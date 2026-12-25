"""Fixed bimanual Slot readouts and masked losses."""

import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F

# Adapted from the RoboDojo training implementation. The caller supplies
# 25 pooled context vectors, one per entity, with no extra input tokens.
FIELDS = ("q1.progress", "q2.phase", "q3.target_bbox", "q4.gripper_bbox",
          "q5.target_delta_m", "q5.gripper_delta_m", "q5.relative_delta_m",
          "q6.contact_xy", "q7.gripper_transition", "q8.contact_transition",
          "q9.obstacle_bbox", "q9.risk_score")


def enabled_slot_fields(settings):
    for field in FIELDS:
        if not settings["head_weights"][field.split(".")[0]]:
            continue
        if field.startswith("q5.") and not settings["metric_delta_enabled"]:
            continue
        if field == "q9.risk_score" and not settings["obstacle_risk_enabled"]:
            continue
        yield field



def normalized_loss(numerator, denominator, *, distributed=True, valid_count=None):
    """Give DDP the global-mean gradient and return detached sufficient statistics."""
    numerator = numerator.float()
    values = [numerator.detach(), torch.as_tensor(denominator, device=numerator.device, dtype=torch.float32)]
    if valid_count is not None:
        values.append(valid_count.detach().float())
    pair = torch.stack(values)
    world = 1
    if distributed and dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(pair)
    divisor = torch.where(pair[1] > 0, pair[1], 1.0)
    backward = world * numerator / divisor
    logged = pair[0] / divisor
    return backward + (logged - backward.detach()), pair


def slot_weights(settings):
    points = settings["head_weights"]
    fields = tuple(enabled_slot_fields(settings))
    total = sum(points[head] for head in {name.split(".")[0] for name in fields})
    result = {}
    for name in fields:
        head = name.split(".")[0]
        scale = 1 / 3 if head == "q5" else 1
        if head == "q9" and settings["obstacle_risk_enabled"]:
            scale = 0.9 if name == "q9.obstacle_bbox" else 0.1
        result[name] = points[head] * scale / total
    return result


def class_weights(counts):
    counts = torch.as_tensor(counts, dtype=torch.float32)
    if counts.sum() == 0:
        return torch.ones_like(counts)
    return (counts.mean() / counts.clamp_min(1)).sqrt().clamp(0.5, 3)


def xyxy(box):
    center, extent = box[..., :2], box[..., 2:] / 2
    return torch.cat([center - extent, center + extent], dim=-1)


def cxcywh(box):
    low, high = box[..., :2], box[..., 2:]
    return torch.cat([(low + high) / 2, high - low], dim=-1)


def box_decode(raw):
    low = raw[..., :2].float().sigmoid()
    high = low + (1 - low) * raw[..., 2:].float().sigmoid()
    return torch.cat([low, high], dim=-1)


def box_overlap(pred, target):
    def area(lower, upper):
        return (upper - lower).clamp_min(0).prod(-1)

    p0, p1 = pred[..., :2], pred[..., 2:]
    t0, t1 = target[..., :2], target[..., 2:]
    inter = area(torch.maximum(p0, t0), torch.minimum(p1, t1))
    union = area(p0, p1) + area(t0, t1) - inter
    enclosing = area(torch.minimum(p0, t0), torch.maximum(p1, t1))
    iou = inter / union.clamp_min(1e-8)
    return iou, iou - (enclosing - union) / enclosing.clamp_min(1e-8)


def box_loss(pred, label):
    _, giou = box_overlap(pred, xyxy(label))
    smooth = F.smooth_l1_loss(cxcywh(pred), label, reduction="none", beta=0.05).mean(-1)
    return smooth + 0.5 * (1 - giou)


class RoboDojoSlotHeads(nn.Module):
    def __init__(self, hidden_size, settings):
        super().__init__()
        self.weights = slot_weights(settings)
        self.projections = nn.ModuleDict({
            role: nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 256), nn.GELU())
            for role in ("global", "arm", "target", "relation", "obstacle")
        })
        self.relation = nn.Sequential(nn.Linear(768, 256), nn.GELU())
        self.q1 = nn.Linear(256, 2)
        self.q2 = nn.Linear(256, 18)
        self.q3 = nn.Linear(256, 8)
        self.q4 = nn.Linear(256, 8)
        self.q6 = nn.Linear(256, 2)
        self.q7 = nn.Linear(256, 4)
        self.q8 = nn.Linear(256, 4)
        self.q9 = nn.Linear(256, 8)
        if settings["metric_delta_enabled"]:
            self.target_delta = nn.Linear(256, 3)
            self.gripper_delta = nn.Linear(256, 3)
        if settings["obstacle_risk_enabled"]:
            self.risk = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 1))

    def forward(self, slots):
        b = slots.size(0)
        if slots.shape[1] != 25:
            raise ValueError("Expected 25 entity features")
        global_slot = self.projections["global"](slots[:, 0])
        arms = self.projections["arm"](slots[:, 1:3])
        targets = self.projections["target"](slots[:, 3:9])
        relations = self.projections["relation"](slots[:, 9:21]).reshape(b, 2, 6, 256)
        obstacles = self.projections["obstacle"](slots[:, 21:25])
        combined = self.relation(torch.cat([relations, arms[:, :, None].expand(-1, -1, 6, -1),
                                            targets[:, None].expand(-1, 2, -1, -1)], dim=-1))
        outputs = {
            "q1.progress": self.q1(global_slot).float().sigmoid(),
            "q2.phase": self.q2(arms).reshape(b, 2, 2, 9),
            "q3.target_bbox": box_decode(self.q3(targets).reshape(b, 6, 2, 4)),
            "q4.gripper_bbox": box_decode(self.q4(arms).reshape(b, 2, 2, 4)),
            "q6.contact_xy": self.q6(combined).float().sigmoid(),
            "q7.gripper_transition": self.q7(arms),
            "q8.contact_transition": self.q8(combined),
            "q9.obstacle_bbox": box_decode(self.q9(obstacles).reshape(b, 4, 2, 4)),
        }
        if hasattr(self, "target_delta"):
            targets = self.target_delta(targets).float()
            arms_delta = self.gripper_delta(arms).float()
            outputs.update({"q5.target_delta_m": targets, "q5.gripper_delta_m": arms_delta,
                            "q5.relative_delta_m": arms_delta[:, :, None] - targets[:, None]})
        if hasattr(self, "risk"):
            pairs = torch.cat([obstacles[:, :, None].expand(-1, -1, 2, -1),
                               arms[:, None].expand(-1, 4, -1, -1)], dim=-1)
            outputs["q9.risk_score"] = self.risk(pairs).squeeze(-1).float().sigmoid()
        return outputs

    def loss(self, predictions, targets, counts, *, distributed):
        results, stats, weighted = {}, {}, []
        for name, scale in self.weights.items():
            prediction = predictions[name].float()
            mask = targets[name]["mask"].bool()
            y = targets[name]["value"][mask]
            x = prediction[mask]
            denominator = mask.sum()
            if name in ("q2.phase", "q7.gripper_transition", "q8.contact_transition"):
                weights = class_weights(counts[name]).to(x.device) if name in counts else None
                numerator = F.cross_entropy(x, y.long(), weight=weights, reduction="sum")
                if weights is not None:
                    denominator = weights[y.long()].sum()
            elif name.endswith("_bbox"):
                numerator = box_loss(x, y.float()).sum()
            else:
                beta = 0.05 if name in ("q1.progress", "q9.risk_score") else 0.02
                units = F.smooth_l1_loss(x, y.float(), reduction="none", beta=beta)
                numerator = (units.mean(-1) if prediction.ndim > mask.ndim else units).sum()
            loss, summary = normalized_loss(numerator, denominator, distributed=distributed, valid_count=mask.sum())
            weighted.append(scale * loss)
            stats[name] = summary[:2]
            results[f"slot/{name}"] = loss.detach()
            results[f"slot/{name}_weighted"] = loss.detach() * scale
            results[f"slot/{name}_valid"] = summary[2]
            results[f"slot/{name}_numerator"] = summary[0]
            results[f"slot/{name}_denominator"] = summary[1]
        # Every enabled metric still has its own coefficient when a field is empty.
        return sum(weighted), results, stats
