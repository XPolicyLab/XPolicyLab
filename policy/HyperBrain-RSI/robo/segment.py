import hashlib
import threading
from collections import OrderedDict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

THRESHOLD = 0.4
DUPLICATE_IOU = 0.7
CACHE_IMAGES = 4
CACHE_TEXTS = 64
COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230), (210, 245, 60), (0, 128, 128), (170, 110, 40)]


class Segmenter:
    def __init__(self, weights_dir, device="cuda"):
        self.weights_dir = str(weights_dir)
        self.device = device
        self.dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.detector = None
        self.cache = {}
        self.texts = OrderedDict()
        self.lock = threading.Lock()

    def load(self):
        if self.detector is not None:
            return
        from transformers import Sam3Model, Sam3Processor, Sam3TrackerModel
        self.processor = Sam3Processor.from_pretrained(self.weights_dir)
        self.detector = Sam3Model.from_pretrained(self.weights_dir, dtype=self.dtype).to(self.device).eval()
        tracker = Sam3TrackerModel.from_pretrained(self.weights_dir, dtype=self.dtype)
        tracker.vision_encoder.backbone = self.detector.vision_encoder.backbone
        self.tracker = tracker.to(self.device).eval()

    def segment(self, image, text, hint=None, threshold=None):
        with self.lock:
            return self._segment(image, text, hint, threshold)

    @torch.inference_mode()
    def _segment(self, image, text, hint, threshold):
        self.load()
        image = np.asarray(image)
        h, w = image.shape[:2]
        feats = self.features(image)
        text_embeds, text_mask = self.text(text)
        out = self.detector(vision_embeds=feats["vision"], text_embeds=text_embeds, attention_mask=text_mask)
        scores = (out.pred_logits.sigmoid() * out.presence_logits.sigmoid())[0].float()
        keep = torch.nonzero(scores > (THRESHOLD if threshold is None else threshold)).flatten()
        keep = keep[scores[keep].argsort(descending=True)]
        if len(keep) == 0:
            return []
        masks = F.interpolate(out.pred_masks[0, keep][None].float(), size=(h, w), mode="bilinear",
                              align_corners=False)[0] > 0
        masks = masks.cpu().numpy()
        found = []
        for score, mask in zip(scores[keep].tolist(), masks):
            if not mask.any() or any(iou(mask, f["mask"]) > DUPLICATE_IOU for f in found):
                continue
            found.append({"mask": mask, "box": box_of(mask), "score": round(score, 3)})
        if hint is not None:
            found.sort(key=lambda f: distance(f["mask"], hint))
        return found

    def segment_point(self, image, uv):
        with self.lock:
            return self._segment_point(image, uv)

    @torch.inference_mode()
    def _segment_point(self, image, uv):
        self.load()
        image = np.asarray(image)
        h, w = image.shape[:2]
        size = self.tracker.prompt_encoder.input_image_size
        point = torch.tensor([[[[uv[0] * size / w, uv[1] * size / h]]]], dtype=self.dtype, device=self.device)
        label = torch.ones((1, 1, 1), dtype=torch.int, device=self.device)
        out = self.tracker(image_embeddings=self.tracker_features(image), input_points=point, input_labels=label,
                           multimask_output=True)
        if out.object_score_logits.item() <= 0:
            return None
        best = out.iou_scores[0, 0].float().argmax().item()
        mask = F.interpolate(out.pred_masks[0, 0, best][None, None].float(), size=(h, w), mode="bilinear",
                             align_corners=False)[0, 0] > 0
        mask = mask.cpu().numpy()
        if not mask.any():
            return None
        return {"mask": mask, "box": box_of(mask), "score": round(out.iou_scores[0, 0, best].item(), 3)}

    def features(self, image):
        key = hashlib.sha1(image.tobytes()).hexdigest() + str(image.shape)
        if key not in self.cache:
            if len(self.cache) >= CACHE_IMAGES:
                self.cache.pop(next(iter(self.cache)))
            pixels = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
            self.cache[key] = {"vision": self.detector.vision_encoder(pixels), "tracker": None}
        return self.cache[key]

    def tracker_features(self, image):
        feats = self.features(image)
        if feats["tracker"] is None:
            hidden = feats["vision"].last_hidden_state
            side = self.tracker.prompt_encoder.image_embedding_size
            spatial = hidden.view(hidden.shape[0], *side, -1).permute(0, 3, 1, 2)
            maps = list(self.tracker.vision_encoder.neck(spatial)[0][:-1])
            maps[0] = self.tracker.mask_decoder.conv_s0(maps[0])
            maps[1] = self.tracker.mask_decoder.conv_s1(maps[1])
            maps[-1] = maps[-1] + self.tracker.no_memory_embedding.view(1, -1, 1, 1)
            feats["tracker"] = maps
        return feats["tracker"]

    def text(self, text):
        if text not in self.texts:
            tokens = self.processor(text=text, return_tensors="pt").to(self.device)
            embeds = self.detector.get_text_features(input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"])
            self.texts[text] = (embeds, tokens["attention_mask"])
            if len(self.texts) > CACHE_TEXTS:
                self.texts.popitem(last=False)
        else:
            self.texts.move_to_end(text)
        return self.texts[text]


def box_of(mask):
    rows, cols = np.nonzero(mask)
    return (int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max()))


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / union if union else 0.0


def distance(mask, uv):
    rows, cols = np.nonzero(mask)
    return float(np.min((cols - uv[0]) ** 2 + (rows - uv[1]) ** 2)) ** 0.5


def overlay(image, candidates, path, hint=None):
    img = np.asarray(image, np.uint8).copy()
    for i, c in enumerate(candidates):
        color = COLORS[i % len(COLORS)]
        m = c["mask"]
        img[m] = (0.8 * img[m] + 0.2 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, contours, -1, color, 2, cv2.LINE_AA)
    for i, c in enumerate(candidates):
        x0, y0, x1, _ = c["box"]
        label = str(i + 1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        x, y = min(max((x0 + x1 - tw) // 2 - 2, 0), img.shape[1] - tw - 4), max(y0 - 3, th + 4)
        cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y), COLORS[i % len(COLORS)], -1)
        cv2.putText(img, label, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if hint is not None:
        cv2.drawMarker(img, (int(round(hint[0])), int(round(hint[1]))), (255, 255, 0), cv2.MARKER_CROSS, 12, 2)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
