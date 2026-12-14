"""Native action profiles and supervision transforms for Canonical55."""

from copy import deepcopy

import numpy as np

from .geometry import matrix6d, rotation6d, transform


DIM = 55
ROBOTWIN = "aloha_agilex"
ASTRIBOT = "astribot_s1"
ROBO = "arx_x5"
ROBO_EEF = [*range(7, 16), *range(24, 33)]
ARX_JOINT = [*range(6), 16, *range(17, 23), 33]
ASTRI_JOINT = [*range(7), 16, *range(17, 24), 33, *range(34, 38), *range(50, 55)]
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def field(name, offset, width=1, kind="linear", **options):
    return dict(name=name, kind=kind, model_offset=offset, width=width, **options)


def field_slots(item):
    start = item["model_offset"]
    width = 9 if item["kind"].startswith("eef_") else item["width"]
    return slice(start, start + width)


def active_mask(action):
    mask = np.zeros(DIM, dtype=bool)
    mask[action.get("prediction_only_indices", [])] = True
    for item in action["fields"]:
        mask[field_slots(item)] = item.get("model_used", True)
    return mask


def preset_profile(recipe):
    embodiment = recipe["embodiment"]
    left_grip = field("left_gripper", 16)
    right_grip = field("right_gripper", 33)
    left_eef = field("left_eef", 7, kind="eef_camera")
    right_eef = field("right_eef", 24, kind="eef_camera")
    action = dict(normalization="action_normalization.json")
    if embodiment == ROBO:
        action.update(
            fields=[field("left_arm_qpos", 0, 6), left_grip, field("right_arm_qpos", 17, 6), right_grip],
            prediction_only_indices=ROBO_EEF,
            absolute_prediction_only_indices=ROBO_EEF,
        )
    elif embodiment == ROBOTWIN:
        action["fields"] = [left_eef, left_grip, right_eef, right_grip]
    elif embodiment == ASTRIBOT:
        eef_only = recipe["profile_name"] in ("astribot_s1_4tasks", "astribot_s1_demo_rtc")
        action["fields"] = [
            field("torso_eef", 41, kind="eef_camera"),
            field("head_qpos", 50, 2, "relative", model_used=not eef_only),
            left_eef, left_grip, right_eef, right_grip,
        ]
        if not eef_only:
            action.update(
                prediction_only_indices=[*range(7), *range(17, 24), *range(34, 38), *range(52, 55)],
                absolute_prediction_only_indices=list(range(34, 38)),
            )
            action["chassis_indices"] = [52, 53, 54]
    else:
        raise ValueError(f"Supply an explicit profile for {embodiment}")
    profile = dict(
        views=[dict(name=name, view_id=i, area=area, multiple=16)
               for i, (name, area) in enumerate(zip(CAMERAS, (120000, 30000, 30000)))],
        latent_frames=(recipe["num_frames"] - 1) // 4 + 1,
        observed_frames=1,
        action_steps=(recipe["num_frames"] - 1) * recipe["video_action_freq"],
        patch_size=1,
        rope_mode="per_view",
        geometry_layers=list(range(10, 25, 2)),
        geometry_size=[280, 504],
        action=action,
    )
    if recipe.get("sparse_history"):
        profile["sparse_history"] = recipe["sparse_history"]
    return profile


def packed_joints(values, slots):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(slots):
        raise ValueError(f"Expected {len(slots)} joint-layout columns, got {values.shape}")
    out = np.zeros((len(values), DIM), dtype=np.float32)
    valid = np.zeros_like(out, dtype=bool)
    out[:, slots] = values
    valid[:, slots] = np.isfinite(values)
    return out, valid


def relative_slots(action):
    indices = set(action.get("prediction_only_indices", []))
    indices.difference_update(action.get("absolute_prediction_only_indices", []))
    return sorted(indices)


def action_targets(profile, actions, valid, reference, ref_valid, camera):
    """Transform labels in place in slot space; absent poses never reach geometry code."""
    spec = profile["action"]
    valid = valid & active_mask(spec)
    actions = np.where(valid, actions, 0).astype(np.float32)
    relative = relative_slots(spec)
    chassis = spec.get("chassis_indices", [])
    relative = sorted(set(relative) - set(chassis))
    valid[:, relative] &= ref_valid[relative]
    actions[:, relative] -= np.where(ref_valid[relative], reference[relative], 0)
    if chassis:
        valid[:, chassis] = (valid[:, chassis].all(1) & ref_valid[chassis].all())[:, None]
        dx, dy, angle = (actions[:, chassis] - reference[chassis]).T
        sine, cosine = np.sin(reference[chassis[2]]), np.cos(reference[chassis[2]])
        actions[:, chassis] = np.stack((cosine * dx + sine * dy, -sine * dx + cosine * dy,
                                        np.arctan2(np.sin(angle), np.cos(angle))), axis=1)
    for item in spec["fields"]:
        kind, slots = item["kind"], field_slots(item)
        if kind == "relative":
            valid[:, slots] &= ref_valid[slots]
            actions[:, slots] -= np.where(ref_valid[slots], reference[slots], 0)
        elif kind.startswith("eef_"):
            rows = valid[:, slots].all(1)
            if kind != "eef_absolute":
                rows &= ref_valid[slots].all()
            valid[:, slots] = rows[:, None]
            if rows.any() and kind != "eef_absolute":
                ref = reference[slots]
                poses = actions[rows, slots]
                delta = poses[:, :3] - ref[:3]
                rotation, origin = matrix6d(poses[:, 3:]), matrix6d(ref[3:])
                if kind == "eef_camera":
                    c = transform(camera)[:3, :3]
                    delta, rotation = delta @ c, c.T @ rotation @ origin.T @ c
                else:
                    rotation = origin.T @ rotation
                actions[rows, slots] = np.concatenate((delta, rotation6d(rotation)), axis=-1)
    return np.where(valid, actions, 0), valid


def export_profile(profile, recipe, seen):
    profile = deepcopy(profile)
    spec = profile["action"]
    spec.pop("chassis_indices", None)  # Chassis is prediction-only, not part of the native wire.
    spec["normalization"] = "action_normalization.json"
    for key in ("prediction_only_indices", "absolute_prediction_only_indices"):
        if key in spec:
            spec[key] = [i for i in spec[key] if seen[i]]
    for item in spec["fields"]:
        if not np.all(seen[field_slots(item)]):
            item["model_used"] = False
    wire = [f"{x['name']}[{7 if x['kind'].startswith('eef_') else x['width']}]" for x in spec["fields"]]
    width = sum(7 if x["kind"].startswith("eef_") else x["width"] for x in spec["fields"])
    camera = {"astribot_s1": "astribot_head", "aloha_agilex": "observation"}.get(recipe["embodiment"], "none")
    profile["rwi"] = dict(
        state_dim=width, action_dim=width,
        state_reference=any(x["kind"] in ("eef_camera", "eef_relative", "relative") for x in spec["fields"]),
        prompt_template=recipe["prompt_template"].rstrip(),
        camera_extrinsic=camera,
        history="sparse" if profile.get("sparse_history") else "single",
        requires_action_stats=True,
        wire_config=dict(video_action_rate=2 if recipe["embodiment"] == ASTRIBOT else 1,
                         video_length=-1 if profile.get("sparse_history") else 1,
                         image_format="raw"),
    )
    return profile, wire


def render_prompt(template, instruction):
    instruction = instruction.strip()
    if not instruction:
        raise ValueError("An instruction is required")
    template = template.rstrip()
    if template != "{instruction}":
        before, after = template.split("{instruction}")
        if instruction.startswith(before) and instruction.endswith(after):
            return instruction
    return template.format(instruction=instruction)
