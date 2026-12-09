"""Training-only camera appearance policies at the shared loader boundary.

RNG is keyed by the logical global draw position, not worker scheduling. The
same recovered sample therefore receives the same transform after resume.
Geometry, action/state, masks, prompts and sample membership are untouched.

Provenance:
    Internal source: archived NOE extraction (F060).
    Source SHA256: cbd251c10e5c7730533f681737db83b79bb0d54a804e9c17d166aca83180231e.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F060 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch

from .artifacts import canonical_bytes


def validate_augmentation(value: dict | None) -> dict | None:
    """Retain the source ``validate_augmentation`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::validate_augmentation; see module provenance
        (F060).
    """
    if value is None:
        return None
    from .appearance import PROFILE, validate_policy

    if (
        not isinstance(value, dict)
        or set(value) != {"profile", "parameters"}
        or value["profile"] != PROFILE
    ):
        raise ValueError("augmentation requires a supported profile and parameters")
    return dict(profile=PROFILE, parameters=validate_policy(value["parameters"]))


class TrainingAugmentation:
    """C2R-DR4 includes ColorJitter; never stack a second photometric pass.

    Provenance:
        Extracted from archived NOE source::TrainingAugmentation; see module provenance (F060).
    """

    def __init__(self, policy: dict, *, seed: int):
        """Retain the source ``TrainingAugmentation.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TrainingAugmentation.__init__; see module
            provenance (F060).
        """
        self.policy = validate_augmentation(policy)
        if self.policy is None:
            raise ValueError("TrainingAugmentation requires an enabled policy")
        self.seed = seed

    def __call__(self, sample: dict, *, position: int) -> dict:
        """Retain the source ``TrainingAugmentation.__call__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::TrainingAugmentation.__call__; see module
            provenance (F060).
        """
        from .appearance import _seed, augment_views

        head = sample["rgb"]
        if head.dtype != torch.uint8 or head.ndim != 4 or head.shape[0] != 3:
            raise ValueError("Augmentation expects CPU uint8 RGB [3,T,H,W]")
        cameras = {"head": head.permute(1, 0, 2, 3).float().div(255)}
        if "wrist_rgb" in sample:
            wrists, valid = sample["wrist_rgb"], sample["wrist_valid"]
            wrists = sample.get("wrist_video_rgb", wrists)
            for i, side in enumerate(("left", "right")):
                if bool(valid[i]):
                    cameras[side] = wrists[i].permute(1, 0, 2, 3).float().div(255)
        augmented, receipt = augment_views(
            {},
            cameras,
            self.policy["parameters"],
            seed=_seed(self.seed, f"draw:{position}"),
            causal_style=True,
        )
        result = dict(sample)
        if receipt["applied"]:

            def pixels(value):
                """Retain the source ``TrainingAugmentation.__call__.pixels`` implementation with documented adaptations.

                Provenance:
                    Extracted from archived NOE source::TrainingAugmentation.__call__.pixels; see module
                    provenance (F060).
                """
                return (
                    value.mul(255)
                    .round()
                    .clamp(0, 255)
                    .to(torch.uint8)
                    .permute(1, 0, 2, 3)
                    .contiguous()
                )

            result["rgb"] = pixels(augmented["head"])
            if "wrist_rgb" in sample:
                result["wrist_rgb"] = sample["wrist_rgb"].clone()
                if "wrist_video_rgb" in sample:
                    result["wrist_video_rgb"] = sample["wrist_video_rgb"].clone()
                for i, side in enumerate(("left", "right")):
                    if side in augmented:
                        clip = pixels(augmented[side])
                        result["wrist_rgb"][i] = clip[:, :1]
                        if "wrist_video_rgb" in sample:
                            result["wrist_video_rgb"][i] = clip
        result["_augmentation_json"] = canonical_bytes(receipt).decode("ascii")
        return result
