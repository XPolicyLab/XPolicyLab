"""Keep the native EEF16 labels and exact float camera canvas.

Provenance:
    Internal source: archived NOE extraction (F008).
    Source SHA256: 6f9c40d8f7318eb6cbabe7f7c078d04b9707d8929ea19edf559815f5788ea799.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE extracts and narrows the frozen implementation; see the per-symbol mapping for retained and adapted code.
    Audit record: F008 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from pathlib import Path

import torch
from torch.utils.data import Dataset


def select_reference_dataloader() -> None:
    """Retain the source ``select_reference_dataloader`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::select_reference_dataloader; see module
        provenance (F008).
    """
    import noe_wam.dataloader

    path = str(Path(__file__).resolve().parents[1] / "vendor/noe_wam/dataloader")
    if path not in noe_wam.dataloader.__path__:
        noe_wam.dataloader.__path__.insert(0, path)


select_reference_dataloader()


class RobotwinEEF16(Dataset):
    """Retain the source ``RobotwinEEF16`` class with documented adaptations.

    Provenance:
        Adapted from archived NOE source::RobotwinEEF16; see module provenance (F008).
    """

    def __init__(self, dataset):
        """Retain the source ``RobotwinEEF16.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::RobotwinEEF16.__init__; see module
            provenance (F008).
        """
        self.dataset = dataset

    def __len__(self):
        """Retain the source ``RobotwinEEF16.__len__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::RobotwinEEF16.__len__; see module provenance
            (F008).
        """
        return len(self.dataset)

    def __getitem__(self, index):
        """Retain the source ``RobotwinEEF16.__getitem__`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::RobotwinEEF16.__getitem__; see module
            provenance (F008).
        """
        row = self.dataset[index]
        canvas = row["video"]
        if canvas.shape != (3, 9, 384, 320):
            raise ValueError("Expected native three-view canvas")

        valid = row["action_valid_mask"].bool()
        padded = row["action_is_pad"].bool()[:, None]
        action_mask = valid & ~padded
        forward_valid = row.get("action_forward_valid_mask")
        if forward_valid is None:
            forward_valid = valid | padded
        state = row["proprio"][0]
        state_mask = row["state_mask"][0].bool()
        image_padding = row["image_is_pad"].bool()
        temporal_mask = torch.cat(
            (~image_padding[:1], ~image_padding[1:].view(-1, 4).all(-1))
        )
        result = {
            "rgb": canvas,
            "action": row["action"],
            "action_valid": action_mask,
            "action_forward_valid": forward_valid.bool(),
            "proprio": state,
            "proprio_valid": state_mask,
            "prompt": row["prompt"],
            "video_valid": temporal_mask,
            "action_loss_suppress": row.get(
                "action_loss_suppress", torch.tensor(False)
            ),
        }
        if "video_spatial_valid_mask" in row:
            result["spatial_valid"] = row["video_spatial_valid_mask"].bool()
        return result
