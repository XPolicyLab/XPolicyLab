"""Parameter-free patch, rotary-grid and timestep interface for video experts.

Provenance:
    Internal source: archived NOE extraction (F082).
    Source SHA256: 290b5f08c2b8d55042ad84a09f695c3aed10997195cfa2f457393c37e82c54cc.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F082 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch
from einops import rearrange

from noe_wam.model.modules.wam.wan_video_dit import sinusoidal_embedding_1d


class VideoTokenGeometry:
    """Retain the source ``VideoTokenGeometry`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::VideoTokenGeometry; see module provenance (F082).
    """

    def patch_tokens(self, x: torch.Tensor):
        """Retain the source ``VideoTokenGeometry.patch_tokens`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::VideoTokenGeometry.patch_tokens; see module
            provenance (F082).
        """
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError("Video latent spatial dimensions must be even")
        packed = self.patch_embedding(x)
        tokens = rearrange(packed, "b d f h w -> b (f h w) d").contiguous()
        return tokens, tuple(packed.shape[2:])

    def rotary_grid(self, grid: tuple[int, int, int], *, device, row=0, col=0):
        """Retain the source ``VideoTokenGeometry.rotary_grid`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::VideoTokenGeometry.rotary_grid; see module
            provenance (F082).
        """
        f, h, w = grid
        if (
            any(
                n > table.shape[0]
                for n, table in zip((f, row + h, col + w), self.freqs, strict=True)
            )
            or min(row, col) < 0
        ):
            raise ValueError("Video latent grid exceeds the rotary table")
        temporal, height, width = self.freqs
        return (
            torch.cat(
                (
                    temporal[:f, None, None].expand(f, h, w, -1),
                    height[None, row : row + h, None].expand(f, h, w, -1),
                    width[None, None, col : col + w].expand(f, h, w, -1),
                ),
                dim=-1,
            )
            .reshape(f * h * w, 1, -1)
            .to(device)
        )

    def embed_timestep(self, timestep: torch.Tensor):
        """Retain the source ``VideoTokenGeometry.embed_timestep`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::VideoTokenGeometry.embed_timestep; see module
            provenance (F082).
        """
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep).to(
                self.time_embedding[0].weight
            )
        )
        return t, self.time_projection(t).unflatten(1, (6, self.hidden_dim))
