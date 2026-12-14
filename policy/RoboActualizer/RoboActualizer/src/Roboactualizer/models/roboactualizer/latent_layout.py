"""Token layout of per-camera latents, shared by the latent-cache dataset and online (eval) encoding."""

import torch


def tile_camera_latents(z: torch.Tensor, merge: int = 1) -> torch.Tensor:
    """``[..., V, N, D]`` per-camera tokens (square g x g grid per view) -> ``[..., N', D']``.

    The views are tiled side by side in token space (the [g, V*g] grid a horizontally tiled image gives,
    row-major). ``merge`` m > 1 first concatenates every m x m block of a view channel-wise, channel order
    (dy, dx, D): grid g/m, dim m*m*D.
    """
    *lead, v, n, d = z.shape
    g = int(round(n ** 0.5))
    if g * g != n:
        raise ValueError(f"per-camera latents need a square patch grid, got N={n}")
    z = z.reshape(-1, v, g, g, d)
    if merge > 1:
        if g % merge:
            raise ValueError(f"latent_patch_merge={merge} must divide the per-camera grid {g}")
        gm = g // merge  # [B,V,gm,dy,gm,dx,D] -> [B,V,gm,gm,(dy,dx,D)]
        z = z.reshape(-1, v, gm, merge, gm, merge, d).permute(0, 1, 2, 4, 3, 5, 6)
        g, d = gm, merge * merge * d
        z = z.reshape(-1, v, g, g, d)
    z = z.permute(0, 2, 1, 3, 4).reshape(*lead, g * v * g, d)
    return z
