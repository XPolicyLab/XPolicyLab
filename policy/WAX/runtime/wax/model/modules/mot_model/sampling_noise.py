"""Per-example diffusion noise, independent of request batching and ordering."""

import torch


def sample_noise(*shape, device, dtype, generator=None):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    if isinstance(generator, list):
        if len(generator) != shape[0]:
            raise ValueError("One noise generator is required per batch example")
        return torch.cat(
            [torch.randn((1, *shape[1:]), device=device, dtype=dtype, generator=item) for item in generator], dim=0
        )
    return torch.randn(*shape, device=device, dtype=dtype, generator=generator)
