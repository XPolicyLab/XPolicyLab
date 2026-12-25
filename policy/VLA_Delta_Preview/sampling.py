"""Generate per-environment XR1 noise without changing the shared runtime."""
import torch
from torch.overrides import TorchFunctionMode


class ActionNoise(TorchFunctionMode):
    """Independent streams start from the same seed regardless of batch position."""
    def __init__(self, streams, keys, seed, shape):
        self.streams, self.keys, self.seed = streams, keys, seed
        self.shape = (len(keys), *shape)
        self.draws = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not torch.randn_like or tuple(args[0].shape) != self.shape:
            return func(*args, **kwargs)
        if kwargs or self.draws:
            raise RuntimeError("Unexpected XR1 noise call")
        self.draws += 1
        rows = []
        for key, row in zip(self.keys, args[0]):
            if key not in self.streams:
                self.streams[key] = torch.Generator(device=row.device).manual_seed(self.seed)
            rows.append(torch.randn(row.shape, generator=self.streams[key],
                                    dtype=row.dtype, device=row.device))
        return torch.stack(rows)
