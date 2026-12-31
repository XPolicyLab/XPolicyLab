"""Shared augmentation draws; only the current observed image gets pixel noise."""

import torch


def blend_strength(settings, generator=None, *, device=None, shape=()):
    probability = settings.get("probability", 0.0)
    if not probability:
        return torch.zeros(shape, device=device)
    low, high = settings["range"]
    selected = torch.rand(shape, device=device, generator=generator) < probability
    if not shape and not selected:
        return selected.float()
    uniform = torch.rand(shape, device=device, generator=generator)
    return selected * (low + (high - low) * uniform)


def jitter_clips(clips, settings, generator):
    if not any(settings.values()):
        return clips
    from torchvision.transforms.v2 import functional as F

    operations = [("brightness", F.adjust_brightness), ("contrast", F.adjust_contrast),
                  ("saturation", F.adjust_saturation), ("hue", F.adjust_hue)]
    device = generator.device if generator is not None else clips[0].device
    order = torch.randperm(len(operations), generator=generator, device=device).tolist()
    factors = {}
    # v2 samples factors in B/C/S/H order, then applies the shared permutation.
    for key, _ in operations:
        amount = settings.get(key, 0)
        if amount:
            center = 0 if key == "hue" else 1
            low = center - amount if key == "hue" else max(0, center - amount)
            factors[key] = torch.empty((), device=device).uniform_(low, center + amount, generator=generator).item()
    for i in order:
        key, op = operations[i]
        if key in factors:
            clips = [op(clip, factors[key]) for clip in clips]
    return clips
