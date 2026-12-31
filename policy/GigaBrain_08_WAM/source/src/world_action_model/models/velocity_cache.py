"""Joint velocity reuse for Giga World Policy's Euler sampler."""

import math

import torch
from torch.nn import functional as F


class JointVelocityCache:
    def __init__(self, cosine_threshold=0.99, max_skips=3):
        if not math.isfinite(cosine_threshold) or not -1 <= cosine_threshold <= 1:
            raise ValueError("cosine_threshold must be finite and within [-1,1]")
        if isinstance(max_skips, bool) or int(max_skips) != max_skips or max_skips < 0:
            raise ValueError("max_skips must be a nonnegative integer")
        self.threshold, self.limit = float(cosine_threshold), int(max_skips)
        self.previous = self.latest = None
        self.skipped = 0

    def get(self):
        """Reuse only when both modality predictions have stabilized."""
        if self.previous is None or self.skipped >= self.limit:
            return None
        for before, after in zip(self.previous, self.latest):
            similarity = F.cosine_similarity(before.flatten().float()[None], after.flatten().float()[None])
            if similarity.item() < self.threshold:
                return None
        self.skipped += 1
        return self.latest

    def update(self, video, action):
        self.previous, self.latest = self.latest, (video.detach().clone(), action.detach().clone())
        self.skipped = 0


def make_velocity_cache(config):
    if config is None or config is False:
        return None
    if config is True:
        config = {"enabled": True}
    if not isinstance(config, dict):
        raise ValueError("velocity_cache must be a boolean or configuration dict")
    if not config.get("enabled", False):
        return None
    return JointVelocityCache(config.get("cosine_threshold", 0.99), config.get("max_skips", 3))
