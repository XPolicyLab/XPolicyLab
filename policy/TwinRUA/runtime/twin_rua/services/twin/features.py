"""Process switches sampled once per twin episode."""
from dataclasses import dataclass
import os

def enabled(name, default='0', *, allow_empty=True):
    value = os.environ.get(name, default).strip().casefold()
    if value in ('1', 'true', 'on'):
        return True
    if value in ('0', 'false', 'off') or allow_empty and not value:
        return False
    raise ValueError(f'{name} must be on or off')

@dataclass(frozen=True)
class TwinFeatures:
    recovery: bool = False
    effects: bool = False
    geometry: bool = False
    stale_pose: bool = False
    row_budget: bool = False
    relocate: bool = False
    history: bool = False
    compact_budget: bool = False
    identity_guard: bool = False
    robot_visual_mask: bool = False
    thin_grip_fix: bool = False
    stationary_reanchor: bool = False
    tracking_fix: bool = False
    queue_coalesce: bool = False

    @classmethod
    def from_environment(cls):
        def flag(name):
            prefix = 'RD_' if name in ('robot_visual_mask', 'thin_grip_fix') else 'RD_TWIN_'
            return enabled(prefix + name.upper(), '1' if name in ('recovery','effects','geometry') else '0', allow_empty=False)
        return cls(**{name: flag(name) for name in cls.__annotations__})

def features(host):
    return getattr(host, 'features', TwinFeatures())
