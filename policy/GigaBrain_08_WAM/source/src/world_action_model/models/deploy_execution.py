"""Configuration-driven action execution for GigaBrain-0.8-WAM."""

import numpy as np

# EEF20 layout: per arm xyz, rot6d, gripper (left 0-9, right 10-19).
_XYZ = ((0, 1, 2), (10, 11, 12))
_ROT = (tuple(range(3, 9)), tuple(range(13, 19)))
_GRIP = (9, 19)
SELECTION_MODES = ("consensus", "coherence")


def chunk_distance(a, b):
    """Mean per-step distance between two EEF20 chunks: 2 cm of xyz = 0.2 of rot6d = 0.2 of gripper = 1."""
    d = 0.0
    for arm in (0, 1):
        d += np.linalg.norm(a[:, list(_XYZ[arm])] - b[:, list(_XYZ[arm])], axis=1).mean() / 0.02
        d += np.linalg.norm(a[:, list(_ROT[arm])] - b[:, list(_ROT[arm])], axis=1).mean() / 0.2
        d += np.abs(a[:, _GRIP[arm]] - b[:, _GRIP[arm]]).mean() / 0.2
    return float(d)


def medoid(chunks):
    """Index of the chunk with the smallest summed distance to the others (first one on ties)."""
    n = len(chunks)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dist[i, j] = dist[j, i] = chunk_distance(chunks[i], chunks[j])
    return int(dist.sum(1).argmin())


def coherence_distance(chunk, previous_tail, decay=0.9):
    """Distance between the start of ``chunk`` and the unexecuted remainder of the previous chunk, aligned in time
    and weighted ``decay ** t`` (same units as ``chunk_distance``)."""
    n = min(len(chunk), len(previous_tail))
    w = decay ** np.arange(n)
    d = np.zeros(n)
    for arm in (0, 1):
        d += np.linalg.norm(chunk[:n, list(_XYZ[arm])] - previous_tail[:n, list(_XYZ[arm])], axis=1) / 0.02
        d += np.linalg.norm(chunk[:n, list(_ROT[arm])] - previous_tail[:n, list(_ROT[arm])], axis=1) / 0.2
        d += np.abs(chunk[:n, _GRIP[arm]] - previous_tail[:n, _GRIP[arm]]) / 0.2
    return float((w * d).sum() / w.sum())


def selection_settings(config):
    """Validated ``inference.sample_selection``; ``None`` when disabled (one chunk per replan)."""
    if not config:
        return None
    if not isinstance(config, dict) or set(config) - {"mode", "num_samples", "seed_stride", "coherence_decay"}:
        raise ValueError("sample_selection takes mode, num_samples, seed_stride and coherence_decay")
    mode = config.get("mode")
    if mode not in SELECTION_MODES:
        raise ValueError(f"sample_selection.mode must be one of {SELECTION_MODES}")
    k = config.get("num_samples")
    if isinstance(k, bool) or not isinstance(k, int) or k < 3:
        raise ValueError("sample_selection.num_samples must be an integer >= 3")
    stride = config.get("seed_stride", 7919)
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("sample_selection.seed_stride must be a positive integer")
    decay = config.get("coherence_decay", 0.9)
    if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not 0 < decay <= 1:
        raise ValueError("sample_selection.coherence_decay must lie in (0, 1]")
    return {"mode": mode, "num_samples": k, "seed_stride": stride, "coherence_decay": float(decay)}


class ActionExecution:
    """Per-environment execution state: fixed-horizon chunks with an optional contact latch."""

    def __init__(self, config, horizon, checkpoint_binary_dims=()):
        self.config = config
        self.horizon = horizon
        self.binary_dims = tuple(checkpoint_binary_dims)
        self.project_binary_commands = config.get("project_binary_commands", True)
        if type(self.project_binary_commands) is not bool:
            raise ValueError("project_binary_commands must be a boolean")
        self.last_horizon = horizon
        # Contact latch: float32 chunk, optional truncation at the first large predicted gripper change,
        # and per-step gripper commands from the latch state machine (see latch_action).
        latch = config.get("contact_latch") or {}
        self.latch = None
        self.grip_horizon = 0.
        if latch.get("enabled", False):
            from .contact_latch import ContactLatch
            if set(self.binary_dims) & {9, 19, 43}:
                raise ValueError("contact_latch cannot be combined with binary gripper command dimensions")
            self.latch = ContactLatch(latch.get("params"))
            self.grip_horizon = float(latch.get("grip_horizon", 0.) or 0.)
        # Optional multi-sample selection: draw num_samples chunks per replan (noise seeds seed + i * seed_stride) and
        # execute the medoid (consensus) or, after the first chunk of an episode, the chunk closest to the unexecuted
        # remainder of the previous one (coherence). max_executed_steps caps each executed chunk.
        self.selection = selection_settings(config.get("sample_selection"))
        self.num_samples = self.selection["num_samples"] if self.selection else 1
        cap = config.get("max_executed_steps")
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 8):
            raise ValueError("max_executed_steps must be null or an integer >= 8")
        self.max_executed_steps = cap
        self.previous_tail = None

    def prepare(self, actions):
        actions = np.asarray(actions)
        if actions.ndim != 2 or len(actions) == 0 or self.horizon > len(actions):
            raise ValueError("Action chunk must cover the configured execution horizon")
        horizon = self.horizon
        if self.latch is not None:
            from .contact_latch import gripper_horizon
            actions = np.array(actions, np.float32)
            if self.grip_horizon > 0 and actions.shape[-1] == 20:
                horizon = gripper_horizon(actions.astype(np.float64), horizon, self.grip_horizon)
        if self.max_executed_steps is not None:
            horizon = min(horizon, self.max_executed_steps)
        if self.selection is not None and self.selection["mode"] == "coherence":
            tail = np.array(actions, np.float32)
            self.previous_tail = tail[horizon:].copy() if horizon < len(tail) else None
        self.last_horizon = horizon
        return actions[:horizon]

    def sample_seeds(self, seed):
        """Noise seeds for one replan: [seed] without selection, else seed + i * seed_stride."""
        if self.selection is None:
            return [seed]
        return [seed + self.selection["seed_stride"] * i for i in range(self.num_samples)]

    def select(self, chunks):
        """Pick the chunk to execute from the samples of one replan."""
        if len(chunks) == 1:
            return chunks[0]
        chunks = [np.array(chunk, np.float32) for chunk in chunks]
        tail = self.previous_tail
        if self.selection["mode"] == "coherence" and tail is not None and len(tail) >= 4:
            scores = [coherence_distance(chunk, tail, self.selection["coherence_decay"]) for chunk in chunks]
            return chunks[int(np.argmin(scores))]
        return chunks[medoid(chunks)]

    def emit(self, action):
        action = np.array(action, copy=True)
        for dim in self.binary_dims if self.project_binary_commands else ():
            if not 0 <= dim < action.shape[-1]:
                raise ValueError("Binary command dimension exceeds the action width")
            action[..., dim] = np.where(action[..., dim] > .75, 1., -1.)
        return action

    def latch_action(self, action, state, remaining):
        """Apply the contact latch to an emitted action; ``state`` is the raw proprioception of this step and
        ``remaining`` the number of actions still buffered. Identity when the latch is disabled."""
        if self.latch is None:
            return action
        return self.latch.apply(action, state, remaining)

    def reset(self):
        self.last_horizon = self.horizon
        self.previous_tail = None
        if self.latch is not None:
            self.latch.reset()
