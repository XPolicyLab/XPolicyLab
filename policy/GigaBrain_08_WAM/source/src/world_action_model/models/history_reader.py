"""Dynamic history readers between the video and action streams (DynMoT).

After selected MoT layers, a gated residual branch lets one stream read a
content-routed mixture of the other stream's earlier layer outputs:

* ``action_reads_video``: action tokens read video hidden states of completed layers.
* ``video_reads_action``: future video tokens read action hidden states; the
  clean video prefix is never written.
* ``both``: two independent readers that read the same pre-write snapshots.

Routing is ``dynamic``/``content``: a query from the destination stream is
scored against one key per candidate source layer; source keys are per source.
Parameter names match the checkpoint's ``dynamic_history_reader.*`` tensors.
Only the configurations of released checkpoints are implemented.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def sinusoidal_embedding(dim, position):
    phase = torch.outer(position.type(torch.float64),
                        torch.pow(10000, -torch.arange(dim // 2, dtype=torch.float64,
                                                       device=position.device).div(dim // 2)))
    return torch.cat([torch.cos(phase), torch.sin(phase)], dim=1).to(position.dtype)


class TimestepEmbedding(nn.Module):
    def __init__(self, freq_dim, dim):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, timestep):
        return self.mlp(sinusoidal_embedding(self.freq_dim, timestep))


class _ReadAttention(nn.Module):
    def __init__(self, query_dim, condition_dim, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(query_dim)
        self.query = nn.Linear(query_dim, condition_dim)
        self.key = nn.Linear(condition_dim, condition_dim)
        self.value = nn.Linear(condition_dim, condition_dim)
        self.output = nn.Linear(condition_dim, query_dim)

    def forward(self, x, context):
        def split(t):
            return t.reshape(t.shape[0], t.shape[1], self.heads, -1).transpose(1, 2)

        q = split(self.query(self.norm(x)))
        k, v = split(self.key(context)), split(self.value(context))
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.output(out.transpose(1, 2).flatten(2))


class _ActionQuery(nn.Module):
    """Action demand: mean action token, action time embedding and first-frame summary."""

    def __init__(self, action_dim, video_dim, router_dim):
        super().__init__()
        self.action_router = nn.Linear(action_dim, router_dim)
        self.action_time_router = nn.Linear(action_dim, router_dim)
        self.obs_router = nn.Linear(video_dim, router_dim)
        self.router_norm = nn.LayerNorm(router_dim)

    def forward(self, action, action_time, obs):
        state = (self.action_router(action.mean(dim=1))
                 + self.action_time_router(action_time.to(action.dtype))
                 + self.obs_router(obs.to(action.dtype)))
        return F.silu(self.router_norm(state)).unsqueeze(1)


class _VideoQuery(nn.Module):
    """Future-video demand: mean future token, raw video time and first-frame summary."""

    def __init__(self, video_dim, router_dim):
        super().__init__()
        self.video_router = nn.Linear(video_dim, router_dim)
        self.video_time_router = TimestepEmbedding(256, router_dim)
        self.obs_router = nn.Linear(video_dim, router_dim)
        self.router_norm = nn.LayerNorm(router_dim)

    def forward(self, video, video_time, obs):
        state = (self.video_router(video.mean(dim=1))
                 + self.video_time_router(video_time.to(dtype=video.dtype))
                 + self.obs_router(obs.to(dtype=video.dtype)))
        return F.silu(self.router_norm(state)).unsqueeze(1)


class _ContentKey(nn.Module):
    def __init__(self, condition_dim, router_dim):
        super().__init__()
        self.norm = nn.LayerNorm(condition_dim)
        self.hidden = nn.Linear(condition_dim + router_dim, router_dim)
        self.output = nn.Linear(router_dim, router_dim)
        nn.init.zeros_(self.output.weight)  # Uniform initial routing.
        nn.init.zeros_(self.output.bias)

    def forward(self, summary, time):
        return self.output(F.silu(self.hidden(torch.cat((self.norm(summary), time), dim=-1))))


def _resolve_source_map(source_map, num_layers):
    if not source_map:
        raise ValueError("source_map must not be empty")
    resolved = {}
    for stage, sources in source_map.items():
        stage, sources = int(stage), tuple(int(j) for j in sources)
        if stage in resolved or not 0 <= stage < num_layers:
            raise ValueError(f"Duplicate/out-of-range injection layer: {stage}")
        if not sources or len(set(sources)) != len(sources) or any(j < 0 or j > stage for j in sources):
            raise ValueError(f"Sources at layer {stage} must be distinct completed layers")
        resolved[stage] = sources
    return dict(sorted(resolved.items()))


def _video_time(video_time, batch, like):
    if video_time is None:
        raise ValueError("Dynamic history requires the raw video timestep")
    time = video_time.reshape(-1).to(device=like.device, dtype=like.dtype)
    if time.numel() == 1:
        time = time.expand(batch)
    if time.numel() != batch:
        raise ValueError("video timestep must contain one scalar per batch item")
    return time


class _Reader(nn.Module):
    """Shared structure: per-source norms, projection, routing and gated attention."""

    def __init__(self, *, source_map, num_layers, query_dim, source_dim, router_dim, condition_dim,
                 reader_heads, checkpoint_reader):
        super().__init__()
        if condition_dim <= 0 or reader_heads <= 0 or condition_dim % reader_heads:
            raise ValueError("condition_dim must be positive and divisible by reader_heads")
        if min(query_dim, source_dim, router_dim) <= 0:
            raise ValueError("Reader dimensions must be positive")
        self.source_map = _resolve_source_map(source_map, num_layers)
        self.source_layers = tuple(sorted({j for ids in self.source_map.values() for j in ids}))
        self.router_dim = router_dim
        self.checkpoint_reader = bool(checkpoint_reader)
        self.source_norms = nn.ModuleDict({str(j): nn.LayerNorm(source_dim) for j in self.source_layers})
        self.shared_projector = nn.Linear(source_dim, condition_dim)
        self.attentions = nn.ModuleDict({str(i): _ReadAttention(query_dim, condition_dim, reader_heads)
                                         for i in self.source_map})
        self.residual_gates = nn.ParameterDict({str(i): nn.Parameter(torch.zeros(())) for i in self.source_map})
        self.mixed = {str(i): len(ids) for i, ids in self.source_map.items() if len(ids) > 1}
        self.static_logits = nn.ParameterDict({k: nn.Parameter(torch.zeros(n)) for k, n in self.mixed.items()})

    def _mixed_sources(self):
        return sorted({j for stage in self.mixed for j in self.source_map[int(stage)]})

    def _build_keys(self, condition_dim, router_dim):
        # Distinct per-source key encoders start identical (uniform routing).
        prototype = _ContentKey(condition_dim, router_dim)
        for source in self._mixed_sources():
            key = _ContentKey(condition_dim, router_dim)
            key.load_state_dict(prototype.state_dict(), strict=True)
            self.key_encoders[str(source)] = key

    def _read(self, stage, destination, sources, scores):
        ids = self.source_map[stage]
        if len(sources) != len(ids):
            raise ValueError("History tensor count differs from the configured source_map")
        shape = sources[0].shape
        projected = []
        for j, hidden in zip(ids, sources):
            if hidden.ndim != 3 or hidden.shape != shape or hidden.shape[0] != destination.shape[0]:
                raise ValueError("History sources must share one [B, tokens, dim] layout")
            projected.append(self.shared_projector(self.source_norms[str(j)](hidden.to(destination.dtype))))
        if len(ids) == 1:
            alpha = torch.ones(destination.shape[0], 1, device=destination.device, dtype=torch.float32)
        else:
            query, keys = scores(tuple(projected))
            with torch.autocast(device_type=destination.device.type, enabled=False):
                delta = torch.matmul(query.float(), keys.float().transpose(1, 2)).squeeze(1)
            alpha = (self.static_logits[str(stage)].float().unsqueeze(0) + delta / self.router_dim ** 0.5).softmax(-1)
        context = None
        for position, z in enumerate(projected):
            weighted = z * alpha[:, position, None, None].to(z.dtype)
            context = weighted if context is None else context + weighted
        readout = self.attentions[str(stage)](destination, context)
        return destination + self.residual_gates[str(stage)].tanh().to(destination.dtype) * readout


class VideoToActionReader(_Reader):
    """Action tokens read routed video history (``action_reads_video``)."""

    direction = "action_reads_video"

    def __init__(self, *, source_map, num_layers, video_dim, action_dim, condition_dim=1024, router_dim=256,
                 reader_heads=8, checkpoint_reader=True):
        super().__init__(source_map=source_map, num_layers=num_layers, query_dim=action_dim,
                         source_dim=video_dim, router_dim=router_dim, condition_dim=condition_dim,
                         reader_heads=reader_heads, checkpoint_reader=checkpoint_reader)
        self.action_dim, self.video_dim = action_dim, video_dim
        self.query_encoders = nn.ModuleDict()
        self.key_encoders = nn.ModuleDict()
        if self.mixed:
            self.query_encoders["shared"] = _ActionQuery(action_dim, video_dim, router_dim)
            self.video_time_router = TimestepEmbedding(256, router_dim)
            self._build_keys(condition_dim, router_dim)

    def forward(self, action, action_time, video_time, obs, *sources, stage):
        if action.ndim != 3 or action.shape[-1] != self.action_dim or not action.shape[1]:
            raise ValueError("Action hidden states must have nonempty layout [B, Ta, Da]")
        batch = action.shape[0]
        time = _video_time(video_time, batch, action)

        def scores(projected):
            if action_time.shape != (batch, self.action_dim) or obs.shape != (batch, self.video_dim):
                raise ValueError("Content query requires action_time [B, Da] and obs [B, Dv]")
            query = self.query_encoders["shared"](action, action_time, obs)
            embedding = self.video_time_router(time)
            keys = [self.key_encoders[str(j)](z.mean(dim=1), embedding)
                    for j, z in zip(self.source_map[stage], projected)]
            return query, torch.stack(keys, dim=1)

        return self._read(stage, action, sources, scores)


class ActionToVideoReader(_Reader):
    """Future video tokens read routed action history (``video_reads_action``)."""

    direction = "video_reads_action"

    def __init__(self, *, source_map, num_layers, video_dim, action_dim, condition_dim=1024, router_dim=256,
                 reader_heads=8, checkpoint_reader=True):
        super().__init__(source_map=source_map, num_layers=num_layers, query_dim=video_dim,
                         source_dim=action_dim, router_dim=router_dim, condition_dim=condition_dim,
                         reader_heads=reader_heads, checkpoint_reader=checkpoint_reader)
        self.action_dim, self.video_dim = action_dim, video_dim
        self.query_encoders = nn.ModuleDict()
        self.key_encoders = nn.ModuleDict()
        if self.mixed:
            self.query_encoders["shared"] = _VideoQuery(video_dim, router_dim)
            self.action_time_router = nn.Linear(action_dim, router_dim)
            self._build_keys(condition_dim, router_dim)

    def forward(self, video, action_time, video_time, obs, *sources, stage):
        if video.ndim != 3 or video.shape[-1] != self.video_dim or not video.shape[1]:
            raise ValueError("Future video hidden states must have nonempty layout [B, Sv, Dv]")
        batch = video.shape[0]
        if action_time.shape != (batch, self.action_dim) or obs.shape != (batch, self.video_dim):
            raise ValueError("Reverse routing requires action_time [B, Da] and obs [B, Dv]")
        time = _video_time(video_time, batch, video)

        def scores(projected):
            query = self.query_encoders["shared"](video, time, obs)
            embedding = self.action_time_router(action_time.to(dtype=video.dtype))
            keys = [self.key_encoders[str(j)](z.mean(dim=1), embedding)
                    for j, z in zip(self.source_map[stage], projected)]
            return query, torch.stack(keys, dim=1)

        return self._read(stage, video, sources, scores)


class BidirectionalReader(nn.Module):
    """Both readers on the same snapshots; neither sees the other's write."""

    direction = "both"

    def __init__(self, **options):
        super().__init__()
        self.action_reads_video = VideoToActionReader(**options)
        self.video_reads_action = ActionToVideoReader(**options)
        self.source_map = self.action_reads_video.source_map
        self.source_layers = self.action_reads_video.source_layers
        self.checkpoint_reader = self.action_reads_video.checkpoint_reader

    def forward(self, future_video, action, action_time, video_time, obs, *sources, stage):
        count = len(self.source_map[stage])
        if len(sources) != 2 * count:
            raise ValueError("Bidirectional history requires all video sources, then all action sources")
        updated_action = self.action_reads_video(action, action_time, video_time, obs, *sources[:count], stage=stage)
        updated_video = self.video_reads_action(future_video, action_time, video_time, obs, *sources[count:],
                                                stage=stage)
        return updated_video, updated_action


READERS = {"action_reads_video": VideoToActionReader, "video_reads_action": ActionToVideoReader,
           "both": BidirectionalReader}
# Accepted configuration values; anything else is rejected rather than ignored.
_FIXED = {"mode": "dynamic", "routing": "content", "query_sharing": "shared", "key_sharing": "per_source",
          "fusion": "residual"}
_IGNORED = {"collect_diagnostics"}


def build_history_reader(config, *, num_layers, video_dim, action_dim):
    """Build the reader described by a checkpoint's ``architecture.dynamic_history``."""
    if not config or not config.get("enabled", False):
        return None
    options = {k: v for k, v in config.items() if k != "enabled" and k not in _IGNORED}
    direction = options.pop("direction", "action_reads_video")
    for key, value in _FIXED.items():
        if options.pop(key, value) != value:
            raise ValueError(f"Unsupported dynamic history setting {key}={config.get(key)!r}; "
                             f"this port implements {key}={value!r}")
    if direction not in READERS:
        raise ValueError(f"Unsupported dynamic history direction: {direction!r}")
    allowed = {"source_map", "condition_dim", "router_dim", "reader_heads", "checkpoint_reader"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unknown dynamic history options: {sorted(unknown)}")
    return READERS[direction](num_layers=num_layers, video_dim=video_dim, action_dim=action_dim, **options)
