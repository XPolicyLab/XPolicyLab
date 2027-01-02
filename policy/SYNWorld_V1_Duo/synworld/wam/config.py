"""Architecture of the video and action streams in a SYNWorld-V1 snapshot."""

from typing import Literal

from pydantic import BaseModel, PositiveFloat, PositiveInt


class ActionConfig(BaseModel, frozen=True, allow_inf_nan=False):
    """Action token width, hidden dimensions and temporal RoPE reference rate."""

    action_dim: Literal[71]
    dim: PositiveInt
    ffn_dim: PositiveInt
    rope_reference_fps: PositiveFloat


class WAMConfig(BaseModel, frozen=True, allow_inf_nan=False):
    """Dimensions used by the joint transformer and its input and output projections."""

    model_type: Literal["synworld_v1_wam"]
    patch_size: tuple[Literal[1], Literal[2], Literal[2]]
    text_len: Literal[512]
    in_dim: Literal[48]
    out_dim: Literal[48]
    dim: Literal[3072]
    ffn_dim: PositiveInt
    freq_dim: Literal[256]
    text_dim: Literal[4096]
    num_heads: Literal[24]
    num_layers: PositiveInt
    eps: PositiveFloat
    action_config: ActionConfig
