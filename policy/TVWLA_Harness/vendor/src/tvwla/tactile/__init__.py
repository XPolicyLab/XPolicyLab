"""Fast-loop tactile processing, Mini-TWM world model, and ORL/PPO residual learning."""

from tvwla.tactile.descriptor import TactileDescriptorExtractor
from tvwla.tactile.episode_buffer import EpisodeBuffer, EpisodeTrace
from tvwla.tactile.gating import GateDecision, GateMode, ResidualAuthorityGate
from tvwla.tactile.mini_twm import MiniTWM, TWMOutput
from tvwla.tactile.residual_ppo import ResidualPPOPolicy, build_ppo_observation, compute_tactile_reward
from tvwla.tactile.trainer import OnlineORLTrainer, ORLUpdateMetrics

__all__ = [
    "EpisodeBuffer",
    "EpisodeTrace",
    "GateDecision",
    "GateMode",
    "MiniTWM",
    "ORLUpdateMetrics",
    "OnlineORLTrainer",
    "ResidualAuthorityGate",
    "ResidualPPOPolicy",
    "TWMOutput",
    "TactileDescriptorExtractor",
    "build_ppo_observation",
    "compute_tactile_reward",
]
