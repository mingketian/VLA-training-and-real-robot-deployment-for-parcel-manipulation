"""Reinforcement learning on top of the frozen VLA: reward, bounded residual, rounds."""

from parcelvla.rl.loop import (
    Episode,
    ReplayBuffer,
    RoundResult,
    TrainingLoop,
    Transition,
    seed_from_corrections,
)
from parcelvla.rl.residual import (
    CEMConfig,
    CEMResult,
    LinearResidual,
    ResidualBounds,
    fit_residual,
)
from parcelvla.rl.reward import (
    PARCEL_REWARD,
    Outcome,
    RewardBreakdown,
    RewardSpec,
    StepContext,
    episode_return,
    sanity_check,
)

__all__ = [
    "CEMConfig", "CEMResult", "LinearResidual", "ResidualBounds", "fit_residual",
    "PARCEL_REWARD", "Outcome", "RewardBreakdown", "RewardSpec", "StepContext",
    "episode_return", "sanity_check",
    "Episode", "ReplayBuffer", "RoundResult", "TrainingLoop", "Transition",
    "seed_from_corrections",
]
