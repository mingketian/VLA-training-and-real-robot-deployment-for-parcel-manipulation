"""DAgger-style correction collection: detection, aggregation, weighting.

The SpaceMouse itself lives in :mod:`parcelvla.teleop`; this package is about what to
do with what the human did.
"""

from parcelvla.dagger.corrections import (
    ControlSource,
    CorrectionAggregator,
    CorrectiveSegment,
    FailureMode,
    Frame,
    Intervention,
    Rollout,
    RolloutStats,
    summarise_rollouts,
    write_segments,
)
from parcelvla.dagger.teleop import (
    DetectorEvent,
    DetectorSignal,
    FailureDetector,
)
from parcelvla.teleop import SpaceMouseState, SpaceMouseTeleop

__all__ = [
    "ControlSource", "CorrectionAggregator", "CorrectiveSegment", "DetectorEvent",
    "DetectorSignal", "FailureDetector", "FailureMode", "Frame", "Intervention",
    "Rollout", "RolloutStats", "SpaceMouseState", "SpaceMouseTeleop",
    "summarise_rollouts", "write_segments",
]
