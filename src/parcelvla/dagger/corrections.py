"""DAgger-style correction collection.

The failure this fixes
----------------------
A policy trained purely on human demonstrations only ever saw states a competent
demonstrator visits. The moment it makes a small error it is in a state no
demonstration covers, the next prediction is worse, and the error compounds. This is
the covariate-shift problem, and on the parcel task it looked like: the gripper closes
two centimetres short, the bag is not in the hand, and the policy — having never seen
"holding nothing after a grasp attempt" — lifts anyway.

More demonstrations do not fix it. They add more of the same on-distribution states.
What fixes it is demonstrations **at the states the policy itself reaches**, which is
what DAgger prescribes and what this module collects.

How it works in practice
------------------------
The policy runs. A human watches with a SpaceMouse in hand. When the policy is about
to fail — or has just failed — the human takes over, corrects, and releases. The
corrected segment is labelled, and only the corrected segments are aggregated into the
next training round.

Two design choices worth defending
----------------------------------
**A window before the intervention is kept, not just the intervention itself.** By the
time a human reacts, the policy has already been in trouble for several frames. The
interesting states are the ones *leading into* the failure, so
``pre_intervention_frames`` captures them. Training only on the corrections themselves
teaches recovery but not avoidance.

**Corrections are weighted above demonstrations.** They are rarer and they cover
exactly the states the policy gets wrong, so ``sample_weight`` defaults above 1.0. The
alternative — letting a few hundred corrective frames drown in tens of thousands of
demonstration frames — is how a DAgger round produces no measurable change.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)


class ControlSource(str, Enum):
    """Who produced the action at a given frame."""

    POLICY = "policy"
    HUMAN = "human"
    BLENDED = "blended"
    """Shared control: the human nudges while the policy still contributes."""


class FailureMode(str, Enum):
    """Why an intervention happened. Recorded so the aggregate is diagnosable."""

    MISSED_GRASP = "missed_grasp"
    """Fingers closed on nothing, or the parcel slipped out."""

    WRONG_APPROACH = "wrong_approach"
    """Reached toward the wrong object or the wrong face of it."""

    STALLED = "stalled"
    """Policy stopped making progress without failing outright."""

    UNSAFE_MOTION = "unsafe_motion"
    """Heading for a collision, a joint limit, or out of the workcell."""

    DROPPED = "dropped"
    """Grasped, then lost it during the lift."""

    OTHER = "other"


@dataclass
class Frame:
    """One control step of a rollout."""

    index: int
    state: np.ndarray
    action: np.ndarray
    source: ControlSource = ControlSource.POLICY
    timestamp: float = field(default_factory=time.time)
    video: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def is_correction(self) -> bool:
        return self.source in (ControlSource.HUMAN, ControlSource.BLENDED)


@dataclass
class Intervention:
    """One human takeover within a rollout."""

    start_frame: int
    end_frame: int
    failure_mode: FailureMode = FailureMode.OTHER
    note: str = ""

    @property
    def length(self) -> int:
        return self.end_frame - self.start_frame + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "length": self.length,
            "failure_mode": self.failure_mode.value,
            "note": self.note,
        }


@dataclass
class Rollout:
    """One attempt at the task, with any interventions that occurred."""

    rollout_id: str
    frames: list[Frame] = field(default_factory=list)
    interventions: list[Intervention] = field(default_factory=list)
    success: bool = False
    task_description: str = ""
    policy_id: str = ""
    started_at: float = field(default_factory=time.time)

    @property
    def length(self) -> int:
        return len(self.frames)

    @property
    def intervened(self) -> bool:
        return bool(self.interventions)

    @property
    def autonomous(self) -> bool:
        """A rollout the policy completed with no human input at all."""
        return not self.intervened

    @property
    def intervention_frames(self) -> int:
        return sum(item.length for item in self.interventions)

    @property
    def intervention_fraction(self) -> float:
        return self.intervention_frames / self.length if self.length else 0.0

    def failure_modes(self) -> list[FailureMode]:
        return [item.failure_mode for item in self.interventions]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollout_id": self.rollout_id,
            "policy_id": self.policy_id,
            "success": self.success,
            "autonomous": self.autonomous,
            "length": self.length,
            "intervention_frames": self.intervention_frames,
            "intervention_fraction": round(self.intervention_fraction, 4),
            "interventions": [item.to_dict() for item in self.interventions],
            "task_description": self.task_description,
        }


@dataclass
class CorrectiveSegment:
    """A contiguous stretch of frames selected for the next training round."""

    rollout_id: str
    start_frame: int
    states: np.ndarray
    actions: np.ndarray
    failure_mode: FailureMode
    sample_weight: float = 1.0
    pre_intervention_frames: int = 0
    """How many of the leading frames precede the human takeover."""

    @property
    def length(self) -> int:
        return int(self.states.shape[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollout_id": self.rollout_id,
            "start_frame": self.start_frame,
            "length": self.length,
            "failure_mode": self.failure_mode.value,
            "sample_weight": self.sample_weight,
            "pre_intervention_frames": self.pre_intervention_frames,
        }


@dataclass
class RolloutStats:
    """Aggregate outcomes over a batch of rollouts - the DAgger round's scorecard."""

    total: int = 0
    successes: int = 0
    autonomous_successes: int = 0
    intervened: int = 0
    failure_counts: dict[str, int] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        return self.successes / self.total if self.total else 0.0

    @property
    def autonomous_success_rate(self) -> float:
        """Succeeded **without** any human input. The number that actually matters."""
        return self.autonomous_successes / self.total if self.total else 0.0

    @property
    def intervention_rate(self) -> float:
        return self.intervened / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollouts": self.total,
            "success_rate": round(self.success_rate, 4),
            "autonomous_success_rate": round(self.autonomous_success_rate, 4),
            "intervention_rate": round(self.intervention_rate, 4),
            "failure_counts": dict(sorted(self.failure_counts.items())),
        }

    def summary(self) -> str:
        lines = [
            f"rollouts                  : {self.total}",
            f"autonomous success rate   : {self.autonomous_success_rate:.1%}",
            f"intervention rate         : {self.intervention_rate:.1%}",
        ]
        if self.failure_counts:
            lines.append("failure modes:")
            for mode, count in sorted(
                self.failure_counts.items(), key=lambda item: -item[1]
            ):
                lines.append(f"  {mode:<18} {count}")
        return "\n".join(lines)


def summarise_rollouts(rollouts: Sequence[Rollout]) -> RolloutStats:
    """Score a batch of rollouts."""
    stats = RolloutStats(total=len(rollouts))
    for rollout in rollouts:
        if rollout.success:
            stats.successes += 1
            if rollout.autonomous:
                stats.autonomous_successes += 1
        if rollout.intervened:
            stats.intervened += 1
        for mode in rollout.failure_modes():
            stats.failure_counts[mode.value] = stats.failure_counts.get(mode.value, 0) + 1
    return stats


@dataclass
class CorrectionAggregator:
    """Turn rollouts into weighted training segments.

    Args:
        pre_intervention_frames: Frames captured *before* the human took over. By the
            time a person reacts the policy has been in trouble for a while, and those
            leading states are what teaches avoidance rather than only recovery.
        post_intervention_frames: Frames captured after the human releases, to cover
            the hand-back moment.
        base_weight: Sampling weight for corrective frames relative to the
            demonstration corpus. Above 1.0 because corrections are rare and
            targeted; at 1.0 a few hundred corrective frames vanish into tens of
            thousands of demonstration frames and the round changes nothing.
        weight_by_failure: Per-mode multipliers, for when one failure mode dominates
            and needs disproportionate coverage.
        min_segment_length: Segments shorter than this are dropped. A two-frame
            twitch is noise, not a correction.
    """

    pre_intervention_frames: int = 10
    post_intervention_frames: int = 5
    base_weight: float = 3.0
    weight_by_failure: dict[FailureMode, float] = field(default_factory=dict)
    min_segment_length: int = 5

    def extract(self, rollout: Rollout) -> list[CorrectiveSegment]:
        """Pull the corrective segments out of one rollout."""
        segments: list[CorrectiveSegment] = []

        for intervention in rollout.interventions:
            start = max(0, intervention.start_frame - self.pre_intervention_frames)
            end = min(
                rollout.length - 1,
                intervention.end_frame + self.post_intervention_frames,
            )
            if end - start + 1 < self.min_segment_length:
                LOGGER.debug(
                    "dropping %s frames from %s: below min_segment_length",
                    end - start + 1,
                    rollout.rollout_id,
                )
                continue

            window = rollout.frames[start : end + 1]
            multiplier = self.weight_by_failure.get(intervention.failure_mode, 1.0)
            segments.append(
                CorrectiveSegment(
                    rollout_id=rollout.rollout_id,
                    start_frame=start,
                    states=np.stack([frame.state for frame in window]),
                    actions=np.stack([frame.action for frame in window]),
                    failure_mode=intervention.failure_mode,
                    sample_weight=self.base_weight * multiplier,
                    pre_intervention_frames=intervention.start_frame - start,
                )
            )

        return segments

    def aggregate(self, rollouts: Iterable[Rollout]) -> list[CorrectiveSegment]:
        """Extract segments across many rollouts."""
        segments: list[CorrectiveSegment] = []
        for rollout in rollouts:
            segments.extend(self.extract(rollout))
        LOGGER.info("aggregated %s corrective segments", len(segments))
        return segments

    def coverage(self, segments: Sequence[CorrectiveSegment]) -> dict[str, Any]:
        """What the aggregated set actually contains.

        Worth looking at before retraining. A round whose corrections are 90% one
        failure mode will fix that mode and may regress the others, and knowing that
        in advance is cheaper than discovering it in the next evaluation.
        """
        if not segments:
            return {"segments": 0, "frames": 0, "by_failure_mode": {}}

        by_mode: dict[str, dict[str, Any]] = {}
        for segment in segments:
            entry = by_mode.setdefault(
                segment.failure_mode.value, {"segments": 0, "frames": 0}
            )
            entry["segments"] += 1
            entry["frames"] += segment.length

        total_frames = sum(segment.length for segment in segments)
        for entry in by_mode.values():
            entry["frame_share"] = round(entry["frames"] / total_frames, 4)

        return {
            "segments": len(segments),
            "frames": total_frames,
            "mean_segment_length": round(total_frames / len(segments), 2),
            "by_failure_mode": dict(sorted(by_mode.items())),
        }


def write_segments(segments: Sequence[CorrectiveSegment], directory: str | Path) -> Path:
    """Write segments plus a manifest, ready to merge into the training corpus."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)

    manifest = []
    for index, segment in enumerate(segments):
        name = f"correction_{index:05d}.npz"
        np.savez_compressed(
            root / name,
            states=segment.states,
            actions=segment.actions,
            sample_weight=segment.sample_weight,
        )
        manifest.append({**segment.to_dict(), "file": name})

    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"segments": manifest, "total_frames": sum(s.length for s in segments)},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest_path
