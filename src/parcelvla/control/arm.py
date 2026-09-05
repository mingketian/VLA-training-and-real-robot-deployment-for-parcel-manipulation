"""Arm command conversion: normalised policy output to Duco poses.

This is the bridge between two incompatible conventions, and it is where a deployment
goes wrong quietly.

**GR00T predicts relative motion.** The `OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT`
embodiment emits, per chunk step, a delta translation and a delta rotation from the
*current* end-effector pose.

**The Duco API takes absolute poses.** ``servoj_pose`` expects an absolute TCP pose in
the robot base frame.

Feeding a relative prediction straight into an absolute interface commands the arm
toward the origin of the base frame. On a 7-DoF cobot holding a payload that is a
mistake you make exactly once, which is why the composition, the bounds, and the
rejection path all live in one auditable module with tests rather than inline in the
control loop.

Three guards, in order of how often they fire
---------------------------------------------
1. **Per-step motion cap.** No single chunk step may translate more than 5 cm or
   rotate more than 0.35 rad. A wild prediction becomes a slow move instead of a fast
   one. This fires most often, usually on the first step after a chunk boundary.
2. **Workcell bounds.** The composed absolute pose must land inside the box the parcel
   table occupies. Outside it is a policy error, not a reachable target.
3. **Joint limits.** Applied after inverse kinematics, mirroring the teach pendant.

Every guard reports *which* bound it hit. "The arm was clamped" is not a diagnosis;
"joint 3 hit its upper limit on chunk step 11" is.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from parcelvla.embodiment.spec import (
    SIASUN_DUAL_ARM,
    ActionSpace,
    CartesianLimits,
    EmbodimentSpec,
    JointLimits,
)

Pose = tuple[float, float, float, float, float, float]
"""TCP pose: x, y, z in metres; rx, ry, rz as an axis-angle rotation vector in radians."""


class GuardKind(str, Enum):
    """Which safety guard modified or rejected a command."""

    STEP_TRANSLATION = "step_translation"
    STEP_ROTATION = "step_rotation"
    WORKCELL_BOUNDS = "workcell_bounds"
    JOINT_LIMIT = "joint_limit"
    NON_FINITE = "non_finite"


@dataclass
class GuardEvent:
    """One guard firing, with enough detail to diagnose it."""

    kind: GuardKind
    detail: str
    step: int = -1
    rejected: bool = False
    """True when the command could not be made safe and was dropped entirely."""

    def __str__(self) -> str:
        prefix = "REJECT" if self.rejected else "clamp "
        where = f"step {self.step}: " if self.step >= 0 else ""
        return f"[{prefix}] {where}{self.kind.value} - {self.detail}"


def _finite(values: Sequence[float]) -> bool:
    return all(math.isfinite(float(value)) for value in values)


def _norm3(vector: Sequence[float]) -> float:
    return math.sqrt(sum(float(component) ** 2 for component in vector[:3]))


@dataclass
class ArmCommandConverter:
    """Turn one arm's policy output into absolute Duco poses.

    Args:
        spec: The embodiment. Supplies the action space and both limit sets.
        scale_translation: Multiplier on predicted delta translation. 1.0 unless the
            training data was recorded in different units than the controller expects.
        scale_rotation: Multiplier on predicted delta rotation.
        reject_out_of_bounds: When true, a pose outside the workcell is dropped rather
            than clamped onto the boundary. Clamping is the right default during
            bring-up (you see where the policy wanted to go); rejection is the right
            default once a policy is trusted to run unattended.
    """

    spec: EmbodimentSpec = field(default_factory=lambda: SIASUN_DUAL_ARM)
    scale_translation: float = 1.0
    scale_rotation: float = 1.0
    reject_out_of_bounds: bool = False
    events: list[GuardEvent] = field(default_factory=list)

    @property
    def cartesian_limits(self) -> CartesianLimits:
        return self.spec.cartesian_limits

    @property
    def joint_limits(self) -> JointLimits:
        return self.spec.arm_limits

    def reset_events(self) -> None:
        self.events.clear()

    # ── the core conversion ───────────────────────────────────────────
    def compose(self, current: Pose, delta: Sequence[float], *, step: int = -1) -> Pose | None:
        """Compose a predicted delta onto the current pose.

        Args:
            current: The arm's current TCP pose, from ``get_tcp_pose_coord``.
            delta: Six predicted values. Interpreted as a delta when the embodiment's
                action space is ``RELATIVE_EEF``, and as an absolute pose otherwise.
            step: Chunk step index, recorded on any guard event.

        Returns:
            The absolute pose to command, or ``None`` when a guard rejected it.
        """
        if not _finite(delta):
            self.events.append(
                GuardEvent(GuardKind.NON_FINITE, f"prediction {list(delta)}", step, rejected=True)
            )
            return None

        if self.spec.action_space is ActionSpace.RELATIVE_EEF:
            capped = self._cap_step(delta, step)
            target = tuple(
                float(current[index]) + float(capped[index]) for index in range(6)
            )
        else:
            target = tuple(float(value) for value in delta[:6])

        position, moved = self.cartesian_limits.clamp_position(
            (target[0], target[1], target[2])
        )
        if moved:
            detail = (
                f"requested {tuple(round(v, 4) for v in target[:3])} -> "
                f"{tuple(round(v, 4) for v in position)}"
            )
            if self.reject_out_of_bounds:
                self.events.append(
                    GuardEvent(GuardKind.WORKCELL_BOUNDS, detail, step, rejected=True)
                )
                return None
            self.events.append(GuardEvent(GuardKind.WORKCELL_BOUNDS, detail, step))

        return (position[0], position[1], position[2], target[3], target[4], target[5])

    def _cap_step(self, delta: Sequence[float], step: int) -> list[float]:
        """Scale a delta down until it respects the per-step motion caps.

        Scaled rather than truncated per axis: truncating one axis of a 3-D
        translation changes the *direction* of the motion, which is worse than
        completing the same motion more slowly.
        """
        values = [
            float(delta[index]) * (self.scale_translation if index < 3 else self.scale_rotation)
            for index in range(6)
        ]

        translation = _norm3(values)
        cap = self.cartesian_limits.max_step_translation_m
        if translation > cap:
            factor = cap / translation
            self.events.append(
                GuardEvent(
                    GuardKind.STEP_TRANSLATION,
                    f"{translation:.4f} m > {cap:.4f} m, scaled by {factor:.3f}",
                    step,
                )
            )
            values[:3] = [component * factor for component in values[:3]]

        rotation = _norm3(values[3:])
        rotation_cap = self.cartesian_limits.max_step_rotation_rad
        if rotation > rotation_cap:
            factor = rotation_cap / rotation
            self.events.append(
                GuardEvent(
                    GuardKind.STEP_ROTATION,
                    f"{rotation:.4f} rad > {rotation_cap:.4f} rad, scaled by {factor:.3f}",
                    step,
                )
            )
            values[3:] = [component * factor for component in values[3:]]

        return values

    # ── chunk-level ───────────────────────────────────────────────────
    def compose_chunk(
        self, current: Pose, chunk: Sequence[Sequence[float]]
    ) -> list[Pose]:
        """Compose a whole action chunk into a sequence of absolute poses.

        Deltas compose **cumulatively against the composed pose**, not repeatedly
        against the pose the arm was in when the chunk was predicted. The policy
        predicted a trajectory; each step continues from where the previous one ends.
        Re-basing every step on the original pose would collapse the trajectory into
        a single small move.

        Rejected steps break the chunk: once a step is unsafe, every later step in it
        was predicted from a state the arm will not reach, so executing them is
        meaningless.
        """
        poses: list[Pose] = []
        cursor: Pose = tuple(float(value) for value in current)  # type: ignore[assignment]

        for step, delta in enumerate(chunk):
            composed = self.compose(cursor, delta, step=step)
            if composed is None:
                break
            poses.append(composed)
            cursor = composed

        return poses

    # ── joint-space guard ─────────────────────────────────────────────
    def clamp_joints(self, joints: list[float], *, step: int = -1) -> list[float]:
        """Clamp joint angles to the software limits, recording which joints hit them."""
        clamped, touched = self.joint_limits.clamp(joints)
        for index in touched:
            side = "lower" if clamped[index] == self.joint_limits.lower_rad[index] else "upper"
            self.events.append(
                GuardEvent(
                    GuardKind.JOINT_LIMIT,
                    f"joint {index} hit its {side} limit "
                    f"({math.degrees(clamped[index]):.1f} deg)",
                    step,
                )
            )
        return clamped

    # ── reporting ─────────────────────────────────────────────────────
    def summary(self) -> dict[str, int]:
        """How many times each guard fired, for the rollout log."""
        counts = {kind.value: 0 for kind in GuardKind}
        for event in self.events:
            counts[event.kind.value] += 1
        counts["rejected"] = sum(1 for event in self.events if event.rejected)
        return counts

    def report(self) -> str:
        if not self.events:
            return "no guard fired"
        return "\n".join(str(event) for event in self.events)


def smooth_chunk(chunk: Sequence[Sequence[float]], window: int = 9, order: int = 2):
    """Savitzky-Golay smoothing across a chunk's time axis.

    Chunk steps are predicted jointly but not constrained to be smooth, and small
    step-to-step jitter becomes audible and visible on a real arm - the servo tracks
    it, so the arm buzzes. Savitzky-Golay is the right filter here because it
    preserves the shape of the trajectory (it fits a local polynomial) rather than
    flattening its peaks the way a moving average does, and a grasp approach *is*
    mostly a peak.

    Falls back to the unsmoothed chunk when SciPy is unavailable or the chunk is
    shorter than the window; smoothing is an improvement, not a requirement.
    """
    import numpy as np

    array = np.asarray(chunk, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"Expected a 2-D chunk, got shape {array.shape}.")
    if array.shape[0] < window:
        return array

    try:
        from scipy.signal import savgol_filter
    except ImportError:  # pragma: no cover - dependency-gated
        return array

    length = window if window % 2 == 1 else window + 1
    smoothed = np.empty_like(array)
    for column in range(array.shape[1]):
        smoothed[:, column] = savgol_filter(array[:, column], window_length=length, polyorder=order)
    return smoothed
