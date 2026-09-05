"""The parcel-picking task, and the part of it the policy is actually responsible for.

The task is express-parcel sorting: bagged parcels arrive on a table, the robot picks
them up one at a time and drops them into a crate. Written out like that it sounds like
one behaviour. It is not, and the split is the most important design decision in the
whole deployment.

The hand-off
------------
A VLA policy owns three phases::

    HOME -> APPROACH -> GRASP -> LIFT -> | -> PLACE -> RETURN -> HOME
            \\________ VLA ________/     |    \\__ scripted __/
                                    hand-off

The policy drives the right arm from a fixed home pose toward the parcel, closes the
hand, and lifts. The moment the lift completes, a scripted controller takes the arm,
carries it to the crate, opens the hand, and returns to home. Then the policy gets the
arm back for the next parcel.

This is not a limitation being apologised for — it is the right factoring. Approach and
grasp are the parts that depend on where the parcel *is*, what it looks like, and how it
deforms: perception problems, and a VLA is the right tool. Carrying a held object to a
fixed crate and returning to a fixed home pose is a scripted motion between two known
poses, with no perception in it at all. Learning it would mean spending demonstration
budget, model capacity and closed-loop risk on a trajectory that ``movej2`` already
executes perfectly and repeatably.

It also bounds the blast radius. The policy is in control for roughly two seconds per
parcel, always starting from the same home pose, always ending with the arm high and
clear. Everything outside that window is deterministic.

The action space
----------------
Seven dimensions, not twenty-four:

* six for the right arm's end effector — ``x, y, z, rx, ry, rz``
* one for the hand — the middle finger's angle, 0-82 degrees

The full :class:`~parcelvla.embodiment.spec.EmbodimentSpec` describes both arms and both
6-DoF hands because that is what the cell *has*. This task uses one arm and collapses
the hand to a single scalar, because that is what the task *needs* and because every
dimension in the action space is a dimension the model has to learn to hold still.

Collapsing five finger joints to one is the same argument as the grasp threshold in
:mod:`parcelvla.control.hand`: on a deformable bag, a partial closure either slips or
stalls, so the useful control signal is one number that means "how closed". The middle
finger is the one that was instrumented, and the other fingers follow it through the
calibration tables at deployment.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from parcelvla.embodiment.spec import SIASUN_SONGYI, EmbodimentSpec, Side

__all__ = [
    "Phase",
    "Controller",
    "PhaseSpec",
    "TaskSpec",
    "PARCEL_PICK",
    "PhaseMachine",
]


class Controller(str, Enum):
    """Who is driving the arm right now."""

    POLICY = "policy"
    """The VLA. Owns approach, grasp and lift."""

    SCRIPTED = "scripted"
    """A fixed joint-space motion between known poses. Owns place and return."""

    OPERATOR = "operator"
    """A human on the SpaceMouse. Can pre-empt either of the above."""


class Phase(str, Enum):
    """Where in one parcel's cycle the robot is."""

    HOME = "home"
    """Parked at the standard start pose, waiting for a parcel."""

    APPROACH = "approach"
    """Policy-driven reach toward the parcel."""

    GRASP = "grasp"
    """Policy-driven closure on the parcel."""

    LIFT = "lift"
    """Policy-driven lift clear of the table."""

    PLACE = "place"
    """Scripted carry to the crate and release."""

    RETURN = "return"
    """Scripted return to the home pose."""

    ABORTED = "aborted"
    """A guard fired, a detector tripped, or the operator stopped the cycle."""


@dataclass(frozen=True)
class PhaseSpec:
    """One phase: who drives it, how long it may take, and how it ends."""

    phase: Phase
    controller: Controller
    max_steps: int
    """Ceiling at the control rate. A phase that overruns has failed, not stalled."""

    exit_note: str = ""

    @property
    def max_seconds(self) -> float:
        return self.max_steps / SIASUN_SONGYI.control_rate_hz


@dataclass(frozen=True)
class TaskSpec:
    """A task the policy is fine-tuned for, and the slice of the robot it uses."""

    name: str = "parcel_pick"
    instruction: str = "pick up the parcel and lift it"
    """The language conditioning. One string, used at training and at inference; a
    policy conditioned on a phrase it never saw is a policy conditioned on noise."""

    manipulator: Side = Side.RIGHT
    eef_dim: int = 6
    """x, y, z, rx, ry, rz."""

    gripper_dim: int = 1
    """The middle finger's angle. One scalar, not six joints."""

    gripper_range_deg: tuple[float, float] = (0.0, 82.0)
    """Open to closed. The upper bound is an estimate refined from the recorded
    maximum: normalising against a nominal range the data never reaches wastes most of
    the channel, and normalising against a range the data exceeds clips the grasp."""

    camera_roles: tuple[str, ...] = ("head_view", "right_view", "ego_view")
    """Three views. The head sees the scene and the crate, the right wrist sees the
    grasp, the top view resolves the parcel's extent on the table."""

    phases: tuple[PhaseSpec, ...] = (
        PhaseSpec(Phase.HOME, Controller.SCRIPTED, 20,
                  "exits when a parcel is present and the operator releases the cycle"),
        PhaseSpec(Phase.APPROACH, Controller.POLICY, 60,
                  "exits when the hand is within grasp range of the parcel"),
        PhaseSpec(Phase.GRASP, Controller.POLICY, 30,
                  "exits when the finger encoders report a seated closure"),
        PhaseSpec(Phase.LIFT, Controller.POLICY, 40,
                  "exits when the TCP clears the table by the lift margin"),
        PhaseSpec(Phase.PLACE, Controller.SCRIPTED, 80,
                  "scripted movej2 to the crate, then release"),
        PhaseSpec(Phase.RETURN, Controller.SCRIPTED, 60,
                  "scripted movej2 back to the home pose"),
    )

    lift_margin_m: float = 0.12
    """How far above the grasp height counts as lifted."""

    grasp_seated_index: int = 300
    """Finger index below which a commanded-closed hand is holding nothing. Read from
    the encoders, so an empty grasp is caught before the lift starts."""

    home_joints_rad: tuple[float, ...] = (
        -0.52, 0.87, 0.43, 1.335, -1.896, -0.07, -0.07,
    )
    """The right arm's standard start pose, from the deployed evaluation node. Every
    policy-owned phase begins here, which is what makes a two-second policy window
    reproducible."""

    loss_target: float = 0.01
    """Training-loss gate. Below this the checkpoint is worth evaluating open-loop;
    above it, it is not worth putting on a robot. A threshold, not a result."""

    # ── derived ───────────────────────────────────────────────────────
    @property
    def action_dim(self) -> int:
        return self.eef_dim + self.gripper_dim

    @property
    def state_dim(self) -> int:
        return self.action_dim

    @property
    def action_keys(self) -> tuple[str, ...]:
        return (f"{self.manipulator.value}_arm", f"{self.manipulator.value}_gripper")

    @property
    def policy_phases(self) -> tuple[Phase, ...]:
        return tuple(
            spec.phase for spec in self.phases if spec.controller is Controller.POLICY
        )

    @property
    def policy_window_s(self) -> float:
        """How long the policy is in control, at most, per parcel."""
        return sum(
            spec.max_seconds for spec in self.phases
            if spec.controller is Controller.POLICY
        )

    def spec_for(self, phase: Phase) -> PhaseSpec:
        for spec in self.phases:
            if spec.phase is phase:
                return spec
        raise KeyError(f"{phase.value} is not a phase of {self.name}")

    def normalise_gripper(self, degrees: float) -> float:
        """Map a finger angle onto [0, 1]. Clamped: the range is a measured maximum."""
        low, high = self.gripper_range_deg
        return min(max((degrees - low) / (high - low), 0.0), 1.0)

    def denormalise_gripper(self, value: float) -> float:
        """Map a policy output back to degrees."""
        low, high = self.gripper_range_deg
        return low + min(max(value, 0.0), 1.0) * (high - low)

    def gripper_radians(self, value: float) -> float:
        return math.radians(self.denormalise_gripper(value))

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.name,
            "instruction": self.instruction,
            "manipulator": self.manipulator.value,
            "action_dim": self.action_dim,
            "eef_dim": self.eef_dim,
            "gripper_dim": self.gripper_dim,
            "gripper_range_deg": list(self.gripper_range_deg),
            "camera_roles": list(self.camera_roles),
            "policy_phases": [phase.value for phase in self.policy_phases],
            "policy_window_s": round(self.policy_window_s, 2),
            "loss_target": self.loss_target,
        }

    def describe(self) -> str:
        lines = [
            f"task: {self.name}",
            f'  instruction  : "{self.instruction}"',
            f"  manipulator  : {self.manipulator.value} arm",
            f"  action dim   : {self.action_dim}  "
            f"({self.eef_dim} EEF + {self.gripper_dim} gripper)",
            f"  gripper      : middle finger, "
            f"{self.gripper_range_deg[0]:.0f}-{self.gripper_range_deg[1]:.0f} deg",
            f"  views        : {', '.join(self.camera_roles)}",
            f"  loss gate    : < {self.loss_target}",
            "  phases       :",
        ]
        for spec in self.phases:
            owner = spec.controller.value
            lines.append(
                f"    {spec.phase.value:<9} {owner:<9} "
                f"<= {spec.max_steps:>3} steps ({spec.max_seconds:4.1f}s)  {spec.exit_note}"
            )
        lines.append(
            f"  policy is in control for at most {self.policy_window_s:.1f}s per parcel"
        )
        return "\n".join(lines)


PARCEL_PICK = TaskSpec()
"""The deployed task."""


@dataclass
class PhaseMachine:
    """Runs the cycle, and decides who is driving.

    Deliberately explicit rather than implicit. A deployment loop that infers the phase
    from the state ("the hand is closed, so we must be lifting") gets it wrong exactly
    when the state is wrong, which is the moment the answer matters. Phases advance on
    events the caller reports, and every transition is recorded.
    """

    task: TaskSpec = field(default_factory=lambda: PARCEL_PICK)
    spec: EmbodimentSpec = field(default_factory=lambda: SIASUN_SONGYI)
    phase: Phase = Phase.HOME
    steps_in_phase: int = 0
    history: list[tuple[Phase, int, str]] = field(default_factory=list)
    cycles_completed: int = 0

    _ORDER: tuple[Phase, ...] = (
        Phase.HOME, Phase.APPROACH, Phase.GRASP, Phase.LIFT, Phase.PLACE, Phase.RETURN,
    )

    @property
    def controller(self) -> Controller:
        if self.phase is Phase.ABORTED:
            return Controller.SCRIPTED
        return self.task.spec_for(self.phase).controller

    @property
    def policy_in_control(self) -> bool:
        return self.controller is Controller.POLICY

    def step(self) -> bool:
        """Count one control step. Returns False if the phase has overrun its budget."""
        if self.phase is Phase.ABORTED:
            return False
        self.steps_in_phase += 1
        return self.steps_in_phase <= self.task.spec_for(self.phase).max_steps

    def advance(self, reason: str = "") -> Phase:
        """Move to the next phase in the cycle."""
        if self.phase is Phase.ABORTED:
            return self.phase
        index = self._ORDER.index(self.phase)
        self._record(reason or "advanced")
        if index + 1 < len(self._ORDER):
            self.phase = self._ORDER[index + 1]
        else:
            self.phase = Phase.HOME
            self.cycles_completed += 1
        self.steps_in_phase = 0
        return self.phase

    def abort(self, reason: str) -> Phase:
        """End the cycle. The scripted controller recovers the arm from wherever it is."""
        self._record(f"aborted: {reason}")
        self.phase = Phase.ABORTED
        self.steps_in_phase = 0
        return self.phase

    def reset(self) -> None:
        self._record("reset")
        self.phase = Phase.HOME
        self.steps_in_phase = 0

    def _record(self, reason: str) -> None:
        self.history.append((self.phase, self.steps_in_phase, reason))

    # ── event helpers ─────────────────────────────────────────────────
    def grasp_is_seated(self, finger_indices: Sequence[int]) -> bool:
        """Whether a commanded-closed hand is actually holding something.

        Checked before the lift, not after. A lift that starts on an empty hand looks
        exactly like a successful one until the arm arrives at the crate with nothing
        in it, and by then the cycle has cost its full duration.
        """
        if not finger_indices:
            return False
        seated = list(finger_indices[:4])
        return bool(seated) and min(seated) >= self.task.grasp_seated_index

    def has_lifted(self, grasp_height_m: float, current_height_m: float) -> bool:
        return current_height_m - grasp_height_m >= self.task.lift_margin_m

    def summary(self) -> str:
        lines = [
            f"phase: {self.phase.value} ({self.controller.value}), "
            f"step {self.steps_in_phase}",
            f"cycles completed: {self.cycles_completed}",
        ]
        if self.history:
            lines.append("history:")
            for phase, steps, reason in self.history[-8:]:
                lines.append(f"  {phase.value:<9} after {steps:>3} steps  {reason}")
        return "\n".join(lines)
