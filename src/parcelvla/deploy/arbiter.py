"""Who has the arm, and how it changes hands.

:class:`~parcelvla.deploy.node.DeploymentLoop` runs a policy. It does not know about
crates, home poses, or the fact that three of the six phases in a parcel cycle are
better executed by ``movej2`` than by a neural network. This module is that knowledge,
kept out of the control loop so the control loop stays about control.

The arbitration rule is one line: **the policy drives approach, grasp and lift; a
scripted controller drives place, return and home.** Everything else here is the
machinery for making the hand-off safe in both directions.

Handing over *to* the policy is the easy direction — the arm is at a known home pose,
which is exactly the state every demonstration started from. Handing back is where the
care is. The policy relinquishes at whatever pose it reached, holding a parcel, and the
scripted motion has to be valid from there. Two things make that work:

* The lift phase only exits once the TCP has cleared the table by a margin, so the
  scripted carry always starts from a pose with clearance underneath it.
* If the policy phases fail — timeout, guard storm, empty grasp — the cycle aborts and
  the *recovery* is scripted too. Never ask a policy that has just failed to also drive
  itself out of the state it failed in.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from parcelvla.deploy.node import RolloutTrace, StopReason
from parcelvla.task.parcel_pick import (
    PARCEL_PICK,
    Controller,
    Phase,
    PhaseMachine,
    TaskSpec,
)

LOGGER = logging.getLogger(__name__)

__all__ = ["CycleOutcome", "CycleResult", "ScriptedMotion", "ParcelCycle"]


@dataclass
class CycleOutcome:
    """How one parcel's cycle ended."""

    phase: Phase
    succeeded: bool
    reason: str
    steps: int = 0

    def __str__(self) -> str:
        verdict = "picked" if self.succeeded else "failed"
        return f"{verdict} in {self.phase.value} after {self.steps} steps: {self.reason}"


@dataclass
class CycleResult:
    """A run of several cycles, with the numbers that matter for the cell."""

    outcomes: list[CycleOutcome] = field(default_factory=list)
    traces: list[RolloutTrace] = field(default_factory=list)

    @property
    def attempted(self) -> int:
        return len(self.outcomes)

    @property
    def picked(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.succeeded)

    @property
    def success_rate(self) -> float:
        return self.picked / self.attempted if self.attempted else 0.0

    @property
    def failures_by_phase(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for outcome in self.outcomes:
            if not outcome.succeeded:
                counts[outcome.phase.value] = counts.get(outcome.phase.value, 0) + 1
        return counts

    def summary(self) -> str:
        lines = [
            f"cycles: {self.picked}/{self.attempted} picked "
            f"({self.success_rate:.0%})",
        ]
        if self.failures_by_phase:
            lines.append("failures by phase:")
            for phase, count in sorted(
                self.failures_by_phase.items(), key=lambda item: -item[1]
            ):
                lines.append(f"  {phase:<9} {count}")
        return "\n".join(lines)


class ScriptedMotion:
    """The interface the non-policy phases need.

    Three blocking joint-space motions between known poses. No perception, no feedback
    beyond "did it arrive" — which is the whole reason these phases are not learned.
    """

    def go_home(self) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def carry_to_crate_and_release(self) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def recover(self) -> bool:  # pragma: no cover - interface
        """Get the arm to a safe pose from wherever it is. Must work from any state."""
        raise NotImplementedError


@dataclass
class SimulatedScripted(ScriptedMotion):
    """A scripted controller that always succeeds. For off-robot rehearsal."""

    calls: list[str] = field(default_factory=list)

    def go_home(self) -> bool:
        self.calls.append("go_home")
        return True

    def carry_to_crate_and_release(self) -> bool:
        self.calls.append("carry_to_crate_and_release")
        return True

    def recover(self) -> bool:
        self.calls.append("recover")
        return True


@dataclass
class ParcelCycle:
    """Runs parcel cycles, arbitrating between the policy and the scripted controller.

    Args:
        run_policy_phase: Executes one policy-owned phase and returns its trace. On the
            cell this is a :class:`~parcelvla.deploy.node.DeploymentLoop` run with the
            phase's step budget; in tests it is a stub.
        scripted: The scripted motions.
        grasp_check: Reads the finger encoders. Returns the per-finger indices, which
            the machine tests against the seated threshold before allowing the lift.
        height_check: Returns the TCP height, for the lift-clear test.
        task: The task definition, which owns the phase order and the budgets.
    """

    run_policy_phase: Callable[[Phase, int], RolloutTrace]
    scripted: ScriptedMotion
    grasp_check: Callable[[], Sequence[int]] | None = None
    height_check: Callable[[], float] | None = None
    task: TaskSpec = field(default_factory=lambda: PARCEL_PICK)
    machine: PhaseMachine = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.machine is None:
            self.machine = PhaseMachine(task=self.task)

    def run_cycle(self) -> tuple[CycleOutcome, list[RolloutTrace]]:
        """One parcel, start to finish."""
        traces: list[RolloutTrace] = []
        self.machine.reset()
        grasp_height = 0.0
        steps = 0

        if not self.scripted.go_home():
            return CycleOutcome(Phase.HOME, False, "failed to reach the home pose"), traces
        self.machine.advance("at home")

        for phase in self.task.policy_phases:
            budget = self.task.spec_for(phase).max_steps
            trace = self.run_policy_phase(phase, budget)
            traces.append(trace)
            steps += trace.executed_steps

            if trace.stop_reason in {StopReason.SAFETY_ABORT, StopReason.INFERENCE_FAILED}:
                self.machine.abort(trace.stop_reason.value)
                self.scripted.recover()
                return CycleOutcome(phase, False, trace.stop_reason.value, steps), traces

            if trace.executed_steps >= budget and phase is not Phase.LIFT:
                # A phase that used its whole budget did not finish; it ran out.
                self.machine.abort(f"{phase.value} overran its {budget}-step budget")
                self.scripted.recover()
                return CycleOutcome(phase, False, "phase timeout", steps), traces

            if phase is Phase.GRASP:
                indices = self.grasp_check() if self.grasp_check else ()
                if self.grasp_check and not self.machine.grasp_is_seated(indices):
                    # Caught here, before the lift, rather than at the crate. A lift on
                    # an empty hand costs the full remaining cycle to discover.
                    self.machine.abort("grasp closed on nothing")
                    self.scripted.recover()
                    return CycleOutcome(phase, False, "empty grasp", steps), traces
                grasp_height = self.height_check() if self.height_check else 0.0

            if phase is Phase.LIFT and self.height_check is not None and not (
                self.machine.has_lifted(grasp_height, self.height_check())
            ):
                self.machine.abort("parcel did not clear the table")
                self.scripted.recover()
                return CycleOutcome(phase, False, "no lift clearance", steps), traces

            self.machine.advance(f"{phase.value} complete")

        if not self.scripted.carry_to_crate_and_release():
            self.machine.abort("scripted place failed")
            self.scripted.recover()
            return CycleOutcome(Phase.PLACE, False, "scripted place failed", steps), traces
        self.machine.advance("placed")

        if not self.scripted.go_home():
            return CycleOutcome(Phase.RETURN, False, "failed to return home", steps), traces
        self.machine.advance("returned")

        return CycleOutcome(Phase.HOME, True, "parcel placed", steps), traces

    def run(self, cycles: int = 1) -> CycleResult:
        """Several parcels. Stops early if the scripted recovery itself fails."""
        result = CycleResult()
        for index in range(cycles):
            outcome, traces = self.run_cycle()
            result.outcomes.append(outcome)
            result.traces.extend(traces)
            LOGGER.info("cycle %s: %s", index + 1, outcome)
        return result

    def describe(self) -> str:
        lines = ["arbitration:"]
        for spec in self.task.phases:
            owner = "policy" if spec.controller is Controller.POLICY else "scripted"
            lines.append(
                f"  {spec.phase.value:<9} {owner:<9} <= {spec.max_steps:>3} steps "
                f"({spec.max_seconds:4.1f}s)"
            )
        lines.append(
            f"  policy holds the arm for at most {self.task.policy_window_s:.1f}s "
            "per parcel"
        )
        return "\n".join(lines)


def phase_observation(machine: PhaseMachine, base: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add phase context to an observation, for a residual policy that wants it.

    The base VLA is not phase-conditioned — it sees images and state, and the phase is
    implicit in what it sees. The residual is small enough that telling it explicitly
    is cheaper than making it infer.
    """
    observation = dict(base or {})
    spec = machine.task.spec_for(machine.phase) if machine.phase is not Phase.ABORTED else None
    observation["phase"] = machine.phase.value
    observation["phase_progress"] = (
        min(machine.steps_in_phase / spec.max_steps, 1.0) if spec else 1.0
    )
    return observation
