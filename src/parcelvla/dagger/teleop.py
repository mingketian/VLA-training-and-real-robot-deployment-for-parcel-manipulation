"""Noticing that the policy is in trouble, before a human does.

The operator is not the first line of detection. By the time a person sees a failure,
decides to act and moves their hand, about a second has passed - and on a 10 Hz loop
that is ten steps of a policy going somewhere wrong. These detectors run every frame.

The cheapest one is the most useful. If the hand is commanded closed and the finger
encoders report near-open, there is nothing between the fingers. No vision, no force
sensor, no extra hardware - the encoders already report it, every frame, and it
catches the most common failure on this task before the arm starts a lift that is
going to end with an empty hand.
"""


from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from parcelvla.dagger.corrections import FailureMode

LOGGER = logging.getLogger(__name__)


class DetectorSignal(str, Enum):
    """What the detector noticed."""

    NO_PROGRESS = "no_progress"
    OSCILLATION = "oscillation"
    GUARD_STORM = "guard_storm"
    GRIPPER_EMPTY = "gripper_empty"


@dataclass
class DetectorEvent:
    """One flag raised, with the evidence behind it."""

    signal: DetectorSignal
    frame: int
    detail: str
    suggested_mode: FailureMode

    def __str__(self) -> str:
        return f"frame {self.frame}: {self.signal.value} - {self.detail}"


@dataclass
class FailureDetector:
    """Watch a rollout and flag likely failures.

    Every signal is a heuristic and every one has a false-positive story, so the
    detector **suggests** rather than acts. The value is latency: it flags a stall
    seconds before a watching human would, and those seconds are the difference
    between capturing the approach to a failure and capturing only its aftermath.

    Args:
        window: Frames of history each signal considers.
        progress_epsilon: Total EEF motion below which the window counts as no
            progress.
        oscillation_threshold: Direction reversals within the window that count as
            oscillation. A policy caught between two modes flips sign repeatedly while
            its net displacement stays near zero.
        guard_storm_threshold: Safety-guard firings within the window that indicate
            the policy is pushing against its bounds rather than doing the task.
    """

    window: int = 20
    progress_epsilon: float = 0.005
    oscillation_threshold: int = 6
    guard_storm_threshold: int = 8

    _positions: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=64), init=False)
    _guards: deque[int] = field(default_factory=lambda: deque(maxlen=64), init=False)
    _frame: int = field(default=0, init=False)

    def reset(self) -> None:
        self._positions.clear()
        self._guards.clear()
        self._frame = 0

    def observe(
        self, eef_position: np.ndarray, *, guard_events: int = 0
    ) -> list[DetectorEvent]:
        """Feed one frame. Returns any signals raised on it."""
        self._positions.append(np.asarray(eef_position, dtype=np.float64)[:3])
        self._guards.append(int(guard_events))
        self._frame += 1

        if len(self._positions) < self.window:
            return []

        events: list[DetectorEvent] = []
        recent = list(self._positions)[-self.window :]

        travelled = float(
            np.sum(
                [
                    np.linalg.norm(recent[index] - recent[index - 1])
                    for index in range(1, len(recent))
                ]
            )
        )
        if travelled < self.progress_epsilon:
            events.append(
                DetectorEvent(
                    DetectorSignal.NO_PROGRESS,
                    self._frame,
                    f"{travelled * 1000:.1f} mm over {self.window} frames",
                    FailureMode.STALLED,
                )
            )

        reversals = self._count_reversals(recent)
        net = float(np.linalg.norm(recent[-1] - recent[0]))
        if reversals >= self.oscillation_threshold and net < self.progress_epsilon * 4:
            events.append(
                DetectorEvent(
                    DetectorSignal.OSCILLATION,
                    self._frame,
                    f"{reversals} direction reversals, net displacement {net * 1000:.1f} mm",
                    FailureMode.STALLED,
                )
            )

        guard_total = sum(list(self._guards)[-self.window :])
        if guard_total >= self.guard_storm_threshold:
            events.append(
                DetectorEvent(
                    DetectorSignal.GUARD_STORM,
                    self._frame,
                    f"{guard_total} guard firings over {self.window} frames",
                    FailureMode.UNSAFE_MOTION,
                )
            )

        return events

    @staticmethod
    def _count_reversals(positions: list[np.ndarray]) -> int:
        """Sign changes in the dominant axis of motion."""
        if len(positions) < 3:
            return 0
        deltas = np.diff(np.stack(positions), axis=0)
        axis = int(np.argmax(np.abs(deltas).sum(axis=0)))
        signs = np.sign(deltas[:, axis])
        signs = signs[signs != 0]
        return int(np.sum(signs[1:] != signs[:-1])) if signs.size > 1 else 0

    def check_grasp(
        self, finger_indices: list[int], expected_closed: bool, *, tolerance: int = 60
    ) -> DetectorEvent | None:
        """Detect a closed-on-nothing grasp.

        When the hand is commanded closed and the fingers reach *past* where a parcel
        would stop them, there is nothing in the hand. This is the single most common
        failure on the task and the cheapest to detect, because it needs no vision -
        only the finger encoders the controller already reports.
        """
        if not expected_closed:
            return None
        if min(finger_indices[:4]) < tolerance:
            return DetectorEvent(
                DetectorSignal.GRIPPER_EMPTY,
                self._frame,
                f"fingers closed to index {min(finger_indices[:4])} (< {tolerance}); "
                "nothing between them",
                FailureMode.MISSED_GRASP,
            )
        return None
