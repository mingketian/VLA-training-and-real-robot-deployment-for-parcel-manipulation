"""SpaceMouse teleoperation and automatic failure detection.

The human half of the DAgger loop. A 3Dconnexion SpaceMouse gives six analogue axes —
three translation, three rotation — which map directly onto the relative-EEF action
space the policy already predicts in. That correspondence is the reason this device
was chosen over a gamepad: a correction is expressed in *exactly the same units and
frame* as the policy output, so a corrected frame needs no conversion before it
becomes a training target.

Two mechanisms
--------------
:class:`SpaceMouseTeleop` reads the device and produces deltas.
:class:`FailureDetector` watches the rollout and flags likely failures **before** a
human notices, which matters because reaction time is the dominant cost in a DAgger
session — every frame between the policy going wrong and the human reacting is a frame
of bad data.

Takeover policy
---------------
Takeover is deliberately *not* automatic. The detector raises a flag; a person decides.
An auto-takeover on a heuristic threshold produces corrections for states the policy
would have recovered from on its own, which teaches it to expect help it will not get
at deployment time.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from parcelvla.dagger.corrections import FailureMode

LOGGER = logging.getLogger(__name__)


@dataclass
class SpaceMouseState:
    """One poll of the device."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    buttons: tuple[bool, ...] = ()
    timestamp: float = field(default_factory=time.time)

    @property
    def magnitude(self) -> float:
        return float(
            np.linalg.norm([self.x, self.y, self.z, self.roll, self.pitch, self.yaw])
        )

    def as_delta(
        self, translation_scale: float, rotation_scale: float
    ) -> np.ndarray:
        """The six-vector delta this deflection represents, in policy action units."""
        return np.array(
            [
                self.x * translation_scale,
                self.y * translation_scale,
                self.z * translation_scale,
                self.roll * rotation_scale,
                self.pitch * rotation_scale,
                self.yaw * rotation_scale,
            ],
            dtype=np.float32,
        )


@dataclass
class SpaceMouseTeleop:
    """Read a 3Dconnexion SpaceMouse and turn deflection into relative-EEF deltas.

    Args:
        deadzone: Deflection below this is treated as zero. The device rests slightly
            off-centre and drifts with temperature; without a deadzone an untouched
            SpaceMouse registers as a continuous intervention and every rollout is
            labelled corrected.
        translation_scale: Metres of EEF motion per unit of full deflection, per step.
        rotation_scale: Radians per unit of full deflection, per step.
        engage_threshold: Magnitude above which the human is considered to have taken
            over. Above the deadzone so a brush against the puck does not count.
        release_frames: Consecutive below-threshold polls before the human is
            considered to have released. Debounces the moment of letting go, which is
            otherwise recorded as several micro-interventions.
    """

    deadzone: float = 0.08
    translation_scale: float = 0.01
    rotation_scale: float = 0.05
    engage_threshold: float = 0.15
    release_frames: int = 5

    _device: Any = field(default=None, init=False, repr=False)
    _engaged: bool = field(default=False, init=False)
    _quiet_polls: int = field(default=0, init=False)

    def open(self) -> None:
        """Connect to the device. Idempotent."""
        if self._device is not None:
            return
        try:
            import pyspacemouse
        except ImportError as exc:  # pragma: no cover - dependency-gated
            raise RuntimeError(
                "SpaceMouseTeleop needs pyspacemouse. "
                "Install with: pip install 'parcelvla[teleop]'"
            ) from exc

        if not pyspacemouse.open():
            raise RuntimeError("Could not open a SpaceMouse. Check the USB connection.")
        self._device = pyspacemouse
        LOGGER.info("SpaceMouse connected")

    def close(self) -> None:
        if self._device is not None:
            self._device.close()
            self._device = None

    def _apply_deadzone(self, value: float) -> float:
        """Rescale past the deadzone so the usable range still spans [0, 1].

        Subtracting the deadzone without rescaling would make the first usable
        deflection jump from 0 to 0.08, which feels like a dead spot followed by a
        lurch.
        """
        if abs(value) < self.deadzone:
            return 0.0
        sign = 1.0 if value > 0 else -1.0
        return sign * (abs(value) - self.deadzone) / (1.0 - self.deadzone)

    def poll(self) -> SpaceMouseState:
        """Read the device once, with the deadzone applied."""
        self.open()
        raw = self._device.read()
        return SpaceMouseState(
            x=self._apply_deadzone(raw.x),
            y=self._apply_deadzone(raw.y),
            z=self._apply_deadzone(raw.z),
            roll=self._apply_deadzone(raw.roll),
            pitch=self._apply_deadzone(raw.pitch),
            yaw=self._apply_deadzone(raw.yaw),
            buttons=tuple(bool(button) for button in getattr(raw, "buttons", ())),
        )

    def update_engagement(self, state: SpaceMouseState) -> bool:
        """Track engage/release with debouncing. Returns whether the human is driving."""
        if state.magnitude >= self.engage_threshold:
            if not self._engaged:
                LOGGER.info("human took over")
            self._engaged = True
            self._quiet_polls = 0
        elif self._engaged:
            self._quiet_polls += 1
            if self._quiet_polls >= self.release_frames:
                LOGGER.info("human released")
                self._engaged = False
                self._quiet_polls = 0
        return self._engaged

    @property
    def engaged(self) -> bool:
        return self._engaged

    def delta(self, state: SpaceMouseState) -> np.ndarray:
        return state.as_delta(self.translation_scale, self.rotation_scale)

    def blend(
        self, policy_action: np.ndarray, state: SpaceMouseState, authority: float = 1.0
    ) -> np.ndarray:
        """Mix a human delta with the policy's.

        ``authority=1.0`` is full takeover; below that is shared control, where the
        human nudges a policy that is broadly right. Shared control produces gentler
        corrections and is the better mode for a policy that is close but imprecise -
        full takeover on a nearly-correct policy overwrites the parts it had right.
        """
        human = self.delta(state)
        if authority >= 1.0:
            return human
        return (1.0 - authority) * np.asarray(policy_action, dtype=np.float32) + authority * human


# ── automatic failure detection ───────────────────────────────────────────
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
