"""The SpaceMouse: how a human takes the arm, and hands it back.

A 3Dconnexion SpaceMouse is a six-axis puck. Push it and the arm translates, twist
it and the arm rotates, let go and it springs back to centre. One hand, no mode
switching, no buttons to find - which is the entire reason it is the right device
here. The operator's hand can rest on it through a whole rollout and take over the
instant something looks wrong, and the half-second spent reaching for a keyboard is
the half-second in which the parcel is already on the floor.

Two details in this file were found on the robot rather than designed:

**The deadzone rescales rather than subtracting.** ``output = input - deadzone``
means the first usable input past the threshold jumps discontinuously from zero to
the deadzone width. On hardware that is a visible lurch at exactly the moment a
human is trying to make a delicate correction.

**The release is debounced.** A SpaceMouse passes through neutral on the way from
one direction to another. Without debouncing, control snaps back to the policy
mid-correction and then to the human a frame later, and the two of them fight over
the arm at 10 Hz.
"""


from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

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


# ── the device ────────────────────────────────────────────────────────────
@dataclass
class SpaceMouseDevice:
    """The physical puck, behind an interface that works without one.

    ``pyspacemouse`` is an optional dependency and the device is USB hardware that is
    not present on a laptop, in CI, or on the inference workstation. Everything above
    this class is pure arithmetic on a :class:`SpaceMouseState`, so the interesting
    logic is testable; this is the thin layer that is not.

    Axis signs are per-installation, not per-device. The puck can be mounted rotated
    relative to the robot base frame, and the only way to know is to push it forward and
    watch which way the arm goes. :attr:`axis_signs` is where that lives, once, instead
    of being scattered as minus signs through the control code.
    """

    axis_signs: tuple[int, ...] = (1, 1, 1, 1, 1, 1)
    swap_xy: bool = False
    _device: Any = field(default=None, init=False, repr=False)

    def open(self) -> bool:
        """Connect. Returns False rather than raising when there is no device."""
        if self._device is not None:
            return True
        try:
            import pyspacemouse
        except ImportError:
            LOGGER.warning(
                "pyspacemouse is not installed; teleop will report a neutral device. "
                "Install parcelvla[teleop] on the machine with the puck attached."
            )
            return False
        self._device = pyspacemouse.open()
        if not self._device:
            LOGGER.warning("no SpaceMouse found on the USB bus")
            self._device = None
            return False
        LOGGER.info("SpaceMouse connected")
        return True

    @property
    def connected(self) -> bool:
        return self._device is not None

    def read(self) -> SpaceMouseState:
        """One sample. Neutral when there is no device, so callers need no branch."""
        if self._device is None:
            return SpaceMouseState()
        try:
            import pyspacemouse

            raw = pyspacemouse.read()
        except Exception as exc:  # noqa: BLE001 - a dropped USB device is not fatal
            LOGGER.warning("SpaceMouse read failed: %s", exc)
            return SpaceMouseState()

        values = [
            float(getattr(raw, name, 0.0))
            for name in ("x", "y", "z", "roll", "pitch", "yaw")
        ]
        values = [value * sign for value, sign in zip(values, self.axis_signs, strict=False)]
        if self.swap_xy:
            values[0], values[1] = values[1], values[0]
        return SpaceMouseState(
            x=values[0], y=values[1], z=values[2],
            roll=values[3], pitch=values[4], yaw=values[5],
            buttons=tuple(bool(b) for b in getattr(raw, "buttons", ()) or ()),
        )

    def close(self) -> None:
        if self._device is None:
            return
        try:
            import pyspacemouse

            pyspacemouse.close()
        except Exception:  # noqa: BLE001 - closing a gone device is not an error
            pass
        self._device = None


@dataclass
class TeleopSession:
    """One operator session: who was driving, and what they did about it.

    Records the takeover boundaries as they happen rather than reconstructing them
    afterwards from the control signal. Reconstruction gets the boundaries slightly
    wrong, and the boundaries are precisely what
    :class:`~parcelvla.dagger.corrections.CorrectionAggregator` slices its windows
    around.
    """

    teleop: SpaceMouseTeleop = field(default_factory=lambda: SpaceMouseTeleop())
    device: SpaceMouseDevice | None = None
    frame: int = 0
    engaged: bool = False
    spans: list[tuple[int, int]] = field(default_factory=list)
    _current_start: int | None = field(default=None, init=False, repr=False)

    def poll(self, state: SpaceMouseState | None = None) -> tuple[bool, SpaceMouseState]:
        """Advance one frame. Returns whether the human is driving, and the input."""
        if state is None:
            state = self.device.read() if self.device is not None else SpaceMouseState()

        engaged = self.teleop.update_engagement(state)
        if engaged and not self.engaged:
            self._current_start = self.frame
        elif self.engaged and not engaged and self._current_start is not None:
            self.spans.append((self._current_start, self.frame - 1))
            self._current_start = None

        self.engaged = engaged
        self.frame += 1
        return engaged, state

    def finish(self) -> list[tuple[int, int]]:
        """Close any span still open at the end of the rollout."""
        if self._current_start is not None:
            self.spans.append((self._current_start, max(self.frame - 1, self._current_start)))
            self._current_start = None
            self.engaged = False
        return self.spans

    @property
    def frames_driven(self) -> int:
        return sum(end - start + 1 for start, end in self.spans)

    @property
    def intervention_share(self) -> float:
        return self.frames_driven / self.frame if self.frame else 0.0

    def summary(self) -> str:
        return (
            f"teleop: {len(self.spans)} takeover(s) over {self.frame} frames, "
            f"{self.frames_driven} frames driven ({self.intervention_share:.1%})"
        )
