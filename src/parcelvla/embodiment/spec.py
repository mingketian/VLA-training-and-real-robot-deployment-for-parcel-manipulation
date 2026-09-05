"""The SIASUN dual-arm embodiment.

A VLA policy is only as transferable as its embodiment description. GR00T ships with
tags for the embodiments it was pretrained on — `OXE_DROID`, `GR1`, `SO100` — and each
one fixes a state layout, an action layout, and the *convention* those numbers are
expressed in. Deploying on a robot the model has never seen means writing that
description down precisely, once, and deriving everything else from it.

This module is that description. It is deliberately data, not code: the control layer,
the dataset converter, the evaluation harness and the DAgger collector all read the
same :class:`EmbodimentSpec`, so a convention change happens in one place instead of
four.

The robot
---------
Two 7-DoF SIASUN Duco cobot arms, each with a 6-DoF dexterous hand, controlled over
the Duco TCP API on ports 7003 (left) and 7004 (right). Four Intel RealSense cameras;
two of them (top and right-wrist) carry the policy's visual input.

The convention that matters
---------------------------
GR00T's `OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT` tag predicts **relative** end-effector
motion: a delta translation and a delta rotation from the current pose, not an absolute
target. The Duco API's ``servoj_pose`` takes an **absolute** pose in the base frame.
Bridging those two is the single most error-prone step in the whole deployment, and
:mod:`parcelvla.control` exists to do it in one auditable place.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Side(str, Enum):
    """Which arm."""

    LEFT = "left"
    RIGHT = "right"


class ActionSpace(str, Enum):
    """How the policy's arm output should be interpreted.

    The distinction is not cosmetic. A relative-EEF policy that is read as absolute
    will drive the arm to the origin of the base frame on the first inference step,
    which on a 7-DoF cobot with a payload is the kind of mistake you make once.
    """

    RELATIVE_EEF = "relative_eef"
    """Delta translation (m) and delta rotation (rad) from the current TCP pose."""

    ABSOLUTE_EEF = "absolute_eef"
    """Absolute TCP pose in the robot base frame."""

    JOINT_POSITION = "joint_position"
    """Absolute joint angles (rad)."""


@dataclass(frozen=True)
class JointLimits:
    """Per-joint software limits, in radians.

    These mirror the limits configured on the SIASUN teach pendant. They are enforced
    in software as well because a policy is perfectly capable of predicting a pose the
    hardware will refuse, and a clamp with a logged warning is a far better outcome
    than a controller fault mid-grasp.
    """

    lower_deg: tuple[float, ...]
    upper_deg: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.lower_deg) != len(self.upper_deg):
            raise ValueError("lower_deg and upper_deg must have the same length.")
        for index, (low, high) in enumerate(zip(self.lower_deg, self.upper_deg, strict=True)):
            if low >= high:
                raise ValueError(f"Joint {index}: lower {low} >= upper {high}.")

    @property
    def dof(self) -> int:
        return len(self.lower_deg)

    @property
    def lower_rad(self) -> tuple[float, ...]:
        return tuple(math.radians(value) for value in self.lower_deg)

    @property
    def upper_rad(self) -> tuple[float, ...]:
        return tuple(math.radians(value) for value in self.upper_deg)

    def clamp(self, values: list[float]) -> tuple[list[float], list[int]]:
        """Clamp joint values into limits.

        Returns the clamped values and the indices that were actually clamped, so the
        caller can log which joint hit its limit rather than only that something did.
        """
        if len(values) != self.dof:
            raise ValueError(f"Expected {self.dof} joint values, got {len(values)}.")

        clamped: list[float] = []
        touched: list[int] = []
        for index, value in enumerate(values):
            low, high = self.lower_rad[index], self.upper_rad[index]
            if value < low:
                clamped.append(low)
                touched.append(index)
            elif value > high:
                clamped.append(high)
                touched.append(index)
            else:
                clamped.append(value)
        return clamped, touched


# Software joint limits for the SIASUN 7-DoF arm, mirroring the teach-pendant values.
ARM_JOINT_LIMITS = JointLimits(
    lower_deg=(-173.0, -88.0, -173.0, 2.0, -173.0, -58.0, -58.0),
    upper_deg=(173.0, 88.0, 173.0, 118.0, 173.0, 58.0, 58.0),
)


@dataclass(frozen=True)
class CartesianLimits:
    """A bounding box and per-step motion cap on the end effector.

    The box is a workcell guard: the parcel table occupies a known volume, and a pose
    outside it is a policy error rather than a reachable target. The per-step caps are
    the more important half — they bound how far a *single* action chunk step may move
    the arm, which turns a wild prediction into a slow one instead of a fast one.
    """

    x_range_m: tuple[float, float] = (-0.75, 0.75)
    y_range_m: tuple[float, float] = (-0.75, 0.75)
    z_range_m: tuple[float, float] = (-0.10, 0.90)
    max_step_translation_m: float = 0.05
    max_step_rotation_rad: float = 0.35

    def contains(self, position: tuple[float, float, float]) -> bool:
        x, y, z = position
        return (
            self.x_range_m[0] <= x <= self.x_range_m[1]
            and self.y_range_m[0] <= y <= self.y_range_m[1]
            and self.z_range_m[0] <= z <= self.z_range_m[1]
        )

    def clamp_position(
        self, position: tuple[float, float, float]
    ) -> tuple[tuple[float, float, float], bool]:
        """Clamp a position into the workcell box. Returns the value and whether it moved."""
        x, y, z = position
        cx = min(max(x, self.x_range_m[0]), self.x_range_m[1])
        cy = min(max(y, self.y_range_m[0]), self.y_range_m[1])
        cz = min(max(z, self.z_range_m[0]), self.z_range_m[1])
        return (cx, cy, cz), (cx, cy, cz) != (x, y, z)


@dataclass(frozen=True)
class HandSpec:
    """A 6-DoF dexterous hand, and the index space its controller actually speaks.

    The hand does not accept radians. Its controller takes an integer index into a
    per-joint calibration table, and the tables are neither linear nor shared between
    joints — four fingers span 90-170 degrees ascending, the thumb flexion spans
    170-130 *descending*, and the thumb abduction spans 85-165 ascending. Getting a
    sign wrong here closes the hand when the policy asked it to open.

    :mod:`parcelvla.control.hand` owns the conversion; this class owns the description.
    """

    dof: int = 6
    joint_names: tuple[str, ...] = (
        "index_mcp",
        "middle_mcp",
        "ring_mcp",
        "little_mcp",
        "thumb_flexion",
        "thumb_abduction",
    )
    finger_range_deg: tuple[float, float] = (90.0, 170.0)
    thumb_flexion_range_deg: tuple[float, float] = (130.0, 170.0)
    thumb_abduction_range_deg: tuple[float, float] = (85.0, 165.0)
    table_size: int = 1001
    """Number of entries in each calibration table; the controller index space."""

    grasp_threshold_deg: float = 25.0
    """Above this commanded flexion, the hand is driven to a full grasp rather than a
    proportional pose. Partial closures on a deformable parcel were unreliable: the
    bag either slipped or the fingers stalled against it. A binary open/closed on the
    first finger's command turned out to be both more repeatable and easier to debug."""


@dataclass(frozen=True)
class CameraSpec:
    """One RealSense camera and the role it plays for the policy."""

    name: str
    serial: str
    width: int = 424
    height: int = 240
    fps: int = 30
    role: str = ""
    """Which GR00T video key this camera feeds, empty if it is recorded but unused."""

    @property
    def feeds_policy(self) -> bool:
        return bool(self.role)


# The four cameras on the cell. Only two feed the policy; the head and left-wrist
# streams were recorded for demonstration review and diagnosis, not for inference.
CAMERAS: tuple[CameraSpec, ...] = (
    CameraSpec("top", "335522071338", role="ego_view"),
    CameraSpec("right_wrist", "315122271297", role="right_view"),
    CameraSpec("left_wrist", "315122270876"),
    CameraSpec("head", "052622074745"),
)


@dataclass(frozen=True)
class EmbodimentSpec:
    """The complete description of the robot a policy is being deployed onto."""

    name: str = "siasun_dual_arm"
    gr00t_embodiment_tag: str = "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT"
    arm_dof: int = 7
    eef_dim: int = 6
    """TCP pose dimension: x, y, z, rx, ry, rz."""

    action_space: ActionSpace = ActionSpace.RELATIVE_EEF
    hand: HandSpec = field(default_factory=HandSpec)
    arm_limits: JointLimits = ARM_JOINT_LIMITS
    cartesian_limits: CartesianLimits = field(default_factory=CartesianLimits)
    cameras: tuple[CameraSpec, ...] = CAMERAS

    control_ports: dict[str, int] = field(
        default_factory=lambda: {"left": 7003, "right": 7004}
    )
    controller_host: str = "192.168.1.236"

    action_horizon: int = 16
    """Steps executed per inference call. The checkpoint emits chunks up to 40; 16 was
    the deployment setting - long enough to cover a grasp approach without re-planning
    on every frame, short enough that the open-loop error inside a chunk stays small.
    See docs/EVALUATION.md for the sweep this came from."""

    control_rate_hz: float = 10.0

    # ── derived layouts ───────────────────────────────────────────────
    @property
    def state_keys(self) -> tuple[str, ...]:
        return ("left_arm", "left_hand", "right_arm", "right_hand")

    @property
    def action_keys(self) -> tuple[str, ...]:
        return ("left_arm", "left_hand", "right_arm", "right_hand")

    @property
    def video_keys(self) -> tuple[str, ...]:
        return tuple(camera.role for camera in self.cameras if camera.feeds_policy)

    def state_dim(self, key: str) -> int:
        if key.endswith("_arm"):
            return self.eef_dim
        if key.endswith("_hand"):
            return self.hand.dof
        raise KeyError(f"Unknown state key: {key!r}")

    @property
    def total_state_dim(self) -> int:
        return sum(self.state_dim(key) for key in self.state_keys)

    @property
    def total_action_dim(self) -> int:
        return sum(self.state_dim(key) for key in self.action_keys)

    def camera(self, name: str) -> CameraSpec:
        for spec in self.cameras:
            if spec.name == name:
                return spec
        raise KeyError(f"Unknown camera: {name!r}. Known: {[c.name for c in self.cameras]}")

    def camera_for_role(self, role: str) -> CameraSpec:
        for spec in self.cameras:
            if spec.role == role:
                return spec
        raise KeyError(f"No camera feeds role {role!r}.")

    def port(self, side: Side | str) -> int:
        return self.control_ports[Side(side).value]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "gr00t_embodiment_tag": self.gr00t_embodiment_tag,
            "arm_dof": self.arm_dof,
            "eef_dim": self.eef_dim,
            "action_space": self.action_space.value,
            "hand_dof": self.hand.dof,
            "action_horizon": self.action_horizon,
            "control_rate_hz": self.control_rate_hz,
            "state_keys": list(self.state_keys),
            "action_keys": list(self.action_keys),
            "video_keys": list(self.video_keys),
            "total_state_dim": self.total_state_dim,
            "total_action_dim": self.total_action_dim,
            "cameras": [
                {"name": c.name, "serial": c.serial, "role": c.role,
                 "resolution": [c.width, c.height], "fps": c.fps}
                for c in self.cameras
            ],
            "controller": {"host": self.controller_host, "ports": self.control_ports},
        }

    def describe(self) -> str:
        """A one-screen summary, for logs and the CLI."""
        lines = [
            f"embodiment: {self.name}  (GR00T tag: {self.gr00t_embodiment_tag})",
            f"  action space : {self.action_space.value}",
            f"  arms         : 2 x {self.arm_dof}-DoF, {self.eef_dim}-D TCP pose",
            f"  hands        : 2 x {self.hand.dof}-DoF, index-space controller",
            f"  state dim    : {self.total_state_dim}  {list(self.state_keys)}",
            f"  action dim   : {self.total_action_dim}",
            f"  horizon      : {self.action_horizon} steps @ {self.control_rate_hz:.0f} Hz",
            "  cameras      :",
        ]
        for camera in self.cameras:
            role = camera.role or "(recorded, not used by the policy)"
            lines.append(
                f"    {camera.name:<12} {camera.serial}  "
                f"{camera.width}x{camera.height}@{camera.fps}  -> {role}"
            )
        return "\n".join(lines)


SIASUN_DUAL_ARM = EmbodimentSpec()
"""The deployed embodiment."""
