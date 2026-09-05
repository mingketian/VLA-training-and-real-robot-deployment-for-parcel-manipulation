"""Hand command conversion: policy radians to controller indices.

The policy predicts finger joint angles in radians. The SIASUN dexterous hand's
controller does not accept angles — it accepts an **integer index** into a per-joint
calibration table, and the three tables do not agree with each other:

======================  ==========  =========  ============
joint group             index 0     index 1000  direction
======================  ==========  =========  ============
four fingers (MCP)      90 deg      170 deg     ascending
thumb abduction         85 deg      165 deg     ascending
thumb flexion           170 deg     130 deg     **descending**
======================  ==========  =========  ============

That third row is the trap. A sign error there closes the thumb when the policy asked
it to open, which on a grasp task looks exactly like a policy failure and is not one.

Two behaviours are preserved from the deployed system because they were arrived at on
the real robot, not from first principles:

**Binary grasp, not proportional.** Above a per-hand flexion threshold the whole hand
is driven to a fixed grasp pose; below it, to a fixed open pose. Proportional closure
on a deformable parcel was unreliable — the bag either slipped through a partial grip
or the fingers stalled against it before the controller reported arrival. A binary
decision on the first finger's command was both more repeatable and far easier to
diagnose from a video.

**The two hands have different thresholds and different grasp poses.** They are
mechanically different units with different linkage wear. Left triggers at 10 deg into
a 75 deg grasp; right triggers at 25 deg into an 80 deg grasp. These are calibration
constants, and pretending they are shared would silently degrade one of the hands.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from parcelvla.embodiment.spec import HandSpec, Side

TABLE_SIZE = 1001
"""Entries per calibration table. Index space is [0, TABLE_SIZE - 1]."""


def _ramp(start_deg: float, end_deg: float, size: int = TABLE_SIZE) -> tuple[float, ...]:
    """A linear calibration ramp.

    The deployed system carried these as three literal 1001-element lists. They are
    exact linear ramps to floating-point equality, so generating them removes 27 KB of
    magic numbers without changing a single output index -
    ``test_generated_tables_match_deployed_values`` checks that claim against the
    originals rather than asserting it.
    """
    step = (end_deg - start_deg) / (size - 1)
    return tuple(start_deg + step * index for index in range(size))


FOUR_FINGER_TABLE = _ramp(90.0, 170.0)
THUMB_ABDUCTION_TABLE = _ramp(85.0, 165.0)
THUMB_FLEXION_TABLE = _ramp(170.0, 130.0)


def nearest_index(table: tuple[float, ...], target_deg: float) -> int:
    """Index of the table entry closest to ``target_deg``.

    A binary search would be O(log n), but these tables are monotone linear, so the
    index is computable in closed form. The search is kept because it stays correct if
    a future hand ships a genuinely non-linear table, and 1001 entries is not a cost.
    """
    best_index = 0
    best_error = abs(table[0] - target_deg)
    for index in range(1, len(table)):
        error = abs(table[index] - target_deg)
        if error < best_error:
            best_index, best_error = index, error
    return best_index


@dataclass(frozen=True)
class HandCalibration:
    """Per-hand grasp calibration, measured on the robot.

    Args:
        side: Which hand.
        grasp_threshold_deg: Commanded flexion on the first finger above which the
            hand is driven to a full grasp.
        grasp_pose_deg: The six joint angles of the closed pose.
        open_pose_deg: The six joint angles of the open pose.
    """

    side: Side
    grasp_threshold_deg: float
    grasp_pose_deg: tuple[float, float, float, float, float, float]
    open_pose_deg: tuple[float, float, float, float, float, float]

    def snap(self, commanded_deg: list[float]) -> tuple[list[float], bool]:
        """Snap a commanded pose to open or closed. Returns the pose and whether closed."""
        closing = commanded_deg[0] > self.grasp_threshold_deg
        return list(self.grasp_pose_deg if closing else self.open_pose_deg), closing


LEFT_CALIBRATION = HandCalibration(
    side=Side.LEFT,
    grasp_threshold_deg=10.0,
    grasp_pose_deg=(75.0, 75.0, 75.0, 75.0, 30.0, 60.0),
    open_pose_deg=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
)

RIGHT_CALIBRATION = HandCalibration(
    side=Side.RIGHT,
    grasp_threshold_deg=25.0,
    grasp_pose_deg=(80.0, 80.0, 80.0, 80.0, 35.0, 60.0),
    # The right thumb rests at 60 deg abduction even when open: fully retracting it
    # let the parcel slip past the thumb on approach.
    open_pose_deg=(0.0, 0.0, 0.0, 0.0, 0.0, 60.0),
)


@dataclass
class HandCommandConverter:
    """Convert policy hand output in radians into controller indices."""

    calibration: HandCalibration
    spec: HandSpec = field(default_factory=HandSpec)

    # ── forward: policy -> controller ─────────────────────────────────
    def to_indices(self, action_rad: list[float]) -> list[int]:
        """Convert one hand action to the six controller indices.

        Args:
            action_rad: Six joint angles in radians, in ``HandSpec.joint_names`` order.

        Returns:
            Six integers in ``[0, TABLE_SIZE - 1]``.
        """
        if len(action_rad) != self.spec.dof:
            raise ValueError(
                f"Expected {self.spec.dof} hand values, got {len(action_rad)}."
            )

        commanded_deg = [math.degrees(value) for value in action_rad]
        snapped_deg, _ = self.calibration.snap(commanded_deg)

        indices: list[int] = []

        # Four finger MCPs: table ascends 90 -> 170, and a larger commanded flexion
        # means a *smaller* table angle, hence the 170 - value.
        for joint in range(4):
            value = min(max(snapped_deg[joint], 0.0), 80.0)
            indices.append(nearest_index(FOUR_FINGER_TABLE, round(170.0 - value, 2)))

        # Thumb flexion: table *descends* 170 -> 130, so a larger commanded flexion is
        # a larger table angle. This is the sign that is easy to get backwards.
        flexion = min(max(snapped_deg[4], 0.0), 40.0)
        indices.append(nearest_index(THUMB_FLEXION_TABLE, round(130.0 + flexion, 2)))

        # Thumb abduction: table ascends 85 -> 165, same inversion as the fingers.
        abduction = min(max(snapped_deg[5], 0.0), 80.0)
        indices.append(nearest_index(THUMB_ABDUCTION_TABLE, round(165.0 - abduction, 2)))

        return indices

    # ── inverse: controller -> policy space ───────────────────────────
    def to_radians(self, indices: list[int]) -> list[float]:
        """Convert controller indices back to joint radians.

        Needed by the dataset converter: a recorded demonstration stores what the
        controller was told, and training targets have to be in the same space the
        policy predicts in.
        """
        if len(indices) != self.spec.dof:
            raise ValueError(f"Expected {self.spec.dof} indices, got {len(indices)}.")

        values: list[float] = []
        for joint in range(4):
            table_deg = FOUR_FINGER_TABLE[_bounded(indices[joint])]
            values.append(math.radians(170.0 - table_deg))
        values.append(math.radians(THUMB_FLEXION_TABLE[_bounded(indices[4])] - 130.0))
        values.append(math.radians(165.0 - THUMB_ABDUCTION_TABLE[_bounded(indices[5])]))
        return values

    def is_closed(self, action_rad: list[float]) -> bool:
        """Whether this command means "grasp"."""
        return math.degrees(action_rad[0]) > self.calibration.grasp_threshold_deg


def _bounded(index: int) -> int:
    return min(max(int(index), 0), TABLE_SIZE - 1)


def converter_for(side: Side | str) -> HandCommandConverter:
    """The calibrated converter for one hand."""
    side = Side(side)
    return HandCommandConverter(
        LEFT_CALIBRATION if side is Side.LEFT else RIGHT_CALIBRATION
    )
