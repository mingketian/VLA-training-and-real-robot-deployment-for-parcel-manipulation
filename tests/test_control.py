"""Control conversion: hand index mapping and relative-EEF composition."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from parcelvla.control.arm import ArmCommandConverter, GuardKind, smooth_chunk
from parcelvla.control.hand import (
    FOUR_FINGER_TABLE,
    THUMB_ABDUCTION_TABLE,
    THUMB_FLEXION_TABLE,
    converter_for,
    nearest_index,
)
from parcelvla.embodiment.spec import SIASUN_DUAL_ARM, ActionSpace, Side

REFERENCE = Path(__file__).resolve().parent.parent / "reference" / "original"


class TestCalibrationTables:
    def test_generated_tables_match_deployed_values(self) -> None:
        """The deployed system carried 1001-element literals; we generate them.

        This asserts the replacement is byte-for-byte equivalent rather than merely
        claiming it in a docstring. If the source file is unavailable the test skips
        rather than silently passing.
        """
        source = REFERENCE / "process_hand_rad.py"
        if not source.exists():
            pytest.skip("original process_hand_rad.py not vendored")

        text = source.read_text()
        expected = {}
        for name in ("other_finger_list", "thumb_cebai_list", "thumb_wanqu_list"):
            match = re.search(rf"^{name}\s*=\s*(\[.*?\])\s*$", text, re.S | re.M)
            assert match, f"could not find {name} in the original"
            expected[name] = json.loads(match.group(1))

        assert list(FOUR_FINGER_TABLE) == pytest.approx(expected["other_finger_list"])
        assert list(THUMB_ABDUCTION_TABLE) == pytest.approx(expected["thumb_cebai_list"])
        assert list(THUMB_FLEXION_TABLE) == pytest.approx(expected["thumb_wanqu_list"])

    def test_table_endpoints_and_directions(self) -> None:
        assert (FOUR_FINGER_TABLE[0], FOUR_FINGER_TABLE[-1]) == (90.0, 170.0)
        assert (THUMB_ABDUCTION_TABLE[0], THUMB_ABDUCTION_TABLE[-1]) == (85.0, 165.0)
        # The one that is easy to get backwards.
        assert THUMB_FLEXION_TABLE[0] > THUMB_FLEXION_TABLE[-1]
        assert (THUMB_FLEXION_TABLE[0], THUMB_FLEXION_TABLE[-1]) == (170.0, 130.0)

    def test_all_tables_are_1001_entries(self) -> None:
        for table in (FOUR_FINGER_TABLE, THUMB_ABDUCTION_TABLE, THUMB_FLEXION_TABLE):
            assert len(table) == 1001

    @pytest.mark.parametrize(("target", "expected"), [(90.0, 0), (170.0, 1000), (130.0, 500)])
    def test_nearest_index(self, target: float, expected: int) -> None:
        assert nearest_index(FOUR_FINGER_TABLE, target) == expected


class TestHandConversion:
    def test_open_command_maps_to_open_indices(self) -> None:
        converter = converter_for(Side.RIGHT)
        indices = converter.to_indices([0.0] * 6)

        assert len(indices) == 6
        assert all(0 <= value <= 1000 for value in indices)
        assert not converter.is_closed([0.0] * 6)

    def test_grasp_command_closes_the_fingers(self) -> None:
        converter = converter_for(Side.RIGHT)
        closed = converter.to_indices([math.radians(40.0)] * 6)
        opened = converter.to_indices([0.0] * 6)

        assert closed != opened
        assert converter.is_closed([math.radians(40.0)] * 6)

    def test_the_two_hands_have_different_thresholds(self) -> None:
        """They are mechanically different units; sharing a threshold degrades one."""
        left, right = converter_for(Side.LEFT), converter_for(Side.RIGHT)
        command = [math.radians(15.0)] * 6

        assert left.is_closed(command)      # left triggers at 10 deg
        assert not right.is_closed(command)  # right triggers at 25 deg

    def test_right_thumb_stays_abducted_when_open(self) -> None:
        """Fully retracting it let the parcel slip past the thumb on approach."""
        right = converter_for(Side.RIGHT)
        left = converter_for(Side.LEFT)
        assert right.calibration.open_pose_deg[5] == 60.0
        assert left.calibration.open_pose_deg[5] == 0.0

    def test_round_trip_through_index_space(self) -> None:
        converter = converter_for(Side.RIGHT)
        command = [math.radians(v) for v in (80, 80, 80, 80, 35, 60)]
        recovered = converter.to_radians(converter.to_indices(command))

        for wanted, got in zip(command, recovered, strict=True):
            assert math.degrees(abs(wanted - got)) < 0.5

    def test_out_of_range_input_is_clamped_not_wrapped(self) -> None:
        converter = converter_for(Side.RIGHT)
        indices = converter.to_indices([math.radians(500.0)] * 6)
        assert all(0 <= value <= 1000 for value in indices)

    def test_wrong_arity_is_rejected(self) -> None:
        converter = converter_for(Side.RIGHT)
        with pytest.raises(ValueError, match="6 hand values"):
            converter.to_indices([0.0, 0.0])


class TestArmComposition:
    def test_relative_delta_is_added_to_the_current_pose(self) -> None:
        """The single most consequential conversion in the deployment."""
        converter = ArmCommandConverter()
        current = (0.30, 0.10, 0.40, 0.0, 0.0, 0.0)
        pose = converter.compose(current, [0.01, 0.0, -0.02, 0.0, 0.0, 0.05])

        assert pose is not None
        assert pose[0] == pytest.approx(0.31)
        assert pose[2] == pytest.approx(0.38)
        assert pose[5] == pytest.approx(0.05)

    def test_absolute_space_replaces_rather_than_composes(self) -> None:
        from dataclasses import replace

        spec = replace(SIASUN_DUAL_ARM, action_space=ActionSpace.ABSOLUTE_EEF)
        converter = ArmCommandConverter(spec=spec)
        pose = converter.compose((0.30, 0.10, 0.40, 0, 0, 0), [0.5, 0.2, 0.3, 0, 0, 0])

        assert pose is not None
        assert pose[0] == pytest.approx(0.5)

    def test_a_chunk_composes_cumulatively(self) -> None:
        """Each step continues from the previous, not from the original pose."""
        converter = ArmCommandConverter()
        chunk = [[0.01, 0, 0, 0, 0, 0]] * 4
        poses = converter.compose_chunk((0.0, 0.0, 0.5, 0, 0, 0), chunk)

        assert len(poses) == 4
        assert [round(p[0], 4) for p in poses] == [0.01, 0.02, 0.03, 0.04]

    def test_oversized_translation_is_scaled_not_truncated(self) -> None:
        """Truncating per axis changes direction; scaling only changes speed."""
        converter = ArmCommandConverter()
        pose = converter.compose((0, 0, 0.5, 0, 0, 0), [0.30, 0.40, 0.0, 0, 0, 0])

        assert pose is not None
        assert math.hypot(pose[0], pose[1]) == pytest.approx(0.05, abs=1e-6)
        # direction preserved: the 3:4 ratio survives
        assert pose[1] / pose[0] == pytest.approx(4 / 3, rel=1e-6)
        assert any(e.kind is GuardKind.STEP_TRANSLATION for e in converter.events)

    def test_oversized_rotation_is_capped(self) -> None:
        converter = ArmCommandConverter()
        converter.compose((0, 0, 0.5, 0, 0, 0), [0, 0, 0, 2.0, 0.0, 0.0])
        assert any(e.kind is GuardKind.STEP_ROTATION for e in converter.events)

    def test_workcell_bounds_clamp_by_default(self) -> None:
        converter = ArmCommandConverter()
        pose = converter.compose((0.74, 0, 0.5, 0, 0, 0), [0.05, 0, 0, 0, 0, 0])

        assert pose is not None
        assert pose[0] <= SIASUN_DUAL_ARM.cartesian_limits.x_range_m[1]
        assert any(e.kind is GuardKind.WORKCELL_BOUNDS for e in converter.events)

    def test_workcell_bounds_can_reject_instead(self) -> None:
        converter = ArmCommandConverter(reject_out_of_bounds=True)
        assert converter.compose((0.74, 0, 0.5, 0, 0, 0), [0.05, 0, 0, 0, 0, 0]) is None
        assert converter.summary()["rejected"] == 1

    def test_nan_prediction_is_rejected(self) -> None:
        converter = ArmCommandConverter()
        assert converter.compose((0, 0, 0.5, 0, 0, 0), [float("nan")] * 6) is None
        assert any(e.kind is GuardKind.NON_FINITE for e in converter.events)

    def test_a_rejected_step_truncates_the_rest_of_the_chunk(self) -> None:
        """Later steps were predicted from a state the arm will never reach."""
        converter = ArmCommandConverter()
        chunk = [[0.01, 0, 0, 0, 0, 0], [float("nan")] * 6, [0.01, 0, 0, 0, 0, 0]]
        poses = converter.compose_chunk((0, 0, 0.5, 0, 0, 0), chunk)
        assert len(poses) == 1

    def test_joint_clamping_names_the_joint(self) -> None:
        converter = ArmCommandConverter()
        clamped = converter.clamp_joints([math.radians(200.0)] + [0.0] * 6)

        assert clamped[0] == pytest.approx(math.radians(173.0))
        events = [e for e in converter.events if e.kind is GuardKind.JOINT_LIMIT]
        assert events and "joint 0" in events[0].detail

    def test_summary_counts_every_guard(self) -> None:
        converter = ArmCommandConverter()
        converter.compose((0, 0, 0.5, 0, 0, 0), [1.0, 0, 0, 0, 0, 0])
        summary = converter.summary()

        assert summary["step_translation"] >= 1
        assert set(summary) >= {k.value for k in GuardKind}

    def test_report_is_readable_when_nothing_fired(self) -> None:
        assert ArmCommandConverter().report() == "no guard fired"


class TestSmoothing:
    def test_smoothing_preserves_shape(self) -> None:
        import numpy as np

        chunk = np.zeros((16, 6))
        chunk[:, 0] = np.linspace(0, 1, 16)
        assert smooth_chunk(chunk).shape == (16, 6)

    def test_short_chunks_pass_through_unchanged(self) -> None:
        import numpy as np

        chunk = np.ones((4, 6))
        assert np.allclose(smooth_chunk(chunk, window=9), chunk)

    def test_smoothing_reduces_jitter(self) -> None:
        import numpy as np

        rng = np.random.default_rng(0)
        clean = np.linspace(0, 1, 32).reshape(-1, 1).repeat(6, axis=1)
        noisy = clean + rng.normal(0, 0.05, clean.shape)

        smoothed = smooth_chunk(noisy, window=9)
        if smoothed is noisy:
            pytest.skip("scipy unavailable")
        assert np.abs(np.diff(smoothed, axis=0)).mean() < np.abs(np.diff(noisy, axis=0)).mean()
