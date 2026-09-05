"""Dataset conversion, validation, and DAgger correction aggregation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from parcelvla.dagger.corrections import (
    ControlSource,
    CorrectionAggregator,
    FailureMode,
    Frame,
    Intervention,
    Rollout,
    summarise_rollouts,
    write_segments,
)
from parcelvla.dagger.teleop import DetectorSignal, FailureDetector
from parcelvla.data.convert import DemonstrationConverter, EpisodeValidator, RawEpisode
from parcelvla.embodiment.modality import SIASUN_MODALITY, frame_variant, horizon_variant
from parcelvla.teleop import SpaceMouseState, SpaceMouseTeleop


def make_raw(frames: int = 100, *, grasp: bool = True, jump_at: int | None = None) -> RawEpisode:
    """A synthetic demonstration: reach forward, close the hand, lift."""
    t = np.linspace(0, 1, frames)
    left = np.zeros((frames, 6), dtype=np.float32)
    right = np.zeros((frames, 6), dtype=np.float32)
    right[:, 0] = 0.30 + 0.20 * t
    right[:, 2] = 0.45 - 0.10 * np.sin(np.pi * t)
    left[:, 0] = 0.30

    if jump_at is not None:
        right[jump_at:, 0] += 0.50

    open_idx, closed_idx = 0, 900
    hand = np.full((frames, 6), open_idx, dtype=np.int32)
    if grasp:
        hand[frames // 2 :, :4] = closed_idx

    return RawEpisode(
        episode_id=f"ep_{frames}",
        left_arm_pose=left,
        right_arm_pose=right,
        left_hand_index=np.full((frames, 6), open_idx, dtype=np.int32),
        right_hand_index=hand,
        task_description="pick up the plastic bag",
        timestamps=np.arange(frames, dtype=np.float64) * 0.1,
    )


class TestValidation:
    def test_a_good_episode_passes(self) -> None:
        assert EpisodeValidator().validate(make_raw()) == []

    def test_too_short_is_dropped(self) -> None:
        issues = EpisodeValidator().validate(make_raw(frames=10))
        assert any(issue.code == "too_short" and issue.fatal for issue in issues)

    def test_an_episode_with_no_grasp_is_dropped(self) -> None:
        """A grasp demonstration in which nothing was grasped is a failed take."""
        issues = EpisodeValidator().validate(make_raw(grasp=False))
        assert any(issue.code == "no_grasp" for issue in issues)

    def test_a_pose_jump_is_caught(self) -> None:
        issues = EpisodeValidator().validate(make_raw(jump_at=50))
        assert any(issue.code == "pose_jump" for issue in issues)

    def test_a_timing_gap_is_caught(self) -> None:
        """An operator pause is not a demonstration of standing still."""
        episode = make_raw()
        episode.timestamps[50:] += 2.0
        issues = EpisodeValidator().validate(episode)
        assert any(issue.code == "timing_gap" for issue in issues)

    def test_non_finite_values_are_caught(self) -> None:
        episode = make_raw()
        episode.right_arm_pose[10, 0] = np.nan
        issues = EpisodeValidator().validate(episode)
        assert any(issue.code == "non_finite" for issue in issues)


class TestConversion:
    def test_shapes_and_dimensions(self) -> None:
        converter = DemonstrationConverter()
        converted = converter.convert(make_raw(frames=100))

        assert converted is not None
        # One frame shorter: the last frame has no next state to act toward.
        assert converted.frames == 99
        assert converted.state.shape == (99, 24)
        assert converted.action.shape == (99, 24)

    def test_arm_actions_are_deltas_not_absolute_poses(self) -> None:
        """Training absolute poses under a relative tag learns the workcell, not the task."""
        converter = DemonstrationConverter()
        converted = converter.convert(make_raw(frames=100))

        assert converted is not None
        right_arm = converted.action[:, 12:18]
        # Deltas are small; the absolute poses they came from are ~0.3-0.5 m.
        assert np.abs(right_arm[:, 0]).max() < 0.02
        assert np.abs(converted.state[:, 12]).max() > 0.25

    def test_hand_actions_are_radians_not_indices(self) -> None:
        converter = DemonstrationConverter()
        converted = converter.convert(make_raw(frames=100))

        assert converted is not None
        right_hand = converted.action[:, 18:24]
        # Radians, not a 0-1000 index space.
        assert np.abs(right_hand).max() < math.pi

    def test_a_failing_episode_returns_none_and_is_counted(self) -> None:
        converter = DemonstrationConverter()
        assert converter.convert(make_raw(frames=5)) is None
        assert converter.stats.episodes_dropped == 1
        assert "too_short" in converter.stats.dropped

    def test_statistics_are_computed_over_the_whole_corpus(self) -> None:
        converter = DemonstrationConverter()
        episodes = converter.convert_all([make_raw(80), make_raw(120)])
        stats = converter.compute_statistics(episodes)

        assert "state.right_arm" in stats
        assert len(stats["state.right_arm"]["min"]) == 6
        assert stats["state.right_arm"]["max"][0] > stats["state.right_arm"]["min"][0]

    def test_write_produces_a_loadable_dataset(self, tmp_path: Path) -> None:
        converter = DemonstrationConverter()
        episodes = converter.convert_all([make_raw(80), make_raw(90)])
        root = converter.write(episodes, tmp_path / "dataset")

        assert (root / "modality.json").exists()
        assert (root / "statistics.json").exists()
        assert (root / "episodes.json").exists()
        assert len(list((root / "data").glob("*.npz"))) == 2

    def test_conversion_summary_renders(self) -> None:
        converter = DemonstrationConverter()
        converter.convert_all([make_raw(80), make_raw(5)])
        assert "1/2 kept" in converter.stats.summary()


class TestModalityVariants:
    def test_frame_variant_sets_the_window(self) -> None:
        config = frame_variant(4)
        assert config.video_delta_indices == (-3, -2, -1, 0)
        assert config.num_frames == 4

    def test_single_frame_is_just_zero(self) -> None:
        assert frame_variant(1).video_delta_indices == (0,)

    def test_horizon_variant_sets_the_chunk_length(self) -> None:
        assert len(horizon_variant(40).action_delta_indices) == 40

    @pytest.mark.parametrize("bad", [0, -1])
    def test_invalid_variants_are_rejected(self, bad: int) -> None:
        with pytest.raises(ValueError):
            frame_variant(bad)
        with pytest.raises(ValueError):
            horizon_variant(bad)

    def test_modality_json_declares_every_key(self) -> None:
        payload = SIASUN_MODALITY.to_modality_json()
        assert set(payload["state"]) == set(SIASUN_MODALITY.spec.state_keys)
        assert set(payload["video"]) == set(SIASUN_MODALITY.spec.video_keys)

    def test_arm_actions_are_marked_relative(self) -> None:
        payload = SIASUN_MODALITY.to_modality_json()
        assert payload["action"]["right_arm"]["absolute"] is False
        assert "absolute" not in payload["action"]["right_hand"]


def make_rollout(
    rollout_id: str, *, length: int = 100, success: bool, interventions: list[Intervention]
) -> Rollout:
    frames = []
    intervention_range = {
        index
        for item in interventions
        for index in range(item.start_frame, item.end_frame + 1)
    }
    for index in range(length):
        frames.append(
            Frame(
                index=index,
                state=np.full(24, index, dtype=np.float32),
                action=np.full(24, index * 0.01, dtype=np.float32),
                source=ControlSource.HUMAN if index in intervention_range else ControlSource.POLICY,
            )
        )
    return Rollout(
        rollout_id=rollout_id, frames=frames, interventions=interventions, success=success
    )


class TestRolloutStats:
    def test_autonomous_success_excludes_assisted_runs(self) -> None:
        """The number that matters: succeeded with no human input at all."""
        rollouts = [
            make_rollout("a", success=True, interventions=[]),
            make_rollout("b", success=True,
                         interventions=[Intervention(40, 55, FailureMode.MISSED_GRASP)]),
            make_rollout("c", success=False,
                         interventions=[Intervention(20, 30, FailureMode.STALLED)]),
            make_rollout("d", success=False, interventions=[]),
        ]
        stats = summarise_rollouts(rollouts)

        assert stats.success_rate == 0.5            # 2 of 4 succeeded
        assert stats.autonomous_success_rate == 0.25  # only one did it unaided
        assert stats.intervention_rate == 0.5

    def test_failure_modes_are_counted(self) -> None:
        rollouts = [
            make_rollout("a", success=False,
                         interventions=[Intervention(10, 20, FailureMode.MISSED_GRASP)]),
            make_rollout("b", success=False,
                         interventions=[Intervention(10, 20, FailureMode.MISSED_GRASP)]),
            make_rollout("c", success=False,
                         interventions=[Intervention(10, 20, FailureMode.DROPPED)]),
        ]
        stats = summarise_rollouts(rollouts)
        assert stats.failure_counts["missed_grasp"] == 2
        assert stats.failure_counts["dropped"] == 1

    def test_summary_renders(self) -> None:
        stats = summarise_rollouts([make_rollout("a", success=True, interventions=[])])
        assert "autonomous success rate" in stats.summary()


class TestCorrectionAggregation:
    def test_a_window_before_the_takeover_is_captured(self) -> None:
        """By the time a human reacts, the policy has been in trouble for a while."""
        rollout = make_rollout(
            "r1", success=True,
            interventions=[Intervention(50, 60, FailureMode.MISSED_GRASP)],
        )
        segments = CorrectionAggregator(pre_intervention_frames=10,
                                        post_intervention_frames=5).extract(rollout)

        assert len(segments) == 1
        segment = segments[0]
        assert segment.start_frame == 40
        assert segment.length == 26  # 10 before + 11 during + 5 after
        assert segment.pre_intervention_frames == 10

    def test_corrections_are_weighted_above_demonstrations(self) -> None:
        rollout = make_rollout(
            "r1", success=True,
            interventions=[Intervention(50, 60, FailureMode.MISSED_GRASP)],
        )
        segment = CorrectionAggregator(base_weight=3.0).extract(rollout)[0]
        assert segment.sample_weight == 3.0

    def test_per_mode_weighting(self) -> None:
        rollout = make_rollout(
            "r1", success=True,
            interventions=[Intervention(50, 60, FailureMode.MISSED_GRASP)],
        )
        aggregator = CorrectionAggregator(
            base_weight=2.0, weight_by_failure={FailureMode.MISSED_GRASP: 2.5}
        )
        assert aggregator.extract(rollout)[0].sample_weight == 5.0

    def test_a_rollout_with_no_intervention_yields_nothing(self) -> None:
        rollout = make_rollout("r1", success=True, interventions=[])
        assert CorrectionAggregator().extract(rollout) == []

    def test_a_twitch_is_not_a_correction(self) -> None:
        rollout = make_rollout(
            "r1", success=True, interventions=[Intervention(50, 50, FailureMode.OTHER)]
        )
        aggregator = CorrectionAggregator(
            pre_intervention_frames=0, post_intervention_frames=0, min_segment_length=5
        )
        assert aggregator.extract(rollout) == []

    def test_the_window_is_clipped_at_episode_boundaries(self) -> None:
        rollout = make_rollout(
            "r1", length=100, success=True,
            interventions=[Intervention(2, 8, FailureMode.STALLED)],
        )
        segment = CorrectionAggregator(pre_intervention_frames=20).extract(rollout)[0]
        assert segment.start_frame == 0

    def test_coverage_reports_the_failure_mix(self) -> None:
        """A round that is 90% one failure mode will fix that and may regress others."""
        rollouts = [
            make_rollout("a", success=True,
                         interventions=[Intervention(40, 60, FailureMode.MISSED_GRASP)]),
            make_rollout("b", success=True,
                         interventions=[Intervention(40, 60, FailureMode.MISSED_GRASP)]),
            make_rollout("c", success=True,
                         interventions=[Intervention(40, 50, FailureMode.DROPPED)]),
        ]
        aggregator = CorrectionAggregator()
        coverage = aggregator.coverage(aggregator.aggregate(rollouts))

        assert coverage["segments"] == 3
        assert coverage["by_failure_mode"]["missed_grasp"]["segments"] == 2
        assert coverage["by_failure_mode"]["missed_grasp"]["frame_share"] > 0.5

    def test_segments_write_with_a_manifest(self, tmp_path: Path) -> None:
        rollout = make_rollout(
            "r1", success=True,
            interventions=[Intervention(40, 60, FailureMode.MISSED_GRASP)],
        )
        segments = CorrectionAggregator().extract(rollout)
        manifest = write_segments(segments, tmp_path / "corrections")

        assert manifest.exists()
        assert len(list((tmp_path / "corrections").glob("*.npz"))) == 1


class TestFailureDetector:
    def test_a_stall_is_detected(self) -> None:
        detector = FailureDetector(window=10, progress_epsilon=0.005)
        events = []
        for _ in range(15):
            events = detector.observe(np.array([0.3, 0.1, 0.45]))
        assert any(event.signal is DetectorSignal.NO_PROGRESS for event in events)

    def test_steady_motion_is_not_a_stall(self) -> None:
        detector = FailureDetector(window=10)
        events = []
        for index in range(15):
            events = detector.observe(np.array([0.3 + index * 0.01, 0.1, 0.45]))
        assert not any(event.signal is DetectorSignal.NO_PROGRESS for event in events)

    def test_oscillation_is_detected(self) -> None:
        """A policy caught between two modes flips sign while going nowhere."""
        detector = FailureDetector(window=12, oscillation_threshold=5)
        events = []
        for index in range(20):
            offset = 0.002 if index % 2 == 0 else -0.002
            events = detector.observe(np.array([0.3 + offset, 0.1, 0.45]))
        assert any(event.signal is DetectorSignal.OSCILLATION for event in events)

    def test_a_guard_storm_is_detected(self) -> None:
        detector = FailureDetector(window=10, guard_storm_threshold=5)
        events = []
        for index in range(15):
            events = detector.observe(
                np.array([0.3 + index * 0.01, 0.1, 0.45]), guard_events=1
            )
        assert any(event.signal is DetectorSignal.GUARD_STORM for event in events)

    def test_an_empty_grasp_is_detected_without_vision(self) -> None:
        """The cheapest signal on the task: the finger encoders already report it."""
        detector = FailureDetector()
        event = detector.check_grasp([10, 12, 11, 9, 500, 500], expected_closed=True)
        assert event is not None
        assert event.suggested_mode is FailureMode.MISSED_GRASP

    def test_a_successful_grasp_raises_nothing(self) -> None:
        detector = FailureDetector()
        assert detector.check_grasp([400, 410, 405, 398, 500, 500], expected_closed=True) is None

    def test_an_open_hand_is_never_an_empty_grasp(self) -> None:
        detector = FailureDetector()
        assert detector.check_grasp([0, 0, 0, 0, 0, 0], expected_closed=False) is None


class TestSpaceMouse:
    def test_the_deadzone_rescales_rather_than_truncating(self) -> None:
        """Subtracting without rescaling makes the first usable input lurch."""
        teleop = SpaceMouseTeleop(deadzone=0.1)
        assert teleop._apply_deadzone(0.05) == 0.0
        assert teleop._apply_deadzone(1.0) == pytest.approx(1.0)
        assert teleop._apply_deadzone(-1.0) == pytest.approx(-1.0)

    def test_engagement_debounces_the_release(self) -> None:
        teleop = SpaceMouseTeleop(engage_threshold=0.15, release_frames=3)
        assert teleop.update_engagement(SpaceMouseState(x=0.9))

        for _ in range(2):
            assert teleop.update_engagement(SpaceMouseState())  # still engaged
        assert not teleop.update_engagement(SpaceMouseState())  # released on the third

    def test_delta_scales_translation_and_rotation_separately(self) -> None:
        teleop = SpaceMouseTeleop(translation_scale=0.02, rotation_scale=0.1)
        delta = teleop.delta(SpaceMouseState(x=1.0, yaw=1.0))
        assert delta[0] == pytest.approx(0.02)
        assert delta[5] == pytest.approx(0.1)

    def test_shared_control_blends(self) -> None:
        teleop = SpaceMouseTeleop(translation_scale=1.0)
        policy = np.zeros(6, dtype=np.float32)
        blended = teleop.blend(policy, SpaceMouseState(x=1.0), authority=0.5)
        assert blended[0] == pytest.approx(0.5)

    def test_full_authority_overwrites_the_policy(self) -> None:
        teleop = SpaceMouseTeleop(translation_scale=1.0)
        policy = np.full(6, 99.0, dtype=np.float32)
        assert teleop.blend(policy, SpaceMouseState(x=1.0), authority=1.0)[0] == pytest.approx(1.0)
