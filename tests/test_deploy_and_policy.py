"""The closed loop, the chunk buffer, and open-loop evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from parcelvla.deploy.node import (
    DeploymentLoop,
    SimulatedRobotInterface,
    StopReason,
)
from parcelvla.embodiment.spec import SIASUN_DUAL_ARM, Side
from parcelvla.eval.openloop import (
    Episode,
    OpenLoopEvaluator,
    default_action_extractor,
)
from parcelvla.policy.client import ActionChunkBuffer, InferenceResult, ReplayBackend


def make_chunk(horizon: int = 16, dx: float = 0.005) -> dict[str, np.ndarray]:
    """A chunk that creeps forward in +x with the hands open."""
    arm = np.zeros((horizon, 6), dtype=np.float32)
    arm[:, 0] = dx
    hand = np.zeros((horizon, 6), dtype=np.float32)
    return {
        "left_arm": arm.copy(), "left_hand": hand.copy(),
        "right_arm": arm.copy(), "right_hand": hand.copy(),
    }


class StubPolicy:
    """Returns the same chunk forever."""

    def __init__(self, chunk: dict[str, np.ndarray] | None = None, fail_after: int | None = None):
        self.chunk = chunk if chunk is not None else make_chunk()
        self.fail_after = fail_after
        self.calls = 0

    def infer(self, observation) -> InferenceResult:
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            return InferenceResult(action={}, error="stub failure")
        return InferenceResult(action=self.chunk, latency_s=0.19)


class TestChunkBuffer:
    def test_load_and_drain(self) -> None:
        buffer = ActionChunkBuffer(horizon=16)
        assert buffer.load(make_chunk(16)) == 16

        drained = 0
        while (step := buffer.next_step()) is not None:
            assert set(step) == set(SIASUN_DUAL_ARM.action_keys)
            drained += 1
        assert drained == 16
        assert buffer.needs_refill

    def test_replan_after_stops_early(self) -> None:
        """Halves worst-case staleness for double the inference rate."""
        buffer = ActionChunkBuffer(horizon=16, replan_after=8)
        buffer.load(make_chunk(16))

        drained = sum(1 for _ in iter(buffer.next_step, None))
        assert drained == 8
        assert buffer.needs_refill

    def test_staleness_is_tracked(self) -> None:
        buffer = ActionChunkBuffer(horizon=16)
        buffer.load(make_chunk(16))
        for _ in range(5):
            buffer.next_step()
        assert buffer.staleness_steps == 5

    def test_mismatched_key_lengths_are_rejected(self) -> None:
        buffer = ActionChunkBuffer(horizon=16)
        chunk = make_chunk(16)
        chunk["right_arm"] = np.zeros((8, 6), dtype=np.float32)
        with pytest.raises(ValueError, match="disagree on length"):
            buffer.load(chunk)

    def test_empty_chunk_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="empty action chunk"):
            ActionChunkBuffer().load({})

    def test_replan_after_must_be_within_the_horizon(self) -> None:
        with pytest.raises(ValueError, match="replan_after"):
            ActionChunkBuffer(horizon=16, replan_after=99)


class TestDeploymentLoop:
    def test_the_arm_actually_moves(self) -> None:
        robot = SimulatedRobotInterface()
        start = robot.get_tcp_pose(Side.RIGHT)[0]

        loop = DeploymentLoop(
            policy=StubPolicy(), robot=robot, observer=lambda: {},
            max_steps=32, step_delay_s=0.0,
        )
        trace = loop.run()

        assert trace.executed_steps == 32
        assert trace.stop_reason is StopReason.MAX_STEPS
        assert robot.get_tcp_pose(Side.RIGHT)[0] > start
        assert robot.stopped

    def test_both_arms_and_both_hands_are_commanded(self) -> None:
        robot = SimulatedRobotInterface()
        DeploymentLoop(
            policy=StubPolicy(), robot=robot, observer=lambda: {},
            max_steps=4, step_delay_s=0.0,
        ).run()

        sides = {side for side, _ in robot.commands}
        assert sides == {Side.LEFT, Side.RIGHT}
        assert {side for side, _ in robot.hand_commands} == {Side.LEFT, Side.RIGHT}

    def test_chunk_boundaries_trigger_re_inference(self) -> None:
        policy = StubPolicy()
        DeploymentLoop(
            policy=policy, robot=SimulatedRobotInterface(), observer=lambda: {},
            max_steps=48, step_delay_s=0.0,
        ).run()
        assert policy.calls == 3  # 48 steps / 16-step chunks

    def test_inference_failure_stops_the_loop(self) -> None:
        trace = DeploymentLoop(
            policy=StubPolicy(fail_after=1), robot=SimulatedRobotInterface(),
            observer=lambda: {}, max_steps=200, step_delay_s=0.0,
        ).run()

        assert trace.stop_reason is StopReason.INFERENCE_FAILED
        assert trace.executed_steps == 16

    def test_a_nan_prediction_aborts_rather_than_commanding(self) -> None:
        chunk = make_chunk(16)
        chunk["right_arm"][4, :] = np.nan
        trace = DeploymentLoop(
            policy=StubPolicy(chunk), robot=SimulatedRobotInterface(),
            observer=lambda: {}, max_steps=64, step_delay_s=0.0,
        ).run()

        assert trace.stop_reason is StopReason.SAFETY_ABORT
        assert trace.executed_steps == 4  # the four steps before the bad one

    def test_guard_storm_aborts(self) -> None:
        """A policy fighting its bounds is not doing the task."""
        chunk = make_chunk(16, dx=0.5)  # every step exceeds the 5 cm cap
        trace = DeploymentLoop(
            policy=StubPolicy(chunk), robot=SimulatedRobotInterface(),
            observer=lambda: {}, max_steps=200, step_delay_s=0.0, max_guard_events=20,
        ).run()

        assert trace.stop_reason is StopReason.SAFETY_ABORT
        assert trace.guard_summary["step_translation"] > 0

    def test_operator_gate_stops_before_the_first_chunk(self) -> None:
        trace = DeploymentLoop(
            policy=StubPolicy(), robot=SimulatedRobotInterface(), observer=lambda: {},
            max_steps=64, step_delay_s=0.0, confirm=lambda _trace: False,
        ).run()

        assert trace.stop_reason is StopReason.OPERATOR_STOP
        assert trace.executed_steps == 0

    def test_trace_serialises(self) -> None:
        trace = DeploymentLoop(
            policy=StubPolicy(), robot=SimulatedRobotInterface(), observer=lambda: {},
            max_steps=16, step_delay_s=0.0,
        ).run()
        payload = trace.to_dict()

        assert payload["executed_steps"] == 16
        assert payload["inferences"] == 1
        assert payload["mean_inference_s"] == pytest.approx(0.19)

    def test_guard_report_is_readable_when_clean(self) -> None:
        loop = DeploymentLoop(
            policy=StubPolicy(), robot=SimulatedRobotInterface(), observer=lambda: {},
            max_steps=4, step_delay_s=0.0,
        )
        loop.run()
        assert loop.guard_report() == "no guard fired"


class TestOpenLoopEvaluation:
    @staticmethod
    def make_episode(frames: int = 64, dim: int = 24) -> Episode:
        rng = np.random.default_rng(0)
        return Episode(
            trajectory_id=1,
            states=rng.normal(size=(frames, dim)).astype(np.float32),
            actions=rng.normal(size=(frames, dim)).astype(np.float32),
            task_description="pick up the parcel",
        )

    def test_a_perfect_policy_scores_zero_error(self) -> None:
        episode = self.make_episode()

        class Oracle:
            def infer(self, observation):
                index = observation["frame_index"]
                chunk = episode.actions[index : index + 16]
                return InferenceResult(
                    action={"all": chunk.reshape(chunk.shape[0], -1)}, latency_s=0.01
                )

        report = OpenLoopEvaluator(Oracle(), action_horizon=16).evaluate([episode])
        assert report.mse() == pytest.approx(0.0, abs=1e-10)
        assert report.mae() == pytest.approx(0.0, abs=1e-10)

    def test_error_grows_with_position_in_the_chunk(self) -> None:
        """The drift curve — the quantity action chunking trades away."""
        episode = self.make_episode(frames=64)

        class Drifting:
            def infer(self, observation):
                index = observation["frame_index"]
                chunk = episode.actions[index : index + 16].copy()
                # error proportional to position within the chunk
                ramp = np.linspace(0, 1, chunk.shape[0])[:, None]
                return InferenceResult(action={"all": chunk + ramp}, latency_s=0.01)

        result = OpenLoopEvaluator(Drifting(), action_horizon=16).evaluate_episode(episode)
        curve = result.error_by_chunk_step()

        assert len(curve) > 1
        assert curve[-1] > curve[0]

    def test_action_steps_per_second_uses_the_horizon(self) -> None:
        episode = self.make_episode(frames=32)

        class Fixed:
            def infer(self, observation):
                index = observation["frame_index"]
                chunk = episode.actions[index : index + 8]
                return InferenceResult(action={"all": chunk}, latency_s=0.2)

        report = OpenLoopEvaluator(Fixed(), action_horizon=8).evaluate([episode])
        assert report.action_steps_per_second() == pytest.approx(8 / 0.2, rel=0.05)

    def test_summary_renders(self) -> None:
        episode = self.make_episode(frames=32)

        class Fixed:
            def infer(self, observation):
                index = observation["frame_index"]
                return InferenceResult(
                    action={"all": episode.actions[index : index + 8]}, latency_s=0.2
                )

        report = OpenLoopEvaluator(Fixed(), action_horizon=8).evaluate(
            [episode], model_load_s=10.667
        )
        text = report.summary()

        assert "EVALUATION SUMMARY" in text
        assert "Average MSE" in text
        assert "P90 inference time" in text

    def test_extractor_is_order_deterministic(self) -> None:
        """Column order must not depend on dict iteration order."""
        chunk = {
            "right_hand": np.ones((4, 6)), "left_arm": np.zeros((4, 6)),
            "right_arm": np.full((4, 6), 2.0), "left_hand": np.full((4, 6), 3.0),
        }
        flat = default_action_extractor(chunk)
        reordered = default_action_extractor(dict(reversed(list(chunk.items()))))

        assert flat.shape == (4, 24)
        assert np.array_equal(flat, reordered)

    def test_the_horizon_is_truncated_at_the_end_of_an_episode(self) -> None:
        episode = self.make_episode(frames=20)

        class Fixed:
            def infer(self, observation):
                index = observation["frame_index"]
                return InferenceResult(
                    action={"all": episode.actions[index : index + 16]}, latency_s=0.01
                )

        result = OpenLoopEvaluator(Fixed(), action_horizon=16).evaluate_episode(episode)
        assert result.steps[-1].horizon <= 16


class TestReplayBackend:
    def test_replays_in_order_then_stops(self) -> None:
        backend = ReplayBackend(chunks=[make_chunk(4), make_chunk(4)])
        assert backend.infer({}).ok
        assert backend.infer({}).ok
        assert not backend.infer({}).ok

    def test_loop_wraps_around(self) -> None:
        backend = ReplayBackend(chunks=[make_chunk(4)], loop=True)
        for _ in range(3):
            assert backend.infer({}).ok
