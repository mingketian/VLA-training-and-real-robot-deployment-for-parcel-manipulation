"""Reward design, bounded residuals, the CEM fit, and the round gate."""

from __future__ import annotations

import numpy as np
import pytest

from parcelvla.rl.loop import (
    Episode,
    ReplayBuffer,
    TrainingLoop,
    Transition,
    seed_from_corrections,
)
from parcelvla.rl.residual import (
    CEMConfig,
    LinearResidual,
    ResidualBounds,
    default_features,
    fit_residual,
)
from parcelvla.rl.reward import (
    PARCEL_REWARD,
    Outcome,
    RewardBreakdown,
    RewardSpec,
    StepContext,
    compute_step_reward,
    compute_terminal_reward,
    discounted_return,
    episode_return,
    sanity_check,
)


class TestRewardSpec:
    def test_the_deployed_reward_has_no_known_hack(self) -> None:
        assert sanity_check(PARCEL_REWARD) == []

    def test_missing_must_be_milder_than_stalling(self) -> None:
        """Otherwise a low-success policy correctly learns to never attempt the grasp."""
        assert PARCEL_REWARD.missed_grasp > PARCEL_REWARD.timeout

    def test_flipping_that_ordering_is_caught(self) -> None:
        problems = sanity_check(RewardSpec(missed_grasp=-2.0, timeout=-1.0))
        assert any("stalling" in problem for problem in problems)

    def test_a_high_break_even_success_rate_is_caught(self) -> None:
        """If attempting only pays above 50%, a 30% policy stops attempting."""
        problems = sanity_check(RewardSpec(success=1.0, missed_grasp=-5.0, timeout=-1.0))
        assert any("stop trying" in problem or "stalling" in problem for problem in problems)

    def test_shaping_that_can_outweigh_failure_is_refused_at_construction(self) -> None:
        with pytest.raises(ValueError, match="reward hack"):
            RewardSpec(approach_cap=99.0)

    def test_lift_shaping_larger_than_success_is_caught(self) -> None:
        problems = sanity_check(RewardSpec(lift_scale=40.0))
        assert any("raising the arm becomes worth more" in problem for problem in problems)

    def test_a_negative_success_reward_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            RewardSpec(success=-1.0)

    def test_dropping_is_worse_than_missing(self) -> None:
        """A miss wastes a cycle; a drop puts a parcel outside the crate."""
        assert PARCEL_REWARD.dropped < PARCEL_REWARD.missed_grasp


class TestStepReward:
    def test_approach_is_rewarded(self) -> None:
        breakdown, spent = compute_step_reward(
            StepContext(distance_to_parcel_m=0.20, previous_distance_m=0.25)
        )
        assert breakdown.terms["approach"] == pytest.approx(0.05)
        assert spent == pytest.approx(0.05)

    def test_the_approach_budget_is_per_episode_not_per_step(self) -> None:
        """An oscillating policy must not be able to collect the bonus repeatedly."""
        breakdown, spent = compute_step_reward(
            StepContext(
                distance_to_parcel_m=0.0, previous_distance_m=1.0,
                approach_credit_used=PARCEL_REWARD.approach_cap,
            )
        )
        assert spent == 0.0
        assert "approach" not in breakdown.terms

    def test_the_budget_is_partially_spendable(self) -> None:
        context = StepContext(
            distance_to_parcel_m=0.0, previous_distance_m=1.0, approach_credit_used=1.8
        )
        _, spent = compute_step_reward(context)
        assert spent == pytest.approx(0.2)

    def test_retreating_is_penalised_only_lightly(self) -> None:
        """Backing out of a bad approach is a legitimate recovery."""
        breakdown, _ = compute_step_reward(
            StepContext(distance_to_parcel_m=0.25, previous_distance_m=0.20)
        )
        assert breakdown.terms["retreat"] == pytest.approx(-0.0125)

    def test_holding_switches_the_shaping_to_lift(self) -> None:
        breakdown, _ = compute_step_reward(
            StepContext(
                distance_to_parcel_m=0.0, previous_distance_m=0.5,
                holding=True, height_above_grasp_m=0.10,
            )
        )
        assert "approach" not in breakdown.terms
        assert breakdown.terms["lift"] == pytest.approx(0.4)

    def test_time_always_costs(self) -> None:
        breakdown, _ = compute_step_reward(
            StepContext(distance_to_parcel_m=0.2, previous_distance_m=0.2)
        )
        assert breakdown.terms["time"] == pytest.approx(-PARCEL_REWARD.time_penalty)

    def test_guards_and_jerk_and_residual_are_penalised(self) -> None:
        breakdown, _ = compute_step_reward(
            StepContext(
                distance_to_parcel_m=0.2, previous_distance_m=0.2,
                guard_events=2, jerk=1.5, residual_magnitude=0.4,
            )
        )
        assert breakdown.terms["guards"] == pytest.approx(-0.5)
        assert breakdown.terms["jerk"] == pytest.approx(-0.03)
        assert breakdown.terms["residual"] == pytest.approx(-0.02)


class TestTerminalReward:
    @pytest.mark.parametrize(
        "outcome,expected",
        [
            (Outcome.LIFTED, 10.0), (Outcome.MISSED, -1.0), (Outcome.DROPPED, -3.0),
            (Outcome.TIMEOUT, -2.0), (Outcome.GUARD_ABORT, -5.0),
            (Outcome.OPERATOR_ABORT, 0.0),
        ],
    )
    def test_each_outcome(self, outcome: Outcome, expected: float) -> None:
        assert compute_terminal_reward(outcome).total == pytest.approx(expected)

    def test_an_operator_abort_is_not_the_policys_fault(self) -> None:
        assert compute_terminal_reward(Outcome.OPERATOR_ABORT).total == 0.0

    def test_the_breakdown_names_the_outcome(self) -> None:
        breakdown = compute_terminal_reward(Outcome.DROPPED)
        assert "terminal:dropped" in breakdown.terms


class TestEpisodeReturn:
    @staticmethod
    def approach_contexts(steps: int = 20) -> list[StepContext]:
        return [
            StepContext(
                distance_to_parcel_m=0.4 - 0.02 * (index + 1),
                previous_distance_m=0.4 - 0.02 * index,
            )
            for index in range(steps)
        ]

    def test_success_dominates_a_failure_with_identical_shaping(self) -> None:
        contexts = self.approach_contexts()
        success = episode_return(contexts, Outcome.LIFTED).total
        failure = episode_return(self.approach_contexts(), Outcome.MISSED).total
        assert success - failure == pytest.approx(11.0)

    def test_attempting_and_missing_beats_stalling(self) -> None:
        """The property the whole terminal ordering exists to produce."""
        contexts = self.approach_contexts()
        missed = episode_return(contexts, Outcome.MISSED).total
        stalled = episode_return(self.approach_contexts(), Outcome.TIMEOUT).total
        assert missed > stalled

    def test_the_shaping_budget_is_respected_across_the_episode(self) -> None:
        long_approach = [
            StepContext(distance_to_parcel_m=0.0, previous_distance_m=1.0)
            for _ in range(50)
        ]
        total = episode_return(long_approach, Outcome.MISSED)
        assert total.terms["approach"] <= PARCEL_REWARD.approach_cap + 1e-9

    def test_the_breakdown_is_itemised(self) -> None:
        total = episode_return(self.approach_contexts(), Outcome.LIFTED)
        assert set(total.terms) >= {"approach", "time", "terminal:lifted"}
        assert "approach" in str(total)


class TestRewardBreakdown:
    def test_zero_terms_are_not_recorded(self) -> None:
        breakdown = RewardBreakdown()
        breakdown.add("nothing", 0.0)
        assert breakdown.terms == {}

    def test_merge_sums_shared_terms(self) -> None:
        first, second = RewardBreakdown({"a": 1.0}), RewardBreakdown({"a": 2.0, "b": 1.0})
        merged = first.merge(second)
        assert merged.terms == {"a": 3.0, "b": 1.0}
        assert first.terms == {"a": 1.0}  # not mutated

    def test_empty_renders(self) -> None:
        assert "no terms" in str(RewardBreakdown())

    def test_serialises(self) -> None:
        assert RewardBreakdown({"a": 1.5}).to_dict()["total"] == 1.5


class TestDiscountedReturn:
    def test_undiscounted_is_a_sum(self) -> None:
        assert discounted_return([1.0, 2.0, 3.0], gamma=1.0) == pytest.approx(6.0)

    def test_discounting_weights_the_near_term(self) -> None:
        assert discounted_return([0.0, 0.0, 1.0], gamma=0.5) == pytest.approx(0.25)

    @pytest.mark.parametrize("bad", [0.0, -0.5, 1.5])
    def test_an_invalid_gamma_is_refused(self, bad: float) -> None:
        with pytest.raises(ValueError, match="gamma"):
            discounted_return([1.0], gamma=bad)


class TestResidualBounds:
    def test_the_envelope_is_a_fraction_of_the_guard_caps(self) -> None:
        bounds = ResidualBounds()
        assert bounds.translation_m == pytest.approx(0.05 * 0.15)
        assert bounds.rotation_rad == pytest.approx(0.35 * 0.15)

    def test_tightening_the_guards_tightens_the_residual(self) -> None:
        tight = ResidualBounds(max_step_translation_m=0.02)
        assert tight.translation_m < ResidualBounds().translation_m

    def test_a_residual_as_large_as_the_cap_is_refused(self) -> None:
        """Above half the guard cap it is a replacement policy, not a residual."""
        with pytest.raises(ValueError, match="defeats the point"):
            ResidualBounds(translation_fraction=0.9)

    def test_clipping(self) -> None:
        bounds = ResidualBounds()
        clipped = bounds.clip([1.0] * 7)
        assert clipped[0] == pytest.approx(bounds.translation_m)
        assert clipped[3] == pytest.approx(bounds.rotation_rad)
        assert clipped[6] == pytest.approx(bounds.gripper_fraction)

    def test_describe_renders(self) -> None:
        assert "mm" in ResidualBounds().describe()


class TestLinearResidual:
    OBSERVATION = {
        "tcp_position": (0.30, 0.10, 0.45),
        "parcel_position": (0.46, 0.10, 0.40),
        "gripper": 0.0,
        "phase_progress": 0.5,
    }

    def test_an_untrained_residual_is_exactly_the_base_policy(self) -> None:
        """A freshly constructed RL layer must never be worse than the checkpoint."""
        policy = LinearResidual()
        base = np.array([0.004, 0.0, -0.002, 0, 0, 0, 0.3])
        assert np.array_equal(policy.apply(base, self.OBSERVATION), base)

    def test_it_is_a_small_learning_problem(self) -> None:
        assert LinearResidual().parameter_count == 49

    def test_the_residual_never_leaves_the_envelope(self) -> None:
        rng = np.random.default_rng(0)
        bounds = ResidualBounds()
        limits = bounds.limits(7)
        for _ in range(200):
            policy = LinearResidual(weights=rng.normal(scale=50.0, size=(7, 7)))
            residual = policy.residual(self.OBSERVATION)
            assert np.all(np.abs(residual) <= limits + 1e-12)

    def test_the_weights_are_dimensionless(self) -> None:
        """One step size must mean the same fractional change in every channel."""
        weights = np.zeros((7, 7))
        weights[:, 6] = 1.0  # the bias feature, equally on every output
        policy = LinearResidual(weights=weights)
        residual = policy.residual(self.OBSERVATION)
        limits = policy.bounds.limits(7)
        fractions = residual / limits
        assert np.allclose(fractions, fractions[0])

    def test_features_are_the_geometry_not_the_pixels(self) -> None:
        features = default_features(self.OBSERVATION)
        assert features.shape == (7,)
        assert features[0] == pytest.approx(0.16)
        assert features[3] == pytest.approx(float(np.linalg.norm([0.16, 0.0, -0.05])))
        assert features[6] == 1.0

    def test_a_missing_parcel_position_degrades_to_zero_offset(self) -> None:
        features = default_features({"tcp_position": (0.3, 0.1, 0.45)})
        assert np.allclose(features[:4], 0.0)

    def test_parameters_round_trip(self) -> None:
        policy = LinearResidual()
        vector = np.arange(49, dtype=np.float64)
        policy.set_parameters(vector)
        assert np.array_equal(policy.get_parameters(), vector)

    def test_a_wrong_length_parameter_vector_is_refused(self) -> None:
        with pytest.raises(ValueError, match="expected 49 parameters"):
            LinearResidual().set_parameters(np.zeros(10))

    def test_a_wrong_weight_shape_is_refused(self) -> None:
        with pytest.raises(ValueError, match="weights shape"):
            LinearResidual(weights=np.zeros((3, 3)))

    def test_copy_with_does_not_alias(self) -> None:
        policy = LinearResidual()
        clone = policy.copy_with(np.ones(49))
        assert policy.get_parameters().sum() == 0.0
        assert clone.get_parameters().sum() == 49.0


class TestCEM:
    OBSERVATION = TestLinearResidual.OBSERVATION

    @staticmethod
    def make_objective(target: np.ndarray):
        limits = ResidualBounds().limits(7)

        def evaluate(policy: LinearResidual) -> float:
            action = policy.apply(np.zeros(7), TestCEM.OBSERVATION)
            return -float(np.abs((action - target) / limits).sum())

        return evaluate

    def test_it_recovers_a_reachable_correction(self) -> None:
        target = np.array([0.004, 0.0, -0.001, 0, 0, 0, 0.0])
        evaluate = self.make_objective(target)
        policy = LinearResidual()

        result = fit_residual(policy, evaluate, CEMConfig(population=48, iterations=25, seed=1))

        assert result.improvement > 0
        assert result.best_return > result.baseline_return

    def test_it_declines_when_the_base_policy_is_already_optimal(self) -> None:
        """The property that makes this safe to run on a cell: it can return nothing."""
        evaluate = self.make_objective(np.zeros(7))
        policy = LinearResidual()

        result = fit_residual(policy, evaluate, CEMConfig(population=32, iterations=10, seed=2))

        assert result.improvement <= 1e-9
        assert np.allclose(policy.get_parameters(), 0.0)

    def test_the_baseline_is_always_evaluated_and_eligible(self) -> None:
        calls: list[np.ndarray] = []

        def evaluate(policy: LinearResidual) -> float:
            calls.append(policy.get_parameters())
            return -float(np.abs(policy.get_parameters()).sum())

        fit_residual(LinearResidual(), evaluate, CEMConfig(population=16, iterations=1, seed=0))
        assert np.allclose(calls[0], 0.0)

    def test_sigma_shrinks(self) -> None:
        result = fit_residual(
            LinearResidual(),
            self.make_objective(np.array([0.004, 0, 0, 0, 0, 0, 0])),
            CEMConfig(population=32, iterations=15, seed=4),
        )
        assert result.sigma_history[-1] < result.sigma_history[0]
        assert result.converged

    def test_the_evaluation_count_is_reported(self) -> None:
        config = CEMConfig(population=16, iterations=3, seed=0)
        result = fit_residual(LinearResidual(), self.make_objective(np.zeros(7)), config)
        assert result.evaluations == 1 + 16 * 3

    def test_too_few_elites_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            CEMConfig(population=8, elite_fraction=0.1)

    def test_an_invalid_elite_fraction_is_refused(self) -> None:
        with pytest.raises(ValueError, match="elite_fraction"):
            CEMConfig(elite_fraction=1.5)

    def test_summary_renders_a_declined_fit(self) -> None:
        result = fit_residual(
            LinearResidual(), self.make_objective(np.zeros(7)),
            CEMConfig(population=16, iterations=2, seed=0),
        )
        assert "keep the base policy" in result.summary()


class TestReplayBuffer:
    @staticmethod
    def make_transition(source: str = "policy", weight: float = 1.0) -> Transition:
        return Transition(
            observation={}, base_action=np.zeros(7), residual=np.zeros(7),
            reward=0.0, context=StepContext(0.1, 0.2), source=source, weight=weight,
        )

    def test_eviction_prefers_autonomous_steps_over_corrections(self) -> None:
        """Human corrections are the scarce resource; evicting them is backwards."""
        buffer = ReplayBuffer(capacity=3)
        buffer.add(self.make_transition("human"))
        buffer.add(self.make_transition("policy"))
        buffer.add(self.make_transition("policy"))
        buffer.add(self.make_transition("policy"))

        assert len(buffer) == 3
        assert buffer.composition["human"] == 1

    def test_a_buffer_of_only_corrections_still_evicts(self) -> None:
        buffer = ReplayBuffer(capacity=2)
        for _ in range(4):
            buffer.add(self.make_transition("human"))
        assert len(buffer) == 2

    def test_weighted_sampling_favours_corrections(self) -> None:
        buffer = ReplayBuffer(seed=0)
        buffer.add(self.make_transition("human", weight=100.0))
        for _ in range(9):
            buffer.add(self.make_transition("policy", weight=1.0))

        sampled = buffer.sample(400)
        human = sum(1 for item in sampled if item.source == "human")
        assert human > 200

    def test_sampling_an_empty_buffer_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="empty buffer"):
            ReplayBuffer().sample(1)

    def test_composition_and_summary(self) -> None:
        buffer = ReplayBuffer()
        buffer.add(self.make_transition("human"))
        buffer.add(self.make_transition("policy"))
        assert buffer.human_share == 0.5
        assert "human" in buffer.summary()

    def test_seeding_from_corrections(self) -> None:
        class Segment:
            states = np.zeros((5, 24))
            actions = np.zeros((5, 7))
            sample_weight = 3.0

        transitions = seed_from_corrections([Segment()])
        assert len(transitions) == 5
        assert all(item.source == "human" for item in transitions)
        assert transitions[0].weight == 3.0


class TestEpisode:
    def test_autonomous_success_excludes_assisted_episodes(self) -> None:
        step = Transition(
            observation={}, base_action=np.zeros(7), residual=np.zeros(7),
            reward=0.0, context=StepContext(0.1, 0.2), source="human",
        )
        episode = Episode("e1", [step], Outcome.LIFTED)
        assert episode.succeeded
        assert episode.had_human

    def test_the_total_respects_the_shaping_budget(self) -> None:
        steps = [
            Transition(
                observation={}, base_action=np.zeros(7), residual=np.zeros(7),
                reward=0.0,
                context=StepContext(distance_to_parcel_m=0.0, previous_distance_m=1.0),
            )
            for _ in range(30)
        ]
        total = Episode("e1", steps, Outcome.LIFTED).total_reward()
        assert total.terms["approach"] <= PARCEL_REWARD.approach_cap + 1e-9


class TestTrainingLoop:
    @staticmethod
    def make_loop(target: np.ndarray, **kwargs) -> TrainingLoop:
        limits = ResidualBounds().limits(7)
        observation = TestLinearResidual.OBSERVATION

        def evaluate(policy: LinearResidual) -> float:
            action = policy.apply(np.zeros(7), observation)
            return 10.0 - float(np.abs((action - target) / limits).sum())

        def collect(policy: LinearResidual, count: int) -> list[Episode]:
            return [
                Episode(
                    f"e{index}",
                    [
                        Transition(
                            observation=observation, base_action=np.zeros(7),
                            residual=policy.residual(observation), reward=0.0,
                            context=StepContext(0.1, 0.12),
                        )
                    ],
                    Outcome.LIFTED,
                )
                for index in range(count)
            ]

        defaults = {
            "policy": LinearResidual(), "collect": collect, "evaluate": evaluate,
            "cem": CEMConfig(population=32, iterations=12, seed=1),
            "episodes_per_round": 4, "max_rounds": 3,
        }
        defaults.update(kwargs)
        return TrainingLoop(**defaults)  # type: ignore[arg-type]

    def test_a_round_that_improves_is_accepted(self) -> None:
        loop = self.make_loop(np.array([0.004, 0, 0, 0, 0, 0, 0.0]), min_improvement=0.1)
        rounds = loop.run()
        assert any(result.accepted for result in rounds)

    def test_a_round_that_does_not_improve_is_rejected_and_the_incumbent_stays(self) -> None:
        loop = self.make_loop(np.zeros(7), min_improvement=0.25)
        rounds = loop.run()

        assert not any(result.accepted for result in rounds)
        assert np.allclose(loop.policy.get_parameters(), 0.0)

    def test_patience_stops_the_run(self) -> None:
        loop = self.make_loop(np.zeros(7), min_improvement=0.25, patience=2, max_rounds=10)
        rounds = loop.run()
        assert len(rounds) == 2

    def test_collected_episodes_land_in_the_buffer(self) -> None:
        loop = self.make_loop(np.zeros(7), episodes_per_round=5, patience=1)
        loop.run()
        assert len(loop.buffer) == 5

    def test_rounds_are_numbered_and_serialise(self, tmp_path) -> None:
        loop = self.make_loop(np.zeros(7), patience=1)
        loop.run()
        path = loop.write(tmp_path / "rounds.json")

        assert path.exists()
        assert loop.rounds[0].round_index == 1
        assert "rejected" in loop.summary()

    def test_an_unrun_loop_says_so(self) -> None:
        assert "no rounds" in self.make_loop(np.zeros(7)).summary()
