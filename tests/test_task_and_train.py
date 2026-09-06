"""The parcel task, the phase machine, rotation conventions, and fine-tune planning."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from parcelvla.deploy.arbiter import (
    CycleResult,
    ParcelCycle,
    SimulatedScripted,
    phase_observation,
)
from parcelvla.deploy.node import RolloutTrace, StopReason
from parcelvla.embodiment.spec import SIASUN_SONGYI, Side
from parcelvla.task.parcel_pick import PARCEL_PICK, Controller, Phase, PhaseMachine
from parcelvla.train.finetune import (
    DEPLOYED_PLAN,
    MEASURED_STRATEGIES,
    MODEL_VARIANTS,
    N17_3B,
    N17_7B,
    TOTAL_PARAMETERS,
    ActionEncoding,
    ConvergenceGate,
    FreezeStrategy,
    PlanError,
    TrainingPlan,
    estimate_peak_gb,
    trainable_parameters,
)
from parcelvla.train.rotation import (
    Convention,
    compose,
    from_matrix,
    geodesic_distance,
    identify_convention,
    relative,
    to_matrix,
)


class TestPlatform:
    def test_the_waist_is_held_not_driven(self) -> None:
        """A relative-EEF policy cannot observe its own base frame moving."""
        assert SIASUN_SONGYI.waist.moves_during_rollout is False

    def test_the_base_is_parked(self) -> None:
        assert SIASUN_SONGYI.base.parked_during_rollout is True

    def test_the_platform_is_named(self) -> None:
        assert "Songyi" in SIASUN_SONGYI.platform
        assert "OneHub" in SIASUN_SONGYI.platform

    def test_describe_mentions_the_whole_upper_body(self) -> None:
        text = SIASUN_SONGYI.describe()
        for expected in ("platform", "waist", "base", "arms", "hands"):
            assert expected in text


class TestTaskSpec:
    def test_the_action_space_is_seven_not_twenty_four(self) -> None:
        """Six EEF plus one finger. Every extra dimension is one the model must hold still."""
        assert PARCEL_PICK.action_dim == 7
        assert PARCEL_PICK.eef_dim == 6
        assert PARCEL_PICK.gripper_dim == 1

    def test_the_manipulator_is_the_right_arm(self) -> None:
        assert PARCEL_PICK.manipulator is Side.RIGHT
        assert PARCEL_PICK.action_keys == ("right_arm", "right_gripper")

    def test_three_views(self) -> None:
        assert len(PARCEL_PICK.camera_roles) == 3

    def test_the_policy_owns_exactly_three_phases(self) -> None:
        assert PARCEL_PICK.policy_phases == (Phase.APPROACH, Phase.GRASP, Phase.LIFT)

    def test_place_and_return_are_scripted(self) -> None:
        """Carrying a held object between two fixed poses has no perception in it."""
        for phase in (Phase.PLACE, Phase.RETURN, Phase.HOME):
            assert PARCEL_PICK.spec_for(phase).controller is Controller.SCRIPTED

    def test_the_policy_window_is_short(self) -> None:
        """The blast radius: how long the network holds a real arm per parcel."""
        assert 10.0 <= PARCEL_PICK.policy_window_s <= 14.0

    def test_gripper_normalisation_round_trips(self) -> None:
        for degrees in (0.0, 20.0, 41.0, 82.0):
            value = PARCEL_PICK.normalise_gripper(degrees)
            assert PARCEL_PICK.denormalise_gripper(value) == pytest.approx(degrees)

    def test_gripper_normalisation_clamps_rather_than_extrapolating(self) -> None:
        """82 degrees is a measured maximum, so beyond it there is no calibration."""
        assert PARCEL_PICK.normalise_gripper(120.0) == 1.0
        assert PARCEL_PICK.normalise_gripper(-10.0) == 0.0

    def test_gripper_radians(self) -> None:
        assert PARCEL_PICK.gripper_radians(1.0) == pytest.approx(math.radians(82.0))

    def test_an_unknown_phase_is_an_error(self) -> None:
        with pytest.raises(KeyError, match="aborted"):
            PARCEL_PICK.spec_for(Phase.ABORTED)

    def test_describe_renders(self) -> None:
        text = PARCEL_PICK.describe()
        assert "7" in text and "approach" in text and "scripted" in text


class TestPhaseMachine:
    def test_the_cycle_advances_in_order(self) -> None:
        machine = PhaseMachine()
        order = [machine.phase]
        for _ in range(5):
            order.append(machine.advance())
        assert order == [
            Phase.HOME, Phase.APPROACH, Phase.GRASP, Phase.LIFT, Phase.PLACE, Phase.RETURN
        ]

    def test_the_cycle_wraps_and_counts(self) -> None:
        machine = PhaseMachine()
        for _ in range(6):
            machine.advance()
        assert machine.phase is Phase.HOME
        assert machine.cycles_completed == 1

    def test_the_controller_follows_the_phase(self) -> None:
        machine = PhaseMachine()
        assert machine.controller is Controller.SCRIPTED
        machine.advance()
        assert machine.policy_in_control
        for _ in range(3):
            machine.advance()
        assert machine.phase is Phase.PLACE
        assert not machine.policy_in_control

    def test_a_phase_that_overruns_its_budget_reports_false(self) -> None:
        machine = PhaseMachine()
        machine.advance()  # APPROACH, 60 steps
        for _ in range(60):
            assert machine.step()
        assert not machine.step()

    def test_an_aborted_machine_stops_stepping(self) -> None:
        machine = PhaseMachine()
        machine.abort("guard storm")
        assert machine.phase is Phase.ABORTED
        assert not machine.step()
        assert machine.controller is Controller.SCRIPTED

    def test_advance_is_a_no_op_after_abort(self) -> None:
        machine = PhaseMachine()
        machine.abort("x")
        assert machine.advance() is Phase.ABORTED

    def test_history_records_why(self) -> None:
        machine = PhaseMachine()
        machine.advance("at home")
        machine.abort("empty grasp")
        reasons = [reason for _, _, reason in machine.history]
        assert "at home" in reasons
        assert any("empty grasp" in reason for reason in reasons)

    def test_an_empty_grasp_is_caught_from_the_encoders(self) -> None:
        machine = PhaseMachine()
        assert not machine.grasp_is_seated([10, 12, 11, 9, 500, 500])
        assert machine.grasp_is_seated([400, 410, 405, 398, 500, 500])

    def test_no_encoder_reading_is_not_a_seated_grasp(self) -> None:
        assert not PhaseMachine().grasp_is_seated([])

    def test_lift_clearance(self) -> None:
        machine = PhaseMachine()
        assert machine.has_lifted(0.30, 0.30 + PARCEL_PICK.lift_margin_m)
        assert not machine.has_lifted(0.30, 0.35)

    def test_summary_renders(self) -> None:
        machine = PhaseMachine()
        machine.advance("go")
        assert "cycles completed" in machine.summary()


def trace(steps: int, reason: StopReason = StopReason.COMPLETED) -> RolloutTrace:
    result = RolloutTrace()
    result.stop_reason = reason
    result.steps = [None] * steps  # type: ignore[list-item]
    return result


class TestParcelCycle:
    @staticmethod
    def make(**kwargs) -> ParcelCycle:
        defaults = {
            "run_policy_phase": lambda phase, budget: trace(budget // 2),
            "scripted": SimulatedScripted(),
            "grasp_check": lambda: [400, 400, 400, 400, 500, 500],
            "height_check": lambda: 0.5,
        }
        defaults.update(kwargs)
        return ParcelCycle(**defaults)  # type: ignore[arg-type]

    def test_a_clean_cycle_succeeds(self) -> None:
        heights = iter([0.30, 0.50])
        cycle = self.make(height_check=lambda: next(heights, 0.50))
        outcome, traces = cycle.run_cycle()

        assert outcome.succeeded
        assert outcome.phase is Phase.HOME
        assert len(traces) == 3  # approach, grasp, lift

    def test_the_scripted_controller_does_the_carrying(self) -> None:
        scripted = SimulatedScripted()
        heights = iter([0.30, 0.50])
        self.make(scripted=scripted, height_check=lambda: next(heights, 0.50)).run_cycle()

        assert "carry_to_crate_and_release" in scripted.calls
        assert scripted.calls.count("go_home") == 2  # start and return

    def test_an_empty_grasp_aborts_before_the_lift(self) -> None:
        """The whole point of reading the encoders: fail cheap, not at the crate."""
        scripted = SimulatedScripted()
        cycle = self.make(
            scripted=scripted, grasp_check=lambda: [5, 8, 6, 7, 500, 500]
        )
        outcome, traces = cycle.run_cycle()

        assert not outcome.succeeded
        assert outcome.phase is Phase.GRASP
        assert outcome.reason == "empty grasp"
        assert len(traces) == 2  # never ran the lift
        assert "carry_to_crate_and_release" not in scripted.calls

    def test_a_failed_policy_phase_is_recovered_by_the_scripted_controller(self) -> None:
        """Never ask a policy that just failed to drive itself out of the failure."""
        scripted = SimulatedScripted()
        cycle = self.make(
            run_policy_phase=lambda phase, budget: trace(3, StopReason.SAFETY_ABORT),
            scripted=scripted,
        )
        outcome, _ = cycle.run_cycle()

        assert not outcome.succeeded
        assert outcome.reason == "safety_abort"
        assert "recover" in scripted.calls

    def test_a_phase_that_uses_its_whole_budget_is_a_timeout(self) -> None:
        cycle = self.make(run_policy_phase=lambda phase, budget: trace(budget))
        outcome, _ = cycle.run_cycle()

        assert not outcome.succeeded
        assert outcome.reason == "phase timeout"
        assert outcome.phase is Phase.APPROACH

    def test_a_lift_that_does_not_clear_the_table_fails(self) -> None:
        cycle = self.make(height_check=lambda: 0.30)
        outcome, _ = cycle.run_cycle()

        assert not outcome.succeeded
        assert outcome.reason == "no lift clearance"

    def test_a_failed_home_stops_before_the_policy_runs(self) -> None:
        class NoHome(SimulatedScripted):
            def go_home(self) -> bool:
                return False

        calls: list[Phase] = []
        cycle = self.make(
            scripted=NoHome(),
            run_policy_phase=lambda phase, budget: calls.append(phase) or trace(1),
        )
        outcome, _ = cycle.run_cycle()

        assert not outcome.succeeded
        assert calls == []

    def test_multiple_cycles_are_summarised(self) -> None:
        heights = iter([0.30, 0.50] * 3)
        cycle = self.make(height_check=lambda: next(heights, 0.50))
        result = cycle.run(cycles=3)

        assert result.attempted == 3
        assert result.picked == 3
        assert result.success_rate == 1.0
        assert "3/3 picked" in result.summary()

    def test_failures_are_attributed_to_a_phase(self) -> None:
        cycle = self.make(grasp_check=lambda: [1, 1, 1, 1, 0, 0])
        result = cycle.run(cycles=2)

        assert result.picked == 0
        assert result.failures_by_phase == {"grasp": 2}

    def test_describe_shows_the_arbitration(self) -> None:
        text = self.make().describe()
        assert "policy" in text and "scripted" in text

    def test_phase_observation_carries_progress(self) -> None:
        machine = PhaseMachine()
        machine.advance()
        machine.steps_in_phase = 30
        observation = phase_observation(machine, {"tcp_position": (0, 0, 0)})

        assert observation["phase"] == "approach"
        assert observation["phase_progress"] == pytest.approx(0.5)
        assert "tcp_position" in observation

    def test_phase_observation_on_an_aborted_machine(self) -> None:
        machine = PhaseMachine()
        machine.abort("x")
        assert phase_observation(machine)["phase_progress"] == 1.0

    def test_an_empty_result_summarises_without_dividing_by_zero(self) -> None:
        assert CycleResult().success_rate == 0.0


class TestRotationRoundTrip:
    @pytest.mark.parametrize("convention", list(Convention))
    def test_round_trip_is_exact_to_numerical_noise(self, convention: Convention) -> None:
        rng = random.Random(0)
        worst = 0.0
        for _ in range(400):
            angles = [rng.uniform(-3, 3) for _ in range(3)]
            back = from_matrix(to_matrix(angles, convention), convention)
            worst = max(worst, geodesic_distance(angles, back, convention))
        assert worst < 1e-9

    def test_the_identity_has_exactly_zero_distance(self) -> None:
        """acos-based distance reports ~1e-8 here; atan2-based reports 0."""
        assert geodesic_distance((0, 0, 0), (0, 0, 0), Convention.ROTVEC) == 0.0

    def test_near_pi_is_stable(self) -> None:
        """The branch where the antisymmetric part of the matrix vanishes."""
        rng = random.Random(1)
        for _ in range(200):
            axis = [rng.gauss(0, 1) for _ in range(3)]
            norm = math.sqrt(sum(value * value for value in axis))
            theta = math.pi - 10 ** rng.uniform(-11, -3)
            angles = [value / norm * theta for value in axis]
            back = from_matrix(to_matrix(angles, Convention.ROTVEC), Convention.ROTVEC)
            assert geodesic_distance(angles, back, Convention.ROTVEC) < 1e-4

    @pytest.mark.parametrize("convention", [Convention.EULER_XYZ, Convention.EULER_ZYX])
    @pytest.mark.parametrize("sign", [1, -1])
    def test_gimbal_lock_still_decomposes(self, convention: Convention, sign: int) -> None:
        rng = random.Random(2)
        for _ in range(50):
            angles = [rng.uniform(-3, 3), sign * math.pi / 2, rng.uniform(-3, 3)]
            back = from_matrix(to_matrix(angles, convention), convention)
            assert geodesic_distance(angles, back, convention) < 1e-8

    def test_compose_and_relative_are_inverses(self) -> None:
        rng = random.Random(3)
        for convention in Convention:
            for _ in range(100):
                start = [rng.uniform(-1, 1) for _ in range(3)]
                delta = [rng.uniform(-0.4, 0.4) for _ in range(3)]
                end = compose(start, delta, convention)
                assert geodesic_distance(
                    relative(start, end, convention), delta, convention
                ) < 1e-9

    def test_an_unknown_euler_order_is_rejected(self) -> None:
        from parcelvla.train.rotation import euler_to_matrix, matrix_to_euler

        with pytest.raises(ValueError, match="unsupported"):
            matrix_to_euler(to_matrix((0, 0, 0), Convention.ROTVEC), "xyx")
        with pytest.raises(ValueError, match="permutation of 'xyz'"):
            euler_to_matrix((0, 0, 0), "abc")
        with pytest.raises(ValueError, match="permutation of 'xyz'"):
            euler_to_matrix((0, 0, 0), "xxy")


class TestComponentWiseDifferencing:
    """Subtracting rotation vectors is an approximation. This is how good it is.

    ``data/convert.py`` computes ``action[t] = pose[t+1] - pose[t]`` component-wise,
    rotations included. That is not the rotation taking one pose to the other, and the
    error grows with the size of the step. The committed table says by how much, and
    these tests keep the table honest.
    """

    @staticmethod
    def mean_error_deg(scale: float, steps: int = 400) -> float:
        rng = random.Random(0)
        rotations = [(0.05, -0.02, 0.03)]
        for _ in range(steps):
            delta = tuple(rng.uniform(-scale, scale) for _ in range(3))
            rotations.append(compose(rotations[-1], delta, Convention.ROTVEC))

        errors = []
        for index in range(len(rotations) - 1):
            subtracted = tuple(
                b - a for a, b in zip(rotations[index], rotations[index + 1], strict=True)
            )
            errors.append(
                geodesic_distance(
                    compose(rotations[index], subtracted, Convention.ROTVEC),
                    rotations[index + 1],
                    Convention.ROTVEC,
                )
            )
        return math.degrees(sum(errors) / len(errors))

    def test_it_is_negligible_at_the_rotation_this_task_produces(self) -> None:
        assert self.mean_error_deg(0.02) < 0.15

    def test_it_is_not_negligible_at_the_guard_cap(self) -> None:
        """The cap keeps the arm safe; it does not keep this approximation valid."""
        assert self.mean_error_deg(0.35) > 15.0

    def test_the_error_grows_monotonically_with_step_size(self) -> None:
        errors = [self.mean_error_deg(scale) for scale in (0.005, 0.02, 0.05, 0.15)]
        assert errors == sorted(errors)

    def test_the_committed_table_matches_the_computation(self) -> None:
        import csv
        from pathlib import Path as _Path

        table = (
            _Path(__file__).resolve().parent.parent
            / "results" / "tables" / "rotation_approximation.csv"
        )
        with table.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))

        assert rows, "rotation_approximation.csv is empty"
        for row in rows:
            computed = self.mean_error_deg(float(row["per_step_rad"]))
            assert computed == pytest.approx(float(row["mean_error_deg"]), abs=5e-3), (
                f"per_step_rad={row['per_step_rad']} drifted"
            )

    def test_composing_properly_has_no_such_error(self) -> None:
        """The fix, for a rig that rotates faster: relative() instead of subtraction."""
        rng = random.Random(0)
        start = (0.4, -0.3, 0.2)
        for _ in range(100):
            delta = tuple(rng.uniform(-0.35, 0.35) for _ in range(3))
            end = compose(start, delta, Convention.ROTVEC)
            recovered = relative(start, end, Convention.ROTVEC)
            assert geodesic_distance(
                compose(start, recovered, Convention.ROTVEC), end, Convention.ROTVEC
            ) < 1e-9


class TestConventionIdentification:
    @staticmethod
    def make_trajectory(truth: Convention, seed: int = 1, frames: int = 80):
        rng = random.Random(seed)
        rotations = [(0.05, -0.02, 0.03)]
        deltas = []
        for _ in range(frames):
            delta = tuple(rng.uniform(-0.2, 0.2) for _ in range(3))
            deltas.append(delta)
            rotations.append(compose(rotations[-1], delta, truth))
        return rotations, deltas

    @pytest.mark.parametrize("truth", list(Convention))
    def test_the_generating_convention_is_recovered(self, truth: Convention) -> None:
        rotations, deltas = self.make_trajectory(truth)
        ranked = identify_convention(rotations, deltas)

        assert ranked[0].convention is truth
        assert ranked[0].mean_residual_rad < 1e-12

    def test_the_wrong_convention_is_visibly_wrong(self) -> None:
        """Several degrees of residual, not a marginal difference."""
        rotations, deltas = self.make_trajectory(Convention.ROTVEC)
        ranked = identify_convention(rotations, deltas)
        assert ranked[1].mean_residual_deg > 1.0

    def test_a_trajectory_that_does_not_rotate_cannot_decide(self) -> None:
        """Every convention agrees near the identity; saying so beats guessing."""
        rotations = [(0.0, 0.0, 0.0)] * 20
        deltas = [(0.0, 0.0, 0.0)] * 19
        with pytest.raises(ValueError, match="cannot distinguish"):
            identify_convention(rotations, deltas)

    def test_too_few_frames_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="at least two frames"):
            identify_convention([(0, 0, 0)], [])

    def test_mismatched_lengths_are_caught(self) -> None:
        with pytest.raises(ValueError, match="expected at least one fewer"):
            identify_convention([(0, 0, 0)] * 5, [(0.1, 0, 0)])

    def test_the_score_renders(self) -> None:
        rotations, deltas = self.make_trajectory(Convention.ROTVEC)
        assert "rotvec" in str(identify_convention(rotations, deltas)[0])


class TestTrainingPlan:
    def test_the_deployed_plan_validates(self) -> None:
        DEPLOYED_PLAN.validate()
        assert DEPLOYED_PLAN.trainable == 1_620_515_968
        assert DEPLOYED_PLAN.trainable_percent == pytest.approx(51.54, abs=0.01)

    def test_the_memory_model_reproduces_its_calibration_point(self) -> None:
        measurement = MEASURED_STRATEGIES[FreezeStrategy.ACTION_HEAD]
        estimate = estimate_peak_gb(measurement["trainable"], batch_size=1)
        assert estimate == pytest.approx(measurement["peak_gb_batch1"], abs=0.01)

    def test_the_memory_model_generalises_to_the_other_strategy_that_ran(self) -> None:
        """Out of sample: freeze_llm was not used to fit the overhead."""
        measurement = MEASURED_STRATEGIES[FreezeStrategy.FREEZE_LLM]
        estimate = estimate_peak_gb(measurement["trainable"], batch_size=1)
        assert abs(estimate - measurement["peak_gb_batch1"]) < 1.0

    @pytest.mark.parametrize(
        "strategy", [FreezeStrategy.FREEZE_VIT, FreezeStrategy.FULL]
    )
    def test_the_memory_model_predicts_both_ooms(self, strategy: FreezeStrategy) -> None:
        assert estimate_peak_gb(MEASURED_STRATEGIES[strategy]["trainable"]) > 48.0

    def test_a_trainable_parameter_costs_eight_times_a_frozen_one(self) -> None:
        """The ratio that makes *what* you unfreeze dominate every other choice."""
        none_trainable = estimate_peak_gb(0)
        all_trainable = estimate_peak_gb(TOTAL_PARAMETERS)
        assert (all_trainable - none_trainable) > 0
        # 16 bytes vs 2: the delta is 14 bytes per parameter.
        expected = TOTAL_PARAMETERS * 14 / (1024**3)
        assert (all_trainable - none_trainable) == pytest.approx(expected, rel=1e-6)

    def test_full_fine_tuning_is_refused_with_a_reason(self) -> None:
        plan = TrainingPlan(name="x", strategy=FreezeStrategy.FULL, batch_size=1)
        with pytest.raises(PlanError, match="Adam optimizer state"):
            plan.validate()

    def test_a_batch_above_the_verified_maximum_is_refused(self) -> None:
        plan = TrainingPlan(name="x", strategy=FreezeStrategy.ACTION_HEAD, batch_size=128)
        with pytest.raises(PlanError, match="maximum verified batch"):
            plan.validate()

    def test_absolute_encoding_is_refused_as_a_deployment_plan(self) -> None:
        """It contradicts the embodiment tag and the deployed converter."""
        plan = TrainingPlan(name="x", action_encoding=ActionEncoding.ABSOLUTE)
        with pytest.raises(PlanError, match="contradicts the embodiment tag"):
            plan.validate()

    def test_a_horizon_above_the_chunk_size_is_refused(self) -> None:
        with pytest.raises(PlanError, match="chunk size is 40"):
            TrainingPlan(name="x", action_horizon=50).validate()

    def test_too_many_views_is_refused(self) -> None:
        with pytest.raises(PlanError, match="must lie in"):
            TrainingPlan(name="x", num_views=4).validate()

    def test_partial_vision_unfreezing_is_priced(self) -> None:
        base = trainable_parameters(FreezeStrategy.ACTION_HEAD)
        four = trainable_parameters(
            FreezeStrategy.ACTION_HEAD_PLUS_VISION_TOP, vision_layers_unfrozen=4
        )
        assert four > base
        assert four < trainable_parameters(FreezeStrategy.FREEZE_LLM)

    def test_unfreezing_zero_vision_layers_is_an_error(self) -> None:
        with pytest.raises(PlanError, match="must lie in 1..32"):
            trainable_parameters(
                FreezeStrategy.ACTION_HEAD_PLUS_VISION_TOP, vision_layers_unfrozen=0
            )

    def test_an_unmeasured_strategy_warns_that_it_is_a_model(self) -> None:
        plan = TrainingPlan(
            name="x",
            strategy=FreezeStrategy.ACTION_HEAD_PLUS_VISION_TOP,
            vision_layers_unfrozen=4,
            batch_size=8,
        )
        plan.validate()
        assert any("not measured" in warning for warning in plan.warnings())

    def test_a_short_horizon_warns_that_it_caps_deployment(self) -> None:
        plan = TrainingPlan(name="x", action_horizon=8)
        assert any("caps the deployed horizon" in note for note in plan.warnings())

    def test_a_batch_below_the_verified_maximum_is_flagged_as_free_headroom(self) -> None:
        plan = TrainingPlan(name="x", batch_size=8)
        assert any("nearly free" in note for note in plan.warnings())

    def test_freeze_flags_match_the_strategy(self) -> None:
        flags = DEPLOYED_PLAN.freeze_flags()
        assert flags == {
            "tune_llm": False, "tune_visual": False,
            "tune_projector": True, "tune_diffusion_model": True,
        }

    def test_vision_top_flags_carry_the_layer_count(self) -> None:
        plan = TrainingPlan(
            name="x",
            strategy=FreezeStrategy.ACTION_HEAD_PLUS_VISION_TOP,
            vision_layers_unfrozen=4,
            batch_size=8,
        )
        assert plan.freeze_flags()["tune_visual_last_n_layers"] == 4

    def test_serialises_and_describes(self) -> None:
        payload = DEPLOYED_PLAN.to_dict()
        assert payload["trainable_percent"] == pytest.approx(51.54, abs=0.01)
        assert payload["fits"] is True
        assert "calibration point" in DEPLOYED_PLAN.describe()


class TestSourceCoverage:
    """The committed tables must keep saying what the source log said.

    These are not tests of behaviour; they are tests that a transcription has not
    drifted, and that the things which were *not* measured stay marked that way. The
    second half matters more: an absence is what a reader is most likely to misread.
    """

    TABLES = Path(__file__).resolve().parent.parent / "results" / "tables"

    def read_csv(self, name: str) -> list[dict[str, str]]:
        import csv

        with (self.TABLES / name).open(encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def read_json(self, name: str) -> dict:
        return json.loads((self.TABLES / name).read_text(encoding="utf-8"))

    def test_the_lora_inventory_is_recorded(self) -> None:
        scan = self.read_json("lora_scan.json")
        assert scan["linear_matrices_scanned"] == 472
        assert scan["matched_modules"] == {
            "llm_only": 112, "vision_only": 104, "action_head_common": 216
        }

    def test_lora_sizing_follows_its_own_formula(self) -> None:
        """params scale linearly in rank; a transcription slip breaks that immediately."""
        rows = self.read_csv("lora_ranks.csv")
        by_group: dict[str, dict[int, int]] = {}
        for row in rows:
            by_group.setdefault(row["target_group"], {})[int(row["rank"])] = int(
                row["trainable_params"]
            )

        assert len(by_group) == 3
        for group, ranks in by_group.items():
            base = ranks[8] / 8
            for rank, params in ranks.items():
                assert params == pytest.approx(base * rank, rel=1e-9), group

    def test_the_lora_adapter_is_far_smaller_than_head_fine_tuning(self) -> None:
        rows = self.read_csv("lora_ranks.csv")
        largest = max(int(row["trainable_params"]) for row in rows)
        assert largest < MEASURED_STRATEGIES[FreezeStrategy.ACTION_HEAD]["trainable"] / 20

    def test_the_lora_sweep_is_recorded_as_not_run(self) -> None:
        """Adapter sizing is an estimate; presenting it as a training result would not be."""
        scan = self.read_json("lora_scan.json")
        assert scan["not_completed"]
        assert any("convergence" in item for item in scan["not_completed"])
        assert scan["blocker"]

    def test_unsupported_quantisation_formats_stay_unsupported(self) -> None:
        rows = {row["precision"]: row for row in self.read_csv("quantization_support.csv")}
        assert rows["fp8"]["status"] == "not_supported"
        assert rows["gguf_awq_gptq_q4"]["status"] == "not_supported"
        assert rows["int4"]["status"] == "runs"

    def test_a_quoted_weight_size_is_not_a_capability(self) -> None:
        """Every format has a theoretical size; only some of them load."""
        rows = self.read_csv("quantization_support.csv")
        unsupported = [row for row in rows if row["status"] == "not_supported"]
        assert unsupported
        for row in unsupported:
            assert float(row["theoretical_GB"]) > 0
            assert row["measured_footprint_GB"] == ""

    def test_concurrency_beyond_three_stays_not_tested(self) -> None:
        rows = {row["processes"]: row for row in self.read_csv("concurrency.csv")}
        assert rows["4"]["status"] == "not_tested"
        assert rows["4"]["peak_memory_MiB"] == ""

    def test_the_soak_records_power_and_temperature(self) -> None:
        soak = self.read_json("stability_soak.json")
        assert soak["max_power_W"] == pytest.approx(199.77)
        assert soak["max_temperature_C"] == 81

    def test_every_committed_table_is_referenced_by_a_document(self) -> None:
        """A table nobody points at is a table nobody will read."""
        docs = Path(__file__).resolve().parent.parent / "docs"
        prose = "\n".join(path.read_text(encoding="utf-8") for path in docs.glob("*.md"))
        for table in sorted(self.TABLES.iterdir()):
            if table.name == "provenance.json":
                continue
            assert table.name in prose, f"{table.name} is committed but never referenced"


class TestModelVariants:
    """Both checkpoints were deployed. Only one of them was measured."""

    def test_both_variants_are_registered(self) -> None:
        assert set(MODEL_VARIANTS) == {"n1.7-3b", "n1.7-7b"}

    def test_only_the_3b_is_marked_benchmarked(self) -> None:
        """Every table in this repository is 3B. Saying otherwise would be the lie."""
        assert N17_3B.benchmarked is True
        assert N17_7B.benchmarked is False

    def test_the_3b_split_is_the_measured_one(self) -> None:
        assert N17_3B.has_module_split
        assert N17_3B.total_parameters == 3_144_016_000
        assert N17_3B.module("action_head").parameters == 1_620_515_968

    def test_the_7b_split_is_absent_rather_than_invented(self) -> None:
        assert not N17_7B.has_module_split
        with pytest.raises(PlanError, match="no recorded module split"):
            N17_7B.module("action_head")

    def test_a_partial_freeze_cannot_be_priced_without_a_split(self) -> None:
        """Guessing a plausible module ratio is exactly the failure to avoid."""
        with pytest.raises(PlanError, match="needs a per-module parameter count"):
            trainable_parameters(FreezeStrategy.ACTION_HEAD, variant=N17_7B)

    def test_a_full_fine_tune_can_be_priced_from_the_total_alone(self) -> None:
        assert trainable_parameters(FreezeStrategy.FULL, variant=N17_7B) == 7_000_000_000

    def test_the_3b_measurements_are_not_reused_for_the_7b(self) -> None:
        """A measured row on a 7B plan would silently validate an unmeasured config."""
        three = TrainingPlan(name="x", variant=N17_3B, strategy=FreezeStrategy.ACTION_HEAD)
        seven = TrainingPlan(
            name="x", variant=N17_7B, strategy=FreezeStrategy.FULL,
            batch_size=1, gpu_memory_gb=200.0,
        )
        assert three.measured is not None
        assert seven.measured is None

    def test_a_7b_plan_warns_that_it_is_a_projection(self) -> None:
        plan = TrainingPlan(
            name="x", variant=N17_7B, strategy=FreezeStrategy.FULL,
            batch_size=1, gpu_memory_gb=200.0,
        )
        plan.validate()
        assert any("projection" in note for note in plan.warnings())

    def test_the_7b_needs_more_memory_than_the_3b(self) -> None:
        """Same 16-bytes-per-trainable-parameter arithmetic, larger model."""
        three = estimate_peak_gb(3_144_016_000, total=3_144_016_000)
        seven = estimate_peak_gb(7_000_000_000, total=7_000_000_000)
        assert seven > three * 1.8

    def test_a_7b_full_fine_tune_does_not_fit_one_card(self) -> None:
        with pytest.raises(PlanError, match="exceeds the 48 GB card"):
            TrainingPlan(
                name="x", variant=N17_7B, strategy=FreezeStrategy.FULL, batch_size=1
            ).validate()

    def test_the_refusal_does_not_give_advice_that_does_not_apply(self) -> None:
        """A FULL plan has no vision_layers_unfrozen to reduce."""
        with pytest.raises(PlanError) as excinfo:
            TrainingPlan(
                name="x", variant=N17_7B, strategy=FreezeStrategy.FULL, batch_size=1
            ).validate()
        assert "vision_layers_unfrozen" not in str(excinfo.value)

    def test_the_plan_records_which_checkpoint_it_is_for(self) -> None:
        payload = TrainingPlan(
            name="x", variant=N17_7B, strategy=FreezeStrategy.FULL,
            batch_size=1, gpu_memory_gb=200.0,
        ).to_dict()
        assert payload["model"] == "GR00T-N1.7-7B"
        assert payload["benchmarked_model"] is False

    def test_describe_says_the_split_is_missing(self) -> None:
        assert "module split not recorded" in N17_7B.describe()
        assert "deployed, not benchmarked" in N17_7B.describe()


class TestConvergenceGate:
    def test_a_low_loss_too_early_does_not_pass(self) -> None:
        """The 8-step short fine-tune reached a plausible loss and improved nothing."""
        gate = ConvergenceGate()
        assert not gate.passed(0.005, step=100)
        assert "too early" in gate.verdict(0.005, step=100)

    def test_the_target_passes_once_the_run_is_long_enough(self) -> None:
        gate = ConvergenceGate()
        assert gate.passed(0.008, step=5_000)
        assert "pass" in gate.verdict(0.008, step=5_000)

    def test_patience_runs_out(self) -> None:
        gate = ConvergenceGate()
        assert "stop" in gate.verdict(0.4, step=10_000)

    def test_still_training_in_between(self) -> None:
        assert "training" in ConvergenceGate().verdict(0.05, step=3_000)

    def test_a_plan_whose_budget_cannot_reach_the_gate_warns(self) -> None:
        plan = TrainingPlan(name="x", max_steps=500)
        assert any("gate can never pass" in note for note in plan.warnings())
