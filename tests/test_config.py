"""Run configuration: loading, refusing, and the shipped config files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from parcelvla.config import ConfigError, RunConfig
from parcelvla.deploy.node import SimulatedRobotInterface, StopReason
from parcelvla.embodiment.spec import SIASUN_DUAL_ARM
from parcelvla.policy.client import InferenceResult

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"

yaml = pytest.importorskip("yaml", reason="PyYAML is an optional dependency")


class CreepPolicy:
    """Creeps forward with the hands open, so a loop can be run without a robot."""

    def __init__(self, horizon: int = 16, dx: float = 0.004):
        self.horizon, self.dx = horizon, dx

    def infer(self, observation) -> InferenceResult:
        arm = np.zeros((self.horizon, 6), dtype=np.float32)
        arm[:, 0] = self.dx
        hand = np.zeros((self.horizon, 6), dtype=np.float32)
        return InferenceResult(
            action={"left_arm": arm.copy(), "left_hand": hand.copy(),
                    "right_arm": arm.copy(), "right_hand": hand.copy()},
            latency_s=0.19,
        )


class TestLoading:
    def test_an_empty_config_is_all_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.json"
        path.write_text("{}")
        config = RunConfig.load(path)

        assert config.policy.action_horizon == 16
        assert config.loop.confirm_each_chunk is True

    def test_json_and_yaml_agree(self, tmp_path: Path) -> None:
        payload = {"name": "x", "policy": {"action_horizon": 8}}
        (tmp_path / "a.json").write_text(json.dumps(payload))
        (tmp_path / "b.yaml").write_text(yaml.safe_dump(payload))

        from dataclasses import replace

        first = replace(RunConfig.load(tmp_path / "a.json"), source=None)
        second = replace(RunConfig.load(tmp_path / "b.yaml"), source=None)
        assert first == second

    def test_the_source_path_is_remembered(self, tmp_path: Path) -> None:
        path = tmp_path / "run.json"
        path.write_text("{}")
        assert RunConfig.load(path).source == path

    def test_a_missing_file_says_so(self) -> None:
        with pytest.raises(ConfigError, match="no such config file"):
            RunConfig.load("/nonexistent/run.yaml")

    def test_a_list_at_the_top_level_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.json"
        path.write_text("[1, 2, 3]")
        with pytest.raises(ConfigError, match="must be a mapping"):
            RunConfig.load(path)


class TestUnknownKeys:
    def test_a_typo_in_a_section_is_an_error_not_a_default(self) -> None:
        """The failure a config file exists to prevent — and here it is physical."""
        with pytest.raises(ConfigError, match="max_step_translation"):
            RunConfig.from_mapping({"safety": {"max_step_translaton_m": 0.5}})

    def test_the_error_lists_the_valid_keys(self) -> None:
        with pytest.raises(ConfigError, match="Known keys"):
            RunConfig.from_mapping({"policy": {"hostname": "x"}})

    def test_an_unknown_top_level_section_is_an_error(self) -> None:
        with pytest.raises(ConfigError, match="unknown top-level"):
            RunConfig.from_mapping({"safty": {}})

    def test_a_section_that_is_not_a_mapping_is_an_error(self) -> None:
        with pytest.raises(ConfigError, match="must be a mapping"):
            RunConfig.from_mapping({"loop": 12})


class TestSafetyValidation:
    def test_tightening_the_step_cap_needs_no_permission(self) -> None:
        config = RunConfig.from_mapping({"safety": {"max_step_translation_m": 0.02}})
        assert config.safety.max_step_translation_m == 0.02

    def test_loosening_it_is_refused_by_default(self) -> None:
        with pytest.raises(ConfigError, match="loosens the embodiment"):
            RunConfig.from_mapping({"safety": {"max_step_translation_m": 0.5}})

    def test_loosening_it_deliberately_is_allowed_and_warned_about(self) -> None:
        config = RunConfig.from_mapping({
            "safety": {"max_step_translation_m": 0.5, "allow_limit_increase": True}
        })
        assert any("looser" in note for note in config.warnings())

    def test_the_error_names_both_the_value_and_the_limit(self) -> None:
        with pytest.raises(ConfigError, match=r"0\.500 > 0\.050"):
            RunConfig.from_mapping({"safety": {"max_step_translation_m": 0.5}})

    def test_an_inverted_workcell_range_is_rejected(self) -> None:
        with pytest.raises(ConfigError, match="lower bound must be below"):
            RunConfig.from_mapping({"safety": {"z_range_m": [0.9, 0.1]}})

    def test_a_negative_step_cap_is_rejected(self) -> None:
        with pytest.raises(ConfigError, match="must be positive"):
            RunConfig.from_mapping({"safety": {"max_step_rotation_rad": -1.0}})


class TestPolicyValidation:
    def test_a_horizon_past_the_checkpoint_chunk_size_is_refused(self) -> None:
        """H=50 was measured to fail outright; the config catches it before the GPU does."""
        with pytest.raises(ConfigError, match="chunk size of 40"):
            RunConfig.from_mapping({"policy": {"action_horizon": 50}})

    def test_the_measured_ceiling_is_allowed(self) -> None:
        assert RunConfig.from_mapping({"policy": {"action_horizon": 40}}).policy.action_horizon == 40

    def test_replan_after_must_lie_inside_the_horizon(self) -> None:
        with pytest.raises(ConfigError, match="must lie in 1..16"):
            RunConfig.from_mapping({"policy": {"action_horizon": 16, "replan_after": 20}})

    def test_a_long_horizon_warns_about_drift(self) -> None:
        config = RunConfig.from_mapping({"policy": {"action_horizon": 40}})
        assert any("drift" in note for note in config.warnings())

    def test_a_zero_timeout_is_rejected(self) -> None:
        with pytest.raises(ConfigError, match="timeout_s must be positive"):
            RunConfig.from_mapping({"policy": {"timeout_s": 0}})


class TestWarnings:
    def test_a_gated_default_config_warns_about_nothing(self) -> None:
        assert RunConfig.from_mapping({}).warnings() == []

    def test_running_unattended_is_called_out(self) -> None:
        config = RunConfig.from_mapping({"loop": {"confirm_each_chunk": False}})
        assert any("unattended" in note for note in config.warnings())

    def test_warnings_appear_in_the_description(self) -> None:
        config = RunConfig.from_mapping({"loop": {"confirm_each_chunk": False}})
        assert "warning:" in config.describe()


class TestApplication:
    def test_the_embodiment_picks_up_the_configured_limits(self) -> None:
        config = RunConfig.from_mapping({
            "safety": {"max_step_translation_m": 0.02, "z_range_m": [0.02, 0.70]},
            "policy": {"action_horizon": 8},
            "loop": {"control_rate_hz": 20.0},
        })
        spec = config.apply_to()

        assert spec.cartesian_limits.max_step_translation_m == 0.02
        assert spec.cartesian_limits.z_range_m == (0.02, 0.70)
        assert spec.action_horizon == 8
        assert spec.control_rate_hz == 20.0

    def test_the_shipped_embodiment_is_not_mutated(self) -> None:
        RunConfig.from_mapping({"policy": {"action_horizon": 8}}).apply_to()
        assert SIASUN_DUAL_ARM.action_horizon == 16

    def test_a_gated_config_refuses_to_build_a_loop_without_a_callback(self) -> None:
        """The gate is the point; silently dropping it would be the worst outcome."""
        config = RunConfig.from_mapping({"loop": {"confirm_each_chunk": True}})
        with pytest.raises(ConfigError, match="needs a confirm= callback"):
            config.build_loop(policy=CreepPolicy(), robot=SimulatedRobotInterface(),
                              observer=lambda: {})

    def test_a_gated_config_builds_when_a_callback_is_supplied(self) -> None:
        config = RunConfig.from_mapping({"loop": {"confirm_each_chunk": True, "max_steps": 16}})
        loop = config.build_loop(
            policy=CreepPolicy(), robot=SimulatedRobotInterface(), observer=lambda: {},
            confirm=lambda _trace: True, step_delay_s=0.0,
        )
        assert loop.run().executed_steps == 16

    def test_an_unattended_config_runs(self) -> None:
        config = RunConfig.from_mapping({
            "policy": {"action_horizon": 16},
            "loop": {"confirm_each_chunk": False, "max_steps": 32},
        })
        robot = SimulatedRobotInterface()
        trace = config.build_loop(
            policy=CreepPolicy(), robot=robot, observer=lambda: {}, step_delay_s=0.0
        ).run()

        assert trace.executed_steps == 32
        assert trace.stop_reason is StopReason.MAX_STEPS

    def test_replan_after_reaches_the_chunk_buffer(self) -> None:
        """Halving the chunk before it runs dry should double the inference count."""
        settings = {"loop": {"confirm_each_chunk": False, "max_steps": 32}}
        run = {"policy": {"action_horizon": 16}, **settings}
        replanning = {"policy": {"action_horizon": 16, "replan_after": 8}, **settings}

        def inferences(payload: dict) -> int:
            return RunConfig.from_mapping(payload).build_loop(
                policy=CreepPolicy(), robot=SimulatedRobotInterface(),
                observer=lambda: {}, step_delay_s=0.0,
            ).run().inferences

        assert inferences(run) == 2
        assert inferences(replanning) == 4

    def test_a_tight_step_cap_actually_bites(self) -> None:
        """The config is not decorative: 2 cm caps stop a 4 cm-per-step policy."""
        config = RunConfig.from_mapping({
            "safety": {"max_step_translation_m": 0.02, "max_guard_events": 4},
            "loop": {"confirm_each_chunk": False, "max_steps": 200},
        })
        trace = config.build_loop(
            policy=CreepPolicy(dx=0.04), robot=SimulatedRobotInterface(),
            observer=lambda: {}, step_delay_s=0.0,
        ).run()

        assert trace.stop_reason is StopReason.SAFETY_ABORT
        assert trace.guard_summary["step_translation"] > 0


class TestShippedConfigs:
    @pytest.mark.parametrize("name", sorted(path.name for path in CONFIG_DIR.glob("deploy_*.yaml"))
                             + ["dagger_round.yaml"])
    def test_every_shipped_deployment_config_loads_and_validates(self, name: str) -> None:
        config = RunConfig.load(CONFIG_DIR / name)
        assert config.name
        assert config.describe()

    def test_bringup_is_stricter_than_the_deployed_config(self) -> None:
        bringup = RunConfig.load(CONFIG_DIR / "deploy_bringup.yaml")
        deployed = RunConfig.load(CONFIG_DIR / "deploy_grasp_lift.yaml")

        assert bringup.safety.max_step_translation_m < deployed.safety.max_step_translation_m
        assert bringup.safety.max_guard_events < deployed.safety.max_guard_events
        assert bringup.loop.max_steps < deployed.loop.max_steps
        assert bringup.loop.confirm_each_chunk and not deployed.loop.confirm_each_chunk

    def test_the_deployed_config_matches_the_reported_horizon(self) -> None:
        """The resume says 16-step chunks; the committed config had better say so too."""
        deployed = RunConfig.load(CONFIG_DIR / "deploy_grasp_lift.yaml")
        assert deployed.policy.action_horizon == 16
        assert deployed.policy.replan_after == 8

    def test_the_dagger_config_differs_only_in_who_may_intervene(self) -> None:
        """A correction collected under a different controller corrects nothing."""
        deployed = RunConfig.load(CONFIG_DIR / "deploy_grasp_lift.yaml")
        dagger = RunConfig.load(CONFIG_DIR / "dagger_round.yaml")

        assert dagger.policy.action_horizon == deployed.policy.action_horizon
        assert dagger.policy.replan_after == deployed.policy.replan_after
        assert dagger.safety.max_step_translation_m == deployed.safety.max_step_translation_m
        assert dagger.loop.control_rate_hz == deployed.loop.control_rate_hz

    def test_the_finetune_config_matches_the_measured_parameter_split(self) -> None:
        payload = yaml.safe_load((CONFIG_DIR / "finetune_n17_3b.yaml").read_text())
        measured = json.loads(
            (CONFIG_DIR.parent / "results" / "tables" / "trainable_parameters.json")
            .read_text()
        )

        for flag, value in payload["freeze"].items():
            assert measured[flag] == value, f"{flag} disagrees with the measured run"

    def test_the_finetune_batch_size_is_the_largest_one_measured(self) -> None:
        import csv

        payload = yaml.safe_load((CONFIG_DIR / "finetune_n17_3b.yaml").read_text())
        with (CONFIG_DIR.parent / "results" / "tables" / "finetune_batch.csv").open() as handle:
            successes = [int(row["batch_size"]) for row in csv.DictReader(handle)
                         if row["status"] == "success"]

        assert payload["train"]["batch_size"] == max(successes)

    def test_the_training_horizon_is_at_least_the_deployed_one(self) -> None:
        """A checkpoint cannot emit a longer chunk than it was trained to."""
        payload = yaml.safe_load((CONFIG_DIR / "finetune_n17_3b.yaml").read_text())
        deployed = RunConfig.load(CONFIG_DIR / "deploy_grasp_lift.yaml")
        assert payload["data"]["action_horizon"] >= deployed.policy.action_horizon
