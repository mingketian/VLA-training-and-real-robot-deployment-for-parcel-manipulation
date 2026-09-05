"""The benchmark harness: memory accounting, latency, sweeps, soak."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from parcelvla.bench.harness import (
    BenchmarkPoint,
    BenchmarkSuite,
    LatencyStats,
    ModuleMemory,
    RunStatus,
    SoakResult,
    frame_sweep,
    horizon_sweep,
    measure_first_action,
    measure_latency,
    memory_matrix,
    soak,
)

# The deployed N1.7-3B split, from the measured module report.
ACTION_HEAD = ModuleMemory("action_head", 1_620_515_968)
LLM = ModuleMemory("llm", 1_116_907_520)
VIT = ModuleMemory("vision_tower", 406_592_512)


class TestModuleMemory:
    def test_fp16_is_two_bytes_per_parameter(self) -> None:
        assert ACTION_HEAD.bytes_at("fp16") == 1_620_515_968 * 2

    def test_the_measured_action_head_footprint_is_reproduced(self) -> None:
        """3.0184 GB at FP16 — the number the deployed module report printed."""
        assert ACTION_HEAD.gigabytes_at("fp16") == pytest.approx(3.0184, abs=1e-3)

    def test_int4_is_an_eighth_of_fp32(self) -> None:
        assert ACTION_HEAD.bytes_at("int4") * 8 == ACTION_HEAD.bytes_at("fp32")

    def test_an_unknown_precision_names_the_known_ones(self) -> None:
        with pytest.raises(KeyError, match="fp16"):
            ACTION_HEAD.bytes_at("fp6")

    def test_the_matrix_totals_the_modules(self) -> None:
        matrix = memory_matrix([ACTION_HEAD, LLM, VIT])
        assert matrix["total"]["parameters"] == 3_144_016_000
        assert matrix["total"]["parameters_B"] == pytest.approx(3.144, abs=1e-3)
        assert matrix["total"]["fp16_GB"] == pytest.approx(5.8562, abs=1e-3)

    def test_the_matrix_says_what_it_excludes(self) -> None:
        """5.86 GB of weights against 6.43 GB measured — the note explains the gap."""
        assert "activations" in memory_matrix([ACTION_HEAD])["note"]

    def test_the_action_head_dominates(self) -> None:
        """Over half the parameters are in the head, which is why LoRA targets it."""
        total = sum(module.parameters for module in (ACTION_HEAD, LLM, VIT))
        assert ACTION_HEAD.parameters / total > 0.5


class TestLatencyStats:
    def test_percentiles_interpolate(self) -> None:
        stats = LatencyStats()
        for value in (0.1, 0.2, 0.3, 0.4, 0.5):
            stats.add(value)
        summary = stats.summary()

        assert summary["p50_s"] == pytest.approx(0.3)
        assert summary["p90_s"] == pytest.approx(0.46)
        assert summary["mean_s"] == pytest.approx(0.3)

    def test_order_does_not_matter(self) -> None:
        forward, backward = LatencyStats(), LatencyStats()
        for value in (0.5, 0.1, 0.3, 0.2, 0.4):
            forward.add(value)
        for value in (0.1, 0.2, 0.3, 0.4, 0.5):
            backward.add(value)
        assert forward.summary() == backward.summary()

    def test_no_samples_is_an_empty_summary_not_a_crash(self) -> None:
        assert LatencyStats().summary() == {}

    def test_a_single_sample_is_its_own_percentile(self) -> None:
        stats = LatencyStats()
        stats.add(0.19)
        assert stats.summary()["p90_s"] == pytest.approx(0.19)


class TestBenchmarkPoint:
    def test_throughput_multiplies_by_the_horizon(self) -> None:
        """Chunking is what makes a 0.19 s inference fit a 10 Hz loop."""
        point = BenchmarkPoint(label="h16")
        point.latency.add(0.2)
        assert point.action_steps_per_second(16) == pytest.approx(80.0)
        assert point.action_steps_per_second(1) == pytest.approx(5.0)

    def test_throughput_without_samples_is_zero_not_a_division_error(self) -> None:
        assert BenchmarkPoint(label="empty").action_steps_per_second(16) == 0.0

    def test_serialises(self) -> None:
        point = BenchmarkPoint(label="h16", peak_memory_gb=8.08)
        point.latency.add(0.2223)
        payload = point.to_dict()

        assert payload["status"] == "ok"
        assert payload["peak_memory_GB"] == pytest.approx(8.08)
        assert payload["latency"]["mean_s"] == pytest.approx(0.2223)


class TestBenchmarkSuite:
    def test_ok_points_exclude_failures_and_untested(self) -> None:
        suite = BenchmarkSuite(name="s")
        suite.add(BenchmarkPoint(label="a"))
        suite.add(BenchmarkPoint(label="b", status=RunStatus.OOM))
        suite.add(BenchmarkPoint(label="c", status=RunStatus.NOT_TESTED))

        assert [point.label for point in suite.ok_points()] == ["a"]

    def test_not_tested_is_distinct_from_failed(self) -> None:
        """A concurrency level nobody ran is not a capacity limit."""
        assert RunStatus.NOT_TESTED is not RunStatus.FAILED
        assert RunStatus.NOT_TESTED.value == "not_tested"

    def test_table_renders_without_samples(self) -> None:
        suite = BenchmarkSuite(name="s")
        suite.add(BenchmarkPoint(label="h50", status=RunStatus.FAILED, detail="chunk size 40"))
        table = suite.table()

        assert "h50" in table
        assert "failed" in table

    def test_empty_table_says_so(self) -> None:
        assert BenchmarkSuite(name="s").table() == "(no points)"

    def test_write_round_trips(self, tmp_path: Path) -> None:
        suite = BenchmarkSuite(name="action_horizon", hardware="RTX A6000", model="N1.7-3B")
        point = BenchmarkPoint(label="h16")
        point.latency.add(0.2223)
        suite.add(point)

        destination = suite.write(tmp_path / "nested" / "suite.json")
        payload = json.loads(destination.read_text())

        assert payload["hardware"] == "RTX A6000"
        assert payload["points"][0]["label"] == "h16"


class TestRunners:
    def test_latency_measures_only_post_warmup_calls(self) -> None:
        calls = []

        def infer() -> None:
            calls.append(1)

        point = measure_latency(infer, label="h8", iterations=5, warmup=3)

        assert len(calls) == 8            # warm-up ran
        assert point.latency.count == 5   # but was not measured
        assert point.status is RunStatus.OK

    def test_an_oom_is_classified_separately_from_a_crash(self) -> None:
        def oom() -> None:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

        point = measure_latency(oom, label="h50", iterations=2, warmup=0)

        assert point.status is RunStatus.OOM
        assert "out of memory" in point.detail

    def test_any_other_failure_is_recorded_not_raised(self) -> None:
        def bad() -> None:
            raise ValueError("chunk size 40 exceeds the checkpoint")

        point = measure_latency(bad, label="h50", iterations=2, warmup=0)

        assert point.status is RunStatus.FAILED
        assert "chunk size 40" in point.detail

    def test_first_action_takes_no_warmup(self) -> None:
        """The number the operator feels when a rollout starts."""
        calls = []
        point = measure_first_action(lambda: calls.append(1))

        assert len(calls) == 1
        assert point.latency.count == 1

    def test_horizon_sweep_records_failures_as_points(self) -> None:
        def make(horizon: int):
            def infer() -> None:
                if horizon > 40:
                    raise ValueError(f"horizon {horizon} exceeds chunk size 40")

            return infer

        suite = horizon_sweep(make, horizons=(1, 8, 16, 50), iterations=2)

        assert len(suite.points) == 4
        assert suite.points[-1].status is RunStatus.FAILED
        assert [point.label for point in suite.ok_points()] == ["h1", "h8", "h16"]

    def test_frame_sweep_reports_slowdown_against_one_frame(self) -> None:
        import time as _time

        def make(frames: int):
            def infer() -> None:
                _time.sleep(0.001 * frames)

            return infer

        suite = frame_sweep(make, frame_counts=(1, 4), iterations=3, horizon=8)

        assert suite.points[0].metrics["slowdown_vs_1frame"] == pytest.approx(1.0)
        assert suite.points[1].metrics["slowdown_vs_1frame"] > 1.0
        assert suite.points[1].metrics["speed_pct_of_1frame"] < 100.0


class TestSoak:
    @staticmethod
    def make_result(memory: list[float], latency: list[float], duration_s: float) -> SoakResult:
        return SoakResult(
            label="soak", duration_s=duration_s, runs=len(latency),
            successes=len(latency), memory_samples_gb=memory, latency_samples_s=latency,
        )

    def test_a_flat_trace_has_no_slope(self) -> None:
        result = self.make_result([8.0] * 10, [0.2] * 10, 1800.0)
        assert result.memory_slope_gb_per_hour == pytest.approx(0.0, abs=1e-9)

    def test_a_leak_is_reported_in_gb_per_hour(self) -> None:
        """1 GB over 30 minutes is 2 GB/hour, whatever the sample count."""
        samples = [8.0 + index * (1.0 / 9) for index in range(10)]
        result = self.make_result(samples, [0.2] * 10, 1800.0)
        assert result.memory_slope_gb_per_hour == pytest.approx(2.0, rel=1e-6)

    def test_the_measured_soak_slope_is_small(self) -> None:
        """227.51 MiB/hour over 30 minutes — under the 0.5 GB/hour verdict threshold."""
        rise_gb = 227.51 / 1024
        samples = [8.0 + index * rise_gb / 56 for index in range(57)]
        result = self.make_result(samples, [0.22] * 57, 1800.0)

        assert result.memory_slope_gb_per_hour == pytest.approx(2 * rise_gb, rel=1e-6)
        assert result.verdict() == "stable over the tested window"

    def test_latency_drift_is_signed(self) -> None:
        """The deployed soak got faster, not slower: -15.01%."""
        result = self.make_result([8.0] * 3, [0.25, 0.23, 0.2125], 1800.0)
        assert result.latency_drift_pct == pytest.approx(-15.0, abs=0.1)

    def test_a_negative_drift_is_not_a_problem(self) -> None:
        result = self.make_result([8.0] * 3, [0.25, 0.23, 0.2125], 1800.0)
        assert "drift" not in result.verdict()

    def test_failures_are_named_in_the_verdict(self) -> None:
        result = SoakResult(label="soak", duration_s=60.0, runs=57, successes=55, failures=2)
        assert "2/57 runs failed" in result.verdict()

    def test_a_rising_slope_is_named_in_the_verdict(self) -> None:
        samples = [8.0 + index * 0.5 for index in range(10)]
        result = self.make_result(samples, [0.2] * 10, 1800.0)
        assert "memory rising" in result.verdict()

    def test_one_sample_yields_no_slope_rather_than_a_fake_one(self) -> None:
        result = self.make_result([8.0], [0.2], 1800.0)
        assert result.memory_slope_gb_per_hour == 0.0
        assert result.latency_drift_pct == 0.0

    def test_soak_runs_to_the_deadline_and_survives_failures(self) -> None:
        calls = []

        def flaky() -> None:
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("transient")

        result = soak(flaky, duration_s=0.05, sample_every=1)

        assert result.runs == result.successes + result.failures
        assert result.failures >= 1
        assert result.runs >= 3

    def test_soak_samples_temperature_when_a_probe_is_supplied(self) -> None:
        result = soak(lambda: None, duration_s=0.02, sample_every=1,
                      temperature_fn=lambda: 81.0)
        assert result.to_dict()["max_temperature_C"] == 81.0

    def test_no_probe_reports_no_temperature_rather_than_zero(self) -> None:
        result = soak(lambda: None, duration_s=0.02, sample_every=1)
        assert result.to_dict()["max_temperature_C"] is None
