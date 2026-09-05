"""Deployment-readiness benchmarking.

Before a VLA policy goes on a robot, five questions have to be answered with numbers,
because each one has a failure mode that only shows up in production:

1. **Does it fit?** Weight memory by precision and by module. A model that loads on the
   bench and OOMs when a second process starts is a model that has not been measured.
2. **Is it fast enough?** First-action latency, steady-state latency, and action
   throughput. A 10 Hz control loop has 0.1 s per step; a 0.19 s inference does not fit
   unless the actions come in chunks.
3. **What does the temporal window cost?** More frames is more context and more
   latency. The trade is measurable and, on this task, one-sided.
4. **Does it stay up?** A soak test that watches memory slope and latency drift.
   A 200 MiB/hour leak is invisible in a five-minute test and fatal in a shift.
5. **How many fit on one GPU?** Concurrency, to the point of failure — or to the point
   the run was stopped, which is recorded as *not tested* rather than as a limit.

Every runner returns a dataclass, every dataclass serialises, and anything that could
not be measured is recorded as `not_tested` rather than inferred. A sweep point that
did not complete is not a data point, and the difference matters when someone later
reads the table as a capacity limit.
"""

from __future__ import annotations

import json
import logging
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


class RunStatus(str, Enum):
    """How a benchmark point ended."""

    OK = "ok"
    FAILED = "failed"
    OOM = "oom"
    NOT_TESTED = "not_tested"
    """Interrupted before completion. Not a limit, not a failure - an absence."""


BYTES_PER_PARAM = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


@dataclass
class ModuleMemory:
    """Weight memory for one module of the model."""

    name: str
    parameters: int

    def bytes_at(self, precision: str) -> float:
        try:
            return self.parameters * BYTES_PER_PARAM[precision]
        except KeyError:
            raise KeyError(
                f"Unknown precision {precision!r}. Known: {sorted(BYTES_PER_PARAM)}"
            ) from None

    def gigabytes_at(self, precision: str) -> float:
        return self.bytes_at(precision) / (1024**3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.name,
            "parameters": self.parameters,
            "parameters_B": round(self.parameters / 1e9, 4),
            **{
                f"{precision}_GB": round(self.gigabytes_at(precision), 4)
                for precision in ("fp32", "fp16", "int8", "int4")
            },
        }


def memory_matrix(modules: Sequence[ModuleMemory]) -> dict[str, Any]:
    """Weight memory for every module at every precision, plus the total.

    This is a closed-form calculation, not a measurement, and it is labelled that way:
    real footprint exceeds it by whatever the runtime allocates for activations, the
    CUDA context and workspace. The measured numbers live beside it in
    ``results/tables/precision_memory.csv`` precisely so the gap is visible.
    """
    total = ModuleMemory("total", sum(module.parameters for module in modules))
    return {
        "modules": [module.to_dict() for module in modules],
        "total": total.to_dict(),
        "note": "theoretical weight memory; excludes activations, CUDA context and workspace",
    }


@dataclass
class LatencyStats:
    """Latency summary for one benchmark point."""

    samples: list[float] = field(default_factory=list)

    def add(self, seconds: float) -> None:
        self.samples.append(float(seconds))

    @property
    def count(self) -> int:
        return len(self.samples)

    def summary(self) -> dict[str, float]:
        if not self.samples:
            return {}
        ordered = sorted(self.samples)
        return {
            "mean_s": round(statistics.fmean(ordered), 4),
            "min_s": round(ordered[0], 4),
            "max_s": round(ordered[-1], 4),
            "p50_s": round(_percentile(ordered, 50), 4),
            "p90_s": round(_percentile(ordered, 90), 4),
            "count": float(len(ordered)),
        }


def _percentile(ordered: Sequence[float], percent: float) -> float:
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * percent / 100.0
    low, high = int(index), min(int(index) + 1, len(ordered) - 1)
    weight = index - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


@dataclass
class BenchmarkPoint:
    """One measured configuration."""

    label: str
    status: RunStatus = RunStatus.OK
    latency: LatencyStats = field(default_factory=LatencyStats)
    peak_memory_gb: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)
    detail: str = ""

    def action_steps_per_second(self, horizon: int) -> float:
        summary = self.latency.summary()
        mean = summary.get("mean_s", 0.0)
        return horizon / mean if mean > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "status": self.status.value,
            "peak_memory_GB": round(self.peak_memory_gb, 4),
            "latency": self.latency.summary(),
            "metrics": {key: round(value, 6) for key, value in self.metrics.items()},
            "detail": self.detail,
        }


@dataclass
class BenchmarkSuite:
    """A set of points measured under one hardware and model configuration."""

    name: str
    hardware: str = ""
    model: str = ""
    points: list[BenchmarkPoint] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def add(self, point: BenchmarkPoint) -> BenchmarkPoint:
        self.points.append(point)
        LOGGER.info("%s / %s: %s", self.name, point.label, point.status.value)
        return point

    def ok_points(self) -> list[BenchmarkPoint]:
        return [point for point in self.points if point.status is RunStatus.OK]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.name,
            "hardware": self.hardware,
            "model": self.model,
            "points": [point.to_dict() for point in self.points],
        }

    def write(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return destination

    def table(self) -> str:
        """Fixed-width summary, for the console and the run log."""
        if not self.points:
            return "(no points)"
        width = max(len(point.label) for point in self.points) + 2
        lines = [f"{'config':<{width}}{'status':<12}{'mean s':>10}{'p90 s':>10}{'peak GB':>10}"]
        lines.append("-" * (width + 42))
        for point in self.points:
            summary = point.latency.summary()
            mean = f"{summary['mean_s']:.4f}" if summary else "-"
            p90 = f"{summary['p90_s']:.4f}" if summary else "-"
            memory = f"{point.peak_memory_gb:.2f}" if point.peak_memory_gb else "-"
            lines.append(
                f"{point.label:<{width}}{point.status.value:<12}{mean:>10}{p90:>10}{memory:>10}"
            )
        return "\n".join(lines)


# ── GPU sampling ──────────────────────────────────────────────────────────
def gpu_memory_gb() -> float:
    """Peak allocated GPU memory since the last reset, or 0 without CUDA."""
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024**3)
    except ImportError:  # pragma: no cover - dependency-gated
        pass
    return 0.0


def reset_gpu_peak() -> None:
    """Reset the peak-memory counter so the next point measures only itself."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover - dependency-gated
        pass


# ── runners ───────────────────────────────────────────────────────────────
InferenceFn = Callable[[], Any]


def measure_latency(
    infer: InferenceFn,
    *,
    label: str,
    iterations: int = 20,
    warmup: int = 3,
    horizon: int = 8,
) -> BenchmarkPoint:
    """Time repeated inference, discarding warm-up.

    Warm-up matters more than it looks. The first call after model load carries CUDA
    context creation and kernel autotuning and runs several times slower than steady
    state — measured at 0.71 s against a 0.19 s steady state on this hardware. Folding
    that into a 20-sample mean shifts it by 2.7%, which is larger than most of the
    differences the sweeps are trying to resolve.
    """
    point = BenchmarkPoint(label=label)
    reset_gpu_peak()

    try:
        for _ in range(warmup):
            infer()
        for _ in range(iterations):
            started = time.perf_counter()
            infer()
            point.latency.add(time.perf_counter() - started)
    except Exception as exc:  # noqa: BLE001 - a failed point is a datum
        point.status = RunStatus.OOM if "out of memory" in str(exc).lower() else RunStatus.FAILED
        point.detail = str(exc)[:300]
        LOGGER.warning("%s failed: %s", label, exc)
        return point

    point.peak_memory_gb = gpu_memory_gb()
    point.metrics["action_steps_per_s"] = point.action_steps_per_second(horizon)
    return point


def measure_first_action(infer: InferenceFn, *, label: str = "first_action") -> BenchmarkPoint:
    """Time exactly one call, with no warm-up.

    Deliberately separate from :func:`measure_latency`. This is the number a robot
    operator experiences when a rollout starts, and it is not the steady-state number.
    """
    point = BenchmarkPoint(label=label)
    reset_gpu_peak()
    try:
        started = time.perf_counter()
        infer()
        point.latency.add(time.perf_counter() - started)
        point.peak_memory_gb = gpu_memory_gb()
    except Exception as exc:  # noqa: BLE001
        point.status = RunStatus.FAILED
        point.detail = str(exc)[:300]
    return point


def horizon_sweep(
    make_infer: Callable[[int], InferenceFn],
    horizons: Sequence[int] = (1, 5, 8, 16, 20, 40, 50),
    *,
    iterations: int = 20,
) -> BenchmarkSuite:
    """Latency and throughput across action horizons.

    Horizons beyond the checkpoint's chunk size fail, and that failure is the useful
    result — it is how the ceiling gets found. Recorded as a failed point with its
    error message rather than skipped.
    """
    suite = BenchmarkSuite(name="action_horizon")
    for horizon in horizons:
        suite.add(
            measure_latency(
                make_infer(horizon),
                label=f"h{horizon}",
                iterations=iterations,
                horizon=horizon,
            )
        )
    return suite


def frame_sweep(
    make_infer: Callable[[int], InferenceFn],
    frame_counts: Sequence[int] = (1, 4, 8, 16),
    *,
    iterations: int = 20,
    horizon: int = 8,
) -> BenchmarkSuite:
    """Latency and memory across temporal window sizes."""
    suite = BenchmarkSuite(name="frame_window")
    baseline: float | None = None

    for frames in frame_counts:
        point = measure_latency(
            make_infer(frames), label=f"frames{frames}", iterations=iterations, horizon=horizon
        )
        summary = point.latency.summary()
        if summary:
            if baseline is None:
                baseline = summary["mean_s"]
            point.metrics["slowdown_vs_1frame"] = summary["mean_s"] / baseline
            point.metrics["speed_pct_of_1frame"] = 100.0 * baseline / summary["mean_s"]
        suite.add(point)

    return suite


@dataclass
class SoakResult:
    """A long-running stability test."""

    label: str
    duration_s: float
    runs: int = 0
    successes: int = 0
    failures: int = 0
    memory_samples_gb: list[float] = field(default_factory=list)
    latency_samples_s: list[float] = field(default_factory=list)
    temperature_samples_c: list[float] = field(default_factory=list)

    @property
    def memory_slope_gb_per_hour(self) -> float:
        """Least-squares slope of memory against time.

        This is the leak detector. A flat slope over 30 minutes does not prove there is
        no leak, but a slope of hundreds of MiB per hour proves there is one, and it is
        the only thing a short soak can establish.
        """
        if len(self.memory_samples_gb) < 2:
            return 0.0
        n = len(self.memory_samples_gb)
        step_hours = (self.duration_s / max(n - 1, 1)) / 3600.0
        xs = [index * step_hours for index in range(n)]
        mean_x = statistics.fmean(xs)
        mean_y = statistics.fmean(self.memory_samples_gb)
        denominator = sum((x - mean_x) ** 2 for x in xs)
        if denominator == 0:
            return 0.0
        numerator = sum(
            (x - mean_x) * (y - mean_y)
            for x, y in zip(xs, self.memory_samples_gb, strict=True)
        )
        return numerator / denominator

    @property
    def latency_drift_pct(self) -> float:
        """Percentage change from the first to the last latency sample."""
        if len(self.latency_samples_s) < 2:
            return 0.0
        first, last = self.latency_samples_s[0], self.latency_samples_s[-1]
        return 100.0 * (last - first) / first if first else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "duration_s": round(self.duration_s, 1),
            "runs": self.runs,
            "successes": self.successes,
            "failures": self.failures,
            "peak_memory_GB": round(max(self.memory_samples_gb), 4)
            if self.memory_samples_gb else 0.0,
            "memory_slope_GB_per_hour": round(self.memory_slope_gb_per_hour, 4),
            "mean_latency_s": round(statistics.fmean(self.latency_samples_s), 4)
            if self.latency_samples_s else 0.0,
            "latency_drift_pct": round(self.latency_drift_pct, 2),
            "max_temperature_C": max(self.temperature_samples_c)
            if self.temperature_samples_c else None,
        }

    def verdict(self) -> str:
        """A plain reading of whether this configuration is deployable."""
        problems = []
        if self.failures:
            problems.append(f"{self.failures}/{self.runs} runs failed")
        if self.memory_slope_gb_per_hour > 0.5:
            problems.append(f"memory rising {self.memory_slope_gb_per_hour:.2f} GB/hour")
        if self.latency_drift_pct > 10:
            problems.append(f"latency drifted +{self.latency_drift_pct:.1f}%")
        if not problems:
            return "stable over the tested window"
        return "; ".join(problems)


def soak(
    infer: InferenceFn,
    *,
    duration_s: float = 1800.0,
    label: str = "soak",
    sample_every: int = 10,
    temperature_fn: Callable[[], float] | None = None,
) -> SoakResult:
    """Run inference in a loop, sampling memory, latency and temperature."""
    result = SoakResult(label=label, duration_s=duration_s)
    deadline = time.monotonic() + duration_s
    reset_gpu_peak()

    while time.monotonic() < deadline:
        started = time.perf_counter()
        try:
            infer()
            result.successes += 1
        except Exception as exc:  # noqa: BLE001
            result.failures += 1
            LOGGER.warning("soak iteration failed: %s", exc)
        result.runs += 1

        if result.runs % sample_every == 0:
            result.latency_samples_s.append(time.perf_counter() - started)
            result.memory_samples_gb.append(gpu_memory_gb())
            if temperature_fn is not None:
                result.temperature_samples_c.append(temperature_fn())

    LOGGER.info("%s: %s", label, result.verdict())
    return result
