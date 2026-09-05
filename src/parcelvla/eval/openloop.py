"""Open-loop policy evaluation.

Before a policy touches a robot, it should be scored on trajectories it has never
seen, against what a human demonstrator actually did. That is what this module does:
replay a recorded episode, ask the policy for an action chunk at each decision point,
and compare the predicted chunk to the recorded one.

Why open-loop first
-------------------
A closed-loop rollout is the metric that matters, and it is also expensive, dangerous,
and slow — every trial needs a human to reset the parcel, watch for a collision, and
score the outcome. Twenty rollouts is an afternoon. Twenty open-loop trajectories is
ninety seconds.

Open-loop MSE does not predict success rate. What it *does* do is rank configurations
cheaply, so the expensive closed-loop budget is spent on the two or three candidates
worth spending it on. Every number in ``docs/BENCHMARKS.md`` under "action horizon"
came from here, and only the winner went to the robot.

The distinction that matters
----------------------------
**Per-step error is not per-chunk error.** A policy asked for 16 future steps is
accurate on step 0 and drifts by step 15, because steps 1..15 are predicted from an
observation that is already stale. Reporting a single averaged MSE hides exactly the
quantity that action chunking trades away, so :class:`TrajectoryResult` keeps the
per-step curve and :func:`error_by_chunk_step` surfaces it.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass
class StepRecord:
    """One inference call: what was predicted, what was recorded, what it cost."""

    step_index: int
    predicted: np.ndarray
    """Shape ``(horizon, action_dim)``."""

    ground_truth: np.ndarray
    """Shape ``(horizon, action_dim)``, truncated at the end of the episode."""

    latency_s: float = 0.0

    @property
    def horizon(self) -> int:
        return int(min(self.predicted.shape[0], self.ground_truth.shape[0]))

    def squared_error(self) -> np.ndarray:
        """Per-step, per-dimension squared error over the valid horizon."""
        limit = self.horizon
        return (self.predicted[:limit] - self.ground_truth[:limit]) ** 2

    def absolute_error(self) -> np.ndarray:
        limit = self.horizon
        return np.abs(self.predicted[:limit] - self.ground_truth[:limit])

    def mse(self) -> float:
        return float(self.squared_error().mean())

    def mae(self) -> float:
        return float(self.absolute_error().mean())


@dataclass
class TrajectoryResult:
    """Every inference call made while replaying one episode."""

    trajectory_id: int
    steps: list[StepRecord] = field(default_factory=list)
    state_frames: int = 0
    action_dim: int = 0
    episode_load_s: float = 0.0

    @property
    def inference_calls(self) -> int:
        return len(self.steps)

    def mse(self) -> float:
        return float(np.mean([step.mse() for step in self.steps])) if self.steps else 0.0

    def mae(self) -> float:
        return float(np.mean([step.mae() for step in self.steps])) if self.steps else 0.0

    def latencies(self) -> np.ndarray:
        return np.array([step.latency_s for step in self.steps], dtype=np.float64)

    def error_by_chunk_step(self) -> np.ndarray:
        """Mean squared error as a function of position *within* the chunk.

        This is the drift curve. It should rise monotonically: step 0 acts on a fresh
        observation, step 15 on one that is `horizon / control_rate` seconds old. A
        flat curve means the horizon is not costing anything yet; a steep one means it
        is, and that the horizon is too long for this task.
        """
        if not self.steps:
            return np.zeros(0)

        horizon = max(step.horizon for step in self.steps)
        totals = np.zeros(horizon, dtype=np.float64)
        counts = np.zeros(horizon, dtype=np.int64)

        for step in self.steps:
            errors = step.squared_error().mean(axis=1)
            totals[: len(errors)] += errors
            counts[: len(errors)] += 1

        return np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)

    def to_dict(self) -> dict[str, Any]:
        latencies = self.latencies()
        return {
            "trajectory_id": self.trajectory_id,
            "inference_calls": self.inference_calls,
            "state_frames": self.state_frames,
            "action_dim": self.action_dim,
            "mse": round(self.mse(), 6),
            "mae": round(self.mae(), 6),
            "latency_s": {
                "mean": round(float(latencies.mean()), 4) if latencies.size else 0.0,
                "p90": round(float(np.percentile(latencies, 90)), 4) if latencies.size else 0.0,
            },
            "error_by_chunk_step": [round(v, 6) for v in self.error_by_chunk_step()],
        }


@dataclass
class EvaluationReport:
    """Aggregate over every trajectory in a run."""

    trajectories: list[TrajectoryResult] = field(default_factory=list)
    action_horizon: int = 16
    model_load_s: float = 0.0
    dataset_load_s: float = 0.0
    label: str = ""

    @property
    def total_inference_steps(self) -> int:
        return sum(item.inference_calls for item in self.trajectories)

    def mse(self) -> float:
        values = [item.mse() for item in self.trajectories]
        return float(np.mean(values)) if values else 0.0

    def mae(self) -> float:
        values = [item.mae() for item in self.trajectories]
        return float(np.mean(values)) if values else 0.0

    def latencies(self) -> np.ndarray:
        if not self.trajectories:
            return np.zeros(0)
        return np.concatenate([item.latencies() for item in self.trajectories])

    def action_steps_per_second(self) -> float:
        """Throughput in executable action steps per second.

        ``action_horizon / mean_inference_latency``. This is the number that makes a
        long horizon look good and a short one look bad, which is exactly why it has
        to be read next to the MSE rather than on its own.
        """
        latencies = self.latencies()
        if not latencies.size:
            return 0.0
        mean = float(latencies.mean())
        return self.action_horizon / mean if mean > 0 else 0.0

    def timing(self) -> dict[str, float]:
        latencies = self.latencies()
        if not latencies.size:
            return {}
        return {
            "model_load_s": round(self.model_load_s, 4),
            "dataset_load_s": round(self.dataset_load_s, 4),
            "avg_inference_s": round(float(latencies.mean()), 4),
            "min_inference_s": round(float(latencies.min()), 4),
            "max_inference_s": round(float(latencies.max()), 4),
            "p90_inference_s": round(float(np.percentile(latencies, 90)), 4),
            "total_inference_steps": float(self.total_inference_steps),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "action_horizon": self.action_horizon,
            "trajectories": len(self.trajectories),
            "avg_mse": round(self.mse(), 6),
            "avg_mae": round(self.mae(), 6),
            "action_steps_per_second": round(self.action_steps_per_second(), 2),
            "timing": self.timing(),
            "per_trajectory": [item.to_dict() for item in self.trajectories],
        }

    def summary(self) -> str:
        """The block the deployed harness printed after every run."""
        timing = self.timing()
        lines = [
            "=" * 62,
            "=== EVALUATION SUMMARY ===",
            "=" * 62,
            "",
            "Metrics:",
            f"  Average MSE across all trajs: {self.mse():.6f}",
            f"  Average MAE across all trajs: {self.mae():.6f}",
            f"  Action Step/s:                {self.action_steps_per_second():.2f}",
            "",
        ]
        if timing:
            lines += [
                "=" * 62,
                "=== DETAILED TIMING SUMMARY ===",
                "=" * 62,
                "",
                "Initialization:",
                f"  Model loading time:        {timing['model_load_s']:.4f}s",
                f"  Dataset loader creation:   {timing['dataset_load_s']:.4f}s",
                "",
                f"Per-Trajectory Timings ({len(self.trajectories)} trajectories):",
                "",
                "Inference Statistics:",
                f"  Total inference steps:     {int(timing['total_inference_steps'])}",
                f"  Avg inference time per step: {timing['avg_inference_s']:.4f}s",
                f"  Min inference time:        {timing['min_inference_s']:.4f}s",
                f"  Max inference time:        {timing['max_inference_s']:.4f}s",
                f"  P90 inference time:        {timing['p90_inference_s']:.4f}s",
            ]
        return "\n".join(lines)

    def write(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        return destination


# ── episode source ────────────────────────────────────────────────────────
@dataclass
class Episode:
    """One recorded demonstration, flattened for evaluation."""

    trajectory_id: int
    states: np.ndarray
    """Shape ``(frames, state_dim)``."""

    actions: np.ndarray
    """Shape ``(frames, action_dim)``."""

    task_description: str = ""
    video: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.states.ndim != 2 or self.actions.ndim != 2:
            raise ValueError("states and actions must both be 2-D (frames, dim).")

    @property
    def frames(self) -> int:
        return int(self.states.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])

    def observation_at(self, index: int) -> dict[str, Any]:
        """The observation dict a policy backend expects at one frame."""
        return {
            "state": self.states[index],
            "video": {key: value[index] for key, value in self.video.items()},
            "language": self.task_description,
            "frame_index": index,
        }

    def action_chunk_at(self, index: int, horizon: int) -> np.ndarray:
        """The recorded actions for ``horizon`` steps from ``index``, truncated at the end."""
        return self.actions[index : index + horizon]


def load_episode_npz(path: str | Path, trajectory_id: int = 0) -> Episode:
    """Load an episode from a ``.npz`` with ``states`` and ``actions`` arrays."""
    payload = np.load(path, allow_pickle=True)
    return Episode(
        trajectory_id=trajectory_id,
        states=np.asarray(payload["states"], dtype=np.float32),
        actions=np.asarray(payload["actions"], dtype=np.float32),
        task_description=str(payload.get("task_description", "")),
    )


# ── the harness ───────────────────────────────────────────────────────────
ActionExtractor = Callable[[dict[str, Any]], np.ndarray]


def default_action_extractor(action: dict[str, Any]) -> np.ndarray:
    """Flatten a GR00T action dict into ``(horizon, action_dim)``.

    Keys are concatenated in **sorted order** so the flattened layout is deterministic
    across runs and machines. An evaluation whose column order depends on dict
    iteration order produces numbers that cannot be compared to yesterday's.
    """
    if not action:
        return np.zeros((0, 0), dtype=np.float32)

    columns = []
    for key in sorted(action):
        value = np.asarray(action[key], dtype=np.float32)
        if value.ndim == 1:
            value = value[:, None]
        while value.ndim > 2:
            value = np.squeeze(value, axis=0)
        columns.append(value)
    return np.concatenate(columns, axis=1)


@dataclass
class OpenLoopEvaluator:
    """Replay episodes through a policy and score the chunks it predicts.

    Args:
        policy: Anything with ``infer(observation) -> InferenceResult`` or
            ``get_action(observation) -> (action, info)``.
        action_horizon: Steps requested per call, and the stride between calls.
        stride: Frames between decision points. Defaults to ``action_horizon``, which
            mirrors deployment — the robot executes a whole chunk before re-planning.
        skip_timing_steps: Leading calls excluded from the timing statistics. The
            first call after model load includes CUDA warm-up and is not
            representative; excluding it stops one outlier from dominating the mean.
        extract: How to flatten the policy's action dict.
    """

    policy: Any
    action_horizon: int = 16
    stride: int | None = None
    skip_timing_steps: int = 0
    extract: ActionExtractor = default_action_extractor

    def _infer(self, observation: dict[str, Any]) -> tuple[np.ndarray, float]:
        started = time.perf_counter()
        if hasattr(self.policy, "infer"):
            result = self.policy.infer(observation)
            if not result.ok:
                raise RuntimeError(result.error or "policy returned no action")
            latency = result.latency_s or (time.perf_counter() - started)
            return self.extract(result.action), latency

        action, _ = self.policy.get_action(observation)
        return self.extract(action), time.perf_counter() - started

    def evaluate_episode(self, episode: Episode) -> TrajectoryResult:
        """Replay one episode."""
        stride = self.stride or self.action_horizon
        result = TrajectoryResult(
            trajectory_id=episode.trajectory_id,
            state_frames=episode.frames,
            action_dim=episode.action_dim,
        )

        for call_index, frame in enumerate(range(0, episode.frames, stride)):
            truth = episode.action_chunk_at(frame, self.action_horizon)
            if truth.shape[0] == 0:
                break

            predicted, latency = self._infer(episode.observation_at(frame))
            if predicted.shape[0] == 0:
                continue

            usable = min(predicted.shape[0], truth.shape[0])
            result.steps.append(
                StepRecord(
                    step_index=call_index,
                    predicted=predicted[:usable],
                    ground_truth=truth[:usable],
                    latency_s=0.0 if call_index < self.skip_timing_steps else latency,
                )
            )

        LOGGER.info(
            "trajectory %s: %s calls, MSE %.6f, MAE %.6f",
            episode.trajectory_id,
            result.inference_calls,
            result.mse(),
            result.mae(),
        )
        return result

    def evaluate(
        self, episodes: Sequence[Episode], *, label: str = "", model_load_s: float = 0.0
    ) -> EvaluationReport:
        """Replay every episode and aggregate."""
        report = EvaluationReport(
            action_horizon=self.action_horizon,
            model_load_s=model_load_s,
            label=label or f"h{self.action_horizon}",
        )
        for episode in episodes:
            report.trajectories.append(self.evaluate_episode(episode))
        return report


def horizon_sweep(
    policy_factory: Callable[[int], Any],
    episodes: Sequence[Episode],
    horizons: Sequence[int] = (1, 5, 8, 16, 20, 40),
) -> list[EvaluationReport]:
    """Score the same episodes at several action horizons.

    This produces the accuracy-versus-throughput curve that sets the deployment
    horizon. Horizons beyond the checkpoint's chunk size fail loudly and are recorded
    as failures rather than skipped — a horizon that cannot run is a result.
    """
    reports: list[EvaluationReport] = []
    for horizon in horizons:
        LOGGER.info("horizon sweep: H=%s", horizon)
        try:
            evaluator = OpenLoopEvaluator(
                policy=policy_factory(horizon), action_horizon=horizon
            )
            reports.append(evaluator.evaluate(episodes, label=f"h{horizon}"))
        except Exception as exc:  # noqa: BLE001 - a failed horizon is a datum
            LOGGER.warning("H=%s failed: %s", horizon, exc)
            failed = EvaluationReport(action_horizon=horizon, label=f"h{horizon} (failed)")
            reports.append(failed)
    return reports
