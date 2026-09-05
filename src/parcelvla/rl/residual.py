"""Residual reinforcement learning on a frozen VLA.

The base policy is a 3-billion-parameter model fine-tuned on real demonstrations. It is
mostly right. Fine-tuning it further with RL means backpropagating a noisy, sparse,
real-robot reward into a network that behaviour cloning already placed somewhere good —
which needs far more interaction than a real cell can provide, and which can destroy the
prior it started from long before it improves on it.

Residual RL keeps the base policy frozen and learns a small bounded correction::

    a = clip(a_base + a_residual,  guards)          |a_residual| <= delta

Three properties fall out of that, and all three are what make this deployable:

**Bounded regret.** With ``delta`` at 15% of the per-step motion cap, a completely
untrained residual can degrade the base policy by at most that much per step. There is
no configuration in which the RL layer catastrophically un-learns the demonstrations,
because it cannot reach them.

**A tiny learning problem.** The residual is a function from a compact state to seven
numbers. It has a few thousand parameters, not three billion, and it can be fitted from
the hundreds of episodes a real cell actually produces rather than the millions a
simulator would need.

**The guards still hold.** The residual is added before
:mod:`parcelvla.control.arm` composes and clamps, so every safety property of the
deployment loop is unchanged. RL cannot learn its way past a workcell bound, because
the bound is not in the loop it is optimising.

Why sampling rather than gradients
----------------------------------
The optimiser here is the cross-entropy method: sample residuals, keep the best ones,
refit the sampling distribution, repeat. It is not the most sample-efficient choice on
paper, and a gradient method behind the same :class:`ResidualPolicy` interface would be
a reasonable swap.

It is the right choice *here* for three reasons. It optimises the reward as written,
including the non-differentiable guard and outcome terms, with no surrogate. It has one
meaningful hyperparameter — the elite fraction — so a failed run is diagnosable rather
than mysterious. And it needs no autograd, which means the whole RL layer imports and
runs anywhere the rest of the package does, and its tests execute in milliseconds on a
laptop rather than requiring the GPU that was the scarce resource in the first place.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from parcelvla.task.parcel_pick import PARCEL_PICK, TaskSpec

__all__ = [
    "ResidualBounds",
    "ResidualPolicy",
    "LinearResidual",
    "CEMConfig",
    "CEMResult",
    "fit_residual",
]


@dataclass(frozen=True)
class ResidualBounds:
    """How far the learned correction may move the base action.

    Expressed as a fraction of the guards' own per-step caps, not in absolute units, so
    tightening the guards automatically tightens the residual. A residual that is
    allowed to be as large as the cap is not a residual — it is a replacement policy
    wearing the base policy as a hat.
    """

    translation_fraction: float = 0.15
    rotation_fraction: float = 0.15
    gripper_fraction: float = 0.20
    """The gripper gets a little more room. It is one scalar with a threshold in it, and
    the difference between a grasp that seats and one that slips is a few degrees."""

    max_step_translation_m: float = 0.05
    max_step_rotation_rad: float = 0.35

    def __post_init__(self) -> None:
        for name in ("translation_fraction", "rotation_fraction", "gripper_fraction"):
            value = getattr(self, name)
            if not 0.0 < value <= 0.5:
                raise ValueError(
                    f"{name}={value} must lie in (0, 0.5]. Above half the guard cap the "
                    "residual dominates the base policy, which defeats the point."
                )

    @property
    def translation_m(self) -> float:
        return self.max_step_translation_m * self.translation_fraction

    @property
    def rotation_rad(self) -> float:
        return self.max_step_rotation_rad * self.rotation_fraction

    def limits(self, action_dim: int = 7) -> np.ndarray:
        """Per-dimension absolute bound, ordered ``x y z rx ry rz gripper``."""
        limits = np.empty(action_dim, dtype=np.float64)
        limits[:3] = self.translation_m
        limits[3:6] = self.rotation_rad
        if action_dim > 6:
            limits[6:] = self.gripper_fraction
        return limits

    def clip(self, residual: Sequence[float]) -> np.ndarray:
        """Clamp a residual into the envelope."""
        values = np.asarray(residual, dtype=np.float64)
        limits = self.limits(values.shape[-1])
        return np.clip(values, -limits, limits)

    def describe(self) -> str:
        return (
            f"residual envelope: +-{self.translation_m * 1000:.0f} mm, "
            f"+-{math.degrees(self.rotation_rad):.1f} deg, "
            f"+-{self.gripper_fraction:.0%} of gripper range "
            f"({self.translation_fraction:.0%} of the guard caps)"
        )


def default_features(observation: dict[str, Any], task: TaskSpec = PARCEL_PICK) -> np.ndarray:
    """The compact state the residual sees.

    Deliberately small and deliberately hand-chosen. The base policy already consumes
    the images; the residual's job is to correct for what the base policy is
    systematically getting wrong, and that is a function of geometry, not of pixels.
    Handing it the visual features too would make it a second VLA with a hundred
    episodes of data.
    """
    tcp = np.asarray(observation.get("tcp_position", (0.0, 0.0, 0.0)), dtype=np.float64)
    parcel = np.asarray(observation.get("parcel_position", tcp), dtype=np.float64)
    offset = parcel[:3] - tcp[:3]
    gripper = float(observation.get("gripper", 0.0))
    phase = float(observation.get("phase_progress", 0.0))
    return np.array(
        [
            offset[0], offset[1], offset[2],
            float(np.linalg.norm(offset)),
            gripper,
            phase,
            1.0,  # bias
        ],
        dtype=np.float64,
    )


class ResidualPolicy:
    """The interface an RL layer has to satisfy to be usable on the robot."""

    def residual(self, observation: dict[str, Any]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def apply(
        self, base_action: Sequence[float], observation: dict[str, Any]
    ) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


@dataclass
class LinearResidual(ResidualPolicy):
    """A linear map from features to a bounded residual.

    Linear is not a placeholder for something better. With seven features and seven
    outputs this is 49 parameters, which is the right capacity for a few hundred
    episodes of real-robot data; anything larger overfits the specific parcels that
    happened to be on the table that week. A non-linear head behind the same interface
    is a drop-in change if the data ever justifies it.
    """

    bounds: ResidualBounds = field(default_factory=ResidualBounds)
    task: TaskSpec = field(default_factory=lambda: PARCEL_PICK)
    weights: np.ndarray | None = None
    feature_fn: Callable[[dict[str, Any]], np.ndarray] | None = None

    def __post_init__(self) -> None:
        if self.feature_fn is None:
            self.feature_fn = lambda obs: default_features(obs, self.task)
        if self.weights is None:
            # Zero weights are the identity: an untrained residual returns the base
            # policy exactly, so a freshly constructed RL layer is never worse than
            # the checkpoint it wraps.
            self.weights = np.zeros(
                (self.task.action_dim, self.feature_dim), dtype=np.float64
            )
        self.weights = np.asarray(self.weights, dtype=np.float64)
        expected = (self.task.action_dim, self.feature_dim)
        if self.weights.shape != expected:
            raise ValueError(
                f"weights shape {self.weights.shape} != expected {expected}"
            )

    @property
    def feature_dim(self) -> int:
        return 7

    @property
    def parameter_count(self) -> int:
        return int(self.weights.size)

    def residual(self, observation: dict[str, Any]) -> np.ndarray:
        """The correction, in physical units.

        The weights are **dimensionless**: ``W @ features`` is squashed to a fraction of
        the envelope and only then scaled into metres and radians. That is not
        cosmetic. Mapping weights directly to physical units makes one weight worth
        8 mm and another worth 0.05 rad, so a search with a single step size perturbs
        the rotation channels roughly six times harder than the translation ones and
        spends its whole budget discovering that rotating at random is a bad idea.
        In normalised units one step size means the same fractional change everywhere.

        ``tanh`` rather than a hard clip: a clip has zero gradient outside the envelope
        and a flat region the optimiser cannot see out of, and on hardware it puts a
        discontinuity exactly at the boundary the policy is most likely to sit on.
        """
        features = np.asarray(self.feature_fn(observation), dtype=np.float64)
        limits = self.bounds.limits(self.task.action_dim)
        return limits * np.tanh(self.weights @ features)

    def apply(
        self, base_action: Sequence[float], observation: dict[str, Any]
    ) -> np.ndarray:
        base = np.asarray(base_action, dtype=np.float64)
        return base + self.residual(observation)

    # ── parameter vector, for the optimiser ───────────────────────────
    def get_parameters(self) -> np.ndarray:
        return self.weights.reshape(-1).copy()

    def set_parameters(self, vector: Sequence[float]) -> None:
        values = np.asarray(vector, dtype=np.float64)
        if values.size != self.parameter_count:
            raise ValueError(
                f"expected {self.parameter_count} parameters, got {values.size}"
            )
        self.weights = values.reshape(self.weights.shape).copy()

    def copy_with(self, vector: Sequence[float]) -> LinearResidual:
        clone = LinearResidual(
            bounds=self.bounds, task=self.task,
            weights=self.weights.copy(), feature_fn=self.feature_fn,
        )
        clone.set_parameters(vector)
        return clone


@dataclass(frozen=True)
class CEMConfig:
    """Cross-entropy method settings."""

    population: int = 64
    elite_fraction: float = 0.125
    iterations: int = 20
    initial_sigma: float = 0.25
    """In dimensionless weight units. ``tanh(0.25)`` is about a quarter of the residual
    envelope, which is a large enough first step to find a real correction and small
    enough that a first iteration is not pure noise."""
    sigma_decay: float = 0.92
    min_sigma: float = 1e-4
    seed: int = 0
    trust_region: float = 1.0
    """Cap on how far the mean may move in one iteration, in units of sigma. Keeps a
    single lucky elite from throwing the distribution across the space, which on real
    hardware means one fluke episode redefining the policy."""

    def __post_init__(self) -> None:
        if not 0.0 < self.elite_fraction < 1.0:
            raise ValueError("elite_fraction must lie in (0, 1)")
        if self.elite_count < 2:
            raise ValueError(
                f"population={self.population} with elite_fraction="
                f"{self.elite_fraction} leaves {self.elite_count} elites; "
                "the covariance update needs at least 2"
            )
        if self.iterations < 1:
            raise ValueError("iterations must be at least 1")

    @property
    def elite_count(self) -> int:
        return int(self.population * self.elite_fraction)


@dataclass
class CEMResult:
    """What one fit produced, and how confident it is."""

    parameters: np.ndarray
    best_return: float
    history: list[float] = field(default_factory=list)
    """Mean elite return per iteration. Monotone-ish; a collapse means the evaluation
    is noisier than the improvement."""

    sigma_history: list[float] = field(default_factory=list)
    evaluations: int = 0
    baseline_return: float = 0.0

    @property
    def improvement(self) -> float:
        return self.best_return - self.baseline_return

    @property
    def converged(self) -> bool:
        return len(self.sigma_history) > 1 and self.sigma_history[-1] <= self.sigma_history[0] / 4

    def summary(self) -> str:
        lines = [
            f"CEM: {self.evaluations} evaluations",
            f"  baseline return : {self.baseline_return:+.4f}",
            f"  best return     : {self.best_return:+.4f}  "
            f"({self.improvement:+.4f})",
            f"  sigma           : {self.sigma_history[0]:.4f} -> "
            f"{self.sigma_history[-1]:.4f}" if self.sigma_history else "  sigma: -",
        ]
        if self.improvement <= 0:
            lines.append(
                "  verdict         : no improvement; keep the base policy"
            )
        return "\n".join(lines)


def fit_residual(
    policy: LinearResidual,
    evaluate: Callable[[LinearResidual], float],
    config: CEMConfig | None = None,
) -> CEMResult:
    """Fit a residual by cross-entropy method against a rollout evaluator.

    Args:
        policy: The residual to fit. Its current parameters seed the search, so
            warm-starting from a previous round is just passing the previous policy.
        evaluate: Runs episodes with the given residual and returns a mean return.
            On hardware this is the deployment loop; in tests it is a closed form.
        config: Search settings.

    Returns:
        The best parameters found, together with the search trace. **The zero vector is
        always evaluated and always eligible to win**, so a fit that finds nothing
        returns the base policy rather than a random perturbation of it. This is the
        property that makes the method safe to run on a cell: it can decline.
    """
    config = config or CEMConfig()
    rng = np.random.default_rng(config.seed)

    dimension = policy.parameter_count
    mean = policy.get_parameters().astype(np.float64)
    sigma = np.full(dimension, config.initial_sigma, dtype=np.float64)

    baseline = evaluate(policy.copy_with(np.zeros(dimension)))
    best_parameters = np.zeros(dimension)
    best_return = baseline
    evaluations = 1

    history: list[float] = []
    sigma_history: list[float] = [float(sigma.mean())]

    for _ in range(config.iterations):
        samples = rng.normal(
            loc=mean, scale=sigma, size=(config.population, dimension)
        )
        returns = np.empty(config.population, dtype=np.float64)
        for index, candidate in enumerate(samples):
            returns[index] = evaluate(policy.copy_with(candidate))
        evaluations += config.population

        elite_indices = np.argsort(returns)[-config.elite_count:]
        elites = samples[elite_indices]

        if returns[elite_indices[-1]] > best_return:
            best_return = float(returns[elite_indices[-1]])
            best_parameters = samples[elite_indices[-1]].copy()

        new_mean = elites.mean(axis=0)
        # Trust region: never move the mean further than `trust_region` sigmas.
        step = np.clip(new_mean - mean, -config.trust_region * sigma,
                       config.trust_region * sigma)
        mean = mean + step

        sigma = np.maximum(
            elites.std(axis=0) * config.sigma_decay,
            config.min_sigma,
        )
        history.append(float(returns[elite_indices].mean()))
        sigma_history.append(float(sigma.mean()))

    policy.set_parameters(best_parameters)
    return CEMResult(
        parameters=best_parameters,
        best_return=best_return,
        history=history,
        sigma_history=sigma_history,
        evaluations=evaluations,
        baseline_return=baseline,
    )
