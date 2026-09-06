"""Planning a task-specific fine-tune, and refusing the ones that will not run.

The fine-tuning brief for the parcel task left four things open:

1. **What to unfreeze.** Action head only, or action head plus the vision tower's
   output layer and some number of layers below it.
2. **Absolute or relative actions.** Both were on the table.
3. **How many views.** Three cameras exist for the task.
4. **When to stop.** A training loss below 0.01 was the stated gate.

None of those is a matter of taste. Each one either fits on the card or does not, and
each one either matches the deployed controller's convention or silently does not. This
module turns each into a plan that can be checked before a GPU is occupied for hours.

The memory model
----------------
Peak training memory under mixed-precision Adam is dominated by terms that scale with
the *trainable* parameter count, not with the batch::

    BF16 weights, frozen and trainable alike     2 bytes x all parameters
    FP32 master copy of the trainable weights    4 bytes x trainable
    FP32 gradients                               4 bytes x trainable
    Adam moments, m and v, FP32                  8 bytes x trainable
    activations                                  batch-dependent, and small here

So every trainable parameter costs **16 bytes**, and every frozen one costs 2. That
ratio is the whole story: unfreezing the language backbone adds 1.1 B parameters and
about 17 GB, which is why it OOMs at batch size 1 while batch size itself moves the
peak by 0.2 GB.

The fixed overhead — CUDA context, allocator workspace, the action head's own buffers —
is calibrated once against the measured ACTION_HEAD run at batch 1 and then left alone.
That makes ACTION_HEAD fit by construction and every other strategy an out-of-sample
test. :meth:`TrainingPlan.estimate_error_gb` reports the residual, because a model
tuned until it matches everything is not a model.

Out of sample it lands within about 1 GB on FREEZE_LLM and correctly rules out both
strategies that OOM. Note that the "measured peak" for those two is where the allocator
gave up, roughly the size of the card — it is a ceiling that was hit, not a requirement
that was met.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from parcelvla.task.parcel_pick import PARCEL_PICK, TaskSpec

__all__ = [
    "FreezeStrategy",
    "ActionEncoding",
    "ModuleBudget",
    "N17_MODULES",
    "ModelVariant",
    "MODEL_VARIANTS",
    "N17_3B",
    "N17_7B",
    "MEASURED_STRATEGIES",
    "estimate_peak_gb",
    "TrainingPlan",
    "ConvergenceGate",
    "PlanError",
    "trainable_parameters",
    "TOTAL_PARAMETERS",
    "DEPLOYED_PLAN",
    "VISION_TOP_PLAN",
]


class PlanError(ValueError):
    """A training plan that will not run, or will not produce a deployable policy."""


class FreezeStrategy(str, Enum):
    """Which parts of GR00T N1.7-3B are trainable."""

    ACTION_HEAD = "action_head"
    """Projector + diffusion action head. The upstream default, and the only strategy
    that leaves real headroom on one 48 GB card."""

    ACTION_HEAD_PLUS_VISION_TOP = "action_head_plus_vision_top"
    """The above, plus the vision tower's output layer and the N layers below it. The
    second option in the brief: adapt the visual features to a workcell the pretrained
    tower never saw, without paying for the whole tower."""

    FREEZE_LLM = "freeze_llm"
    """Everything except the language backbone. Fits at batch 16."""

    FREEZE_VIT = "freeze_vit"
    """Everything except the vision tower. Does not run on one card."""

    FULL = "full"
    """Everything. Does not run on one card."""


class ActionEncoding(str, Enum):
    """What the predicted action means.

    This is not a hyperparameter. It is a contract with the deployment code, and the
    two halves are written months apart by different people. Training absolute and
    deploying relative produces a policy that creeps a few millimetres per step and
    looks merely bad; training relative and deploying absolute drives the arm at the
    base-frame origin on the first step.
    """

    RELATIVE = "relative"
    """Delta from the current pose. Matches ``OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT``
    and matches what :mod:`parcelvla.control.arm` composes."""

    ABSOLUTE = "absolute"
    """Absolute pose in the base frame."""


@dataclass(frozen=True)
class ModuleBudget:
    """One module's parameter count, and how much of it a strategy trains."""

    name: str
    parameters: int
    layers: int = 0
    """Transformer layers, where the module has them. Used to price partial unfreezing."""

    @property
    def parameters_per_layer(self) -> int:
        return self.parameters // self.layers if self.layers else 0


# Measured module split of GR00T N1.7-3B. Layer counts are the published depths for the
# Cosmos-Reason2-2B backbone's vision tower and language model.
N17_MODULES: tuple[ModuleBudget, ...] = (
    ModuleBudget("action_head", 1_620_515_968),
    ModuleBudget("llm", 1_116_907_520, layers=28),
    ModuleBudget("vision_tower", 406_592_512, layers=32),
)

TOTAL_PARAMETERS = sum(module.parameters for module in N17_MODULES)


@dataclass(frozen=True)
class ModelVariant:
    """A GR00T N1.7 checkpoint, and how much is known about it.

    Both the 3B and the 7B variants were deployed on the cell. Only the 3B was
    instrumented: every table under ``results/tables/`` is 3B on one A6000 48 GB, and
    the module split above was read out of that checkpoint's weights.

    The 7B is present here because it was run and because sizing a fine-tune for it is a
    real question, not because there is a measurement behind it. Its
    :attr:`modules` is empty, which is the honest representation of "the split was never
    recorded" — and which makes every derived number for it a projection that
    :meth:`TrainingPlan.warnings` says so about.
    """

    name: str
    total_parameters: int
    modules: tuple[ModuleBudget, ...] = ()
    benchmarked: bool = False
    """Whether the tables in this repository characterise this checkpoint."""

    @property
    def has_module_split(self) -> bool:
        return bool(self.modules)

    def module(self, name: str) -> ModuleBudget:
        for item in self.modules:
            if item.name == name:
                return item
        raise PlanError(
            f"{self.name} has no recorded module split, so {name!r} cannot be priced. "
            "Only the 3B checkpoint's weights were read out."
        )

    def describe(self) -> str:
        split = (
            ", ".join(f"{m.name} {m.parameters / 1e9:.3f} B" for m in self.modules)
            if self.modules
            else "module split not recorded"
        )
        return (
            f"{self.name}: {self.total_parameters / 1e9:.3f} B total; {split}"
            + ("" if self.benchmarked else "  (deployed, not benchmarked here)")
        )


N17_3B = ModelVariant(
    name="GR00T-N1.7-3B",
    total_parameters=TOTAL_PARAMETERS,
    modules=N17_MODULES,
    benchmarked=True,
)
"""The checkpoint every measurement in this repository was taken on."""

N17_7B = ModelVariant(
    name="GR00T-N1.7-7B",
    total_parameters=7_000_000_000,
    benchmarked=False,
)
"""Also deployed on the cell. Nothing here was measured on it, and the total is the
nominal model scale rather than a parameter count read out of the weights."""

MODEL_VARIANTS: dict[str, ModelVariant] = {
    "n1.7-3b": N17_3B,
    "n1.7-7b": N17_7B,
}

# What actually ran on one A6000 48 GB. See results/tables/freeze_strategies.csv.
MEASURED_STRATEGIES: dict[FreezeStrategy, dict[str, Any]] = {
    FreezeStrategy.ACTION_HEAD: {
        "trainable": 1_620_515_968, "max_batch": 64, "first_oom_batch": 128,
        "peak_gb": 36.8193, "peak_gb_batch1": 36.6162,
    },
    FreezeStrategy.FREEZE_LLM: {
        "trainable": 2_027_473_024, "max_batch": 16, "first_oom_batch": 32,
        "peak_gb": 43.5791, "peak_gb_batch1": 42.52,
    },
    FreezeStrategy.FREEZE_VIT: {
        "trainable": 2_737_058_944, "max_batch": 0, "first_oom_batch": 1,
        "peak_gb": 47.39, "peak_gb_batch1": 47.39,
    },
    FreezeStrategy.FULL: {
        "trainable": 3_144_016_000, "max_batch": 0, "first_oom_batch": 1,
        "peak_gb": 47.3975, "peak_gb_batch1": 47.3975,
    },
}

BYTES_PER_FROZEN_PARAM = 2
"""BF16 weights. Frozen parameters cost only this."""

BYTES_PER_TRAINABLE_PARAM = 16
"""BF16 weight (2) + FP32 master copy (4) + FP32 gradient (4) + Adam m and v (8).
Eight times what a frozen parameter costs, which is why *what* you unfreeze dominates
every other training decision on a single card."""

BYTES_PER_SAMPLE = 12_000_000
"""Activation memory per batch element. Small, and measured to be small: peak moved
0.2 GB between batch 1 and batch 64."""

_FIXED_OVERHEAD_GB = 9.62
"""CUDA context, allocator workspace and the action head's fixed buffers. Solved once
so the model reproduces the measured ACTION_HEAD run at batch 1 exactly; every other
strategy is then an out-of-sample prediction."""


def trainable_parameters(
    strategy: FreezeStrategy,
    *,
    vision_layers_unfrozen: int = 0,
    variant: ModelVariant = N17_3B,
) -> int:
    """How many parameters a strategy trains on a given checkpoint.

    Every strategy except ``FULL`` needs the module split, so on a variant whose split
    was never recorded only ``FULL`` can be priced. That is a real limit and it raises
    rather than guessing a plausible ratio.
    """
    if strategy is FreezeStrategy.FULL:
        return variant.total_parameters
    if not variant.has_module_split:
        raise PlanError(
            f"{strategy.value} needs a per-module parameter count, and {variant.name} "
            "has none recorded — only the 3B checkpoint's weights were read out. "
            "Either supply the split or plan against n1.7-3b."
        )

    head = variant.module("action_head")
    llm = variant.module("llm")
    vit = variant.module("vision_tower")

    if strategy is FreezeStrategy.ACTION_HEAD:
        return head.parameters
    if strategy is FreezeStrategy.ACTION_HEAD_PLUS_VISION_TOP:
        if not 1 <= vision_layers_unfrozen <= vit.layers:
            raise PlanError(
                f"vision_layers_unfrozen={vision_layers_unfrozen} must lie in "
                f"1..{vit.layers} for {strategy.value}"
            )
        return head.parameters + vit.parameters_per_layer * vision_layers_unfrozen
    if strategy is FreezeStrategy.FREEZE_LLM:
        return head.parameters + vit.parameters
    return head.parameters + llm.parameters


def estimate_peak_gb(
    trainable: int, *, batch_size: int = 1, total: int = TOTAL_PARAMETERS
) -> float:
    """Estimated peak training memory, in GiB.

    Deliberately crude and deliberately explicit. The activation term is the only
    batch-dependent one and it is small under every strategy that runs here, which is
    itself the finding.
    """
    if trainable > total:
        raise PlanError(f"{trainable:,} trainable exceeds the model's {total:,}")
    frozen = total - trainable
    total_bytes = (
        frozen * BYTES_PER_FROZEN_PARAM
        + trainable * BYTES_PER_TRAINABLE_PARAM
        + batch_size * BYTES_PER_SAMPLE
    )
    return total_bytes / (1024**3) + _FIXED_OVERHEAD_GB


@dataclass(frozen=True)
class ConvergenceGate:
    """When a checkpoint has earned an open-loop evaluation.

    A gate, not a result. Loss below the threshold means the run is worth the next
    step; it does not mean the policy works, and the 8-step short fine-tune that hit a
    reasonable loss and produced no open-loop improvement is the standing reminder.
    """

    loss_target: float = 0.01
    min_steps: int = 2_000
    """Below this, a low loss is more likely to be a small-sample artefact than
    convergence."""

    patience_steps: int = 4_000
    """Give up if the target has not been reached within this many steps past
    ``min_steps``. A run that is going to converge has usually shown it by then, and
    the card is worth more than the sunk cost."""

    def verdict(self, loss: float, step: int) -> str:
        if step < self.min_steps:
            return f"too early: {step} < {self.min_steps} steps"
        if loss <= self.loss_target:
            return f"pass: loss {loss:.4f} <= {self.loss_target}"
        if step > self.min_steps + self.patience_steps:
            return (
                f"stop: loss {loss:.4f} still above {self.loss_target} after {step} steps"
            )
        return f"training: loss {loss:.4f} above {self.loss_target}"

    def passed(self, loss: float, step: int) -> bool:
        return step >= self.min_steps and loss <= self.loss_target


@dataclass(frozen=True)
class TrainingPlan:
    """One fine-tuning run, described completely enough to be argued with."""

    name: str
    strategy: FreezeStrategy = FreezeStrategy.ACTION_HEAD
    action_encoding: ActionEncoding = ActionEncoding.RELATIVE
    task: TaskSpec = field(default_factory=lambda: PARCEL_PICK)
    variant: ModelVariant = N17_3B

    vision_layers_unfrozen: int = 0
    batch_size: int = 64
    learning_rate: float = 1e-4
    max_steps: int = 20_000
    action_horizon: int = 16
    num_views: int = 3
    gpu_memory_gb: float = 48.0
    gate: ConvergenceGate = field(default_factory=ConvergenceGate)
    note: str = ""

    # ── derived ───────────────────────────────────────────────────────
    @property
    def trainable(self) -> int:
        return trainable_parameters(
            self.strategy,
            vision_layers_unfrozen=self.vision_layers_unfrozen,
            variant=self.variant,
        )

    @property
    def trainable_percent(self) -> float:
        return 100.0 * self.trainable / self.variant.total_parameters

    @property
    def estimated_peak_gb(self) -> float:
        return estimate_peak_gb(
            self.trainable,
            batch_size=self.batch_size,
            total=self.variant.total_parameters,
        )

    @property
    def measured(self) -> dict[str, Any] | None:
        """The measured run for this strategy, if there is one for *this* checkpoint.

        The measurements are 3B. Reusing them to validate a 7B plan would be the exact
        mistake this whole module exists to prevent, so a non-benchmarked variant has no
        measured row and falls back to the estimate.
        """
        if not self.variant.benchmarked:
            return None
        return MEASURED_STRATEGIES.get(self.strategy)

    @property
    def fits(self) -> bool:
        measurement = self.measured
        if measurement is not None:
            return bool(measurement["max_batch"]) and self.batch_size <= measurement["max_batch"]
        return self.estimated_peak_gb <= self.gpu_memory_gb

    def estimate_error_gb(self) -> float | None:
        """Estimate minus measurement, for the strategies that were actually run."""
        measurement = self.measured
        if measurement is None:
            return None
        return (
            estimate_peak_gb(measurement["trainable"], batch_size=1)
            - measurement["peak_gb_batch1"]
        )

    # ── validation ────────────────────────────────────────────────────
    def validate(self) -> None:
        """Raise :class:`PlanError` if this run should not be started."""
        if self.batch_size < 1:
            raise PlanError("batch_size must be at least 1")
        if self.action_horizon < 1 or self.action_horizon > 40:
            raise PlanError(
                f"action_horizon={self.action_horizon} must lie in 1..40; the "
                "checkpoint's chunk size is 40"
            )
        if self.num_views < 1 or self.num_views > len(self.task.camera_roles):
            raise PlanError(
                f"num_views={self.num_views} must lie in "
                f"1..{len(self.task.camera_roles)} for {self.task.name}"
            )
        if self.action_encoding is not ActionEncoding.RELATIVE:
            raise PlanError(
                "action_encoding=absolute contradicts the embodiment tag "
                "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT and the deployed converter, "
                "which composes deltas onto the current pose. Run it as a labelled "
                "ablation with allow_absolute=True on the ablation helper, not as a "
                "deployment plan."
            )

        measurement = self.measured
        if measurement is not None and not measurement["max_batch"]:
            raise PlanError(
                f"{self.strategy.value} OOMs at batch size 1 on one "
                f"{self.gpu_memory_gb:.0f} GB card ({measurement['trainable']:,} "
                "trainable parameters; the bottleneck is Adam optimizer state, not "
                "activations). Needs FSDP, ZeRO offload or an 8-bit optimizer."
            )
        if measurement is not None and self.batch_size > measurement["max_batch"]:
            raise PlanError(
                f"batch_size={self.batch_size} exceeds the maximum verified batch of "
                f"{measurement['max_batch']} for {self.strategy.value} "
                f"(OOM at {measurement['first_oom_batch']})"
            )
        if measurement is None and self.estimated_peak_gb > self.gpu_memory_gb:
            if not self.variant.benchmarked:
                remedy = (
                    f"{self.variant.name} was never benchmarked here, so this is a "
                    "projection from the 3B measurements. Freeze more, use more cards, "
                    "or measure it."
                )
            elif self.strategy is FreezeStrategy.ACTION_HEAD_PLUS_VISION_TOP:
                remedy = "reduce vision_layers_unfrozen."
            else:
                remedy = "freeze more of the model, or use a larger card."
            raise PlanError(
                f"estimated peak {self.estimated_peak_gb:.1f} GB exceeds the "
                f"{self.gpu_memory_gb:.0f} GB card. This configuration was not "
                f"measured, so the estimate is all there is - {remedy}"
            )

    def warnings(self) -> list[str]:
        """Legal, but worth reading before occupying a card for hours."""
        notes: list[str] = []
        if not self.variant.benchmarked:
            notes.append(
                f"{self.variant.name} was deployed but never benchmarked here; every "
                "memory figure for it is a projection from the 3B measurements, not a "
                "result"
            )
        if not self.variant.has_module_split:
            notes.append(
                f"{self.variant.name} has no recorded module split, so the trainable "
                "fraction is only meaningful for a full fine-tune"
            )
        if self.strategy is FreezeStrategy.ACTION_HEAD_PLUS_VISION_TOP:
            notes.append(
                f"vision layers are estimated at "
                f"{N17_MODULES[2].parameters_per_layer / 1e6:.1f} M each; this strategy "
                "was not measured, so the memory figure is a model, not a result"
            )
        if self.max_steps < self.gate.min_steps:
            notes.append(
                f"max_steps={self.max_steps} is below the convergence gate's minimum "
                f"of {self.gate.min_steps}; the gate can never pass"
            )
        if self.num_views < len(self.task.camera_roles):
            notes.append(
                f"training on {self.num_views} of {len(self.task.camera_roles)} views; "
                "the deployed observation must match this exactly"
            )
        if self.action_horizon < 16:
            notes.append(
                f"action_horizon={self.action_horizon} caps the deployed horizon at "
                f"{self.action_horizon}; a checkpoint cannot emit a longer chunk than "
                "it was trained to"
            )
        measurement = self.measured
        if measurement and self.batch_size < measurement["max_batch"]:
            notes.append(
                f"batch {self.batch_size} is below the verified maximum of "
                f"{measurement['max_batch']}; under this strategy peak memory barely "
                "moves with batch, so the larger one is nearly free"
            )
        return notes

    # ── output ────────────────────────────────────────────────────────
    def freeze_flags(self) -> dict[str, Any]:
        """The upstream trainer's flags for this strategy."""
        flags = {
            "tune_llm": self.strategy in {FreezeStrategy.FREEZE_VIT, FreezeStrategy.FULL},
            "tune_visual": self.strategy in {FreezeStrategy.FREEZE_LLM, FreezeStrategy.FULL},
            "tune_projector": True,
            "tune_diffusion_model": True,
        }
        if self.strategy is FreezeStrategy.ACTION_HEAD_PLUS_VISION_TOP:
            flags["tune_visual"] = True
            flags["tune_visual_last_n_layers"] = self.vision_layers_unfrozen
        return flags

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model": self.variant.name,
            "benchmarked_model": self.variant.benchmarked,
            "strategy": self.strategy.value,
            "action_encoding": self.action_encoding.value,
            "task": self.task.name,
            "action_dim": self.task.action_dim,
            "num_views": self.num_views,
            "action_horizon": self.action_horizon,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "max_steps": self.max_steps,
            "trainable_parameters": self.trainable,
            "trainable_percent": round(self.trainable_percent, 2),
            "estimated_peak_GB": round(self.estimated_peak_gb, 2),
            "measured_peak_GB": self.measured["peak_gb"] if self.measured else None,
            "fits": self.fits,
            "freeze_flags": self.freeze_flags(),
            "loss_target": self.gate.loss_target,
            "warnings": self.warnings(),
        }

    def describe(self) -> str:
        measurement = self.measured
        lines = [
            f"plan: {self.name}",
            f"  task         : {self.task.name}  "
            f"({self.task.action_dim}-d action, {self.num_views} views)",
            f"  strategy     : {self.strategy.value}",
            f"  encoding     : {self.action_encoding.value}",
            f"  model        : {self.variant.describe()}",
            f"  trainable    : {self.trainable:,} / {self.variant.total_parameters:,} "
            f"({self.trainable_percent:.2f}%)",
            f"  batch        : {self.batch_size}"
            + (f"  (max verified {measurement['max_batch']})" if measurement else ""),
            f"  horizon      : {self.action_horizon}",
            f"  memory       : estimated {self.estimated_peak_gb:.1f} GB"
            + (f", measured {measurement['peak_gb']:.1f} GB" if measurement else "")
            + f"  on a {self.gpu_memory_gb:.0f} GB card",
            f"  loss gate    : < {self.gate.loss_target} after "
            f">= {self.gate.min_steps} steps",
        ]
        error = self.estimate_error_gb()
        if error is not None:
            calibrated = self.strategy is FreezeStrategy.ACTION_HEAD
            provenance = "calibration point" if calibrated else "out of sample"
            lines.append(
                f"  model error  : {error:+.2f} GB at batch 1 ({provenance})"
            )
        if self.note:
            lines.append(f"  note         : {self.note}")
        for warning in self.warnings():
            lines.append(f"  warning      : {warning}")
        return "\n".join(lines)


DEPLOYED_PLAN = TrainingPlan(
    name="parcel_pick_action_head",
    strategy=FreezeStrategy.ACTION_HEAD,
    action_encoding=ActionEncoding.RELATIVE,
    batch_size=64,
    action_horizon=16,
    num_views=3,
    note="The strategy the deployed checkpoint was trained under.",
)
"""The plan behind the deployed policy."""


VISION_TOP_PLAN = TrainingPlan(
    name="parcel_pick_action_head_plus_vision_top4",
    strategy=FreezeStrategy.ACTION_HEAD_PLUS_VISION_TOP,
    vision_layers_unfrozen=4,
    batch_size=16,
    action_horizon=16,
    num_views=3,
    note=(
        "The brief's second option: adapt the top of the vision tower to a workcell "
        "the pretrained tower never saw. Estimated, not measured."
    ),
)
"""The second strategy from the fine-tuning brief."""
