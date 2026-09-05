"""Run configuration.

Everything that differs between a bring-up session and an unattended rollout lives in
a YAML file rather than in a flag, because the interesting settings are the *unsafe*
ones. ``max_step_translation_m`` is the difference between a policy that lurches and a
policy that creeps; ``confirm_each_chunk`` is the difference between a human at the
e-stop and nobody watching. Those belong in a file that can be reviewed, diffed and
committed alongside the run it produced — not in a shell history.

Two rules the loader enforces:

* **Unknown keys are errors.** A typo in ``max_step_translation_m`` that silently
  falls back to the default is exactly the failure mode a config file is supposed to
  prevent, and on a robot it is a physical one.
* **Limits only ever tighten by default.** :meth:`RunConfig.validate` refuses a config
  that loosens a Cartesian step cap past the embodiment's own value unless
  ``allow_limit_increase`` is set explicitly. Loosening is sometimes right; doing it
  by accident never is.

Example::

    config = RunConfig.load("configs/deploy_bringup.yaml")
    loop = config.build_loop(policy=client, robot=robot, observer=observe)
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from parcelvla.embodiment.spec import SIASUN_DUAL_ARM, CartesianLimits, EmbodimentSpec

__all__ = ["ConfigError", "PolicyConfig", "SafetyConfig", "LoopConfig", "RunConfig"]


class ConfigError(ValueError):
    """A configuration file that cannot be trusted to drive a robot."""


def _load_mapping(path: Path) -> dict[str, Any]:
    """Read YAML if PyYAML is installed, JSON otherwise.

    JSON is a subset of YAML, so a ``.json`` config always loads; a ``.yaml`` one needs
    the optional dependency and says so rather than failing on a parse error.
    """
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - dependency-gated
            raise ConfigError(
                f"{path.name} is YAML but PyYAML is not installed. "
                "Reinstall the package (pip install -e .) or use a .json config."
            ) from exc
        payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)

    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ConfigError(f"{path.name}: top level must be a mapping, got {type(payload).__name__}")
    return payload


def _build(cls: type, payload: Mapping[str, Any], *, where: str) -> Any:
    """Construct a dataclass from a mapping, rejecting unknown keys."""
    known = {item.name for item in fields(cls)}
    unknown = set(payload) - known
    if unknown:
        raise ConfigError(
            f"{where}: unknown key(s) {sorted(unknown)}. Known keys: {sorted(known)}"
        )
    return cls(**payload)


@dataclass(frozen=True)
class PolicyConfig:
    """Where the policy lives and how patient the client is with it."""

    host: str = "192.168.0.87"
    port: int = 5555
    timeout_s: float = 5.0
    max_retries: int = 2
    action_horizon: int = 16
    replan_after: int | None = None
    """Re-plan before the chunk is exhausted. ``None`` runs each chunk to the end."""

    def validate(self) -> None:
        if self.action_horizon < 1:
            raise ConfigError("policy.action_horizon must be at least 1")
        if self.action_horizon > 40:
            raise ConfigError(
                f"policy.action_horizon={self.action_horizon} exceeds the checkpoint's "
                "chunk size of 40; H=50 was measured to fail outright"
            )
        if self.replan_after is not None and not 1 <= self.replan_after <= self.action_horizon:
            raise ConfigError(
                f"policy.replan_after={self.replan_after} must lie in "
                f"1..{self.action_horizon}"
            )
        if self.timeout_s <= 0:
            raise ConfigError("policy.timeout_s must be positive")


@dataclass(frozen=True)
class SafetyConfig:
    """The guards. These are the settings worth reviewing before a run."""

    max_step_translation_m: float = 0.05
    max_step_rotation_rad: float = 0.35
    x_range_m: tuple[float, float] = (-0.75, 0.75)
    y_range_m: tuple[float, float] = (-0.75, 0.75)
    z_range_m: tuple[float, float] = (-0.10, 0.90)
    reject_out_of_bounds: bool = False
    max_guard_events: int = 60
    allow_limit_increase: bool = False
    """Permit caps looser than the embodiment default. Off unless stated."""

    def as_limits(self) -> CartesianLimits:
        return CartesianLimits(
            x_range_m=tuple(self.x_range_m),           # type: ignore[arg-type]
            y_range_m=tuple(self.y_range_m),           # type: ignore[arg-type]
            z_range_m=tuple(self.z_range_m),           # type: ignore[arg-type]
            max_step_translation_m=self.max_step_translation_m,
            max_step_rotation_rad=self.max_step_rotation_rad,
        )

    def validate(self, baseline: CartesianLimits) -> None:
        if self.max_step_translation_m <= 0 or self.max_step_rotation_rad <= 0:
            raise ConfigError("safety step caps must be positive")
        for name, low, high in (
            ("x_range_m", *self.x_range_m),
            ("y_range_m", *self.y_range_m),
            ("z_range_m", *self.z_range_m),
        ):
            if low >= high:
                raise ConfigError(f"safety.{name}: lower bound must be below upper bound")
        if self.max_guard_events < 1:
            raise ConfigError("safety.max_guard_events must be at least 1")

        if self.allow_limit_increase:
            return
        loosened = [
            f"{name} {value:.3f} > {limit:.3f}"
            for name, value, limit in (
                ("max_step_translation_m", self.max_step_translation_m,
                 baseline.max_step_translation_m),
                ("max_step_rotation_rad", self.max_step_rotation_rad,
                 baseline.max_step_rotation_rad),
            )
            if value > limit
        ]
        if loosened:
            raise ConfigError(
                "safety loosens the embodiment's step caps ("
                + "; ".join(loosened)
                + "). Set safety.allow_limit_increase: true to mean it."
            )


@dataclass(frozen=True)
class LoopConfig:
    """How the closed loop runs, and who is watching it."""

    max_steps: int = 400
    control_rate_hz: float = 10.0
    confirm_each_chunk: bool = True
    """Pause for an operator between chunks. True during bring-up, and the default:
    an unattended run should be something a config file has to opt into."""

    smooth_chunks: bool = True
    log_every: int = 16
    """Log progress every N executed steps. 0 disables it."""

    def validate(self) -> None:
        if self.max_steps < 1:
            raise ConfigError("loop.max_steps must be at least 1")
        if self.control_rate_hz <= 0:
            raise ConfigError("loop.control_rate_hz must be positive")
        if self.log_every < 0:
            raise ConfigError("loop.log_every must be 0 (off) or positive")


@dataclass(frozen=True)
class RunConfig:
    """A complete, reviewable description of one rollout."""

    name: str = "unnamed"
    description: str = ""
    task: str = "pick up the parcel"
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    source: Path | None = None

    # ── loading ───────────────────────────────────────────────────────
    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any], *, where: str = "config") -> RunConfig:
        sections = {"policy": PolicyConfig, "safety": SafetyConfig, "loop": LoopConfig}
        scalars = {"name", "description", "task"}
        unknown = set(payload) - set(sections) - scalars
        if unknown:
            raise ConfigError(
                f"{where}: unknown top-level key(s) {sorted(unknown)}. "
                f"Known: {sorted(scalars | set(sections))}"
            )

        built: dict[str, Any] = {key: payload[key] for key in scalars if key in payload}
        for key, section_cls in sections.items():
            section = payload.get(key, {})
            if not isinstance(section, dict):
                raise ConfigError(f"{where}.{key}: must be a mapping")
            built[key] = _build(section_cls, section, where=f"{where}.{key}")

        config = cls(**built)
        config.validate()
        return config

    @classmethod
    def load(cls, path: str | Path) -> RunConfig:
        source = Path(path)
        if not source.is_file():
            raise ConfigError(f"{source}: no such config file")
        config = cls.from_mapping(_load_mapping(source), where=source.name)
        return replace(config, source=source)

    # ── validation ────────────────────────────────────────────────────
    def validate(self, spec: EmbodimentSpec | None = None) -> None:
        """Raise :class:`ConfigError` if this config should not drive a robot."""
        spec = spec or SIASUN_DUAL_ARM
        self.policy.validate()
        self.safety.validate(spec.cartesian_limits)
        self.loop.validate()

    def warnings(self) -> list[str]:
        """Things that are legal but worth reading aloud before pressing go."""
        notes: list[str] = []
        if not self.loop.confirm_each_chunk:
            notes.append("unattended: no operator confirmation between chunks")
        if self.safety.allow_limit_increase:
            notes.append("step caps are looser than the embodiment default")
        if self.safety.reject_out_of_bounds:
            notes.append("out-of-bounds poses are dropped, not clamped")
        if not self.loop.smooth_chunks:
            notes.append("chunk smoothing is off; expect jitter at chunk boundaries")
        if self.policy.action_horizon > 20:
            notes.append(
                f"H={self.policy.action_horizon}: open-loop drift grows quickly past 20 "
                "(see results/tables/horizon_sweep.csv)"
            )
        return notes

    # ── application ───────────────────────────────────────────────────
    def apply_to(self, spec: EmbodimentSpec | None = None) -> EmbodimentSpec:
        """Return the embodiment this run actually uses."""
        base = spec or SIASUN_DUAL_ARM
        return replace(
            base,
            cartesian_limits=self.safety.as_limits(),
            action_horizon=self.policy.action_horizon,
            control_rate_hz=self.loop.control_rate_hz,
        )

    def build_loop(self, *, policy: Any, robot: Any, observer: Any, **overrides: Any) -> Any:
        """Construct the :class:`~parcelvla.deploy.node.DeploymentLoop` this run describes."""
        from parcelvla.control.arm import ArmCommandConverter
        from parcelvla.deploy.node import DeploymentLoop, Side

        spec = self.apply_to()
        converter_for_side = {
            side: ArmCommandConverter(
                spec=spec, reject_out_of_bounds=self.safety.reject_out_of_bounds
            )
            for side in (Side.LEFT, Side.RIGHT)
        }
        if self.loop.confirm_each_chunk and "confirm" not in overrides:
            raise ConfigError(
                f"{self.name}: loop.confirm_each_chunk is true, so build_loop needs a "
                "confirm= callback to ask the operator with. Pass one, or set "
                "loop.confirm_each_chunk: false to run unattended."
            )

        settings: dict[str, Any] = {
            "policy": policy,
            "robot": robot,
            "observer": observer,
            "spec": spec,
            "max_steps": self.loop.max_steps,
            "max_guard_events": self.safety.max_guard_events,
            "arm_converters": converter_for_side,
            "smooth_chunks": self.loop.smooth_chunks,
            "log_every": self.loop.log_every,
            "replan_after": self.policy.replan_after,
        }
        settings.update(overrides)
        return DeploymentLoop(**settings)

    def describe(self) -> str:
        lines = [
            f"run:      {self.name}",
            f"task:     {self.task}",
            f"policy:   {self.policy.host}:{self.policy.port}  H={self.policy.action_horizon}"
            + (f"  replan@{self.policy.replan_after}" if self.policy.replan_after else ""),
            f"loop:     {self.loop.max_steps} steps @ {self.loop.control_rate_hz:g} Hz"
            + ("  (operator-gated)" if self.loop.confirm_each_chunk else "  (unattended)"),
            f"safety:   <= {self.safety.max_step_translation_m * 100:.1f} cm and "
            f"{self.safety.max_step_rotation_rad:.2f} rad per step, "
            f"abort after {self.safety.max_guard_events} guard events",
        ]
        if self.description:
            lines.insert(1, f"          {self.description}")
        for note in self.warnings():
            lines.append(f"warning:  {note}")
        if self.source is not None:
            lines.append(f"source:   {self.source}")
        return "\n".join(lines)
