"""GR00T modality configuration.

GR00T reads a dataset through a `modality.json` that declares, for every key, which
slice of the underlying array it occupies and how it should be normalised. Getting
this file wrong does not raise — it trains a policy on misaligned columns, which shows
up later as a model that confidently moves the wrong joint.

So this module generates it from the :class:`~parcelvla.embodiment.spec.EmbodimentSpec`
rather than having it hand-written and drifting. The state and action layouts are
derived from one ordered list of keys, and the offsets are computed, not typed.

The two decisions worth explaining
----------------------------------
**Arm channels normalise with min-max, hand channels do not.** The arm's relative EEF
deltas are roughly symmetric and bounded, so min-max into [-1, 1] is well behaved. The
hand's commanded angles are effectively bimodal — a grasp task spends almost all its
time fully open or fully closed — and min-max on a bimodal channel wastes most of the
output range on values that never occur.

**`video.delta_indices` is the temporal window.** `[0]` is single-frame; `[-3..0]`
gives four frames. This is the single knob behind the frame-count sweep in
docs/BENCHMARKS.md, where 1 -> 16 frames cost 2.67x latency for no measured accuracy
gain on this task.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from parcelvla.embodiment.spec import SIASUN_DUAL_ARM, EmbodimentSpec


class Normalization:
    """Normalisation modes GR00T understands."""

    MIN_MAX = "min_max"
    Q99 = "q99"
    MEAN_STD = "mean_std"
    BINARY = "binary"
    NONE = None


@dataclass(frozen=True)
class ModalitySlice:
    """One key's span within the flat state or action array."""

    key: str
    start: int
    end: int
    normalization: str | None = Normalization.MIN_MAX
    absolute: bool = True
    """False for channels the policy predicts as deltas rather than absolute values."""

    @property
    def dim(self) -> int:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"start": self.start, "end": self.end}
        if self.normalization is not None:
            payload["normalization"] = self.normalization
        if not self.absolute:
            payload["absolute"] = False
        return payload


def _build_slices(
    spec: EmbodimentSpec, keys: tuple[str, ...], *, relative_arms: bool
) -> list[ModalitySlice]:
    """Lay out keys contiguously, computing offsets rather than hard-coding them."""
    slices: list[ModalitySlice] = []
    cursor = 0
    for key in keys:
        dim = spec.state_dim(key)
        is_arm = key.endswith("_arm")
        slices.append(
            ModalitySlice(
                key=key,
                start=cursor,
                end=cursor + dim,
                # Hand channels are bimodal in a grasp task; min-max would spend most
                # of the output range on values the task never visits.
                normalization=Normalization.MIN_MAX if is_arm else Normalization.NONE,
                absolute=not (is_arm and relative_arms),
            )
        )
        cursor += dim
    return slices


@dataclass
class ModalityConfig:
    """The full `modality.json` for one embodiment."""

    spec: EmbodimentSpec = field(default_factory=lambda: SIASUN_DUAL_ARM)
    video_delta_indices: tuple[int, ...] = (0,)
    """Temporal window fed to the vision encoder. See the module docstring."""

    state_delta_indices: tuple[int, ...] = (0,)
    action_delta_indices: tuple[int, ...] = ()
    """Populated from ``action_horizon`` when empty."""

    task_description: str = "Pick up the plastic bag from the tabletop one by one."

    def __post_init__(self) -> None:
        if not self.action_delta_indices:
            object.__setattr__(
                self, "action_delta_indices", tuple(range(self.spec.action_horizon))
            )

    # ── layouts ───────────────────────────────────────────────────────
    @property
    def state_slices(self) -> list[ModalitySlice]:
        return _build_slices(self.spec, self.spec.state_keys, relative_arms=False)

    @property
    def action_slices(self) -> list[ModalitySlice]:
        from parcelvla.embodiment.spec import ActionSpace

        return _build_slices(
            self.spec,
            self.spec.action_keys,
            relative_arms=self.spec.action_space is ActionSpace.RELATIVE_EEF,
        )

    def state_slice(self, key: str) -> ModalitySlice:
        for item in self.state_slices:
            if item.key == key:
                return item
        raise KeyError(f"Unknown state key: {key!r}")

    def action_slice(self, key: str) -> ModalitySlice:
        for item in self.action_slices:
            if item.key == key:
                return item
        raise KeyError(f"Unknown action key: {key!r}")

    @property
    def num_frames(self) -> int:
        return len(self.video_delta_indices)

    # ── serialisation ─────────────────────────────────────────────────
    def to_modality_json(self) -> dict[str, Any]:
        """The `modality.json` GR00T's dataset loader reads."""
        return {
            "state": {item.key: item.to_dict() for item in self.state_slices},
            "action": {item.key: item.to_dict() for item in self.action_slices},
            "video": {
                role: {"original_key": f"observation.images.{role}"}
                for role in self.spec.video_keys
            },
            "annotation": {
                "human.task_description": {"original_key": "annotation.human.task_description"}
            },
        }

    def to_data_config(self) -> dict[str, Any]:
        """The delta-index configuration GR00T's data transform pipeline consumes."""
        return {
            "embodiment_tag": self.spec.gr00t_embodiment_tag,
            "video_keys": [f"video.{role}" for role in self.spec.video_keys],
            "state_keys": [f"state.{key}" for key in self.spec.state_keys],
            "action_keys": [f"action.{key}" for key in self.spec.action_keys],
            "language_keys": ["annotation.human.task_description"],
            "video_delta_indices": list(self.video_delta_indices),
            "state_delta_indices": list(self.state_delta_indices),
            "action_delta_indices": list(self.action_delta_indices),
        }

    def write(self, directory: str | Path) -> Path:
        """Write `modality.json` into a dataset directory."""
        path = Path(directory) / "modality.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_modality_json(), indent=2) + "\n", encoding="utf-8")
        return path

    def describe(self) -> str:
        lines = [
            f"modality: {self.spec.name}",
            f"  frames        : {self.num_frames}  delta_indices={list(self.video_delta_indices)}",
            f"  action horizon: {len(self.action_delta_indices)}",
            "  state layout:",
        ]
        for item in self.state_slices:
            lines.append(
                f"    {item.key:<12} [{item.start:>2}:{item.end:>2}]  dim={item.dim}  "
                f"norm={item.normalization or 'none'}"
            )
        lines.append("  action layout:")
        for item in self.action_slices:
            kind = "absolute" if item.absolute else "relative"
            lines.append(
                f"    {item.key:<12} [{item.start:>2}:{item.end:>2}]  dim={item.dim}  "
                f"norm={item.normalization or 'none'}  {kind}"
            )
        return "\n".join(lines)


SIASUN_MODALITY = ModalityConfig()
"""The deployed configuration: single-frame input, 16-step action chunks."""


def frame_variant(num_frames: int, base: ModalityConfig | None = None) -> ModalityConfig:
    """A copy of a config with a different temporal window.

    Used by the frame-count sweep: `[0]`, `[-3..0]`, `[-7..0]`, `[-15..0]`. Building
    these programmatically is what let the sweep run against four checkpoint variants
    without four hand-edited config files drifting apart.
    """
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1.")
    base = base or SIASUN_MODALITY
    return ModalityConfig(
        spec=base.spec,
        video_delta_indices=tuple(range(-(num_frames - 1), 1)),
        state_delta_indices=base.state_delta_indices,
        action_delta_indices=base.action_delta_indices,
        task_description=base.task_description,
    )


def horizon_variant(horizon: int, base: ModalityConfig | None = None) -> ModalityConfig:
    """A copy with a different action horizon, for the horizon sweep."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    base = base or SIASUN_MODALITY
    return ModalityConfig(
        spec=base.spec,
        video_delta_indices=base.video_delta_indices,
        state_delta_indices=base.state_delta_indices,
        action_delta_indices=tuple(range(horizon)),
        task_description=base.task_description,
    )
