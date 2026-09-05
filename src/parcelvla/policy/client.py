"""GR00T policy client and the action-chunk buffer.

The policy runs as an inference server on the GPU workstation; the robot runs on a
separate machine on the cell network. That split is not incidental — the A6000 is not
in the robot cabinet, and putting a 3B-parameter forward pass inside a 10 Hz control
loop would not work even if it were.

So the deployment is: observation over the wire, action chunk back, and the chunk is
executed locally while nothing is being inferred. Which raises the question this module
exists to answer.

Why a chunk buffer
------------------
Inference measured **0.19 s** on this hardware (P90 0.28 s). A 10 Hz control loop has
0.1 s per step. Inferring every step is not possible, and the standard fix — hold the
last action until the next one arrives — makes the arm stutter at exactly the inference
period.

Action chunking solves it: one inference returns 16 future steps, and the robot
executes all of them before asking again. At 10 Hz that is 1.6 s of motion per 0.19 s
of compute, so the GPU is idle 88% of the time and the arm never waits.

The cost is that steps 1..15 are **open-loop** — predicted from an observation that is
now stale. That cost is measurable, and it is exactly what the horizon sweep in
docs/BENCHMARKS.md measures: MSE rises from 0.0054 at H=1 to 0.1263 at H=40. H=16 sits
where the curve is still shallow.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

LOGGER = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """One policy call: the chunk, and what it cost."""

    action: dict[str, Any]
    """Per-key arrays of shape ``(horizon, dim)``."""

    latency_s: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.action)

    def horizon(self) -> int:
        for value in self.action.values():
            try:
                return int(value.shape[0])
            except AttributeError:
                return len(value)
        return 0


@runtime_checkable
class PolicyBackend(Protocol):
    """Anything that maps an observation to an action chunk."""

    name: str

    def get_action(self, observation: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        ...


@dataclass
class GR00TPolicyClient:
    """Talk to a GR00T inference server over ZMQ.

    Args:
        host: Inference server address. The GPU workstation, not the robot.
        port: Server port.
        timeout_s: Per-call ceiling. A control loop that blocks forever on a hung
            server is worse than one that reports a failed step and holds position.
        max_retries: Attempts before the call is reported failed. Kept low
            deliberately: retrying a stale observation gives an action for a world
            that has moved on.
    """

    host: str = "192.168.0.87"
    port: int = 5555
    timeout_s: float = 5.0
    max_retries: int = 2
    name: str = "gr00t-client"

    _client: Any = field(default=None, init=False, repr=False)

    def connect(self) -> None:
        """Open the connection. Idempotent."""
        if self._client is not None:
            return
        try:
            from gr00t.policy.server_client import PolicyClient
        except ImportError as exc:  # pragma: no cover - dependency-gated
            raise RuntimeError(
                "GR00TPolicyClient needs the Isaac-GR00T package on the PYTHONPATH. "
                "See docs/DEPLOYMENT.md for the server setup."
            ) from exc

        LOGGER.info("Connecting to GR00T inference server at %s:%s", self.host, self.port)
        self._client = PolicyClient(host=self.host, port=self.port)

    def get_action(self, observation: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Raw call, matching the upstream client's signature."""
        self.connect()
        return self._client.get_action(observation)

    def infer(self, observation: dict[str, Any]) -> InferenceResult:
        """Call the policy, timing it and surfacing failures rather than raising."""
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            started = time.perf_counter()
            try:
                action, info = self.get_action(observation)
                return InferenceResult(
                    action=action,
                    latency_s=time.perf_counter() - started,
                    info=info or {},
                )
            except Exception as exc:  # noqa: BLE001 - reported, not swallowed
                last_error = exc
                LOGGER.warning(
                    "Inference attempt %s/%s failed: %s", attempt + 1, self.max_retries, exc
                )

        return InferenceResult(action={}, error=f"inference failed: {last_error}")


@dataclass
class ReplayBackend:
    """Replay recorded chunks instead of calling a model.

    This is what makes the control stack testable without a GPU, a network, or a
    robot. The control conversion, the safety guards, the chunk buffer and the
    executor are all exercised end to end against a recorded trajectory, which is how
    a sign error in the hand mapping gets caught in CI rather than on the cell.
    """

    chunks: list[dict[str, Any]] = field(default_factory=list)
    loop: bool = False
    name: str = "replay"
    _cursor: int = field(default=0, init=False)

    def get_action(self, observation: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.chunks:
            raise RuntimeError("ReplayBackend has no chunks to replay.")
        if self._cursor >= len(self.chunks):
            if not self.loop:
                raise StopIteration("Replay exhausted.")
            self._cursor = 0

        chunk = self.chunks[self._cursor]
        self._cursor += 1
        return chunk, {"source": "replay", "index": self._cursor - 1}

    def infer(self, observation: dict[str, Any]) -> InferenceResult:
        try:
            action, info = self.get_action(observation)
            return InferenceResult(action=action, latency_s=0.0, info=info)
        except (RuntimeError, StopIteration) as exc:
            return InferenceResult(action={}, error=str(exc))

    def reset(self) -> None:
        self._cursor = 0


@dataclass
class ActionChunkBuffer:
    """Hold a predicted chunk and hand out one step at a time.

    ``replan_after`` is the knob that trades staleness against inference load. It
    exists because executing all 16 steps of a chunk means the last one acts on a
    1.5-second-old observation, which is fine while the arm is traversing free space
    and not fine while it is closing on a parcel. Consuming 8 of 16 and re-planning
    halves the worst-case staleness for double the inference rate - still only 2 Hz,
    comfortably inside the 0.19 s budget.
    """

    horizon: int = 16
    replan_after: int | None = None
    """Steps to consume before requesting a new chunk. ``None`` means the whole chunk."""

    _chunk: dict[str, Any] = field(default_factory=dict, init=False)
    _cursor: int = field(default=0, init=False)
    _chunk_length: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.replan_after is not None and not 1 <= self.replan_after <= self.horizon:
            raise ValueError(
                f"replan_after must be within [1, {self.horizon}], got {self.replan_after}."
            )

    @property
    def consume_limit(self) -> int:
        return self.replan_after or self.horizon

    @property
    def steps_remaining(self) -> int:
        return max(min(self._chunk_length, self.consume_limit) - self._cursor, 0)

    @property
    def needs_refill(self) -> bool:
        return self.steps_remaining <= 0

    @property
    def staleness_steps(self) -> int:
        """How many steps have been executed since the observation that produced them."""
        return self._cursor

    def load(self, action: dict[str, Any]) -> int:
        """Load a fresh chunk. Returns its usable length."""
        if not action:
            raise ValueError("Cannot load an empty action chunk.")

        by_key: dict[str, int] = {}
        for key, value in action.items():
            try:
                by_key[key] = int(value.shape[0])
            except AttributeError:
                by_key[key] = len(value)
        lengths = set(by_key.values())
        if len(lengths) > 1:
            # Naming the keys matters: a chunk whose arm and hand keys disagree is
            # usually one key that was not squeezed, and the name says which.
            detail = ", ".join(f"{key}={length}" for key, length in sorted(by_key.items()))
            raise ValueError(f"Chunk keys disagree on length: {detail}")

        self._chunk = action
        self._chunk_length = lengths.pop() if lengths else 0
        self._cursor = 0
        return self._chunk_length

    def next_step(self) -> dict[str, Any] | None:
        """One step across every key, or ``None`` when the buffer needs a refill."""
        if self.needs_refill:
            return None
        step = {key: value[self._cursor] for key, value in self._chunk.items()}
        self._cursor += 1
        return step

    def peek_all(self) -> list[dict[str, Any]]:
        """Every remaining step, without consuming. Used by the executor."""
        limit = min(self._chunk_length, self.consume_limit)
        return [
            {key: value[index] for key, value in self._chunk.items()}
            for index in range(self._cursor, limit)
        ]

    def clear(self) -> None:
        self._chunk = {}
        self._chunk_length = 0
        self._cursor = 0
