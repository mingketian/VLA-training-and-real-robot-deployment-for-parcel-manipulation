"""Closed-loop deployment: GR00T predictions to a moving robot.

This is the loop that runs on the cell. It reads state and images, asks the policy for
an action chunk, converts every step into robot commands under the safety guards, and
executes them — then does it again.

The structure is deliberately split so that only the last layer needs a robot:

* :class:`RobotInterface` — a protocol. Anything that can report a pose and accept a
  command satisfies it.
* :class:`DucoRobotInterface` — the real one, over the SIASUN Duco TCP API.
* :class:`SimulatedRobotInterface` — an integrator that accepts poses and reports them
  back. Not a physics simulation and not pretending to be one; it exists so the
  conversion, the guards, the chunk buffer and the loop logic can be exercised in CI.
* :class:`DeploymentLoop` — the control loop, which talks only to the protocol.

Why the loop is not a ROS2 node
-------------------------------
The deployed system was a `rclpy` node, because hand and waist state arrive on ROS2
topics. But the loop's actual dependencies are "read state, write command", and tying
that to a ROS2 executor makes it untestable off-robot. So the ROS2 plumbing lives in
:class:`ROS2StateBridge` and the loop takes an interface. On the robot they compose;
in CI the loop runs alone.

Safety
------
The loop holds three stopping conditions and one hard rule. The hard rule: **a rejected
step ends the chunk**. Every later step in that chunk was predicted from a state the
arm will now not reach, so executing them means commanding a trajectory for a world
that does not exist.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

import numpy as np

from parcelvla.control.arm import ArmCommandConverter, Pose, smooth_chunk
from parcelvla.control.hand import HandCommandConverter, converter_for
from parcelvla.embodiment.spec import SIASUN_DUAL_ARM, EmbodimentSpec, Side
from parcelvla.policy.client import ActionChunkBuffer, InferenceResult

LOGGER = logging.getLogger(__name__)


class StopReason(str, Enum):
    """Why the loop ended."""

    COMPLETED = "completed"
    MAX_STEPS = "max_steps"
    OPERATOR_STOP = "operator_stop"
    INFERENCE_FAILED = "inference_failed"
    SAFETY_ABORT = "safety_abort"
    HUMAN_TAKEOVER = "human_takeover"


@runtime_checkable
class RobotInterface(Protocol):
    """The whole surface the control loop needs from a robot."""

    def get_tcp_pose(self, side: Side) -> Pose: ...
    def get_joint_positions(self, side: Side) -> list[float]: ...
    def servo_pose(self, side: Side, pose: Pose) -> None: ...
    def set_hand(self, side: Side, indices: list[int]) -> None: ...
    def stop(self) -> None: ...


@dataclass
class SimulatedRobotInterface:
    """An integrator that accepts poses and reports them back.

    Deliberately not a physics simulation. Its job is to close the loop so that
    everything above it — chunk buffering, relative-EEF composition, the guards, the
    hand mapping, the executor — runs end to end in a test. A policy that drives this
    "robot" into a wall will not be caught here; a sign error in the hand mapping will.
    """

    pose: dict[Side, Pose] = field(
        default_factory=lambda: {
            Side.LEFT: (0.30, 0.20, 0.45, 0.0, 0.0, 0.0),
            Side.RIGHT: (0.30, -0.20, 0.45, 0.0, 0.0, 0.0),
        }
    )
    joints: dict[Side, list[float]] = field(
        default_factory=lambda: {Side.LEFT: [0.0] * 7, Side.RIGHT: [0.0] * 7}
    )
    hand: dict[Side, list[int]] = field(default_factory=dict)
    commands: list[tuple[Side, Pose]] = field(default_factory=list)
    hand_commands: list[tuple[Side, list[int]]] = field(default_factory=list)
    stopped: bool = False

    def get_tcp_pose(self, side: Side) -> Pose:
        return self.pose[Side(side)]

    def get_joint_positions(self, side: Side) -> list[float]:
        return list(self.joints[Side(side)])

    def servo_pose(self, side: Side, pose: Pose) -> None:
        side = Side(side)
        self.pose[side] = tuple(float(value) for value in pose)  # type: ignore[assignment]
        self.commands.append((side, self.pose[side]))

    def set_hand(self, side: Side, indices: list[int]) -> None:
        side = Side(side)
        self.hand[side] = list(indices)
        self.hand_commands.append((side, list(indices)))

    def stop(self) -> None:
        self.stopped = True


@dataclass
class DucoRobotInterface:
    """The real robot, over the SIASUN Duco TCP API.

    Two arms are two independent connections on two ports. They are commanded in the
    same loop iteration but are not synchronised by the controller, so a chunk step
    issues left then right back to back and accepts the sub-millisecond skew.

    Hand commands do not go through this API at all — they are ROS2 topics, so
    :class:`ROS2StateBridge` publishes them. Keeping that split visible is better than
    hiding two transports behind one method that looks uniform and is not.
    """

    spec: EmbodimentSpec = field(default_factory=lambda: SIASUN_DUAL_ARM)
    servo_velocity: float = 1.0
    servo_acceleration: float = 10.0
    hand_publisher: Any = None
    """Something with ``publish(side, indices)``; the ROS2 bridge supplies it."""

    _cobots: dict[Side, Any] = field(default_factory=dict, init=False)

    def connect(self) -> None:
        """Open, power on and enable both arms. Idempotent."""
        if self._cobots:
            return
        try:
            from ducocobotdrapi.DucoCobotAPI_py.DucoCobot import DucoCobot
        except ImportError as exc:  # pragma: no cover - dependency-gated
            raise RuntimeError(
                "DucoRobotInterface needs the SIASUN Duco SDK on the PYTHONPATH. "
                "See docs/DEPLOYMENT.md."
            ) from exc

        for side in (Side.LEFT, Side.RIGHT):
            cobot = DucoCobot(self.spec.controller_host, self.spec.port(side))
            LOGGER.info("opening %s arm on port %s", side.value, self.spec.port(side))
            cobot.open()
            cobot.power_on(True)
            cobot.enable(True)
            self._cobots[side] = cobot

    def get_tcp_pose(self, side: Side) -> Pose:
        self.connect()
        return tuple(self._cobots[Side(side)].get_tcp_pose_coord("", ""))  # type: ignore[return-value]

    def get_joint_positions(self, side: Side) -> list[float]:
        self.connect()
        return list(self._cobots[Side(side)].get_actual_joints_position())

    def servo_pose(self, side: Side, pose: Pose) -> None:
        self.connect()
        self._cobots[Side(side)].servoj_pose(
            list(pose), self.servo_velocity, self.servo_acceleration, "", "", "", False
        )

    def set_hand(self, side: Side, indices: list[int]) -> None:
        if self.hand_publisher is None:
            LOGGER.debug("no hand publisher wired; dropping %s hand command", side)
            return
        self.hand_publisher.publish(Side(side), indices)

    def move_to_home(self, side: Side, joints: list[float], *, block: bool = True) -> None:
        """Move to a known joint configuration before handing control to the policy.

        A rollout that starts from wherever the last one ended is not repeatable, and
        the first relative-EEF prediction is composed against the *current* pose - so
        a different start pose is a different trajectory even from an identical policy.
        """
        self.connect()
        self._cobots[Side(side)].movej2(joints, 5, 1, 0, block, None)

    def stop(self) -> None:
        for cobot in self._cobots.values():
            cobot.stop(True)


@dataclass
class StepTrace:
    """One executed chunk step, for the rollout log."""

    chunk_index: int
    step_index: int
    poses: dict[str, Pose] = field(default_factory=dict)
    hand_indices: dict[str, list[int]] = field(default_factory=dict)
    guards_fired: int = 0


@dataclass
class RolloutTrace:
    """Everything one rollout did."""

    steps: list[StepTrace] = field(default_factory=list)
    inferences: int = 0
    inference_latency_s: float = 0.0
    stop_reason: StopReason | None = None
    guard_summary: dict[str, int] = field(default_factory=dict)
    wall_s: float = 0.0

    @property
    def executed_steps(self) -> int:
        return len(self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "executed_steps": self.executed_steps,
            "inferences": self.inferences,
            "mean_inference_s": round(
                self.inference_latency_s / self.inferences, 4
            ) if self.inferences else 0.0,
            "wall_s": round(self.wall_s, 3),
            "stop_reason": self.stop_reason.value if self.stop_reason else None,
            "guards": self.guard_summary,
        }


@dataclass
class DeploymentLoop:
    """Run a GR00T policy on the robot in closed loop.

    Args:
        policy: Anything with ``infer(observation) -> InferenceResult``.
        robot: Anything satisfying :class:`RobotInterface`.
        observer: Callable returning the observation dict the policy expects.
        spec: The embodiment.
        max_steps: Hard ceiling on executed steps.
        step_delay_s: Sleep between commands. ``1 / control_rate_hz`` by default.
        confirm: Optional callback invoked before each chunk. Returning False stops
            the loop. This is the operator gate the deployed system ran with during
            bring-up — a human pressing enter between chunks.
        max_guard_events: Abort if the guards fire this many times in one rollout. A
            policy fighting its bounds is not doing the task.
        smooth_chunks: Savitzky-Golay filter each arriving chunk along its time axis
            before executing it. The chunk steps are predicted jointly but nothing
            constrains them to be smooth, and the servo faithfully tracks the jitter,
            so the arm buzzes. Off by default: during bring-up you want to see what the
            policy actually predicted, unfiltered.
        log_every: Log progress every N executed steps. 0 disables it.
        replan_after: Abandon the rest of a chunk and re-infer after this many steps.
            ``None`` runs each chunk to the end. Trades inference calls for freshness:
            at 0.2223 s per call against a 1.6 s chunk there is room to halve the
            worst-case staleness for free.
    """

    policy: Any
    robot: RobotInterface
    observer: Any
    spec: EmbodimentSpec = field(default_factory=lambda: SIASUN_DUAL_ARM)
    max_steps: int = 400
    step_delay_s: float | None = None
    confirm: Any = None
    max_guard_events: int = 60
    smooth_chunks: bool = False
    log_every: int = 0
    replan_after: int | None = None

    arm_converters: dict[Side, ArmCommandConverter] = field(default_factory=dict)
    hand_converters: dict[Side, HandCommandConverter] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for side in (Side.LEFT, Side.RIGHT):
            self.arm_converters.setdefault(side, ArmCommandConverter(spec=self.spec))
            self.hand_converters.setdefault(side, converter_for(side))
        if self.step_delay_s is None:
            self.step_delay_s = 1.0 / self.spec.control_rate_hz

    def _delay(self) -> None:
        if self.step_delay_s and self.step_delay_s > 0:
            time.sleep(self.step_delay_s)

    def run(self) -> RolloutTrace:
        """Execute until a stopping condition fires."""
        trace = RolloutTrace()
        buffer = ActionChunkBuffer(
            horizon=self.spec.action_horizon, replan_after=self.replan_after
        )
        started = time.perf_counter()
        chunk_index = 0

        for converter in self.arm_converters.values():
            converter.reset_events()

        try:
            while trace.executed_steps < self.max_steps:
                if self.confirm is not None and not self.confirm(trace):
                    trace.stop_reason = StopReason.OPERATOR_STOP
                    break

                observation = self.observer()
                result: InferenceResult = self.policy.infer(observation)
                if not result.ok:
                    LOGGER.error("inference failed: %s", result.error)
                    trace.stop_reason = StopReason.INFERENCE_FAILED
                    break

                trace.inferences += 1
                trace.inference_latency_s += result.latency_s
                buffer.load(self._prepare(result.action))

                if not self._execute_chunk(buffer, chunk_index, trace):
                    trace.stop_reason = StopReason.SAFETY_ABORT
                    break

                chunk_index += 1
                if self._guard_total() >= self.max_guard_events:
                    LOGGER.error(
                        "aborting: %s guard events in one rollout", self._guard_total()
                    )
                    trace.stop_reason = StopReason.SAFETY_ABORT
                    break
            else:
                trace.stop_reason = StopReason.MAX_STEPS
        finally:
            self.robot.stop()
            trace.wall_s = time.perf_counter() - started
            trace.guard_summary = self._merged_guard_summary()

        if trace.stop_reason is None:
            trace.stop_reason = StopReason.COMPLETED
        LOGGER.info("rollout finished: %s", trace.to_dict())
        return trace

    def _prepare(self, action: dict[str, Any]) -> dict[str, Any]:
        """Squeeze the batch axis off every key, and smooth the arm keys if asked."""
        prepared: dict[str, Any] = {}
        for key, value in action.items():
            chunk = np.squeeze(value)
            if self.smooth_chunks and key.endswith("_arm") and chunk.ndim == 2:
                chunk = np.asarray(smooth_chunk(chunk.tolist()), dtype=chunk.dtype)
            prepared[key] = chunk
        return prepared

    def _execute_chunk(
        self, buffer: ActionChunkBuffer, chunk_index: int, trace: RolloutTrace
    ) -> bool:
        """Execute one chunk. Returns False when a guard rejected a step."""
        step_index = 0

        while not buffer.needs_refill and trace.executed_steps < self.max_steps:
            step = buffer.next_step()
            if step is None:
                break

            entry = StepTrace(chunk_index=chunk_index, step_index=step_index)
            before = self._guard_total()

            for side in (Side.LEFT, Side.RIGHT):
                arm_key, hand_key = f"{side.value}_arm", f"{side.value}_hand"

                if arm_key in step:
                    converter = self.arm_converters[side]
                    pose = converter.compose(
                        self.robot.get_tcp_pose(side),
                        np.asarray(step[arm_key], dtype=np.float64).tolist(),
                        step=step_index,
                    )
                    if pose is None:
                        LOGGER.error(
                            "chunk %s step %s: %s arm command rejected; "
                            "abandoning the rest of the chunk",
                            chunk_index, step_index, side.value,
                        )
                        return False
                    self.robot.servo_pose(side, pose)
                    entry.poses[side.value] = pose

                if hand_key in step:
                    indices = self.hand_converters[side].to_indices(
                        np.asarray(step[hand_key], dtype=np.float64).tolist()
                    )
                    self.robot.set_hand(side, indices)
                    entry.hand_indices[side.value] = indices

            entry.guards_fired = self._guard_total() - before
            trace.steps.append(entry)
            step_index += 1
            if self.log_every and trace.executed_steps % self.log_every == 0:
                LOGGER.info(
                    "step %s/%s (chunk %s, %s guard events so far)",
                    trace.executed_steps, self.max_steps, chunk_index, self._guard_total(),
                )
            self._delay()

        return True

    def _guard_total(self) -> int:
        return sum(len(converter.events) for converter in self.arm_converters.values())

    def _merged_guard_summary(self) -> dict[str, int]:
        merged: dict[str, int] = {}
        for converter in self.arm_converters.values():
            for key, value in converter.summary().items():
                merged[key] = merged.get(key, 0) + value
        return merged

    def guard_report(self) -> str:
        """Every guard event across both arms, in order."""
        lines: list[str] = []
        for side, converter in self.arm_converters.items():
            for event in converter.events:
                lines.append(f"{side.value}: {event}")
        return "\n".join(lines) if lines else "no guard fired"
