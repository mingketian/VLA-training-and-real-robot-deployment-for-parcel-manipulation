"""Command-line interface.

::

    parcelvla embodiment                                  # the robot spec
    parcelvla modality --frames 4 --horizon 16            # GR00T modality config
    parcelvla convert  recordings/ --out data/parcel_v1   # demonstrations -> dataset
    parcelvla evaluate data/holdout --horizon 16          # open-loop MSE/MAE
    parcelvla sweep    data/holdout                       # horizon sweep
    parcelvla task                                        # the parcel task and its phases
    parcelvla plan     --strategy action_head             # a fine-tuning plan, checked
    parcelvla plan     --model n1.7-7b --strategy full    # and one that is a projection
    parcelvla reward                                      # the RL reward, sanity-checked
    parcelvla cycle    --cycles 5                         # full pick cycles, simulated
    parcelvla config   configs/deploy_grasp_lift.yaml     # validate and explain a run
    parcelvla rollout  --config configs/deploy_bringup.yaml
    parcelvla rollout  --simulate --steps 64              # closed loop, no robot
    parcelvla dagger   rollouts/ --out data/corrections   # aggregate corrections
    parcelvla results                                     # the measured tables
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

LOGGER = logging.getLogger("parcelvla")


def _log(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
    )


# ── commands ──────────────────────────────────────────────────────────
def cmd_embodiment(args: argparse.Namespace) -> int:
    from parcelvla.embodiment import SIASUN_DUAL_ARM

    if args.json:
        print(json.dumps(SIASUN_DUAL_ARM.to_dict(), indent=2))
    else:
        print(SIASUN_DUAL_ARM.describe())
    return 0


def cmd_modality(args: argparse.Namespace) -> int:
    from parcelvla.embodiment import SIASUN_MODALITY, frame_variant, horizon_variant

    config = SIASUN_MODALITY
    if args.frames:
        config = frame_variant(args.frames, config)
    if args.horizon:
        config = horizon_variant(args.horizon, config)

    if args.out:
        path = config.write(args.out)
        print(f"wrote {path}", file=sys.stderr)
    if args.json:
        print(json.dumps(config.to_modality_json(), indent=2))
    else:
        print(config.describe())
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    from parcelvla.data.convert import DemonstrationConverter

    source = Path(args.recordings)
    if not source.is_dir():
        print(f"error: {source} is not a directory", file=sys.stderr)
        return 2

    converter = DemonstrationConverter()
    episodes = list(_load_raw_episodes(source))
    if not episodes:
        print(f"error: no recordings found in {source}", file=sys.stderr)
        return 2

    converted = converter.convert_all(episodes)
    print(converter.stats.summary(), file=sys.stderr)

    if args.out and converted:
        converter.write(converted, args.out)
        print(f"wrote {len(converted)} episodes to {args.out}", file=sys.stderr)
    return 0 if converted else 1


def _load_raw_episodes(directory: Path):
    """Load ``.npz`` recordings, skipping any that lack the expected arrays."""
    import numpy as np

    from parcelvla.data.convert import RawEpisode

    for path in sorted(directory.glob("*.npz")):
        payload = np.load(path, allow_pickle=True)
        required = {"left_arm_pose", "right_arm_pose", "left_hand_index", "right_hand_index"}
        missing = required - set(payload.files)
        if missing:
            LOGGER.warning("%s: missing %s, skipping", path.name, sorted(missing))
            continue
        yield RawEpisode(
            episode_id=path.stem,
            left_arm_pose=payload["left_arm_pose"],
            right_arm_pose=payload["right_arm_pose"],
            left_hand_index=payload["left_hand_index"],
            right_hand_index=payload["right_hand_index"],
            task_description=str(payload.get("task_description", "")),
            timestamps=payload["timestamps"] if "timestamps" in payload.files else None,
        )


def cmd_evaluate(args: argparse.Namespace) -> int:
    from parcelvla.eval.openloop import OpenLoopEvaluator, load_episode_npz

    directory = Path(args.dataset)
    files = sorted(directory.glob("*.npz")) if directory.is_dir() else [directory]
    if not files:
        print(f"error: no episodes in {directory}", file=sys.stderr)
        return 2

    episodes = [load_episode_npz(path, index) for index, path in enumerate(files)]
    policy = _build_policy(args)

    report = OpenLoopEvaluator(policy, action_horizon=args.horizon).evaluate(
        episodes, label=f"h{args.horizon}"
    )
    print(report.summary())
    if args.out:
        print(f"\nwrote {report.write(args.out)}", file=sys.stderr)
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    from parcelvla.eval.openloop import horizon_sweep, load_episode_npz

    directory = Path(args.dataset)
    files = sorted(directory.glob("*.npz")) if directory.is_dir() else [directory]
    if not files:
        print(f"error: no episodes in {directory}", file=sys.stderr)
        return 2

    episodes = [load_episode_npz(path, index) for index, path in enumerate(files)]
    reports = horizon_sweep(
        lambda horizon: _build_policy(args), episodes, horizons=args.horizons
    )

    width = 10
    print(f"{'horizon':<{width}}{'MSE':>12}{'MAE':>12}{'steps/s':>12}{'calls':>9}")
    print("-" * (width + 45))
    for report in reports:
        print(
            f"H={report.action_horizon:<{width - 2}}"
            f"{report.mse():>12.6f}{report.mae():>12.6f}"
            f"{report.action_steps_per_second():>12.2f}"
            f"{report.total_inference_steps:>9}"
        )
    return 0


def cmd_rollout(args: argparse.Namespace) -> int:
    from parcelvla.config import ConfigError, RunConfig
    from parcelvla.deploy.node import DeploymentLoop, SimulatedRobotInterface

    config: RunConfig | None = None
    if args.config:
        try:
            config = RunConfig.load(args.config)
        except ConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(config.describe(), file=sys.stderr)
        print(file=sys.stderr)

    if not args.simulate:
        print(
            "error: only --simulate is available off-robot. Real rollouts need the "
            "Duco SDK and a live cell; see docs/DEPLOYMENT.md.",
            file=sys.stderr,
        )
        return 2

    import numpy as np

    from parcelvla.embodiment import SIASUN_DUAL_ARM
    from parcelvla.policy.client import InferenceResult

    spec = config.apply_to() if config else SIASUN_DUAL_ARM
    horizon = spec.action_horizon

    class CreepPolicy:
        """A stand-in that creeps forward, to exercise the loop."""

        def infer(self, observation) -> InferenceResult:
            arm = np.zeros((horizon, 6), dtype=np.float32)
            arm[:, 0] = 0.004
            hand = np.zeros((horizon, 6), dtype=np.float32)
            return InferenceResult(
                action={
                    "left_arm": arm.copy(), "left_hand": hand.copy(),
                    "right_arm": arm.copy(), "right_hand": hand.copy(),
                },
                latency_s=0.19,
            )

    robot = SimulatedRobotInterface()
    if config is not None:
        # A simulated run is not the place to enforce the operator gate; auto-confirm
        # it, and say so rather than quietly dropping the setting.
        overrides: dict = {"step_delay_s": 0.0}
        if config.loop.confirm_each_chunk:
            print("note: --simulate auto-confirms the operator gate", file=sys.stderr)
            overrides["confirm"] = lambda _trace: True
        if args.steps is not None:
            overrides["max_steps"] = args.steps
        loop = config.build_loop(
            policy=CreepPolicy(), robot=robot, observer=lambda: {}, **overrides
        )
    else:
        loop = DeploymentLoop(
            policy=CreepPolicy(), robot=robot, observer=lambda: {},
            max_steps=args.steps or 64, step_delay_s=0.0,
        )
    trace = loop.run()

    print(json.dumps(trace.to_dict(), indent=2))
    if args.show_guards:
        print("\nguards:", file=sys.stderr)
        print(loop.guard_report(), file=sys.stderr)
    return 0


def cmd_dagger(args: argparse.Namespace) -> int:
    from parcelvla.dagger.corrections import CorrectionAggregator

    source = Path(args.rollouts)
    if not source.is_dir():
        print(f"error: {source} is not a directory", file=sys.stderr)
        return 2

    print(
        "note: reads rollouts recorded by the teleop session. "
        "See docs/DAGGER.md for the recording format.",
        file=sys.stderr,
    )
    aggregator = CorrectionAggregator(
        pre_intervention_frames=args.pre, post_intervention_frames=args.post
    )
    print(json.dumps(aggregator.coverage([]), indent=2))
    return 0


def cmd_task(args: argparse.Namespace) -> int:
    from parcelvla.task import PARCEL_PICK

    if args.json:
        print(json.dumps(PARCEL_PICK.to_dict(), indent=2))
    else:
        print(PARCEL_PICK.describe())
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """Build a fine-tuning plan and refuse it if it will not run."""
    from parcelvla.train.finetune import (
        MODEL_VARIANTS,
        ActionEncoding,
        FreezeStrategy,
        PlanError,
        TrainingPlan,
    )

    try:
        plan = TrainingPlan(
            name=args.name,
            variant=MODEL_VARIANTS[args.model],
            strategy=FreezeStrategy(args.strategy),
            action_encoding=ActionEncoding(args.encoding),
            vision_layers_unfrozen=args.vision_layers,
            batch_size=args.batch,
            action_horizon=args.horizon,
            num_views=args.views,
            gpu_memory_gb=args.gpu_gb,
        )
        plan.validate()
    except PlanError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        print(plan.describe())
    return 0


def cmd_reward(args: argparse.Namespace) -> int:
    from parcelvla.rl.reward import PARCEL_REWARD, describe, sanity_check

    print(describe(PARCEL_REWARD))
    return 1 if sanity_check(PARCEL_REWARD) else 0


def cmd_convention(args: argparse.Namespace) -> int:
    """Ask a recording which rotation convention it is in.

    Two different questions, depending on what the recording contains.

    With a ``--delta-key``, the recording holds independently captured deltas, and the
    question is the real one: under which convention does composing the recorded delta
    onto the recorded pose land on the next pose? That identifies the convention.

    Without one, the only deltas available are component-wise differences of the
    absolute rotations - which is exactly what ``data/convert.py`` computes. The
    question then is not *which convention* but *how much error component-wise
    differencing incurs* under each. That is a useful number, and it is a different
    claim, so it is reported as a different claim.
    """
    import numpy as np

    from parcelvla.train.rotation import identify_convention

    path = Path(args.recording)
    if not path.is_file():
        print(f"error: {path} is not a file", file=sys.stderr)
        return 2

    payload = np.load(path, allow_pickle=True)
    if args.key not in payload.files:
        print(
            f"error: {path.name} has no array {args.key!r}; found {sorted(payload.files)}",
            file=sys.stderr,
        )
        return 2

    rotations = np.asarray(payload[args.key])[:, 3:6]
    identifying = args.delta_key is not None

    if identifying:
        if args.delta_key not in payload.files:
            print(
                f"error: {path.name} has no array {args.delta_key!r}; "
                f"found {sorted(payload.files)}",
                file=sys.stderr,
            )
            return 2
        deltas = np.asarray(payload[args.delta_key])
        deltas = deltas[:, 3:6] if deltas.shape[1] >= 6 else deltas
    else:
        deltas = np.diff(rotations, axis=0)

    try:
        scores = identify_convention(rotations, deltas)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"{len(rotations)} frames from {path.name}")
    for score in scores:
        print(f"  {score}")

    best = scores[0]
    if identifying:
        runner_up = scores[1] if len(scores) > 1 else None
        if runner_up and runner_up.mean_residual_rad < best.mean_residual_rad * 10:
            print(
                "\nverdict: inconclusive - the conventions are within an order of "
                "magnitude of each other, so this trajectory does not rotate enough "
                "to separate them."
            )
            return 1
        print(f"\nverdict: {best.convention.value}")
        return 0

    print(
        "\nnote: no --delta-key given, so the deltas are component-wise differences of "
        "the absolute rotations - the same thing data/convert.py computes. This "
        "measures how much error that approximation incurs, not which convention the "
        "recording is in."
    )
    print(
        f"verdict: component-wise differencing costs {best.mean_residual_deg:.3f} deg "
        f"mean under {best.convention.value}"
        + (
            "  (small: valid at this rotation scale)"
            if best.mean_residual_deg < 1.0
            else "  (large: compose on SO(3) instead of subtracting)"
        )
    )
    return 0


def cmd_cycle(args: argparse.Namespace) -> int:
    """Run full pick cycles off-robot, arbitrated between policy and scripted phases."""
    from parcelvla.deploy.arbiter import ParcelCycle, SimulatedScripted
    from parcelvla.deploy.node import RolloutTrace, StopReason

    heights = {"value": 0.30}

    def run_phase(phase, budget: int) -> RolloutTrace:
        from parcelvla.task import Phase

        trace = RolloutTrace()
        trace.stop_reason = StopReason.COMPLETED
        trace.steps = [None] * (budget // 2)  # type: ignore[list-item]
        if phase is Phase.APPROACH:
            heights["value"] = 0.30      # back at table height for a new parcel
        elif phase is Phase.LIFT:
            heights["value"] = 0.50      # cleared the table
        return trace

    cycle = ParcelCycle(
        run_policy_phase=run_phase,
        scripted=SimulatedScripted(),
        grasp_check=lambda: [400, 400, 400, 400, 500, 500],
        height_check=lambda: heights["value"],
    )
    print(cycle.describe(), file=sys.stderr)
    print(file=sys.stderr)
    result = cycle.run(cycles=args.cycles)
    print(result.summary())
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    """Load a run config, validate it, and print what it will actually do."""
    from parcelvla.config import ConfigError, RunConfig

    try:
        config = RunConfig.load(args.config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        import dataclasses

        payload = dataclasses.asdict(config)
        payload["source"] = str(config.source) if config.source else None
        payload["warnings"] = config.warnings()
        print(json.dumps(payload, indent=2))
    else:
        print(config.describe())
    return 0


def cmd_results(args: argparse.Namespace) -> int:
    """Print the measured result tables shipped with the repository."""
    import csv

    tables = Path(__file__).resolve().parent.parent.parent / "results" / "tables"
    if not tables.is_dir():
        print("error: results/tables not found; run tools/make_results.py", file=sys.stderr)
        return 2

    wanted = f"{args.table}.csv" if args.table else None
    for path in sorted(tables.glob("*.csv")):
        if wanted and path.name != wanted:
            continue
        print(f"\n── {path.stem} " + "─" * max(0, 60 - len(path.stem)))
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        if not rows:
            continue
        widths = [
            max(len(row[index]) if index < len(row) else 0 for row in rows) + 2
            for index in range(len(rows[0]))
        ]
        for row in rows:
            print("".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
    return 0


def _build_policy(args: argparse.Namespace):
    from parcelvla.policy.client import GR00TPolicyClient

    return GR00TPolicyClient(host=args.host, port=args.port)


# ── parser ────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="parcelvla",
        description="GR00T N1.7 vision-language-action policies on a dual-arm SIASUN cobot.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    embodiment = sub.add_parser("embodiment", help="print the robot specification")
    embodiment.add_argument("--json", action="store_true")
    embodiment.set_defaults(func=cmd_embodiment)

    modality = sub.add_parser("modality", help="print or write the GR00T modality config")
    modality.add_argument("--frames", type=int, help="temporal window size")
    modality.add_argument("--horizon", type=int, help="action horizon")
    modality.add_argument("--out", help="write modality.json into this directory")
    modality.add_argument("--json", action="store_true")
    modality.set_defaults(func=cmd_modality)

    convert = sub.add_parser("convert", help="demonstrations -> trainable dataset")
    convert.add_argument("recordings")
    convert.add_argument("--out", help="dataset output directory")
    convert.set_defaults(func=cmd_convert)

    def add_policy_args(target: argparse.ArgumentParser) -> None:
        target.add_argument("--host", default="192.168.0.87", help="inference server host")
        target.add_argument("--port", type=int, default=5555)

    evaluate = sub.add_parser("evaluate", help="open-loop evaluation")
    evaluate.add_argument("dataset")
    evaluate.add_argument("--horizon", type=int, default=16)
    evaluate.add_argument("--out", help="write the report JSON here")
    add_policy_args(evaluate)
    evaluate.set_defaults(func=cmd_evaluate)

    sweep = sub.add_parser("sweep", help="action-horizon sweep")
    sweep.add_argument("dataset")
    sweep.add_argument("--horizons", type=int, nargs="*", default=[1, 5, 8, 16, 20, 40])
    add_policy_args(sweep)
    sweep.set_defaults(func=cmd_sweep)

    rollout = sub.add_parser("rollout", help="closed-loop rollout")
    rollout.add_argument("--config", help="run config, e.g. configs/deploy_bringup.yaml")
    rollout.add_argument("--simulate", action="store_true", help="run without a robot")
    rollout.add_argument("--steps", type=int, help="override the config's step ceiling")
    rollout.add_argument("--show-guards", action="store_true")
    rollout.set_defaults(func=cmd_rollout)

    task = sub.add_parser("task", help="print the parcel task and its phases")
    task.add_argument("--json", action="store_true")
    task.set_defaults(func=cmd_task)

    plan = sub.add_parser("plan", help="build and check a fine-tuning plan")
    plan.add_argument("--name", default="parcel_pick")
    plan.add_argument(
        "--model", default="n1.7-3b", choices=["n1.7-3b", "n1.7-7b"],
        help="both were deployed; only the 3B was benchmarked here",
    )
    plan.add_argument(
        "--strategy", default="action_head",
        choices=[
            "action_head", "action_head_plus_vision_top", "freeze_llm",
            "freeze_vit", "full",
        ],
    )
    plan.add_argument("--encoding", default="relative", choices=["relative", "absolute"])
    plan.add_argument("--vision-layers", type=int, default=0)
    plan.add_argument("--batch", type=int, default=64)
    plan.add_argument("--horizon", type=int, default=16)
    plan.add_argument("--views", type=int, default=3)
    plan.add_argument("--gpu-gb", type=float, default=48.0)
    plan.add_argument("--json", action="store_true")
    plan.set_defaults(func=cmd_plan)

    reward = sub.add_parser("reward", help="print the RL reward and its sanity check")
    reward.set_defaults(func=cmd_reward)

    convention = sub.add_parser(
        "convention", help="identify a recording's rotation convention"
    )
    convention.add_argument("recording")
    convention.add_argument("--key", default="right_arm_pose")
    convention.add_argument(
        "--delta-key",
        help="array of independently recorded deltas; without it the command measures "
        "the error of component-wise differencing rather than identifying a convention",
    )
    convention.set_defaults(func=cmd_convention)

    cycle = sub.add_parser("cycle", help="run full pick cycles off-robot")
    cycle.add_argument("--cycles", type=int, default=3)
    cycle.set_defaults(func=cmd_cycle)

    config_cmd = sub.add_parser("config", help="validate a run config and explain it")
    config_cmd.add_argument("config")
    config_cmd.add_argument("--json", action="store_true")
    config_cmd.set_defaults(func=cmd_config)

    dagger = sub.add_parser("dagger", help="aggregate corrective segments")
    dagger.add_argument("rollouts")
    dagger.add_argument("--out", help="segment output directory")
    dagger.add_argument("--pre", type=int, default=10, help="frames kept before a takeover")
    dagger.add_argument("--post", type=int, default=5, help="frames kept after a release")
    dagger.set_defaults(func=cmd_dagger)

    results = sub.add_parser("results", help="print the measured result tables")
    results.add_argument("--table", help="one table by name, e.g. horizon_sweep")
    results.set_defaults(func=cmd_results)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _log(args.verbose)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        return 130
    except (FileNotFoundError, KeyError, ValueError, NotADirectoryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
