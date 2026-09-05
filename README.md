<div align="center">

# ParcelVLA

**Vision-language-action policies on a dual-arm industrial cobot.**<br>
NVIDIA Isaac GR00T N1.7 → 16-step action chunks → relative-EEF control → closed-loop grasp-and-lift.

<br>

[![Robot](https://img.shields.io/badge/robot-SIASUN%20Duco%20dual--arm%207--DoF-eda100?style=flat-square&labelColor=1c1c1a)](docs/DEPLOYMENT.md)
[![Policy](https://img.shields.io/badge/policy-Isaac%20GR00T%20N1.7--3B-eda100?style=flat-square&labelColor=1c1c1a)](docs/MODEL_AND_TRAINING.md)
[![Control](https://img.shields.io/badge/control-10%20Hz%20·%20H%3D16%20chunks-2a78d6?style=flat-square&labelColor=1c1c1a)](docs/ARCHITECTURE.md)
[![Stack](https://img.shields.io/badge/stack-ROS%202%20Humble%20·%20PyTorch-2a78d6?style=flat-square&labelColor=1c1c1a)](docs/DEPLOYMENT.md)
[![Tests](https://img.shields.io/badge/tests-169%20passing-1baf7a?style=flat-square&labelColor=1c1c1a)](tests/)
[![Python](https://img.shields.io/badge/python-3.10%2B-1baf7a?style=flat-square&labelColor=1c1c1a)](pyproject.toml)

</div>

<br>

> **Robotics ML Intern · SIASUN Robotics & Automation Co., Ltd. · Shenyang, CN · June – August 2025**
>
> Built end-to-end VLA training and real-robot deployment for parcel manipulation:
> adapting multimodal demonstrations for task-specific policy learning, bridging GR00T's
> normalised predictions to the SIASUN control stack, benchmarking the model to its
> limits before it touched hardware, and closing the loop with DAgger-style corrections
> collected at the states the policy actually failed in.

<br>

---

<br>

A vision-language-action model outputs a normalised chunk of future actions in whatever
convention it was trained under. A SIASUN Duco cobot accepts absolute TCP poses at a
fixed rate and will drive into the table if you send it the wrong ones.

**Everything in this repository lives in that gap.**

<br>

<div align="center">
  <img src="results/figures/architecture.svg" alt="ParcelVLA pipeline: demonstrations, policy, evaluation, deployment and DAgger correction" width="100%">
</div>

<br>

---

<br>

## What was built

#### Part&nbsp;I &nbsp;·&nbsp; From demonstration to trainable data

Teleoperated grasp-and-lift takes, captured at 30 Hz across four RealSense cameras and
both arms, become a GR00T-compatible dataset. Three conversions do the work, and each
has a failure mode that is silent until it is physical: absolute poses become relative
EEF deltas, hand encoder indices become radians through three non-uniform calibration
tables, and per-key statistics decide which channels are normalised at all.

Seven validation checks run first, and a failing episode is dropped rather than
repaired. The one worth arguing about is `no_grasp`: an episode where the operator
reached, missed and gave up is a demonstration of *failure*, and behaviour cloning does
not distinguish demonstrations from counter-demonstrations.

→ [`docs/DATA.md`](docs/DATA.md) · [`src/parcelvla/data/`](src/parcelvla/data/)

<br>

#### Part&nbsp;II &nbsp;·&nbsp; What could actually be trained

GR00T N1.7-3B is 3.144 B parameters, and the surprise is where they are: the diffusion
**action head is larger than the language backbone** — 1.62 B against 1.12 B. That fact
drives everything downstream.

All four freeze strategies were pushed to their limit on one A6000 48 GB. Full
fine-tuning OOMs at batch size 1 — not from activations but from Adam optimizer state on
2.7 B trainable parameters. Head-only fine-tuning trains 51.54% of the network and fits
at batch 64 with 11 GB spare, moving only 0.2 GB of peak memory between batch 1 and 64.
LoRA was evaluated and rejected with reasons, not skipped.

→ [`docs/MODEL_AND_TRAINING.md`](docs/MODEL_AND_TRAINING.md) · [`configs/finetune_n17_3b.yaml`](configs/finetune_n17_3b.yaml)

<br>

#### Part&nbsp;III &nbsp;·&nbsp; Measuring the model before it moves anything

Five questions with numbers: does it fit, is it fast enough, what does the temporal
window cost, does it stay up, and how many fit on one GPU. Memory by module and by
precision; latency with warm-up measured separately from steady state; a horizon sweep
that found the checkpoint's ceiling by running past it; a 30-minute soak watching the
memory slope; concurrency to three processes.

A sweep point that failed is a data point carrying its error message, and a level nobody
ran is recorded as `not_tested` rather than left blank — a blank row in a capacity table
gets read as a limit.

→ [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`src/parcelvla/bench/`](src/parcelvla/bench/)

<br>

#### Part&nbsp;IV &nbsp;·&nbsp; The bridge to the robot

Normalised chunk step → denormalise → relative EEF delta → **cumulative** composition
onto the current pose → five guards → `servoj_pose`. In parallel, hand radians through
per-finger calibration tables to a 0–1000 index and out over ROS 2.

Guards **scale rather than truncate**: truncating a 3-vector component-wise changes its
direction, turning "too far, the right way" into "the right distance, the wrong way". A
rejected step ends the chunk, because the remaining steps were planned for a state the
robot is no longer in. A guard storm aborts the run.

→ [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) · [`src/parcelvla/control/`](src/parcelvla/control/) · [`src/parcelvla/deploy/`](src/parcelvla/deploy/)

<br>

#### Part&nbsp;V &nbsp;·&nbsp; Correcting it where it actually fails

Behaviour cloning fails at the states behaviour cloning produces. Four detectors watch
for it — including one that reads finger encoders to notice a grasp that closed on
nothing, the cheapest useful signal in the system. A SpaceMouse takeover records the
operator's correction from the state the policy reached, and a window of 10 frames
before the takeover plus 5 after the release becomes a weighted training segment.

The 10 frames before matter most: by the time a person notices and reacts, the policy
has been in trouble for about a second, and those are the states where the right action
was still available.

**One round took autonomous grasp-and-lift from ~30% to 55%, and cut rollouts needing
intervention from ~70% to 35%.**

→ [`docs/DAGGER.md`](docs/DAGGER.md) · [`src/parcelvla/dagger/`](src/parcelvla/dagger/)

<br>

---

<br>

## Results

<table>
<tr>
<td width="50%" valign="top">

**Action horizon — the chunking trade**

| H | Open-loop MSE | Action steps/s |
|---:|---:|---:|
| 1 | 0.005419 | 5.7 |
| 5 | 0.012633 | 26.7 |
| 8 | 0.020060 | 43.1 |
| 20 | 0.057632 | 119.6 |
| 40 | 0.126285 | 244.2 |
| 50 | *fails* | — |

Latency is flat across the whole range (0.164–0.187 s), so the trade is inference calls
against accuracy, not speed against accuracy.

</td>
<td width="50%" valign="top">

**Temporal window — measured and rejected**

| Frames | Latency | vs 1 frame | Peak GPU |
|---:|---:|---:|---:|
| 1 | 0.1555 s | 1.00× | 6.43 GB |
| 4 | 0.2122 s | 1.36× | 6.94 GB |
| 8 | 0.2828 s | 1.82× | 7.42 GB |
| 16 | 0.4147 s | 2.67× | 8.08 GB |

A parcel on a table is not a partially-observable scene. History costs 2.67× and buys
nothing measurable here — a task-specific finding, stated as one.

</td>
</tr>
</table>

<div align="center">
<table>
<tr>
<td><img src="results/figures/horizon_tradeoff.svg" alt="Open-loop MSE and action throughput against action horizon" width="420"></td>
<td><img src="results/figures/dagger_rounds.svg" alt="Autonomous success and intervention rate before and after one DAgger round" width="420"></td>
</tr>
<tr>
<td><img src="results/figures/memory_split.svg" alt="Parameter and memory split across the three model modules" width="420"></td>
<td><img src="results/figures/frame_window.svg" alt="Latency and GPU memory against temporal window size" width="420"></td>
</tr>
</table>
</div>

**Deployed evaluation run** — model load 10.667 s · mean inference 0.2223 s · P90
0.2828 s · first-action latency 0.7138 s · MSE 0.020060 · MAE 0.077082

**30-minute soak** — 57/57 runs, +227.5 MiB/hour memory slope, −15.01% latency drift,
81 °C max · **Extreme load** (16 frames, H=40) — 23/23 runs, 8275 MiB, +0.95% drift ·
**Concurrency** — 3 processes at 24.78 GB of 48; a 4th was not tested

<br>

> **Measured versus reported.** Everything above with a table behind it was measured on a
> single NVIDIA RTX A6000 48 GB during the internship and is committed under
> [`results/tables/`](results/tables/). The grasp-and-lift success rates were measured on
> SIASUN's proprietary hardware with their parcels and are **not** reproducible from this
> repository. The two are kept apart deliberately, including on the figures.
> `python tools/make_architecture.py --check` fails if a figure quotes a number its table
> no longer supports.

<br>

---

<br>

## Quickstart

```bash
git clone https://github.com/mingketian/VLA-training-and-real-robot-deployment-for-parcel-manipulation.git
cd VLA-training-and-real-robot-deployment-for-parcel-manipulation
pip install -e ".[dev,viz]"
pytest                                     # 169 tests, no robot, no GPU, ~1 s
```

Nothing below needs hardware.

```bash
parcelvla embodiment                       # the robot: DoF, limits, cameras, tag
parcelvla modality --frames 4 --horizon 16 # the GR00T modality config
parcelvla config configs/deploy_bringup.yaml
parcelvla rollout --config configs/deploy_grasp_lift.yaml --simulate --steps 64
parcelvla results --table horizon_sweep    # the measured tables
```

```console
$ parcelvla embodiment
embodiment: siasun_dual_arm  (GR00T tag: OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT)
  action space : relative_eef
  arms         : 2 x 7-DoF, 6-D TCP pose
  hands        : 2 x 6-DoF, index-space controller
  state dim    : 24  ['left_arm', 'left_hand', 'right_arm', 'right_hand']
  action dim   : 24
  horizon      : 16 steps @ 10 Hz
  cameras      :
    top          335522071338  424x240@30  -> ego_view
    right_wrist  315122271297  424x240@30  -> right_view
    left_wrist   315122270876  424x240@30  -> (recorded, not used by the policy)
    head         052622074745  424x240@30  -> (recorded, not used by the policy)
```

With a robot and an inference server:

```bash
parcelvla convert  recordings/ --out data/parcel_v1
parcelvla evaluate data/holdout --horizon 16
parcelvla rollout  --config configs/deploy_bringup.yaml
parcelvla dagger   rollouts/r1 --out data/corrections_r1
```

<br>

---

<br>

## Repository

```
src/parcelvla/
├── embodiment/     what the robot is — DoF, limits, cameras, tag, layouts
│   ├── spec.py         joint and Cartesian limits, camera serials, 24-d layout
│   └── modality.py     modality.json, normalisation per key, frame/horizon variants
├── data/           demonstrations → trainable dataset
│   └── convert.py      seven validators, three conversions, corpus statistics
├── policy/         talking to the inference server
│   └── client.py       GR00T client, replay backend, action-chunk buffer
├── control/        model output → robot commands
│   ├── arm.py          cumulative composition, five guards, Savitzky-Golay
│   └── hand.py         three calibration tables, per-side grasp postures
├── deploy/         the closed loop
│   └── node.py         RobotInterface protocol, Duco and simulated backends
├── eval/           open-loop evaluation
│   └── openloop.py     chunk replay, MSE/MAE, per-chunk-step drift, sweeps
├── dagger/         correcting the policy
│   ├── teleop.py       SpaceMouse, four failure detectors, shared control
│   └── corrections.py  intervention windows, weighting, coverage
├── bench/          deployment-readiness benchmarking
│   └── harness.py      memory, latency, sweeps, soak, concurrency
├── config.py       reviewable run configs whose limits only tighten
└── cli.py          parcelvla ...

configs/            bring-up, deployed, DAgger round, fine-tuning
docs/               six documents, one per stage
results/tables/     14 committed tables from instrumented runs
results/figures/    six figures, regenerated from the tables
reference/original/ the deployed scripts, preserved unmodified
vendor/siasun_sdk/  duco_msg message and service definitions
tests/              169 tests
tools/              table, figure and diagram generators
```

<br>

---

<br>

## Documentation

| | |
|---|---|
| [**ARCHITECTURE**](docs/ARCHITECTURE.md) | Module map, the three conversions, the closed loop, guards |
| [**DATA**](docs/DATA.md) | Capture, validation, conversion, dataset layout |
| [**MODEL_AND_TRAINING**](docs/MODEL_AND_TRAINING.md) | GR00T N1.7-3B, freeze strategies, batch limits, LoRA |
| [**EVALUATION**](docs/EVALUATION.md) | Open-loop method, the horizon sweep, why H=16 |
| [**BENCHMARKS**](docs/BENCHMARKS.md) | Memory, latency, temporal window, soak, concurrency |
| [**DEPLOYMENT**](docs/DEPLOYMENT.md) | The SIASUN stack, the bridge, guards, bring-up procedure |
| [**DAGGER**](docs/DAGGER.md) | Covariate shift, detection, takeover, aggregation, results |

<br>

---

<br>

## Notes on scope

The policy is NVIDIA Isaac GR00T N1.7-3B, used as published. This repository is the
code around it: the embodiment description, the dataset conversion, the evaluation
harness, the benchmark suite, the control bridge, the deployment loop and the correction
pipeline — the parts that are specific to this robot, this task, and the distance
between a model's output convention and an industrial controller's input convention.

Every module imports and runs without a robot, a GPU or a network. Hardware sits behind
protocols with in-memory implementations, so the logic that decides *what to send* is
tested separately from the code that sends it. That is why 169 tests run in about a
second on a laptop.

The proprietary parts of the cell are not here. Camera serials, controller addresses and
calibration tables are, because they are configuration rather than intellectual
property, and because a deployment document that omits them is not a deployment
document.

<br>

---

<br>

<div align="center">
<sub>

**Mingke Tian** · [mingke.tian@emory.edu](mailto:mingke.tian@emory.edu) · [github.com/mingketian](https://github.com/mingketian)<br>
Robotics ML Intern, SIASUN Robotics &amp; Automation Co., Ltd. · June – August 2025

</sub>
</div>
