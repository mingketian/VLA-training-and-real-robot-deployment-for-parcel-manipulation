<div align="center">

<img src="assets/platform/render.jpg" alt="Wireframe render of the SIASUN Songyi humanoid upper body" width="100%">

<br><br>

# ParcelVLA

### Vision-language-action policies on a SIASUN humanoid

NVIDIA Isaac GR00T N1.7 → 7-DoF task policy → relative-EEF control → closed-loop parcel picking → DAgger + residual RL

<br>

[![Robot](https://img.shields.io/badge/robot-SIASUN%20Songyi%20Agile%20humanoid-5b4fd1?style=for-the-badge&labelColor=14131a)](docs/TASK.md)
[![Policy](https://img.shields.io/badge/policy-Isaac%20GR00T%20N1.7--3B%20%2F%207B-5b4fd1?style=for-the-badge&labelColor=14131a)](docs/MODEL_AND_TRAINING.md)

[![Control](https://img.shields.io/badge/control-10%20Hz%20·%20H%3D16-0d857c?style=flat-square&labelColor=14131a)](docs/ARCHITECTURE.md)
[![Stack](https://img.shields.io/badge/stack-ROS%202%20Humble%20·%20PyTorch-0d857c?style=flat-square&labelColor=14131a)](docs/DEPLOYMENT.md)
[![Action](https://img.shields.io/badge/action-7--d%20·%206%20EEF%20%2B%201%20gripper-9a6a05?style=flat-square&labelColor=14131a)](docs/TASK.md)
[![Tests](https://img.shields.io/badge/tests-351%20passing-a12f52?style=flat-square&labelColor=14131a)](tests/)
[![Python](https://img.shields.io/badge/python-3.10%2B-a12f52?style=flat-square&labelColor=14131a)](pyproject.toml)

</div>

<br>

> ### Robotics ML Intern · SIASUN Robotics &amp; Automation Co., Ltd.
> **Shenyang, CN · June – August 2025**
>
> End-to-end VLA training and real-robot deployment for parcel manipulation on a SIASUN
> Songyi (松羿) Agile humanoid: deploying GR00T N1.7 at **3B and 7B**, benchmarking the
> 3B to its limits before it touched hardware, fine-tuning it for a task-specific 7-DoF
> action space, bridging its normalised predictions to the SIASUN control stack, and
> closing the loop with DAgger corrections and a bounded residual RL layer.

<br>

---

<br>

<div align="center">

## A model's output convention is not a robot's input convention

</div>

A vision-language-action model emits a **normalised chunk of future actions** in whatever
convention it was trained under. A SIASUN Duco arm accepts **absolute TCP poses** at a
fixed rate, and will drive into the table if you send it the wrong ones.

<div align="center"><b>Everything in this repository lives in that gap.</b></div>

<br>

---

<br>

## The task

Bagged express parcels arrive on a table. The robot picks them up one at a time and drops
them into a crate. The policy owns three phases of the six-phase cycle; the rest is
scripted, because carrying a held object between two fixed poses has no perception in it
to learn.

<table>
<tr>
<td width="33.3%"><img src="assets/platform/home_pose.jpg" alt="The humanoid at its standard start pose, arms clear of the table" width="100%"></td>
<td width="33.3%"><img src="assets/platform/workcell.jpg" alt="The right hand reaching toward a bagged parcel on the table, crate at the left" width="100%"></td>
<td width="33.3%"><img src="assets/platform/grasp_lift.jpg" alt="The dexterous hand holding the parcel above the blue crate" width="100%"></td>
</tr>
<tr>
<td align="center"><sub><b>HOME</b> · scripted<br>every cycle starts here</sub></td>
<td align="center"><sub><b>APPROACH → GRASP</b> · policy<br>where the parcel <i>is</i></sub></td>
<td align="center"><sub><b>LIFT</b> · policy → hand-off<br>then scripted to the crate</sub></td>
</tr>
</table>

**The policy holds a real arm for at most 13 seconds per parcel**, always starting from
the same home pose, always ending with the arm high and clear. That bound is what makes
an unattended run defensible at a 55% success rate.

→ [`docs/TASK.md`](docs/TASK.md)

<br>

---

<br>

<div align="center">
  <img src="results/figures/architecture.svg" alt="ParcelVLA pipeline: demonstrations, task and policy, evaluation, deployment, arbitration, and correction with reinforcement learning" width="100%">
</div>

<br>

---

<br>

## The work, in the order it happened

#### Stage&nbsp;I &nbsp;·&nbsp; Characterise the model before trusting it

Five questions answered with numbers: does it fit, is it fast enough, what does the
temporal window cost, does it stay up, how many fit on one GPU. Memory by module and by
precision; latency with warm-up measured separately from steady state; a horizon sweep
that found the checkpoint's ceiling by running past it; a 30-minute soak watching the
memory slope; concurrency to three processes.

The surprise is where the parameters are: the diffusion **action head (1.62 B) is larger
than the language backbone (1.12 B)**, and that single fact drives every training
decision downstream.

A sweep point that failed is a data point carrying its error message; a level nobody ran
is recorded as `not_tested` rather than left blank — *a blank row in a capacity table
gets read as a limit.*

→ [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`src/parcelvla/bench/`](src/parcelvla/bench/)

<br>

#### Stage&nbsp;II &nbsp;·&nbsp; Fine-tune it for one task

The task collapses the robot's 24-dimensional capability into a **7-dimensional action
space** — six for the right arm's end effector, one for the middle finger, 0–82°. Every
extra dimension is one the model must learn to hold still.

All four freeze strategies were pushed to their limit on one A6000 48 GB. Full
fine-tuning OOMs at batch size 1 — **not from activations but from Adam optimizer state**
on 2.7 B trainable parameters, because a trainable parameter costs 16 bytes and a frozen
one costs 2. Head-only training fits at batch 64 with 11 GB spare, and moves peak memory
by 0.2 GB between batch 1 and batch 64. LoRA was evaluated and rejected with reasons.

`parcelvla plan` refuses a plan that will not run, and says why. Both the 3B and 7B
checkpoints were deployed; only the 3B was instrumented, so the planner carries both and
**refuses to price a partial freeze on the 7B** rather than assuming the 3B's module
ratio carries over.

→ [`docs/MODEL_AND_TRAINING.md`](docs/MODEL_AND_TRAINING.md) · [`configs/finetune_n17_3b.yaml`](configs/finetune_n17_3b.yaml)

<br>

#### Stage&nbsp;III &nbsp;·&nbsp; Turn demonstrations into something trainable

Teleoperated takes at 30 Hz across three policy views become a GR00T-compatible dataset.
Seven validators run first — the one worth arguing about is `no_grasp`, because an
episode where the operator reached, missed and gave up is a demonstration of *failure*,
and behaviour cloning does not distinguish demonstrations from counter-demonstrations.

Three conversions, each with a failure mode that stays silent until it is physical:
absolute poses become relative EEF deltas; hand encoder indices become radians through
three non-uniform calibration tables, **one of which runs backwards**; and per-key
statistics decide which channels are normalised at all.

The open question in the brief — *is `(rx, ry, rz)` a rotation vector or Euler angles?* —
is answered from the data rather than guessed. Both are three floats in radians and they
agree near the identity, which is the worst possible failure mode. `parcelvla convention`
replays a trajectory under each and ranks them by composition residual.

→ [`docs/DATA.md`](docs/DATA.md) · [`docs/EVALUATION.md`](docs/EVALUATION.md)

<br>

#### Stage&nbsp;IV &nbsp;·&nbsp; Put it on the robot

Normalised chunk step → denormalise → relative EEF delta → **cumulative** composition
onto the current pose → five guards → `servoj_pose`. In parallel, hand radians through
the calibration tables to a 0–1000 index and out over ROS 2.

Guards **scale rather than truncate**: truncating a 3-vector component-wise changes its
direction, turning "too far, the right way" into "the right distance, the wrong way". A
rejected step ends the chunk, because the remaining steps were planned for a state the
robot is no longer in.

A phase machine arbitrates between the policy and a scripted controller, and reads the
finger encoders *before* the lift — an empty grasp caught there costs nothing, and
discovered at the crate costs the whole cycle.

→ [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) · [`src/parcelvla/control/`](src/parcelvla/control/) · [`src/parcelvla/deploy/`](src/parcelvla/deploy/)

<br>

#### Stage&nbsp;V &nbsp;·&nbsp; Correct it, then optimise it

Behaviour cloning fails at the states behaviour cloning produces. Four detectors watch
for it, including one that reads finger encoders to notice a grasp that closed on
nothing — the cheapest useful signal in the system. A SpaceMouse takeover records the
operator's correction from the state the policy actually reached; a window of 10 frames
before the takeover plus 5 after the release becomes a weighted training segment.

**One DAgger round took autonomous grasp-and-lift from ~30% to 55%, and cut rollouts
needing intervention from ~70% to 35%.**

On top of that, a **bounded residual RL layer**: the VLA stays frozen, and 49 parameters
learn a correction confined to ±8 mm and ±3°. An untrained residual returns the base
policy exactly, the guards are untouched, and a round that does not beat the incumbent is
discarded. The reward's own sanity check caught a stalling incentive in its first draft.

→ [`docs/DAGGER.md`](docs/DAGGER.md) · [`docs/RL.md`](docs/RL.md)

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

Latency is flat across the whole range (0.164–0.187 s), so the trade is **inference calls
against accuracy**, not speed against accuracy.

</td>
<td width="50%" valign="top">

**What fits on one 48 GB card**

| Strategy | Trainable | Max batch |
|---|---:|---:|
| Action head | 51.5% | **64** |
| + ViT | 64.5% | 16 |
| + LLM | 87.1% | — |
| Full | 100% | — |

A trainable parameter costs 16 bytes; a frozen one costs 2. **What** you unfreeze
dominates every other training decision.

</td>
</tr>
</table>

<div align="center">
<table>
<tr>
<td><img src="results/figures/horizon_tradeoff.svg" alt="Open-loop MSE and action throughput against action horizon" width="430"></td>
<td><img src="results/figures/dagger_rounds.svg" alt="Autonomous success and intervention rate before and after one DAgger round" width="430"></td>
</tr>
<tr>
<td><img src="results/figures/freeze_strategies.svg" alt="Peak training memory and trainable parameters for four freeze strategies" width="430"></td>
<td><img src="results/figures/memory_split.svg" alt="Parameter and memory split across the three model modules" width="430"></td>
</tr>
</table>
</div>

**Deployed evaluation** — model load 10.667 s · mean inference 0.2223 s · P90 0.2828 s ·
first-action latency 0.7138 s · MSE 0.020060 · MAE 0.077082

**30-minute soak** — 57/57 runs, +227.5 MiB/hour memory slope, −15.01% latency drift,
81 °C max · **Extreme load** (16 frames, H=40) — 23/23 runs, 8275 MiB, +0.95% drift ·
**Concurrency** — 3 processes at 24.78 GB of 48; a 4th was not tested

<br>

> **Measured, reported, and designed — three different things, kept apart.**
>
> Everything with a table behind it was measured on a single NVIDIA RTX A6000 48 GB during
> the internship and is committed under [`results/tables/`](results/tables/).
> The grasp-and-lift success rates were measured on SIASUN's proprietary hardware with
> their parcels and are **not** reproducible here.
> The residual RL layer is implemented and tested but **no closed-loop RL success rates
> are claimed**, because none were measured.
>
> `python tools/make_architecture.py --check` fails the build if a figure quotes a number
> its table no longer supports, and [`docs/COVERAGE.md`](docs/COVERAGE.md) maps every item
> in the source material to where it lives — **including the ones that were never
> measured**, so an absence never has to be reverse-engineered.

<br>

---

<br>

## Quickstart

```bash
git clone https://github.com/mingketian/VLA-training-and-real-robot-deployment-for-parcel-manipulation.git
cd VLA-training-and-real-robot-deployment-for-parcel-manipulation
pip install -e ".[dev,viz]"
pytest                                     # 351 tests, no robot, no GPU, ~1 s
```

Nothing below needs hardware.

```bash
parcelvla embodiment                       # the robot: arms, hands, waist, base, cameras
parcelvla task                             # the phases, the budgets, who drives each
parcelvla plan --strategy full --batch 1   # a plan that will not run, and why
parcelvla plan --model n1.7-7b --strategy full   # and one that is only a projection
parcelvla reward                           # the RL reward, sanity-checked
parcelvla cycle --cycles 5                 # full pick cycles, arbitrated
parcelvla rollout --config configs/deploy_grasp_lift.yaml --simulate --steps 64
parcelvla results --table horizon_sweep    # the measured tables
```

```console
$ parcelvla task
task: parcel_pick
  instruction  : "pick up the parcel and lift it"
  manipulator  : right arm
  action dim   : 7  (6 EEF + 1 gripper)
  gripper      : middle finger, 0-82 deg
  views        : head_view, right_view, ego_view
  loss gate    : < 0.01
  phases       :
    home      scripted  <=  20 steps ( 2.0s)  exits when a parcel is present ...
    approach  policy    <=  60 steps ( 6.0s)  exits when the hand is within grasp range
    grasp     policy    <=  30 steps ( 3.0s)  exits when the finger encoders report a seated closure
    lift      policy    <=  40 steps ( 4.0s)  exits when the TCP clears the table by the lift margin
    place     scripted  <=  80 steps ( 8.0s)  scripted movej2 to the crate, then release
    return    scripted  <=  60 steps ( 6.0s)  scripted movej2 back to the home pose
  policy is in control for at most 13.0s per parcel
```

With a robot and an inference server:

```bash
parcelvla convert    recordings/ --out data/parcel_v1
parcelvla convention recordings/ep_0001.npz     # rotvec or Euler? ask the data
parcelvla evaluate   data/holdout --horizon 16
parcelvla rollout    --config configs/deploy_bringup.yaml
parcelvla dagger     rollouts/r1 --out data/corrections_r1
```

<br>

---

<br>

## Repository

```
src/parcelvla/
├── embodiment/     what the robot is — arms, hands, waist, base, cameras, tag
│   ├── spec.py         joint and Cartesian limits, 24-d layout, held waist, parked base
│   └── modality.py     modality.json, normalisation per key, frame/horizon variants
├── task/           what it is doing — phases, action space, the hand-off
│   └── parcel_pick.py  6 phases, 7-d action, encoder grasp check, phase machine
├── data/           demonstrations → trainable dataset
│   └── convert.py      seven validators, three conversions, corpus statistics
├── train/          fine-tune planning, and the convention question
│   ├── finetune.py     freeze strategies, a 16-bytes/param memory model, loss gate
│   └── rotation.py     rotvec / Euler, and identifying which one a recording uses
├── policy/         talking to the inference server
│   └── client.py       GR00T client, replay backend, action-chunk buffer
├── control/        model output → robot commands
│   ├── arm.py          cumulative composition, five guards, Savitzky-Golay
│   └── hand.py         three calibration tables, per-side grasp postures
├── deploy/         the closed loop, and who is driving
│   ├── node.py         RobotInterface protocol, Duco and simulated backends
│   └── arbiter.py      policy ↔ scripted arbitration, cycle outcomes
├── eval/           open-loop evaluation
│   └── openloop.py     chunk replay, MSE/MAE, per-chunk-step drift, sweeps
├── teleop/         human-in-the-loop control
│   └── spacemouse.py   6-DoF device, deadzone rescaling, shared authority, sessions
├── dagger/         correcting the policy
│   ├── teleop.py       four failure detectors
│   └── corrections.py  intervention windows, weighting, coverage
├── rl/             optimising the objective, not the imitation
│   ├── reward.py       terminal + bounded shaping, with a reward-hack sanity check
│   ├── residual.py     bounded residual policy, CEM optimiser
│   └── loop.py         seeded replay buffer, gated rounds
├── bench/          deployment-readiness benchmarking
│   └── harness.py      memory, latency, sweeps, soak, concurrency
├── config.py       reviewable run configs whose limits only tighten
└── cli.py          parcelvla ...

assets/platform/    the cell and the robot
configs/            bring-up, deployed, DAgger round, fine-tuning
docs/               eleven documents, one per stage plus coverage and related work
results/tables/     18 committed tables — measured, computed, and explicitly not-measured
results/figures/    seven figures, regenerated from the tables
reference/original/ the deployed scripts and benchmark log, preserved unmodified
vendor/siasun_sdk/  duco_msg message and service definitions
tests/              351 tests
tools/              table, figure and diagram generators
```

<br>

---

<br>

## Documentation

| | |
|---|---|
| [**ARCHITECTURE**](docs/ARCHITECTURE.md) | Module map, the three conversions, the closed loop, guards |
| [**TASK**](docs/TASK.md) | The robot, the task, the six phases, the hand-off |
| [**DATA**](docs/DATA.md) | Capture, validation, conversion, dataset layout |
| [**MODEL_AND_TRAINING**](docs/MODEL_AND_TRAINING.md) | GR00T N1.7-3B, freeze strategies, batch limits, LoRA |
| [**EVALUATION**](docs/EVALUATION.md) | Open-loop method, the horizon sweep, why H=16 |
| [**BENCHMARKS**](docs/BENCHMARKS.md) | Memory, latency, temporal window, soak, concurrency |
| [**DEPLOYMENT**](docs/DEPLOYMENT.md) | The SIASUN stack, the bridge, guards, bring-up procedure |
| [**DAGGER**](docs/DAGGER.md) | Covariate shift, detection, takeover, aggregation, results |
| [**RL**](docs/RL.md) | Reward design, bounded residual policy, gated rounds |
| [**RELATED_WORK**](docs/RELATED_WORK.md) | Where each decision sits in the VLA literature |
| [**COVERAGE**](docs/COVERAGE.md) | Every source item mapped — **including what was never measured** |

<br>

---

<br>

## Notes on scope

The policy is NVIDIA Isaac GR00T N1.7-3B, used as published. This repository is the code
around it — the embodiment description, the task definition, the dataset conversion, the
fine-tuning plan, the evaluation harness, the benchmark suite, the control bridge, the
deployment loop, the arbitration, and the correction and RL pipeline. The parts that are
specific to this robot, this task, and the distance between a model's output convention
and an industrial controller's input convention.

Every module imports and runs without a robot, a GPU or a network. Hardware sits behind
protocols with in-memory implementations, so the logic that decides *what to send* is
tested separately from the code that sends it. That is why 351 tests run in about a
second on a laptop.

The proprietary parts of the cell are not here. Camera serials, controller addresses and
calibration tables are, because they are configuration rather than intellectual property,
and because a deployment document that omits them is not a deployment document.

<br>

---

<br>

<div align="center">
<sub>

**Mingke Tian** · [mingke.tian@emory.edu](mailto:mingke.tian@emory.edu) · [github.com/mingketian](https://github.com/mingketian)<br>
Robotics ML Intern, SIASUN Robotics &amp; Automation Co., Ltd. · June – August 2025

</sub>
</div>
