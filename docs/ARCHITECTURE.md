# Architecture

![Pipeline](../results/figures/architecture.svg)

ParcelVLA is the code around a vision-language-action policy — everything between a
teleoperated demonstration and an arm that closes on a parcel. The policy itself is
NVIDIA Isaac GR00T N1.7-3B, used as-is. What this repository contains is the part that
is specific to *this* robot, *this* task, and the gap between what a VLA emits and what
an industrial controller accepts.

That gap is the whole project. A VLA outputs a normalised chunk of future actions in
whatever convention it was trained under. A SIASUN Duco arm accepts absolute TCP poses
at a fixed rate and will happily drive straight into the table if you send it the wrong
ones. Twelve modules sit between those two facts.

---

## Module map

| Module | Responsibility | Files |
|---|---|---|
| `parcelvla.embodiment` | What the robot is: DoF, limits, waist, base, cameras, tag | `spec.py`, `modality.py` |
| `parcelvla.task` | What the robot is *doing*: phases, action space, hand-off | `parcel_pick.py` |
| `parcelvla.data` | Demonstrations → trainable dataset | `convert.py` |
| `parcelvla.train` | Fine-tune planning, and the rotation-convention question | `finetune.py`, `rotation.py` |
| `parcelvla.policy` | Talking to the inference server; the chunk buffer | `client.py` |
| `parcelvla.control` | Model output → arm poses and hand indices | `arm.py`, `hand.py` |
| `parcelvla.deploy` | The closed loop, and the policy/scripted arbitration | `node.py`, `arbiter.py` |
| `parcelvla.eval` | Open-loop replay against recorded trajectories | `openloop.py` |
| `parcelvla.teleop` | The SpaceMouse, shared authority, session recording | `spacemouse.py` |
| `parcelvla.dagger` | Failure detection and correction aggregation | `corrections.py`, `teleop.py` |
| `parcelvla.rl` | Reward, bounded residual, CEM, gated rounds | `reward.py`, `residual.py`, `loop.py` |
| `parcelvla.bench` | Memory, latency, sweeps, soak, concurrency | `harness.py` |
| `parcelvla.config` | Reviewable run configuration, with limits that only tighten | `config.py` |

Every module is importable without a robot, a GPU or a network. The hardware-touching
parts sit behind protocols (`RobotInterface`) with in-memory implementations
(`SimulatedRobotInterface`, `ReplayBackend`, `SimulatedScripted`) so the logic that
decides *what to send* is testable separately from the code that sends it. 351 tests run
in about a second on a laptop with nothing plugged in.

---

## The three conversions

Three translations do most of the work, and each one has a failure mode that is silent
until it is physical.

### 1. Absolute pose ↔ relative EEF delta

The embodiment tag is `OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT`. Everything downstream
of that string is a *delta*: the model predicts how far to move, not where to be.

The robot, meanwhile, reports and accepts absolute poses. So the conversion runs in
both directions and must agree in both:

- **Recording** (`data/convert.py`): `action[t] = pose[t+1] - pose[t]`. The last frame
  of every episode is dropped, because there is no next state to act toward.
- **Deployment** (`control/arm.py`): `pose = compose(current_pose, delta)`, and within
  a chunk the deltas compose *cumulatively* — step 5 is applied to the pose that steps
  0–4 produced, not to the pose the chunk started from.

Getting this wrong does not raise. Training absolute poses under a relative tag
produces a policy that has memorised the workcell: it reproduces the demonstration
trajectory regardless of where the parcel is. It scores well on open-loop replay and
fails completely on a moved object.

### 2. Radians ↔ hand index space

The dexterous hand is not commanded in radians. It takes an integer index 0–1000 per
finger, mapped through a calibration table. There are three tables, they are not the
same, and one of them is *descending*: thumb flexion runs 170° at index 0 down to 130°
at index 1000. A converter that assumes monotone-increasing tables closes the thumb
when it means to open it.

`control/hand.py` generates all three tables from their endpoints, and a test asserts
the generated values match the deployed 27 KB of literals exactly.

### 3. Normalised model output ↔ physical units

Arm channels are min-max normalised against per-key dataset statistics. Hand channels
are not normalised at all — the distribution is bimodal (open or closed, rarely
between), and min-max normalising a bimodal channel compresses the only two values
that matter into the ends of the range.

`embodiment/modality.py` declares this per key, and writes the `modality.json` that
the trainer reads.

---

## The closed loop

```
observe → infer → buffer 16 steps → for each step:
                                       compose delta onto current pose
                                       guard it
                                       servoj_pose
                                       set hand indices
                                    → refill or stop
```

One inference per chunk, not per step. At 0.2223 s mean latency a per-step loop tops
out near 4.5 Hz; a 16-step chunk at the same latency sustains 10 Hz with room to spare.
That is the entire reason action chunking exists, and `results/figures/horizon_tradeoff.svg`
shows what it costs: open-loop MSE rises from 0.005419 at H=1 to 0.126285 at H=40,
because every step after the first is executed against a world the model has not seen.

Two rules fall out of that:

- **A rejected step ends the chunk.** If a guard refuses step 7 of 16, steps 8–15 are
  abandoned rather than executed. They were predicted from a state the robot is no
  longer in, so they are not a plan any more — they are noise with a plausible shape.
- **Re-plan before the chunk runs dry.** `replan_after: 8` on a 16-step chunk doubles
  the inference rate and halves worst-case staleness. There is latency headroom for it,
  so the deployed config uses it.

---

## Guards

Five, in `control/arm.py`, applied to every composed pose before it reaches the robot:

| Guard | Catches |
|---|---|
| `STEP_TRANSLATION` | A single step that moves the TCP further than the cap |
| `STEP_ROTATION` | A single step that rotates it further than the cap |
| `WORKCELL_BOUNDS` | A pose outside the measured table volume |
| `JOINT_LIMIT` | A joint target outside the teach-pendant limits |
| `NON_FINITE` | NaN or inf anywhere in the prediction |

The first two **scale** rather than truncate. Truncating a 3-axis translation
component-wise changes the direction of motion, which turns "too far, the right way"
into "the right distance, the wrong way" — the arm goes somewhere the policy never
asked it to. Scaling the whole vector down preserves the direction and only changes the
speed.

`NON_FINITE` aborts rather than clamps. A NaN is not a large number, it is a broken
one, and there is no safe value to substitute.

A guard *storm* — many firings in one rollout — aborts the run. A policy fighting its
own bounds is not doing the task, and letting it continue collects noise.

---

## Evaluation before deployment

`eval/openloop.py` replays a recorded episode: at each frame, ask the policy for a
chunk, compare it to what the operator actually did, and never move anything. It is the
cheapest useful signal in the pipeline and it is where the horizon choice came from.

The one thing it cannot measure is compounding error, because the state it feeds back is
always the recorded one. A policy that is 5% off at every step scores well open-loop and
walks off the table closed-loop. `error_by_chunk_step()` is the partial answer: error as
a function of position *within* a chunk, which is the compounding that action chunking
does expose.

---

## Arbitration

The closed loop above runs during three phases of a six-phase cycle. The other three —
carrying the parcel to the crate, releasing it, returning home — are scripted joint-space
motions between known poses, because there is no perception in them to learn.

```
HOME ──▶ APPROACH ──▶ GRASP ──▶ LIFT ──┼──▶ PLACE ──▶ RETURN ──▶ HOME
         └──────── VLA policy ────────┘  │   └──── scripted ────┘
```

The policy holds a real arm for at most 13 seconds per parcel, always from the same home
pose. `PhaseMachine` advances on events the caller reports, never on state it infers — a
loop that guesses the phase from the state gets it wrong exactly when the state is wrong.
Before the lift, the finger encoders are checked: a hand commanded closed that reports
near-open is holding nothing, and catching that costs nothing while discovering it at the
crate costs the rest of the cycle.

If a policy phase fails, the recovery is scripted too. See [TASK.md](TASK.md).

---

## The correction loop

Behaviour cloning fails at the states behaviour cloning produces. The demonstrations
show a competent operator; the policy visits the states a mediocre policy reaches, and
nothing in the dataset says what to do there. That is covariate shift, and more
demonstrations of the same kind do not fix it.

DAgger does. `dagger/` detects the failure (`teleop.py`), records the operator's
correction from the state the policy actually reached, and aggregates a window around
the takeover into weighted training segments (`corrections.py`). The window matters:
it keeps 10 frames *before* the human reacted, because by the time a person notices and
grabs the SpaceMouse the policy has been in trouble for about a second.

One round took autonomous grasp-and-lift from ~30% to 55%, and cut rollouts needing
intervention from ~70% to 35%. See [DAGGER.md](DAGGER.md).

DAgger fixes *coverage*: the policy has never seen the states it fails in, so show it
what to do there. A residual RL layer on top of the frozen VLA fixes *objective*: the
policy is imitating rather than succeeding, so optimise succeeding directly, inside a
±8 mm envelope that leaves every guard intact. The two address different failures and
compose — the corrections are the RL layer's warm start. See [RL.md](RL.md); no
closed-loop RL success rates are claimed, because none were measured.

---

## What is measured versus what is reported

The repository keeps two kinds of number apart, deliberately.

- **Measured by this repository.** Everything under `results/tables/` prefixed with a
  benchmark name — horizon sweeps, frame sweeps, memory splits, soak, concurrency,
  fine-tuning batch limits. These came from instrumented runs on a single NVIDIA RTX
  A6000 48 GB during the internship and are reproducible against the same checkpoint.
- **Reported outcomes.** The grasp-and-lift success rates were measured on SIASUN's
  proprietary hardware with their parcels, and cannot be reproduced from this
  repository. They are labelled as such wherever they appear, including on the figures.

`tools/make_architecture.py --check` asserts that every number printed on the pipeline
diagram still matches the tables it came from. A figure that quotes a stale metric is
worse than no figure.

---

## Further reading

- [TASK.md](TASK.md) — the robot, the task, the phases and the hand-off
- [DATA.md](DATA.md) — capture, validation and conversion
- [MODEL_AND_TRAINING.md](MODEL_AND_TRAINING.md) — GR00T N1.7, freeze strategies, LoRA
- [EVALUATION.md](EVALUATION.md) — open-loop methodology and the horizon sweep
- [BENCHMARKS.md](BENCHMARKS.md) — memory, latency, stability, concurrency
- [DEPLOYMENT.md](DEPLOYMENT.md) — the SIASUN control stack and bring-up procedure
- [DAGGER.md](DAGGER.md) — failure modes, takeover, aggregation
- [RL.md](RL.md) — reward design, bounded residual policy, gated rounds
