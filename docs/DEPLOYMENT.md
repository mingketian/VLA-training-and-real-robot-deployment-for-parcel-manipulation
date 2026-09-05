# Deployment on the SIASUN cell

```bash
parcelvla config  configs/deploy_bringup.yaml      # read it before running it
parcelvla rollout --config configs/deploy_bringup.yaml
```

## The cell

| | |
|---|---|
| Arms | 2 × SIASUN Duco 7-DoF cobot |
| Controller | `192.168.1.236`, port **7003** (left) / **7004** (right) |
| Hands | 2 × 6-DoF dexterous hand, index-space commanded over ROS 2 |
| Cameras | 4 × Intel RealSense, 424×240 @ 30 Hz |
| Middleware | ROS 2 Humble |
| Inference | GR00T policy server on the GPU workstation, `192.168.0.87:5555` |

The arms are driven directly over the Duco TCP API, not through ROS. The hands are
driven over ROS 2 (`duco_msg/CmdSet`, `duco_msg/DataAct`) because that is the interface
the hand controller exposes. So a single control step touches two transports, and the
loop has to be correct in both.

ROS 2 subscriptions use `BEST_EFFORT` reliability and `VOLATILE` durability. This is
not the default and it matters: a `RELIABLE` subscriber will not match a `BEST_EFFORT`
publisher, and the symptom is a topic that exists, is being published to, and delivers
nothing. On a control loop that looks like a robot that has stopped responding.

The `duco_msg` message and service definitions are vendored under
`vendor/siasun_sdk/duco_msg/` so the interface is readable without access to the cell.

---

## The bridge

The whole deployment is one conversion, applied per step:

```
normalised chunk step  →  denormalise  →  relative EEF delta
                       →  compose onto current pose (cumulatively)
                       →  guard
                       →  servoj_pose(pose, 1, 10, "", "", "", False)
```

and, in parallel:

```
hand radians  →  per-finger calibration table  →  index 0–1000
              →  CmdSet{run: true, posset: [...]}  →  publish
```

### Cumulative composition

Within a chunk, step *k* composes onto the pose that steps 0…*k−1* produced, not onto
the pose the chunk started from:

```python
pose = converter.compose(robot.get_tcp_pose(side), delta, step=k)
```

Composing every step against the chunk's starting pose is a natural-looking mistake that
turns a 16-step trajectory into 16 attempts at the same small motion. The arm barely
moves and the policy looks broken.

### Rotation convention

Translation is in metres, rotation in the same rotation-vector representation
`get_tcp_pose_coord` reports. Deltas are added component-wise, exactly inverting what the
recording side does — so the two halves agree by construction, whatever the error of the
approximation itself.

That error is not negligible at every scale. Component-wise addition of rotation vectors
approximates composition on SO(3) only while the rotation is small: 0.6° of error at 2.9°
per step, but **19° at the guards' 0.35 rad cap**
(`results/tables/rotation_approximation.csv`). The cap is a safety limit on the arm; it
is not what makes the approximation valid. What makes it valid is that this task's
per-step rotations are an order of magnitude below the cap. A task that reorients faster
needs `parcelvla.train.rotation.compose` on both sides instead.

### Hand indices

Three calibration tables, 1001 entries each, one of them descending:

| Table | Index 0 | Index 1000 | Direction |
|---|---:|---:|---|
| Four fingers | 90° | 170° | ascending |
| Thumb abduction | 85° | 165° | ascending |
| Thumb flexion | 170° | 130° | **descending** |

The deployed system also applies a per-side snap: above a threshold angle the hand goes
to a fixed grasp posture rather than tracking the predicted angles continuously.

| Side | Threshold | Grasp posture | Open posture |
|---|---:|---|---|
| Left | 10° | `(75, 75, 75, 75, 30, 60)` | all zero |
| Right | 25° | `(80, 80, 80, 80, 35, 60)` | `(0, 0, 0, 0, 0, 60)` |

The two sides are genuinely different, and both were tuned by hand on the real hardware.
The right hand's open posture keeps its last channel at 60 rather than returning to
zero. These asymmetries look like bugs and are not — they are calibration, preserved
exactly, with a test that checks the generated tables against the original deployed
values entry for entry.

---

## Guards

Applied to every composed pose before it reaches `servoj_pose`:

| Guard | Trigger | Response |
|---|---|---|
| `STEP_TRANSLATION` | Step moves TCP further than `max_step_translation_m` | **scale** the whole vector |
| `STEP_ROTATION` | Step rotates further than `max_step_rotation_rad` | **scale** the whole vector |
| `WORKCELL_BOUNDS` | Pose outside the measured table volume | clamp, or reject |
| `JOINT_LIMIT` | Joint target outside teach-pendant limits | clamp, or reject |
| `NON_FINITE` | NaN or inf anywhere in the prediction | **abort** |

Joint limits, measured on the teach pendant (degrees):

```
J1 ±173   J2 ±88   J3 ±173   J4 [2, 118]   J5 ±173   J6 ±58   J7 ±58
```

J4 is the asymmetric one — `[2°, 118°]`, not symmetric about zero — because of the
elbow's mechanical range in this configuration.

**Scaling, not truncating.** Truncating a 3-vector component-wise changes its direction:
a prediction of "8 cm along +x, 1 cm along +y" truncated at 5 cm becomes "5 cm along +x,
1 cm along +y", which points somewhere the policy never asked for. Scaling the whole
vector by 5/8 preserves the direction and only reduces the speed. On a real arm the
difference is the difference between a slow correct motion and a fast wrong one.

**A rejected step ends the chunk.** The remaining steps were predicted from a state the
robot is now not in. Executing them is executing a plan for a different world.

**A guard storm aborts the rollout.** `max_guard_events` in the config. A policy fighting
its own bounds is not doing the task.

---

## Smoothing

Chunk steps are predicted jointly but nothing constrains them to be smooth, and the
servo tracks the jitter faithfully enough that the arm buzzes. A Savitzky-Golay filter
(window 9, order 2) runs along each channel's time axis before execution.

Savitzky-Golay rather than a moving average because it fits a local polynomial and so
preserves the shape of the trajectory. A moving average flattens peaks, and a grasp
approach is mostly a peak — the deceleration into contact is exactly the feature you
cannot afford to smear.

It falls back to the unsmoothed chunk when SciPy is unavailable or the chunk is shorter
than the window. Smoothing is an improvement, not a requirement.

Off during bring-up (`configs/deploy_bringup.yaml`), on in the deployed config: while
diagnosing a policy you want to see what it actually predicted.

---

## Bring-up procedure

1. **Move to the start pose.** `movej2` to a known joint configuration, blocking. The
   policy assumes it starts from somewhere reasonable and nothing in the loop enforces
   that.
2. **Read the config aloud.** `parcelvla config configs/deploy_bringup.yaml` prints the
   step caps, the workcell box, whether the run is gated, and any warnings.
3. **Run gated.** `confirm_each_chunk: true` — a human presses enter between chunks and
   nothing moves without that. 8-step chunks, 2 cm and 0.1 rad caps, abort after 12
   guard events.
4. **Read the guard report.** `--show-guards` lists every firing in order. A clean run
   prints `no guard fired`.
5. **Loosen deliberately.** Move to `configs/deploy_grasp_lift.yaml`: H=16 with
   `replan_after: 8`, 5 cm and 0.35 rad caps, smoothing on, ungated with the operator
   still at the e-stop.

`RunConfig` refuses a config that loosens a step cap past the embodiment's own value
unless `allow_limit_increase: true` is set. Tightening never needs permission; loosening
by accident never happens.

---

## Off-robot rehearsal

The loop, the guards, the converters and the chunk buffer all run against
`SimulatedRobotInterface`, which integrates commanded poses without any hardware:

```bash
parcelvla rollout --config configs/deploy_grasp_lift.yaml --simulate --steps 64
```

```
run:      grasp_lift
task:     pick up the parcel and lift it clear of the table
policy:   192.168.0.87:5555  H=16  replan@8
loop:     400 steps @ 10 Hz  (unattended)
safety:   <= 5.0 cm and 0.35 rad per step, abort after 40 guard events
warning:  unattended: no operator confirmation between chunks
warning:  out-of-bounds poses are dropped, not clamped
```

This is what makes the deployment logic testable at all. `RobotInterface` is a protocol
with two implementations — the Duco one and the simulated one — and every decision about
*what to send* is made above that line.

---

## Failure modes seen in the cell

| Symptom | Cause |
|---|---|
| Topic publishes, subscriber receives nothing | QoS mismatch: `RELIABLE` subscriber against a `BEST_EFFORT` publisher |
| Arm barely moves across a whole chunk | Deltas composed against the chunk's start pose instead of cumulatively |
| Thumb opens when it should close | Assuming all three calibration tables ascend |
| Policy reproduces the demo regardless of parcel position | Absolute poses trained under a relative embodiment tag |
| Arm buzzes audibly along the trajectory | Chunk smoothing disabled |
| Grasp closes on nothing, arm lifts anyway | No grasp-success check before the lift phase — see [DAGGER.md](DAGGER.md) |

Each of these is silent. None of them raises an exception; every one of them produces a
robot that moves confidently and wrongly. That is why the guards, the config validation
and the off-robot rehearsal exist in the shape they do.
