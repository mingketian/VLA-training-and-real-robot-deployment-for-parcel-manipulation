# Demonstrations → dataset

```bash
parcelvla convert recordings/ --out data/parcel_v1
```

## What a recording contains

One episode is a teleoperated grasp-and-lift, captured at 30 Hz:

| Stream | Shape | Units |
|---|---|---|
| `left_arm_pose`, `right_arm_pose` | `(T, 6)` | metres and radians, absolute TCP |
| `left_hand_index`, `right_hand_index` | `(T, 6)` | integer 0–1000 per finger |
| `timestamps` | `(T,)` | seconds |
| `task_description` | string | the language conditioning |

Four RealSense D-series cameras run alongside at 424×240:

| Role | Serial | Feeds the policy |
|---|---|---|
| top | `335522071338` | yes → `ego_view` |
| right wrist | `315122271297` | yes → `right_view` |
| left wrist | `315122270876` | recorded only |
| head | `052622074745` | recorded only |

Two of the four feed the policy. All four are recorded, because a camera that was not
recorded cannot be added to the observation later without re-collecting everything, and
recording is cheap.

424×240 is what the capture runs at. The policy's own input resolution is a separate
question, and the sweep in `results/tables/resolution_sweep.csv` says it is a cheap one:
peak allocated memory rises from 3.997 GB at 224×224 to 4.326 GB at 720p — 8% across a
10x increase in pixels, because the vision tower is a fixed-size encoder and the image
tensor is not what dominates. Resolution is not the memory lever people expect it to be;
temporal frames are (see [BENCHMARKS.md](BENCHMARKS.md)).

---

## Validation

`EpisodeValidator` runs before anything is converted. Seven checks, and a failing
episode is dropped rather than repaired:

| Check | What it catches |
|---|---|
| `too_short` | Fewer frames than a grasp takes |
| `too_long` | A recording left running after the take ended |
| `length_mismatch` | Streams that disagree on frame count |
| `non_finite` | NaN or inf in a pose or an index |
| `timing_gap` | The operator paused mid-take |
| `pose_jump` | A discontinuity larger than the arm can physically move |
| `no_grasp` | The hand never closed |

Two of these are judgement calls rather than corruption checks, and both are set to
drop deliberately.

`no_grasp` is the important one. An episode where the operator reached, missed and gave
up is a demonstration of *failure*, and behaviour cloning does not distinguish
demonstrations from counter-demonstrations — it fits whatever it is shown. A failed take
is not data.

`timing_gap` looks harmless and is not. An operator pause is indistinguishable, in the
recorded state-action stream, from a demonstration of standing still; enough of them
teach a policy to hesitate at exactly the moment the human hesitated. Since the pause
usually sits in the middle of the take, trimming around it is not obviously better than
dropping it, so the episode is dropped and counted.

```
$ parcelvla convert recordings/ --out data/parcel_v1
episodes: 47/52 kept (90%), 8834 frames
dropped:
  no_grasp           2
  too_short          2
  pose_jump          1
```

---

## Conversion

Three transformations, in order.

### Absolute pose → relative EEF delta

```python
action[t] = pose[t + 1] - pose[t]
```

`T` frames in, `T - 1` out: the last frame has no successor to act toward. Dropping it
is correct; padding it with a zero action teaches the policy to stop, which is the one
behaviour it will then reproduce reliably.

The rotation channels are `(rx, ry, rz)` rotation vectors, and they are differenced
**component-wise** — which is an approximation, because subtracting two rotation vectors
is not the rotation that takes one to the other. It is a good approximation only while
the per-step rotation is small, and how small turned out to be worth measuring
(`results/tables/rotation_approximation.csv`):

| Per-step rotation | Mean error of subtracting |
|---:|---:|
| 0.3° | 0.009° |
| 1.1° | 0.095° |
| 2.9° | 0.609° |
| 5.7° | 2.73° |
| 20.1° | **19.4°** |

At the rotation this task actually produces — well under 3° per step at 10 Hz — the
error is a fraction of a degree and subtracting is fine. **At the guards' 0.35 rad
per-step cap it is 19°, which is not an approximation at all.**

That corrects an assumption worth stating plainly: the rotation cap keeps the *arm*
safe, it does not keep this approximation valid. A recording rig that produces larger
per-step rotations must compose on SO(3) (`parcelvla.train.rotation.relative`) rather
than subtract, and `parcelvla convention` reports the error for a given recording so the
question is answered rather than assumed.

### Hand index → radians

The policy predicts joint angles. The hand takes indices. Conversion runs through the
per-finger calibration tables in `control/hand.py`, and the inverse runs at deployment.

Three tables, two ascending and one descending:

| Table | Index 0 | Index 1000 |
|---|---|---|
| Four fingers | 90° | 170° |
| Thumb abduction | 85° | 165° |
| Thumb flexion | **170°** | **130°** |

The thumb-flexion table runs backwards. This is the single most expensive sign error
available in the project — a converter that assumes all three tables ascend opens the
thumb when it is told to close it, and the parcel falls out of a hand that is otherwise
gripping correctly. There is a test named after it.

### Statistics

Per-key min/max/mean/std over the whole corpus, written to `statistics.json` and
declared in `modality.json`. Arm channels are min-max normalised; hand channels are not
normalised at all.

That asymmetry is deliberate. Hand-channel values are bimodal — open or closed, with
very few frames in between — and min-max normalisation maps the two modes onto the ends
of `[-1, 1]`, spending the entire dynamic range on transitions that barely occur. Arm
channels are genuinely continuous and normalise cleanly.

---

## Output layout

```
data/parcel_v1/
├── modality.json        # key layout, normalisation, delta indices, embodiment tag
├── statistics.json      # per-key min/max/mean/std
├── episodes.json        # id, frame count, task description, provenance
└── data/
    ├── ep_0001.npz      # state (T-1, 24), action (T-1, 24)
    └── ...
```

`modality.json` is the contract with the trainer. It declares the arm action keys as
`absolute: false`; the hand keys carry no `absolute` flag at all, because hand commands
*are* absolute joint targets and the tag applies only to the EEF channels.

```bash
parcelvla modality --frames 4 --horizon 16 --out data/parcel_v1
```

---

## State and action layout

24 dimensions, in a fixed order:

```
[ 0: 6]  left_arm     min-max normalised, relative
[ 6:12]  left_hand    no normalisation, absolute
[12:18]  right_arm    min-max normalised, relative
[18:24]  right_hand   no normalisation, absolute
```

The order is fixed by sorted key name, not by dict iteration order, in both the
converter and the evaluator. A column permutation between training and evaluation
produces plausible-looking error numbers that mean nothing, and dict ordering is exactly
the kind of thing that changes when someone refactors an unrelated function. There is a
test for that too.
