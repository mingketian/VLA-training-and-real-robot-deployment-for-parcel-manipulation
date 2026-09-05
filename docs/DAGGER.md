# Correcting the policy where it actually fails

## The problem

Behaviour cloning fails at the states behaviour cloning produces.

The demonstrations show a competent operator doing the task well. The trained policy
visits the states a *mediocre* policy reaches — an approach 2 cm off, a grasp that
closed a fraction early, a lift that started before the fingers seated. Nothing in the
dataset says what to do from there, because a competent operator never went there. The
policy's own errors take it off the distribution it was trained on, and off-distribution
its predictions get worse, which takes it further off. That is covariate shift, and it
is a compounding one.

**More demonstrations do not fix it.** Another fifty perfect takes add more of exactly
the states the policy already handles. The states it fails in remain unlabelled.

DAgger fixes it by labelling the states the policy actually reaches, with the correct
action, from a human. The data has to be collected *under the policy's own state
distribution* — which means running the policy, letting it fail, and correcting it
there.

---

## What happened

![DAgger rounds](../results/figures/dagger_rounds.svg)

| Round | Data | Autonomous success | Rollouts needing intervention |
|---|---|---:|---:|
| Baseline | demonstrations only | ~30% | ~70% |
| DAgger round 1 | + corrective segments | **55%** | **35%** |

One round: autonomous grasp-and-lift success rose from roughly 30% to 55%, and the
fraction of rollouts requiring a human takeover fell from about 70% to 35%.

> These are outcomes measured on SIASUN's hardware with their parcels during the
> internship. They are **not** reproducible from this repository — the robot, the
> objects and the checkpoint are not public. Everything under `results/tables/` that
> came from an instrumented benchmark is separated from these reported outcomes on
> purpose, and the figures carry provenance lines saying which is which.

The second number is the more useful one operationally. Success rate says how often the
policy finishes; intervention rate says how much of a person's attention the cell costs.
Halving the second is what makes a policy worth deploying at 55%.

---

## Detecting the failure

The operator is not the first line of detection. Four signals run continuously
(`dagger/teleop.py`):

| Signal | What it watches | Why it is there |
|---|---|---|
| `NO_PROGRESS` | TCP travel over a sliding window | The policy has stopped without failing outright |
| `OSCILLATION` | Sign flips in the motion direction, with no net travel | Caught between two modes |
| `GUARD_STORM` | Guard firings per window | Fighting its own bounds |
| `GRIPPER_EMPTY` | Finger encoder positions when the hand should be closed | The grasp closed on nothing |

`GRIPPER_EMPTY` is the cheapest useful signal in the system. If the hand is commanded
closed and the finger encoders report near-open, something is between the fingers; if
they report fully closed, nothing is. No vision, no force sensor, no extra hardware —
the encoders already report it, every frame. It catches the single most common failure
on this task before the arm starts a lift that is going to end with an empty hand.

`OSCILLATION` distinguishes "stuck" from "slow": a policy moving steadily toward a
target and a policy flipping between two nearby targets both show small net travel over
a window, but only one of them changes sign every frame.

---

## Taking over

A 3Dconnexion SpaceMouse. 6-DoF, one hand, no mode switching — the operator's hand can
stay on it through an entire rollout and take over the instant something looks wrong.

Two details that turned out to matter:

**The deadzone rescales rather than subtracting.** Naïvely, `output = input - deadzone`
means the first usable input past the threshold produces a *discontinuous* jump from
zero to the deadzone width. On a robot that is a visible lurch at the exact moment the
human is trying to make a delicate correction. Rescaling `[deadzone, 1] → [0, 1]` makes
the first motion past the threshold start from zero.

**The release is debounced.** A SpaceMouse passes through neutral on the way from one
direction to another. Without debouncing, control snaps back to the policy mid-correction
and then back to the human a frame later, and the two of them fight. Engagement is
immediate; release waits several consecutive neutral frames.

Shared control blends the two with an authority parameter — 1.0 is full human override,
values between give a nudge-the-policy mode that is useful for small approach
corrections where a full takeover would discard a good trajectory.

---

## Aggregating the correction

```bash
parcelvla dagger rollouts/r1 --out data/corrections_r1 --pre 10 --post 5
```

The interesting design question is *what counts as the correction*. Not just the frames
where the human held the SpaceMouse.

```
        policy in trouble        human driving        settling
   ┌──────────────────────┬──────────────────────┬──────────────┐
   │   10 frames before   │     intervention     │  5 after     │
   └──────────────────────┴──────────────────────┴──────────────┘
                          ↑                      ↑
                     takeover                 release
```

**10 frames before the takeover.** By the time a person notices a failure, decides to
act, and moves their hand, the policy has been going wrong for about a second. Those
frames are the most valuable in the segment: they are the states where the *right*
action was still available and the policy chose otherwise. Starting the segment at the
takeover teaches recovery from a bad state, which is useful; including the lead-in
teaches avoidance of the bad state, which is better.

**5 frames after the release.** The human lets go while the arm is still settling. Those
frames are the hand-back — the state the policy resumes from — and they are what teaches
it to continue rather than immediately re-fail.

**Weighted 3× against demonstrations.** Corrective samples are rare and they are the only
data covering the states that matter. Unweighted, they are drowned by tens of thousands
of frames of nominal demonstration. Per-failure-mode weight multipliers allow one mode
to be pushed harder in a round where it dominates.

Windows are clipped at episode boundaries, and a segment shorter than
`min_segment_length` is discarded — a twitch on the SpaceMouse is not a correction.

---

## Coverage

`CorrectionAggregator.coverage()` reports the failure-mode mix of a round before it is
trained on:

```json
{
  "segments": 34,
  "frames": 892,
  "by_failure_mode": {
    "missed_grasp":   {"segments": 19, "frames": 501, "frame_share": 0.562},
    "dropped":        {"segments":  8, "frames": 213, "frame_share": 0.239},
    "wrong_approach": {"segments":  5, "frames": 121, "frame_share": 0.136},
    "stalled":        {"segments":  2, "frames":  57, "frame_share": 0.064}
  }
}
```

This is worth looking at before every round. A round that is 90% one failure mode will
fix that mode and may quietly regress the others — DAgger rounds are not monotone
improvements, and a round's composition is the best available predictor of what it will
break. The five modes are recorded per intervention (`MISSED_GRASP`, `WRONG_APPROACH`,
`STALLED`, `UNSAFE_MOTION`, `DROPPED`) precisely so this is answerable.

---

## Measuring honestly

```python
stats = summarise_rollouts(rollouts)
stats.success_rate             # finished, with or without help
stats.autonomous_success_rate  # finished with no human input at all
stats.intervention_rate        # fraction of rollouts a human touched
```

`success_rate` and `autonomous_success_rate` are different numbers and the gap between
them is entirely made of runs a human rescued. Reporting the first as if it were the
second is the easiest way to overstate a policy, and it is easy to do by accident: the
run finished, the parcel is in the bin, the log says success.

The reported 30% → 55% is `autonomous_success_rate`.

---

## Running a round

The DAgger config is deliberately near-identical to the deployed one — same horizon,
same replan point, same step caps, same control rate. Only two things change:
out-of-bounds poses are clamped rather than rejected (a rejected step ends the chunk,
which ends the failure the operator was about to correct), and `max_guard_events` is
generous, because guard storms are one of the failure modes being *collected* rather
than a reason to stop.

A correction collected under a different controller does not correct this one.

```bash
# 1. run the policy with the operator's hand on the SpaceMouse
parcelvla rollout --config configs/dagger_round.yaml --record rollouts/r1

# 2. aggregate the takeovers into weighted training segments
parcelvla dagger rollouts/r1 --out data/corrections_r1

# 3. read the coverage before training on it
# 4. retrain, re-evaluate open-loop, re-run bring-up
```

Then start again at [EVALUATION.md](EVALUATION.md) — a corrected policy is a new
checkpoint and gets the same gate as any other.
