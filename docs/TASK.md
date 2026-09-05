# The task, and the part of it the policy owns

<img src="../assets/platform/workcell.jpg" alt="The SIASUN Songyi humanoid at the parcel table, right hand reaching for a bagged parcel, blue crate at the left" width="100%">

<sub>The cell: bagged parcels on the table, the crate at the left, wrist cameras on both arms, head camera above.</sub>

```bash
parcelvla task                 # the phases, the budgets, who drives each one
parcelvla cycle --cycles 5     # full cycles, off-robot
```

---

## What the robot is

A SIASUN **Songyi (松羿) Agile** wheeled humanoid, from SIASUN's OneHub (羿枢) embodied-AI
line. Not a table-mounted cobot — there is a torso, a waist, a head and an
omnidirectional wheeled base under everything the policy drives.

What the policy actually touches is the upper body:

| | |
|---|---|
| Arms | 2 × 7-DoF, Duco TCP API on ports 7003 (left) / 7004 (right) |
| Hands | 2 × 6-DoF dexterous, commanded in a 0–1000 index space |
| Waist | 2-DoF over ROS 2 `waist_interface`, **held fixed** |
| Base | omnidirectional wheeled, **parked** |
| Cameras | 4 × RealSense — head, top, and one on each wrist |

**The waist is held and the base is parked, and both are decisions rather than
omissions.** A relative-EEF policy predicts deltas in the arm's base frame. Moving the
waist or the base moves that frame without telling the policy, and the model has no way
to observe that it happened — the deltas it emits are suddenly expressed in a frame that
slid out from under them. Parking both makes the arm's base frame the one constant in
the system, and it is the frame every demonstration was recorded in.

---

## What the task is

Express-parcel sorting. Bagged parcels arrive on the table; the robot picks them up one
at a time and drops them into a crate.

<table>
<tr>
<td width="50%"><img src="../assets/platform/home_pose.jpg" alt="The humanoid at its standard start pose, both arms clear of the table" width="100%"></td>
<td width="50%"><img src="../assets/platform/grasp_lift.jpg" alt="The dexterous hand holding a purple bagged parcel above the blue crate" width="100%"></td>
</tr>
<tr>
<td><sub><b>Home.</b> Every policy-owned phase starts here.</sub></td>
<td><sub><b>Lift.</b> Parcel held clear of the table. The hand-off point.</sub></td>
</tr>
</table>

Written as one sentence it sounds like one behaviour. It is not, and splitting it is the
most consequential design decision in the deployment.

---

## The hand-off

```
HOME ──▶ APPROACH ──▶ GRASP ──▶ LIFT ──┼──▶ PLACE ──▶ RETURN ──▶ HOME
         └──────── VLA policy ────────┘  │   └──── scripted ────┘
                                    hand-off
```

| Phase | Driver | Budget | Exits when |
|---|---|---:|---|
| `home` | scripted | 2.0 s | a parcel is present and the cycle is released |
| `approach` | **policy** | 6.0 s | the hand is within grasp range |
| `grasp` | **policy** | 3.0 s | the finger encoders report a seated closure |
| `lift` | **policy** | 4.0 s | the TCP clears the table by the lift margin |
| `place` | scripted | 8.0 s | `movej2` to the crate, then release |
| `return` | scripted | 6.0 s | `movej2` back to home |

**The policy holds a real arm for at most 13 seconds per parcel**, always starting from
the same home pose, always ending with the arm high and clear. Everything outside that
window is deterministic.

This is the right factoring, not a limitation being apologised for. Approach and grasp
depend on where the parcel is, what it looks like and how it deforms — perception
problems, and a VLA is the right tool for them. Carrying a held object to a fixed crate
and returning to a fixed home pose is a motion between two known poses with no
perception in it at all. Learning it would spend demonstration budget, model capacity
and closed-loop risk on a trajectory `movej2` already executes perfectly.

It also bounds the blast radius, which is what makes an unattended run defensible at a
55% success rate.

### Handing back is the hard direction

Handing *to* the policy is easy: the arm is at a known home pose, which is exactly the
state every demonstration started from. Handing *back* happens at whatever pose the
policy reached, holding a parcel. Two things make that safe:

- The lift phase only exits once the TCP has cleared the table by 12 cm, so the scripted
  carry always begins from a pose with clearance underneath it.
- **If a policy phase fails, the recovery is scripted too.** Never ask a policy that has
  just failed to drive itself out of the state it failed in.

### The grasp check

Before the lift, not after. The finger encoders are read and compared against a seated
threshold; a hand commanded closed that reports near-open is holding nothing.

This is the cheapest useful signal in the whole system — no vision, no force sensor, no
extra hardware, and it catches the most common failure on the task. Discovering an empty
grasp at the crate instead costs the full remaining cycle, roughly 14 seconds, and ends
with the robot confidently miming a release over an empty crate.

---

## The action space

**Seven dimensions, not twenty-four.**

```
[0:3]  x, y, z          right-arm EEF translation delta   (metres)
[3:6]  rx, ry, rz       right-arm EEF rotation delta      (rotation vector, radians)
[6]    gripper          middle-finger angle               (0-82 degrees, normalised)
```

The full `EmbodimentSpec` describes both arms and both 6-DoF hands, because that is what
the cell *has*. The task uses one arm and collapses the hand to a single scalar, because
that is what the task *needs* — and because every dimension in the action space is a
dimension the model has to learn to hold still.

**Why one finger and not six.** On a deformable bag a partial closure either slips or
stalls against the parcel; the useful control signal is one number meaning "how closed".
The middle finger is the joint that was instrumented during capture, and the remaining
fingers follow it through the calibration tables at deployment. This is the same
argument as the grasp threshold in `control/hand.py`, arrived at from the other end.

**Why 0–82°.** The upper bound is a measured maximum refined from the recorded data, not
a nominal range. Normalising against a range the data never reaches wastes most of the
channel; normalising against one the data exceeds clips the grasp exactly where it
matters. Values outside the range are clamped rather than extrapolated, because outside
it there is no calibration.

---

## Three views

| Role | Camera | What it resolves |
|---|---|---|
| `head_view` | head | the scene, the crate, where the parcel is on the table |
| `right_view` | right wrist | the grasp itself, at the scale the fingers work at |
| `ego_view` | top | the parcel's extent and orientation |

The deployed dual-arm evaluation node fed the policy two views; the parcel task uses
three. The observation at inference must match the observation at training exactly — a
policy trained on three views and served two is not a degraded policy, it is a policy
being fed a different input than it has ever seen.

---

## Language conditioning

One instruction string, `"pick up the parcel and lift it"`, used identically at training
and at inference. A policy conditioned on a phrase it never saw in training is a policy
conditioned on noise, and the failure is quiet: the model still emits actions, they are
just no longer conditioned on anything.

---

## Running the cycle off-robot

```console
$ parcelvla cycle --cycles 5
arbitration:
  home      scripted  <=  20 steps ( 2.0s)
  approach  policy    <=  60 steps ( 6.0s)
  grasp     policy    <=  30 steps ( 3.0s)
  lift      policy    <=  40 steps ( 4.0s)
  place     scripted  <=  80 steps ( 8.0s)
  return    scripted  <=  60 steps ( 6.0s)
  policy holds the arm for at most 13.0s per parcel

cycles: 5/5 picked (100%)
```

The phase machine advances on **events the caller reports**, never on state it infers.
A loop that guesses the phase from the state ("the hand is closed, so we must be
lifting") gets it wrong exactly when the state is wrong — which is the moment the answer
matters.
