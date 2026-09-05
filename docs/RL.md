# Reinforcement learning on top of a frozen VLA

```bash
parcelvla reward     # the reward, and its sanity check
```

> **Status.** The reward, the bounded residual, the CEM optimiser, the seeded buffer and
> the round gate are implemented and tested here. **No closed-loop RL success rates are
> reported**, because none were measured on the cell — the internship ended at the DAgger
> round. Everything below is design and code; the numbers that exist are the DAgger ones,
> and they are labelled as such in [DAGGER.md](DAGGER.md).

---

## Why not just fine-tune harder

A VLA fine-tuned by behaviour cloning is optimising the wrong objective. It is trained to
match the demonstrator's actions and it is deployed to pick up parcels. Those agree right
up until the policy leaves the demonstration distribution — at which point matching the
demonstrator is undefined, and picking up the parcel is still perfectly well defined.

RL optimises the second one directly. The problem is that the obvious way to do it —
backpropagate a sparse, noisy, real-robot reward into 3.1 billion parameters — needs far
more interaction than a cell that produces about 300 episodes an hour can supply, and can
destroy the behaviour-cloning prior long before it improves on it.

---

## Residual RL

Freeze the VLA. Learn a small bounded correction on top of it:

```
a = clip( a_base + a_residual ,  guards )        |a_residual| <= delta
```

Three properties fall out, and all three are why this is the shape the problem takes on a
real robot:

**Bounded regret.** With `delta` at 15% of the per-step motion cap — ±8 mm and ±3° — a
completely untrained residual can degrade the base policy by at most that much per step.
There is no configuration in which the RL layer catastrophically un-learns the
demonstrations, because it cannot reach them. A freshly constructed residual has zero
weights and returns the base action *exactly*.

**A tiny learning problem.** 49 parameters, not 3.1 billion. Seven geometric features in,
seven action dimensions out. That is the right capacity for a few hundred real episodes;
anything larger overfits the particular parcels that were on the table that week.

**The guards still hold.** The residual is added *before* `control/arm.py` composes and
clamps. Every safety property of the deployment loop is unchanged, and RL cannot learn
its way past a workcell bound because the bound is not inside the loop it is optimising.

### What the residual sees

```
[0:3]  parcel position - TCP position     (the offset that matters)
[3]    |offset|                            (distance)
[4]    gripper state
[5]    phase progress
[6]    bias
```

Deliberately geometric and deliberately small. The base policy already consumes the
images; the residual's job is to correct what the base policy is *systematically* getting
wrong, which is a function of geometry rather than of pixels. Handing it visual features
too would make it a second VLA with a hundred episodes of data.

The weights are **dimensionless** — `W @ features` is squashed through `tanh` to a
fraction of the envelope and only then scaled into metres and radians. That is not
cosmetic. Mapping weights straight to physical units makes one weight worth 8 mm and
another worth 0.05 rad, so a search with a single step size perturbs the rotation
channels about six times harder than the translation ones, and spends its entire budget
rediscovering that rotating at random is a bad idea. (It did, on the first version.)

---

## The reward

```console
$ parcelvla reward
reward:
  success             +10.00
  missed grasp         -1.00
  dropped              -3.00
  timeout              -2.00
  guard abort          -5.00
  approach             +1.00 /m, capped at +2.00 per episode
  lift                 +4.00 /m while holding
  time                -0.010 /step
  guard fired         -0.250 each
  jerk                -0.020 /unit
  residual            -0.050 /unit
  sanity check: no known reward hack is profitable
```

Writing the reward down *is* most of the work. Three rules held:

**Terminal reward dominates.** The task is binary — lifted or not. Shaping exists to make
the gradient findable, not to become the objective, and every shaping term is bounded so
no accumulation of it can outweigh a single failed grasp. `RewardSpec` refuses at
construction to accept an `approach_cap` larger than the worst failure penalty.

**Shaping only rewards things that are true.** Closing the distance to the parcel is
genuinely progress. Downward motion, velocity, or smoothness-for-its-own-sake are proxies
a policy learns to satisfy without doing the task.

**Safety is a penalty and also a hard constraint.** Guard firings carry negative reward
*and* are physically prevented. The penalty teaches the policy not to want them; the
guards exist because learning takes time and the arm is real.

### The ordering that matters most

Missing is **milder** than timing out:

```
missed_grasp  = -1.0
timeout       = -2.0
```

That looks backwards until you write out the two policies. A stalling policy approaches,
collects the full shaping budget, and times out. A trying policy does the same and then
misses. Both pay identical time and approach terms, so the comparison reduces entirely to
the two terminal rewards — and if running out the clock were the cheaper of the two, a
policy with a 30% success rate would correctly learn to hover at a safe pre-grasp pose
forever. The whole cell stops, and the training curve looks fine.

`sanity_check()` tests exactly this, and it caught the first version of this file's own
defaults:

```console
! timeout (-1.00) is milder than a missed grasp (-2.00), so stalling at a safe pose
  scores better than attempting the grasp. A policy with a low success rate will
  learn to stall.
```

It also checks the break-even success rate at which attempting pays, that success
dominates a drop plus full shaping, that lift shaping cannot exceed the success reward,
and that grinding along the workcell boundary is not cheaper than triggering the abort.
Every one of those is a policy that scores well without doing the task, and each has been
found in the wild by somebody.

---

## The optimiser

Cross-entropy method: sample residuals, keep the best, refit the sampling distribution,
repeat. Not the most sample-efficient choice on paper, and a gradient method behind the
same `ResidualPolicy` interface would be a reasonable swap.

It is the right choice *here* for three reasons:

- It optimises the reward **as written**, including the non-differentiable guard and
  outcome terms, with no surrogate.
- It has one meaningful hyperparameter — the elite fraction — so a failed run is
  diagnosable rather than mysterious.
- It needs no autograd, so the RL layer imports and runs anywhere the rest of the package
  does and its tests execute in milliseconds on a laptop, rather than requiring the GPU
  that was the scarce resource to begin with.

**The zero vector is always evaluated and always eligible to win.** A fit that finds
nothing returns the base policy rather than a random perturbation of it. That is the
property that makes the method safe to point at a real cell: it can decline.

A trust region caps how far the sampling mean moves per iteration, so one lucky elite
cannot throw the distribution across the space — which on real hardware means one fluke
episode redefining the policy.

---

## The buffer is seeded, not empty

The DAgger corrections already collected are precisely the state–action pairs at the
states the policy fails in — which is where RL would otherwise spend its first several
hundred episodes getting to. Seeding turns a cold start into a warm one.

The buffer is weighted by **provenance** rather than by TD error: human corrections above
autonomous steps. TD-error prioritisation needs a value estimate that is itself being
learned from a few hundred episodes, and on that much data it mostly amplifies whatever
the estimate is currently wrong about. Provenance is information that is known and
correct.

Eviction drops the oldest *autonomous* step first. Human corrections are the scarce
resource; evicting them to make room for routine rollout steps is exactly backwards.

---

## Rounds are gated

```
collect episodes -> fit a candidate residual -> evaluate -> accept or discard
```

A round that does not beat the incumbent by a margin is **discarded**, and the incumbent
stays deployed. On a real robot "the new policy is not better" is the common outcome and
it has to be cheap.

Two details:

- Improvement is measured against **the same held-out evaluation the incumbent passed**,
  never against the training return — which the optimiser has been maximising and is
  therefore the one number guaranteed to have gone up.
- The margin is not zero. Evaluation on a real cell is noisy, and accepting every nominal
  improvement is how a policy random-walks away from a good one.

After `patience` consecutive rejected rounds the loop stops. The right number of RL
rounds is often zero, and the loop is built to be able to say so.

---

## Where this sits

```
demonstrations ──▶ fine-tune ──▶ evaluate ──▶ deploy ──▶ DAgger ──▶ residual RL
                                                            │            │
                                                            └── seeds ───┘
```

DAgger fixes *coverage* — the policy has never seen the states it fails in, so show it
what to do there. RL fixes *objective* — the policy is imitating rather than succeeding,
so optimise succeeding. They address different failures and they compose: the corrections
DAgger collects are the warm start RL needs.

See [DAGGER.md](DAGGER.md) for the measured half of that pair.
