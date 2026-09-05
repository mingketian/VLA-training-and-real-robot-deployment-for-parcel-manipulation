# Where this sits in the literature

This is not a paper and it does not claim a contribution. It is an engineering project,
and the reason to write this page is narrower: several decisions in it look arbitrary
until you know which line of work they come from, and a couple of them go deliberately
*against* the prevailing choice. Both are worth being explicit about.

Attribution below is to ideas rather than to results. Where a number is quoted it is from
this repository, not from the cited work.

---

## Action chunking

**The idea.** Predict a short sequence of future actions from one observation and execute
it open-loop, instead of predicting one action per observation. Action Chunking with
Transformers (ACT) made the case for it in fine manipulation; Diffusion Policy arrived at
a closely related structure from the generative-modelling side, predicting action
sequences with a diffusion head. GR00T N1.7's diffusion action head is in that lineage.

**Why it is here.** Not for the usual reason. The literature motivates chunking mainly as
a way to handle multimodality and to reduce compounding error from per-step
idiosyncrasies. On this cell it was first of all a *latency* solution: inference is
0.2223 s and the control loop is 10 Hz, so a per-step policy tops out near 4.5 Hz and
simply cannot run. One call producing 16 steps sustains the rate with headroom.

**What this project adds to its own understanding of it.** The horizon sweep
([EVALUATION](EVALUATION.md)) measures the cost directly: open-loop MSE rises 23× from
H=1 to H=40 while latency stays flat across the whole range. That makes the trade
explicit and slightly unusual — it is **inference calls against accuracy**, not speed
against accuracy, because the diffusion head emits the whole chunk in one forward pass.

---

## Vision-language-action models

**The idea.** Fine-tune a pretrained vision-language model to emit robot actions, so that
web-scale semantic priors transfer to manipulation. RT-2 established the framing; OpenVLA
made an open, reproducible version of it; π₀ and Octo pushed toward generalist policies
across many embodiments. Open X-Embodiment assembled the cross-embodiment data that makes
"one policy, many robots" trainable at all, and GR00T's embodiment tags —
`OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT` here — are that idea made into an interface.

**What that interface actually demands.** An embodiment tag is a contract about
conventions, and most of `parcelvla.control` exists because that contract is easy to
satisfy incorrectly and impossible to satisfy silently-wrongly for long. Training
absolute poses under a relative tag produces a policy that memorises the workcell, scores
well on open-loop replay, and fails on a moved object
([ARCHITECTURE](ARCHITECTURE.md#the-three-conversions)).

**A deliberate narrowing.** The generalist direction argues for large, shared action
spaces. This project goes the other way for the deployed task: 24 dimensions collapse to
**7** — six EEF and one finger. On a single task with a few hundred demonstrations, every
dimension the model does not need is a dimension it has to learn to hold still. That is a
task-specific choice, not a criticism of generalist policies, and it is reversible.

---

## Imitation learning and its failure mode

**The idea.** Behaviour cloning fails at the states behaviour cloning produces — the
policy's own errors take it off the training distribution, where its predictions get
worse, which takes it further off. DAgger named this and gave the fix: collect expert
labels *at the states the learner visits*, iteratively. HG-DAgger and related
human-gated variants made it practical on real robots by letting a human decide when to
intervene rather than labelling every state.

**What is here.** A human-gated DAgger loop ([DAGGER](DAGGER.md)) with three details that
came from the hardware rather than the papers:

- **The correction window starts before the takeover.** Ten frames, about a second — by
  the time a person notices a failure and moves their hand, the policy has already been
  in trouble. Those pre-takeover frames are where the *right* action was still available,
  and starting the segment at the takeover teaches recovery instead of avoidance.
- **Failure detection runs faster than the human.** Four detectors, the cheapest being a
  read of the finger encoders: a hand commanded closed that reports near-open is holding
  nothing. No vision, no force sensor.
- **Coverage is reported per failure mode before training on a round.** DAgger rounds are
  not monotone improvements, and a round that is 90% one failure mode will fix that mode
  and may quietly regress others.

---

## Reinforcement learning on top of a prior

**The idea.** Do not fine-tune a large pretrained policy with RL directly — freeze it and
learn a small, bounded correction. Residual RL was introduced for combining a hand-designed
controller with a learned residual on real hardware, and the same argument applies with a
VLA in the base controller's place: the prior is good, the reward is sparse and noisy, and
real interaction is the scarce resource.

**Why it takes that shape here.** A cell producing ~300 episodes an hour cannot supply
what full-policy RL on 3.1 B parameters needs, and can easily supply enough to destroy the
behaviour-cloning prior. The residual is 49 parameters inside a ±8 mm, ±3° envelope; an
untrained one returns the base action exactly, and the guards sit *outside* the loop being
optimised, so RL cannot learn its way past a workcell bound ([RL](RL.md)).

**Reward design over algorithm choice.** The optimiser here is the cross-entropy method,
which is not the sophisticated choice. The reward's `sanity_check()` — which caught a
stalling incentive in its own first draft — is where the real risk was. On a real robot,
a reward that makes never-attempting optimal is a more likely failure than a suboptimal
policy-gradient estimator.

---

## What this project is not

- **Not a new architecture.** GR00T N1.7-3B is used as published.
- **Not a generalisation result.** One task, one cell, one set of parcels. Nothing here
  says anything about transfer.
- **Not a benchmark contribution.** The measurements characterise one checkpoint on one
  GPU so that deployment decisions could be made; they are not a comparison across
  models, and they were never intended to be.
- **Not an RL result.** The RL layer is implemented and tested; no closed-loop success
  rates are claimed, because none were measured.

The contribution such as it is: a complete, tested account of what it takes to put a
published VLA on a specific industrial humanoid and have it pick things up — including
the parts that are usually left out, like which quantised formats will not load, which
freeze strategies OOM and why, and how much error you incur by subtracting rotation
vectors instead of composing them.

---

## Reading order, for someone picking this up

1. **ACT / Diffusion Policy** — why an action chunk, and what it costs.
2. **RT-2 / OpenVLA** — what a VLA is and where the priors come from.
3. **Open X-Embodiment** — why embodiment tags exist and what they promise.
4. **DAgger and its human-gated variants** — the failure mode that motivates
   [DAGGER](DAGGER.md).
5. **Residual RL** — the shape [RL](RL.md) takes and why.

ICRA, CoRL and RSS are where this line of work is published; the GR00T and Open
X-Embodiment repositories are where the code and data actually live.
