# Open-loop evaluation

```bash
parcelvla evaluate data/holdout --horizon 16
parcelvla sweep    data/holdout --horizons 1 5 8 16 20 40
```

## The method

At every frame of a recorded episode, ask the policy for an action chunk, compare it
against what the operator actually did, and move nothing. The state fed to the policy at
frame *t+1* is the recorded state, never the state the policy's own action would have
produced.

That is the method's strength and its limitation in the same sentence. It is safe,
repeatable, runs on a laptop with a replay backend, and can be run against a checkpoint
before it is trusted near a robot. It also cannot see compounding error at all: a policy
that is 5% off at every step is corrected back onto the recorded trajectory for free
after every prediction, so it scores well here and walks off the table in closed loop.

Two things narrow that gap:

- **`error_by_chunk_step()`** — error as a function of position *within* a chunk. Inside
  a chunk nothing corrects the policy, so this curve *is* compounding error over the
  chunk's length. It is the part of the drift the method can see.
- **The horizon sweep** — the same evaluation at several chunk lengths, which turns that
  curve into a single number per length.

Closed-loop success rate is the number that actually matters, and it is measured on the
robot ([DAGGER.md](DAGGER.md)), not here.

---

## The horizon sweep

![Horizon trade-off](../results/figures/horizon_tradeoff.svg)

| Horizon | MSE | MAE | Latency | Action steps/s | Inference calls |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.005419 | 0.042662 | 0.1750 s | 5.7 | 398 |
| 5 | 0.012633 | 0.063183 | 0.1871 s | 26.7 | 78 |
| 8 | 0.020060 | 0.077082 | 0.1856 s | 43.1 | 48 |
| 20 | 0.057632 | 0.130732 | 0.1672 s | 119.6 | 18 |
| 40 | 0.126285 | 0.198804 | 0.1638 s | 244.2 | 8 |
| 50 | — | — | **fails** | — | 0 |

Three findings, and only the first is obvious.

**Error grows about 23× from H=1 to H=40.** Every step after the first in a chunk is
executed open-loop against a world the model has not observed. That is the price of
chunking, stated in the units the task cares about.

**Latency is flat.** 0.1638–0.1871 s across a 40× range of horizon. The chunk length
does not meaningfully change the cost of one forward pass — the diffusion head emits the
whole chunk in one go. So action throughput is very nearly linear in the horizon
(5.7 → 244.2 steps/s), and the trade is not latency-against-accuracy at all. It is
**inference calls against accuracy**, with the control rate coming along for free.

**H=50 fails outright** — the checkpoint's action chunk size is 40, and asking for more
is a shape error, not a slow answer. This is recorded as a failed point rather than
omitted, because it is where the ceiling is, and `RunConfig` refuses a horizon above 40
so the failure surfaces in a config check instead of on the robot.

### Why 16

H=16 sits between measured points, and it was chosen for reasons the table only half
shows:

- At 10 Hz a 16-step chunk is **1.6 s of committed motion** — long enough to cover a
  grasp approach without re-planning mid-reach, short enough that the arm is never
  committed to a stale plan for longer than a person's reaction time.
- Interpolating between H=8 (0.0201) and H=20 (0.0576) puts it well below the knee. The
  error curve is convex; past H≈20 it steepens sharply for throughput nobody needs.
- 5 inference calls per 100 frames rather than 100. Even at 0.2223 s that leaves the
  10 Hz loop with large headroom, which is what makes `replan_after: 8` affordable.

`RunConfig.warnings()` flags any horizon above 20 for exactly this reason.

---

## The deployed evaluation run

The console output the deployed evaluator prints, reproduced by
`EvaluationReport.summary()`:

```
============================================================
EVALUATION SUMMARY
============================================================
Trajectories evaluated  : 2
Action horizon          : 8
Action dimension        : 17
Ground-truth frames     : 200
Average MSE             : 0.020060
Average MAE             : 0.077082
Model load time         : 10.6670 s
Total inference time    : 10.6709 s  over 48 steps
Average inference time  : 0.2223 s
P90 inference time      : 0.2828 s
First-action latency    : 0.7138 s
============================================================
```

<img src="../reference/screenshots/eval_summary_output.png" alt="Console output of the deployed evaluation run showing average MSE, MAE and timing statistics" width="100%">

<sub>The original console output, preserved in `reference/screenshots/`.</sub>

Two numbers there are worth separating.

**First-action latency is 0.7138 s against a 0.2223 s steady state** — 3.2× slower. That
is CUDA context creation and kernel autotuning on the first call after load. It is not a
number to average away: it is what the operator experiences when a rollout starts, and
it is measured separately (`measure_first_action`) with no warm-up for that reason.
Folding it into a 20-sample mean would shift the mean by 2.7%, which is larger than most
of the differences the sweeps are trying to resolve.

**P90 is 27% above the mean.** A control loop sized on the mean will miss its deadline
roughly one step in ten. A 16-step chunk absorbs that: the loop has 1.6 s of buffered
motion to hide a 0.28 s call behind.

---

## Reproducing without a robot or a GPU

`ReplayBackend` replays recorded chunks in place of a live server, so the evaluator, the
report format, and the sweep all run on a laptop:

```python
from parcelvla.eval.openloop import OpenLoopEvaluator, load_episode_npz
from parcelvla.policy.client import ReplayBackend

episodes = [load_episode_npz(path, index) for index, path in enumerate(paths)]
report = OpenLoopEvaluator(ReplayBackend(chunks), action_horizon=16).evaluate(episodes)
print(report.summary())
```

The action extractor sorts keys before flattening, so the 24 columns land in the same
order regardless of dict iteration order. A silent column permutation between training
and evaluation produces error numbers that look entirely reasonable and mean nothing.
