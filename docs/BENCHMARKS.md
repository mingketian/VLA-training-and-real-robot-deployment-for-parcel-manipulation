# Deployment benchmarks

Before a VLA policy goes on a robot, five questions have to be answered with numbers,
because each one has a failure mode that only appears in production.

All measurements: single **NVIDIA RTX A6000 48 GB**, Isaac GR00T-N1.7-**3B**, PyTorch
inference, `demo_data/droid_sample`, embodiment tag
`OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT`. Raw provenance in
`results/tables/provenance.json`; the source notes are preserved verbatim in
`reference/original/benchmark_notes_zh.md`.

The 7B variant was also deployed on the cell, but nothing here was measured on it — see
[MODEL_AND_TRAINING](MODEL_AND_TRAINING.md#two-checkpoints-one-of-them-measured) and
[COVERAGE](COVERAGE.md).

---

## 1. Does it fit?

See [MODEL_AND_TRAINING.md](MODEL_AND_TRAINING.md) for the per-module and
per-precision tables. The short version: 5.856 GB of FP16 weights, 6.476 GB measured
peak at H=8 with one frame, and the action head — not the LLM — is the largest module.

---

## 2. Is it fast enough?

| | |
|---|---:|
| Model load | 10.667 s |
| First action (cold, no warm-up) | 0.7138 s |
| Steady-state mean | 0.2223 s |
| P90 | 0.2828 s |
| Min / max | 0.1625 s / 0.2999 s |

A 10 Hz control loop has 0.1 s per step. A 0.2223 s inference does not fit that, and no
amount of optimisation was going to make it fit. **Action chunking is what makes the
rate achievable**: one call produces 16 steps, so the effective action rate is
16 / 0.2223 ≈ 72 steps/s against a 10 Hz requirement.

Warm-up is discarded from every latency measurement, and measured separately. The first
call after load runs 3.2× slower than steady state, and folding that into a 20-sample
mean shifts it by 2.7% — larger than most of the differences the sweeps are trying to
resolve.

---

## 3. What does the temporal window cost?

![Frame window](../results/figures/frame_window.svg)

| Frames | Delta indices | Latency | Action steps/s | vs 1 frame | Peak GPU |
|---:|---|---:|---:|---:|---:|
| 1 | `[0]` | 0.1555 s | 51.45 | 1.00× | 6.43 GB |
| 4 | `[-3..0]` | 0.2122 s | 37.70 | 1.36× | 6.94 GB |
| 8 | `[-7..0]` | 0.2828 s | 28.29 | 1.82× | 7.42 GB |
| 16 | `[-15..0]` | 0.4147 s | 19.29 | **2.67×** | 8.08 GB |

16 frames of history costs 2.67× the latency and 1.65 GB, and throughput drops to 37.5%
of single-frame. On this task the trade is one-sided: a parcel on a table is not a
partially-observable scene, the current frame contains what the policy needs, and the
history buys nothing that can be measured against what it costs.

This is worth stating precisely because the answer is task-specific and not general. A
task with occlusion, with objects that move on their own, or with any dependence on
velocity would spend that latency differently. Here it was measured and rejected, which
is a different claim from "we used one frame".

Note the contrast with **image resolution**, which is the knob people expect to be
expensive: 224×224 → 720p moves peak allocated memory from 3.997 GB to 4.326 GB, 8%
across a 10× increase in pixel count. The vision tower is fixed-size; frames stack, and
pixels mostly do not.

---

## 4. Does it stay up?

**30-minute soak at H=8**

| | |
|---|---:|
| Runs | 57 / 57 succeeded |
| Failures | 0 |
| Peak memory | 6631 MiB |
| Memory slope | **+227.5 MiB/hour** |
| Mean latency | 0.1874 s |
| Latency drift | **−15.01%** |
| Max temperature | 81 °C |

The memory slope is the leak detector. A flat slope over 30 minutes does not prove
there is no leak; a slope of hundreds of MiB per hour proves there is one, and that is
the only thing a short soak can establish. +227.5 MiB/hour on a 48 GB card is a shift's
worth of headroom, but it is not zero, and the honest statement is that a 30-minute
window cannot distinguish a slow leak from allocator warm-up.

Latency *fell* 15% over the run. That is caching and clock behaviour settling, not
improvement — but it is worth recording, because it means the deadline-relevant number
is the early one, not the average.

**10-minute extreme load: 16 frames + H=40**

| | |
|---|---:|
| Runs | 23 / 23 succeeded |
| Peak memory | 8275 MiB |
| Latency drift | +0.95% |
| Max temperature | 82 °C |
| Mean SM clock | 1366 MHz |
| Max power | 245 W |

At the worst configuration measured — the most frames and the longest chunk — nothing
degraded. 82 °C with no clock collapse and under 1% latency drift means thermal
throttling was not a limiting factor for this workload on this card. That question was
worth asking explicitly, because it is the standard objection to sustained inference on
a workstation GPU.

Neither soak ran longer than 30 minutes. Longer runs were not attempted because the
sessions were driven from a foreground SSH/VS Code connection that made multi-hour runs
impractical in the cell. The tables say 30 minutes and 10 minutes rather than implying
anything about a shift.

---

## 5. How many fit on one GPU?

![Concurrency](../results/figures/concurrency.svg)

At the extreme configuration (16 frames, H=40):

| Concurrent processes | Status | Peak memory | Peak temp |
|---:|---|---:|---:|
| 1 | success | 8275 MiB | 70 °C |
| 2 | success | 16523 MiB | 78 °C |
| 3 | success | 24780 MiB | 84 °C |
| 4 | **not tested** | — | — |

Memory scales almost exactly linearly: 8275 → 16523 → 24780 MiB, about 8.25 GB per
process, because nothing is shared between them. Three processes occupy roughly half of
a 48 GB card, so 5 concurrent inferences would be expected to approach the limit.

Row 4 says **`not_tested`, not `failed`**. Nobody ran it. The distinction is enforced in
the harness — `RunStatus.NOT_TESTED` is a separate value with its own docstring — because
a blank row in a capacity table is read as a limit by the next person to open it, and
that is how a measurement becomes a false claim.

---

## Running the harness

Every runner returns a dataclass, every dataclass serialises, and any point that could
not be measured is recorded rather than skipped:

```python
from parcelvla.bench.harness import horizon_sweep, frame_sweep, soak

suite = horizon_sweep(make_infer, horizons=(1, 5, 8, 16, 20, 40, 50))
print(suite.table())
suite.write("results/raw/horizon.json")

result = soak(infer, duration_s=1800, temperature_fn=read_gpu_temp)
print(result.verdict())      # "stable over the tested window"
```

A sweep point that raised is a `FAILED` (or `OOM`) point carrying its error message, not
a gap in the table. That is how the H=50 ceiling was found, and keeping it in the table
is what makes the ceiling legible.

---

## Regenerating the tables and figures

```bash
python tools/make_results.py           # results/tables/*.csv, *.json
python tools/make_figures.py           # results/figures/*.svg, *.png
python tools/make_architecture.py      # the pipeline diagram
python tools/make_architecture.py --check   # assert the diagram still matches
```

The tables are transcriptions of instrumented runs from the internship, not synthetic
data. `--check` fails the build if a figure quotes a metric that no longer matches its
table.
