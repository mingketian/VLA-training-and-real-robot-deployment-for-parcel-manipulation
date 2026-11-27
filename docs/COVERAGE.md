# What the source material contains, and where each part of it lives

The internship produced two working documents — a benchmark log and a task fine-tuning
brief — plus a set of deployed scripts. This page maps every item in them to where it
ended up, and, more importantly, **names the items that were never measured** so nobody
has to reverse-engineer that from an absence.

Both source documents are preserved verbatim in
[`reference/original/`](../reference/original/).

---

## Benchmark log — *VLA 测试指标*

### 1. GPU memory

| Item | Where | Status |
|---|---|---|
| FP16/BF16 baseline runtime memory | `horizon_sweep.csv` · `precision_memory.csv` | measured |
| Per-module split (ViT / LLM / action head) | `param_memory.csv` · `memory_split.svg` | measured |
| Theoretical weights at every precision | `precision_memory.csv` | computed |
| INT8 / INT4 real load | `precision_memory.csv` | measured |
| FP8 | `quantization_support.csv` | **not supported** — needs Hopper + FP8 path |
| GGUF / AWQ / GPTQ | `quantization_support.csv` | **not supported** for the full VLA |
| Multi-frame stacking, 1/4/8/16 | `frame_sweep.csv` · `frame_window.svg` | measured |
| Image resolution 224 → 720p | `resolution_sweep.csv` | measured |

### 2. Inference speed

| Item | Where | Status |
|---|---|---|
| First-action latency | `deployment_eval.json` · `first_action_latency_s` | measured |
| End-to-end latency | `deployment_eval.json` | measured |
| Steady-state action steps/s | `horizon_sweep.csv` | measured |
| Sliding-window slowdown at 4/8/16 frames | `frame_sweep.csv` · `slowdown_x` | measured |
| Action-sequence length 1/5/8/20/40/50 | `horizon_sweep.csv` | measured, incl. the H=50 failure |
| Memory growth vs sequence length | `horizon_sweep.csv` · `peak_gpu_GB` | measured — flat |
| Accuracy vs sequence length | `horizon_sweep.csv` · `mse`, `mae` | measured |

### 3. Fine-tuning and training

| Item | Where | Status |
|---|---|---|
| Four freeze strategies, max batch each | `freeze_strategies.csv` · `freeze_strategies.svg` | measured |
| Batch sweep 1 → 128 | `finetune_batch.csv` | measured |
| Training throughput (samples/s, steps/s) | `finetune_batch.csv` | measured |
| Trainable-parameter split | `trainable_parameters.json` | measured |
| Gradient checkpointing | [MODEL_AND_TRAINING](MODEL_AND_TRAINING.md) | measured — no benefit here |
| LoRA target inventory, 472 matrices | `lora_scan.json` | measured |
| LoRA adapter sizing, rank 8/16/32/64 × 3 groups | `lora_ranks.csv` | **estimated**, not trained |
| LoRA real rank sweep (memory, convergence, fit) | — | **not run** — no stable LoRA-only PEFT entry point |
| QLoRA INT4 fine-tuning | [MODEL_AND_TRAINING](MODEL_AND_TRAINING.md) | **not completed** — manual patch never trained cleanly |
| FP8 training | `quantization_support.csv` | **not attempted** — wrong GPU architecture |
| Short 8-step fine-tune vs baseline | [MODEL_AND_TRAINING](MODEL_AND_TRAINING.md) | measured — no open-loop improvement |

### 4. Stability and stress

| Item | Where | Status |
|---|---|---|
| 2 h / 6 h / 12 h full-load soak | [BENCHMARKS](BENCHMARKS.md) | **not run** — foreground SSH/VS Code session made it impractical |
| 30-minute smoke soak | `stability_soak.json` | measured — 57/57, +227.5 MiB/hr, −15.01% latency |
| Extreme load, 16 frames + H=40 | `extreme_load.json` | measured — 23/23, +0.95% drift |
| Concurrency 1 / 2 / 3 | `concurrency.csv` · `concurrency.svg` | measured |
| Concurrency 4+ | `concurrency.csv` | **not tested** — recorded as `not_tested`, not as a limit |
| Thermal throttling | `stability_soak.json` · `extreme_load.json` | measured — 81–82 °C, no clock collapse |
| Power draw | `stability_soak.json` · `extreme_load.json` | measured — 199.8 W soak, 245.3 W extreme |

### 5. Model scale reference

| Item | Where | Status |
|---|---|---|
| 3 B / 7 B / 13 B / >13 B tiers | [MODEL_AND_TRAINING](MODEL_AND_TRAINING.md) | context |
| **7 B checkpoint** | `MODEL_VARIANTS["n1.7-7b"]` | **deployed, not benchmarked.** Every table here is the 3 B |

---

## Task brief — *VLA 特定任务微调*

| Item | Where | Status |
|---|---|---|
| Task: pick bagged parcels into a crate | [TASK](TASK.md) · `task/parcel_pick.py` | implemented |
| Right arm from home → approach → grasp → lift | `PARCEL_PICK.phases` | implemented |
| Hand-off to a control program after the lift | `deploy/arbiter.py` | implemented |
| Training data: video + EEF trajectory + middle finger | [DATA](DATA.md) · `data/convert.py` | implemented |
| Middle finger 0–82°, normalised by recorded max | `TaskSpec.gripper_range_deg` | implemented |
| Pose is `(x, y, z, rx, ry, rz)` | `EmbodimentSpec.eef_dim` | implemented |
| GR00T 1.7 official finetune script | `configs/finetune_n17_3b.yaml` | configured |
| Strategy 1 — action head only | `FreezeStrategy.ACTION_HEAD` | measured |
| Strategy 2 — action head + vision output layer + N below | `FreezeStrategy.ACTION_HEAD_PLUS_VISION_TOP` | implemented, **estimated not measured** |
| `ActionType.EEF` / `NonEEF`, 6 EEF + 1 non-EEF | `TaskSpec.action_dim == 7` | implemented |
| Three camera views | `TaskSpec.camera_roles` | implemented |
| `loss < 0.01` gate | `ConvergenceGate` | implemented |
| `action = absolute` vs `action = relative` | `ActionEncoding` | implemented — absolute refused as a deployment plan |
| Is `rxyz` rotvec or Euler? | `train/rotation.py` · `parcelvla convention` | **answered from data**: rotvec |
| Offline evaluation | [EVALUATION](EVALUATION.md) · `eval/openloop.py` | implemented |
| Next: RL / sim / policy optimisation / real deployment | [RL](RL.md) · `rl/` | designed and tested, **no closed-loop RL results** |
| Next: ICRA / CoRL VLA & VLM literature | [RELATED_WORK](RELATED_WORK.md) | positioned |

---

## Résumé claims, checked against the repository

| Claim | Backed by |
|---|---|
| End-to-end VLA training and real-robot deployment for parcel manipulation | The whole pipeline; [TASK](TASK.md) |
| **16-step continuous action-chunk control** | `EmbodimentSpec.action_horizon = 16`, `configs/deploy_grasp_lift.yaml`, `ActionChunkBuffer` |
| Isaac GR00T N1.7-**3B** deployed | Every table under `results/tables/`; `MODEL_VARIANTS["n1.7-3b"]` |
| Isaac GR00T N1.7-**7B** deployed | `MODEL_VARIANTS["n1.7-7b"]` — deployed, **not benchmarked here**. See below |
| PyTorch multimodal inference pipeline | `policy/client.py`, `provenance.json` (`inference_mode: pytorch`) |
| Validating temporal-frame behaviour | `frame_sweep.csv` |
| Validating action-horizon behaviour | `horizon_sweep.csv` |
| Validating GPU-memory behaviour | `param_memory.csv`, `precision_memory.csv`, `resolution_sweep.csv` |
| Validating runtime stability | `stability_soak.json`, `extreme_load.json` |
| Validating concurrent inference | `concurrency.csv` |
| Normalised output → relative EEF translation, rotation, finger commands | `control/arm.py`, `control/hand.py` |
| Closed-loop grasp-and-lift | `deploy/node.py`, `deploy/arbiter.py` |
| Open-loop policy evaluation, MSE/MAE, horizon sweeps | `eval/openloop.py`, `horizon_sweep.csv` |
| SpaceMouse corrections at policy-induced failure states | `teleop/spacemouse.py`, `dagger/teleop.py` |
| DAgger-style aggregation of corrective segments | `dagger/corrections.py` |
| ~30% → 55% autonomous grasp-and-lift success; reduced human intervention | `dagger_rounds.csv` — success is **reported**, not reproducible here; intervention reduction is qualitative |

> **Both checkpoints were deployed; only one was instrumented.** The benchmark log
> records a single checkpoint — GR00T-N1.7-**3B**, at `/home/siasuns2/models/GR00T-N1.7-3B`,
> on one A6000 48 GB — and every table under `results/tables/` is that one. The 7B
> variant was also run on the cell, but no measurement of it survives in the source
> material.
>
> The repository represents that distinction rather than smoothing it over.
> `MODEL_VARIANTS` carries both; the 3B has its module split read out of the weights and
> `benchmarked=True`; the 7B has a nominal total, **no module split**, and
> `benchmarked=False`. Planning a partial freeze against the 7B raises rather than
> guessing a plausible module ratio, the 3B's measured rows are never reused to validate
> a 7B plan, and every 7B figure is labelled a projection:
>
> ```console
> $ parcelvla plan --model n1.7-7b --strategy action_head --batch 8
> error: action_head needs a per-module parameter count, and GR00T-N1.7-7B has none
> recorded — only the 3B checkpoint's weights were read out.
> ```
>
> If the 7B numbers exist somewhere, adding them is one `ModelVariant` and the tables
> follow.

---

## The three kinds of number in this repository

**Measured.** Instrumented runs on one NVIDIA RTX A6000 48 GB during the internship.
Committed under `results/tables/`, reproducible against the same checkpoint.

**Reported.** Outcomes observed on SIASUN's proprietary hardware with their parcels —
the grasp-and-lift success rates. Not reproducible here, and labelled on every figure
that carries them.

**Computed or estimated.** Closed-form results with no run behind them: theoretical
weight memory, LoRA adapter sizing, the training-memory model, the rotation-approximation
error. Each is marked as such where it appears.

A fourth category is deliberately empty: nothing here is inferred from a plausible
assumption and then presented as one of the three above.
