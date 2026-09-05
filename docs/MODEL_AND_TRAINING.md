# The model, and what could actually be trained

## Isaac GR00T N1.7-3B

| | |
|---|---|
| Checkpoint | `GR00T-N1.7-3B` |
| Backbone | `Cosmos-Reason2-2B` |
| Total parameters | 3,144,016,000 |
| Weights at FP16 | 5.856 GB |
| Action chunk size | 40 (the ceiling; H=50 fails outright) |
| Embodiment tag | `OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT` |

Three modules, and the split is the first thing worth knowing about the model:

| Module | Parameters | FP32 | FP16 | INT8 | INT4 |
|---|---:|---:|---:|---:|---:|
| Action head (diffusion) | 1.620 B | 6.037 GB | 3.018 GB | 1.509 GB | 0.755 GB |
| LLM backbone | 1.117 B | 4.159 GB | 2.080 GB | 1.040 GB | 0.520 GB |
| Vision encoder (ViT) | 0.407 B | 1.516 GB | 0.758 GB | 0.379 GB | 0.190 GB |
| **Total** | **3.144 B** | **11.712 GB** | **5.856 GB** | **2.928 GB** | **1.464 GB** |

![Module memory](../results/figures/memory_split.svg)

**The action head is bigger than the language model.** That is not the intuition most
people bring to a "3B VLA", and it drives everything downstream: it is why the default
fine-tuning strategy trains just over half the network, why quantising the LLM saves
less than expected, and why LoRA on the usual attention targets misses the part of the
model that is actually doing the task-specific work.

These are weight-memory figures — a closed-form calculation, not a measurement. The
measured peak at H=8 with a single frame is **6.476 GB**, about 0.62 GB above the FP16
weights: activations, the CUDA context, and the allocator's workspace. Both numbers are
committed (`results/tables/param_memory.csv` and `precision_memory.csv`) so the gap
stays visible rather than being quietly conflated.

The same gap shows up under quantisation, and it grows in relative terms:

| Precision | Theoretical weights | Measured footprint | Measured peak |
|---|---:|---:|---:|
| FP16 / BF16 | 5.856 GB | — | 6.476 GB |
| INT8 | 2.928 GB | 3.53 GB | 4.18 GB |
| INT4 | 1.464 GB | 2.36 GB | 3.22 GB |

INT4 weights are a quarter of FP16's, but the *peak* is only half — the overhead that
does not quantise (context, workspace, activations) becomes the dominant term. Anyone
sizing a deployment from the parameter count alone will be wrong by a wider margin the
harder they quantise.

---

## What can be trained on one GPU

Four freeze strategies, each pushed to its maximum verified batch size on a single
NVIDIA RTX A6000 48 GB (`results/tables/freeze_strategies.csv`):

| Strategy | Trains | Trainable | Max batch | First OOM | Peak |
|---|---|---:|---:|---:|---:|
| **Action head (default)** | projector + diffusion head | 51.54% | **64** | 128 | 36.82 GB |
| Freeze LLM | ViT + projector + head | 64.49% | 16 | 32 | 43.58 GB |
| Freeze ViT | LLM + projector + head | 87.06% | — | **1** | 47.39 GB |
| Full fine-tune | everything | 100.00% | — | **1** | 47.40 GB |

![What fits on one GPU](../results/figures/freeze_strategies.svg)

Both of the bottom two OOM at batch size 1. The bottleneck is not activations and
therefore not batch size — it is Adam optimizer state. Two moments per trainable
parameter in FP32 is 8 bytes per parameter: at 2.7 B trainable that is 21.9 GB of
optimizer state alone, before gradients, before weights, before anything the forward
pass allocates. The OOM lands near `optimizer.step`, which is exactly where that
allocation happens.

Full fine-tuning on this card would need FSDP, ZeRO offload, an 8-bit optimizer, or
more cards. None of those were available in the cell, so the default strategy is not a
preference — it is the only configuration that runs:

```yaml
tune_llm: false            # 1.117 B frozen
tune_visual: false         # 0.407 B frozen
tune_projector: true
tune_diffusion_model: true
# -> 1,620,515,968 / 3,144,016,000 trainable = 51.54%
```

### Batch size is nearly free

| Batch | Peak memory | Samples/s | Loss |
|---:|---:|---:|---:|
| 1 | 36.616 GB | 0.038 | 0.234 |
| 8 | 36.593 GB | 0.263 | 0.421 |
| 32 | 36.735 GB | 0.991 | 0.399 |
| 64 | 36.819 GB | 1.875 | 0.396 |
| 128 | OOM (47.394 GB) | — | — |

Peak memory moves **0.2 GB between batch 1 and batch 64** while throughput rises 49×.
Under this strategy the footprint is dominated by weights, optimizer state and the
action head's fixed buffers, not by per-sample activations — so the correct batch size
is simply the largest one that fits, and 128 is not it.

The loss column is from short runs and is not a convergence result. It is included
because it is what was measured, and because the batch-1 value (0.234) being lower than
the rest is a small-sample artefact rather than evidence that batch 1 trains better.

### Gradient checkpointing does not help here

Measured, and it did not reduce peak memory under this strategy — it only cost
throughput. Gradient checkpointing trades compute for activation memory, and activation
memory is not what is full. It is a good default on a model whose forward pass
dominates; this is not one.

---

## LoRA: evaluated, not adopted

LoRA and QLoRA were the obvious lever to reach for, given that full fine-tuning OOMs.
The answer here is "measured, not assumed", and it is a negative result:

- **There is no native QLoRA training path in the Isaac-GR00T version used.** Adapters
  insert into the action head cleanly enough (`finetune_config.py`,
  `launch_finetune.py`), but the trainer path around quantised base weights was not
  complete, and finishing it was not the internship's task.
- **The memory pressure is in the wrong place for it.** LoRA's saving is on optimizer
  state for the modules it wraps. The module that has to be trained here is the 1.62 B
  diffusion action head — the very part a low-rank adapter is least suited to, and the
  part that most of the parameter count lives in.
- **N1.7's design does not lean that way.** The upstream guidance for this checkpoint
  is full-parameter or head fine-tuning rather than adapters.

Meanwhile the default strategy already fits at batch 64 with 11 GB to spare, so the
problem LoRA would solve does not exist on this configuration. The config file keeps a
disabled LoRA block with the settings that were tested, so the question does not have
to be re-opened from scratch.

`configs/finetune_n17_3b.yaml` records all of the above.

---

## Training-time horizon versus deployed horizon

The dataset declares `action_horizon: 16`. The deployed rollout also runs at 16. These
are separate settings and the relationship between them is one-directional: **a
checkpoint cannot emit a chunk longer than it was trained to produce.** Deploying at a
shorter horizon than trained is always safe; the reverse is not, and it fails as a
shape error at inference rather than as a degraded policy, which is at least loud.

There is a test asserting the shipped training config's horizon is at least the shipped
deployment config's.

### A short fine-tune did not improve open-loop error

An 8-step action-head fine-tune over roughly 512 samples (~57 s of training) produced a
checkpoint whose open-loop action error was not better than the baseline's. That is the
expected outcome for that amount of data and it is recorded rather than omitted: it is
the control that says the evaluation pipeline is measuring the policy and not measuring
itself.

---

## Reproducing

Training runs against upstream Isaac-GR00T, not against this package:

```bash
# upstream repo
bash examples/finetune.sh          # -> gr00t/experiment/launch_finetune.py

# this repo supplies the dataset and the settings
parcelvla convert recordings/ --out data/parcel_v1
parcelvla modality --frames 1 --horizon 16 --out data/parcel_v1
# configs/finetune_n17_3b.yaml
```

Then serve the checkpoint and evaluate it before it touches the robot — see
[EVALUATION.md](EVALUATION.md).
