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

## LoRA: scoped, priced, and not adopted

LoRA was the obvious lever to reach for, given that full fine-tuning OOMs. It was taken
seriously enough to inventory and price, and then not adopted — for reasons that are
worth separating into *what was measured*, *what was blocked*, and *what was simply not
needed*.

### What was measured: the target inventory

The N1.7-3B safetensors were read directly and **472 linear weight matrices** scanned,
grouped by the three places an adapter could plausibly go, and priced at four ranks via
`params = rank × (in_features + out_features)`:

| Target group | Modules matched | Targets |
|---|---:|---|
| LLM only | 112 | `q_proj` `k_proj` `v_proj` `o_proj` `gate_proj` `up_proj` `down_proj` |
| Vision only | 104 | `qkv` `proj` `linear_fc1` `linear_fc2` |
| Action head | 216 | `to_q` `to_k` `to_v` `to_out.0` `ff.net.0.proj` `ff.net.2` |

| Rank | LLM only | Vision only | Action head | FP16 adapter (action head) |
|---:|---:|---:|---:|---:|
| 8 | 4.98 M | 3.60 M | 8.39 M | 16 MB |
| 16 | 9.96 M | 7.21 M | 16.78 M | 32 MB |
| 32 | 19.92 M | 14.42 M | 33.55 M | 64 MB |
| 64 | 39.85 M | 28.84 M | 67.11 M | 128 MB |

Typical `alpha = 2 × rank`. Full table in `results/tables/lora_ranks.csv`, inventory in
`lora_scan.json`.

**The adapters themselves are tiny.** Even the largest configuration measured — action
head, rank 64 — is 67 M trainable parameters and a 128 MB FP16 adapter, against the
1.62 B trainable parameters of plain head fine-tuning. On paper that is a 24× reduction
in what the optimizer has to carry.

That number is also the reason to be careful with it: adapter weight memory is not
training memory. The base model, activations, gradients and optimizer states are all
still there, and only the last two shrink.

### What was blocked

**No real rank sweep was run.** Not memory, not convergence, not open-loop MSE/MAE, not
the effect of alpha. The Isaac-GR00T version in use had no stable LoRA-only PEFT training
entry point, and the manual QLoRA/PEFT patch never trained cleanly.

This is stated rather than papered over. An estimate of adapter size is not a result
about fine-tuning quality, and presenting the first as if it were the second is the
easiest way to overstate this kind of work.

### What was not needed

The default strategy already fits at batch 64 with 11 GB of headroom on the card. The
problem LoRA solves — *the optimizer state does not fit* — does not exist on this
configuration. It would matter on a smaller card, or if the LLM had to be adapted, and
the inventory above is exactly what a future attempt would start from.

There is also a design argument against it here. LoRA's saving is on optimizer state for
the modules it wraps, and the module that has to be trained for this task is the 1.62 B
diffusion action head — a low-rank adapter is not obviously the right fit for a diffusion
head, and upstream guidance for this checkpoint favours full-parameter or head
fine-tuning over adapters.

`configs/finetune_n17_3b.yaml` keeps a disabled LoRA block with the settings that were
scoped, so the question does not have to be re-opened from scratch.

---

## Quantisation: which formats actually run

A weight-size calculator will quote a number for any precision. Whether the full VLA
*runs* in it is a separate question, and the two get conflated constantly:

| Precision | Status | Theoretical | Measured footprint |
|---|---|---:|---:|
| FP32 | runs | 11.712 GB | — |
| FP16 / BF16 | runs | 5.856 GB | — |
| FP8 | **not supported** | 2.928 GB | — |
| INT8 | runs | 2.928 GB | 3.53 GB |
| INT4 | runs | 1.464 GB | 2.36 GB |
| GGUF / AWQ / GPTQ Q4 | **not supported** | 1.464 GB | — |

FP8 needs a Hopper card plus an official FP8 path or TransformerEngine adaptation;
neither was available, so no FP8 training conclusion is drawn.

GGUF, AWQ and GPTQ have no directly runnable format for the full GR00T-N1.7 VLA. A Q4
figure can be quoted for an LLM-backbone-only conversion, but that is a different model
and the 1.464 GB belongs to it, not to this one. It is recorded as a **direction**, not
as a capability.

---

## Two checkpoints, one of them measured

Both **N1.7-3B and N1.7-7B were deployed** on the cell and run through the PyTorch
inference pipeline. Only the 3B was instrumented: every table under `results/tables/` is
the 3B checkpoint on one A6000 48 GB, and the module split above was read out of that
checkpoint's weights.

That distinction is in the code rather than only in prose:

| | N1.7-3B | N1.7-7B |
|---|---|---|
| Total parameters | 3.144 B, read from the weights | ~7 B, nominal scale |
| Module split | measured | **not recorded** |
| `benchmarked` | `True` | `False` |
| Measured rows reused for it | — | **never** |

`trainable_parameters()` refuses to price a partial freeze on a variant with no module
split, rather than assuming the 3B's 51.5 / 35.5 / 13.0 ratio carries over:

```console
$ parcelvla plan --model n1.7-7b --strategy action_head --batch 8
error: action_head needs a per-module parameter count, and GR00T-N1.7-7B has none
recorded — only the 3B checkpoint's weights were read out. Either supply the split or
plan against n1.7-3b.
```

What *can* be said about the 7B follows from the 16-bytes-per-trainable-parameter model
and nothing else. A full fine-tune projects to about **114 GB**, which is two and a half
A6000s — so the conclusion that held for the 3B holds harder: on one card, the only
strategy is to freeze most of it.

```console
$ parcelvla plan --model n1.7-7b --strategy full --batch 1
error: estimated peak 113.9 GB exceeds the 48 GB card. This configuration was not
measured, so the estimate is all there is - GR00T-N1.7-7B was never benchmarked here,
so this is a projection from the 3B measurements. Freeze more, use more cards, or
measure it.
```

For inference the arithmetic is friendlier and still only arithmetic: 7 B at FP16 is
about 13 GB of weights against the 3B's 5.86 GB, plus the same roughly 0.6 GB of context
and workspace the 3B measurement showed. That fits one 48 GB card comfortably, which is
consistent with both checkpoints having been served — but it is a projection, and this
repository does not have a measurement to put next to it.

For wider context, the tiers this sits in:

| Tier | Parameters | This project |
|---|---|---|
| Light | 3 B, 7 B | **both deployed**, 3 B benchmarked |
| Mid | 13 B | — |
| Large | > 13 B | — |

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
