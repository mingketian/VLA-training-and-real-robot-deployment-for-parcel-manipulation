"""Write the committed result tables in results/tables/.

Every number here was **measured during the Siasun internship** on the deployment
hardware, and is transcribed from the run notes preserved at
``reference/original/benchmark_notes_zh.md`` and the evaluation console output in
``reference/screenshots/``. Provenance is recorded per table so a reader can trace any
figure back to the run that produced it.

Hardware, unless a row says otherwise:
  NVIDIA RTX A6000 48 GB · PyTorch inference · GR00T-N1.7-3B
  backbone Cosmos-Reason2-2B · demo_data/droid_sample
  embodiment tag OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT

Run with:  python tools/make_results.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"

PROVENANCE = {
    "source": "Siasun Robotics internship, Jun-Aug 2025",
    "hardware": "NVIDIA RTX A6000 48GB",
    "model": "Isaac GR00T-N1.7-3B (backbone Cosmos-Reason2-2B)",
    "dataset": "demo_data/droid_sample",
    "embodiment_tag": "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT",
    "inference_mode": "pytorch",
    "notes": "reference/original/benchmark_notes_zh.md",
}

# ── 1. model parameter and memory split ───────────────────────────────────
PARAM_MEMORY = [
    # module, params_B, fp32_GB, fp16_GB
    ("action_head", 1.620, 6.0369, 3.0184),
    ("llm_backbone", 1.117, 4.1594, 2.0797),
    ("vision_encoder", 0.407, 1.5160, 0.7580),
    ("total", 3.144, 11.7124, 5.8562),
]

# ── 2. weight memory by precision ─────────────────────────────────────────
PRECISION_MEMORY = [
    # precision, theoretical_GB, measured_footprint_GB, measured_peak_GB
    ("fp32", 11.7124, None, None),
    ("fp16_bf16", 5.8562, None, None),
    ("fp8", 2.9281, None, None),
    ("int8", 2.9281, 3.53, 4.18),
    ("int4", 1.4640, 2.36, 3.22),
]

# ── 3. action horizon sweep ───────────────────────────────────────────────
# The curve that set the deployment horizon: throughput rises with H, accuracy falls.
HORIZON_SWEEP = [
    # horizon, status, avg_latency_s, action_steps_per_s, mse, mae, peak_gpu_GB, infer_calls
    (1, "ok", 0.1750, 5.71, 0.005419, 0.042662, 6.4756, 398),
    (5, "ok", 0.1871, 26.72, 0.012633, 0.063183, 6.4756, 78),
    (8, "ok", 0.1856, 43.10, 0.020060, 0.077082, 6.4756, 48),
    (20, "ok", 0.1672, 119.62, 0.057632, 0.130732, 6.4756, 18),
    (40, "ok", 0.1638, 244.20, 0.126285, 0.198804, 6.4756, 8),
    (50, "failed", None, None, None, None, 6.4756, 0),
]

# ── 4. temporal frame-count sweep ─────────────────────────────────────────
FRAME_SWEEP = [
    # frames, delta_indices, avg_latency_s, action_steps_per_s, slowdown_x, speed_pct, peak_gpu_GB
    (1, "[0]", 0.1555, 51.45, 1.00, 100.0, 6.43),
    (4, "[-3..0]", 0.2122, 37.70, 1.36, 73.3, 6.94),
    (8, "[-7..0]", 0.2828, 28.29, 1.82, 55.0, 7.42),
    (16, "[-15..0]", 0.4147, 19.29, 2.67, 37.5, 8.08),
]

# ── 5. input resolution ───────────────────────────────────────────────────
RESOLUTION_SWEEP = [
    ("224x224", 3.997),
    ("384x384", 4.086),
    ("512x512", 4.192),
    ("720p", 4.326),
]

# ── 6. fine-tuning batch sweep ────────────────────────────────────────────
# Strategy: freeze ViT, freeze LLM, train projector + diffusion action head.
FINETUNE_BATCH = [
    (1, "success", 36.6162, 0.038, 0.038, 0.2339),
    (2, "success", 36.7334, 0.064, 0.032, 0.7406),
    (4, "success", 36.7979, 0.124, 0.031, 0.4880),
    (8, "success", 36.5928, 0.263, 0.033, 0.4211),
    (16, "success", 36.6377, 0.479, 0.030, 0.3964),
    (32, "success", 36.7354, 0.991, 0.031, 0.3992),
    (64, "success", 36.8193, 1.875, 0.029, 0.3959),
]

# Four freeze strategies, each pushed to its maximum verified batch size on one A6000
# 48 GB. The ordering is the finding: what you unfreeze dominates, and batch size barely
# moves the peak at all under the default strategy.
FREEZE_STRATEGIES = [
    ("action_head_default", "projector + diffusion action head",
     1_620_515_968, 51.54, 64, "128", 36.6162, 36.8193),
    ("freeze_llm", "ViT + projector + action head",
     2_027_473_024, 64.49, 16, "32", 42.52, 43.5791),
    ("freeze_vit", "LLM + projector + action head",
     2_737_058_944, 87.06, 0, "1", 47.39, 47.39),
    ("full", "everything",
     3_144_016_000, 100.00, 0, "1", 47.3975, 47.3975),
]

# How much error component-wise differencing of rotation vectors incurs, as a function
# of per-step rotation size. Computed from parcelvla.train.rotation over 400 random
# steps per scale; see tests/test_task_and_train.py. This is a property of the
# parameterisation, not a measurement of the robot - but it is what decides whether
# data/convert.py may subtract rotations or must compose them on SO(3).
ROTATION_APPROXIMATION = [
    (0.005, 0.29, 0.0091),
    (0.010, 0.57, 0.0267),
    (0.020, 1.15, 0.0950),
    (0.050, 2.86, 0.6089),
    (0.100, 5.73, 2.7344),
    (0.150, 8.59, 6.8435),
    (0.350, 20.05, 19.4194),
]

# LoRA target-module inventory and adapter sizing. Read directly from the N1.7-3B
# safetensors: 472 linear weight matrices scanned, grouped by target, and priced at
# rank = 8/16/32/64 via params = rank x (in_features + out_features).
#
# These are ESTIMATES of adapter size, not measurements of a training run. No real LoRA
# rank sweep was completed - the Isaac-GR00T version in use had no stable LoRA-only PEFT
# training entry point, and the QLoRA/PEFT patch never trained cleanly. The estimates are
# committed because they are what decides whether the direction is worth the plumbing;
# the training results are absent because they were never obtained.
LORA_SCAN = {
    "linear_matrices_scanned": 472,
    "formula": "params = rank * (in_features + out_features)",
    "alpha_rule": "alpha = 2 * rank",
    "matched_modules": {
        "llm_only": 112,
        "vision_only": 104,
        "action_head_common": 216,
    },
    "targets": {
        "llm_only": ["q_proj", "k_proj", "v_proj", "o_proj",
                     "gate_proj", "up_proj", "down_proj"],
        "vision_only": ["qkv", "proj", "linear_fc1", "linear_fc2"],
        "action_head_common": ["to_q", "to_k", "to_v", "to_out.0",
                               "ff.net.0.proj", "ff.net.2"],
    },
    "completed": [
        "target module inventory",
        "trainable-parameter estimate per rank",
        "adapter weight memory per rank",
    ],
    "not_completed": [
        "real training memory per rank",
        "convergence speed per rank",
        "open-loop MSE/MAE per rank",
        "real effect of alpha",
    ],
    "blocker": (
        "no stable LoRA-only PEFT training entry point in the Isaac-GR00T version used; "
        "the manual QLoRA/PEFT patch never trained cleanly"
    ),
}

LORA_RANKS = [
    ("llm_only", 8, 4_980_736, 9.50, 19.00, 16),
    ("llm_only", 16, 9_961_472, 19.00, 38.00, 32),
    ("llm_only", 32, 19_922_944, 38.00, 76.00, 64),
    ("llm_only", 64, 39_845_888, 76.00, 152.00, 128),
    ("vision_only", 8, 3_604_480, 6.88, 13.75, 16),
    ("vision_only", 16, 7_208_960, 13.75, 27.50, 32),
    ("vision_only", 32, 14_417_920, 27.50, 55.00, 64),
    ("vision_only", 64, 28_835_840, 55.00, 110.00, 128),
    ("action_head_common", 8, 8_388_608, 16.00, 32.00, 16),
    ("action_head_common", 16, 16_777_216, 32.00, 64.00, 32),
    ("action_head_common", 32, 33_554_432, 64.00, 128.00, 64),
    ("action_head_common", 64, 67_108_864, 128.00, 256.00, 128),
]

# Which quantised formats the full VLA can actually run in, as opposed to which ones a
# weight-size calculator will happily quote a number for.
QUANTIZATION_SUPPORT = [
    ("fp32", "runs", 11.7124, "", "reference precision"),
    ("fp16_bf16", "runs", 5.8562, "", "the deployed precision"),
    ("fp8", "not_supported", 2.9281, "",
     "needs Hopper plus an official FP8 path or TransformerEngine adaptation"),
    ("int8", "runs", 2.9281, 3.53, "loaded; measured footprint above the theoretical"),
    ("int4", "runs", 1.4640, 2.36, "loaded; measured footprint above the theoretical"),
    ("gguf_awq_gptq_q4", "not_supported", 1.4640, "",
     "no directly runnable format for the full GR00T-N1.7 VLA; a Q4 number can be "
     "quoted for an LLM-backbone-only or custom conversion, and that is a different "
     "model"),
]

TRAINABLE = {
    "total_parameters": 3_144_016_000,
    "trainable_parameters": 1_620_515_968,
    "trainable_percent": 51.54,
    "tune_llm": False,
    "tune_visual": False,
    "tune_projector": True,
    "tune_diffusion_model": True,
}

# ── 7. stability: 30-minute inference soak ────────────────────────────────
STABILITY_SOAK = {
    "test": "stress_infer_h8_30min_smoke",
    "action_horizon": 8,
    "duration_min": 30,
    "runs": 57,
    "successes": 57,
    "failures": 0,
    "first_memory_MiB": 15,
    "last_memory_MiB": 6631,
    "max_memory_MiB": 6631,
    "avg_memory_MiB": 4361.94,
    "memory_slope_MiB_per_hour": 227.51,
    "first_avg_latency_s": 0.1985,
    "last_avg_latency_s": 0.1687,
    "avg_latency_s": 0.1874,
    "latency_change_pct": -15.01,
    "avg_mse": 0.020060,
    "avg_mae": 0.077082,
    "max_temperature_C": 81,
    "avg_temperature_C": 76.47,
    "max_power_W": 199.77,
}

# ── 8. extreme single-process load ────────────────────────────────────────
EXTREME_LOAD = {
    "test": "stress_extreme_frames16_h40_10min",
    "frames": 16,
    "action_horizon": 40,
    "duration_min": 10,
    "runs": 23,
    "successes": 23,
    "failures": 0,
    "max_memory_MiB": 8275,
    "avg_memory_MiB": 4555.75,
    "max_temperature_C": 82,
    "avg_temperature_C": 76,
    "avg_sm_clock_MHz": 1366.34,
    "max_power_W": 245.32,
    "first_avg_latency_s": 0.4091,
    "last_avg_latency_s": 0.4130,
    "avg_latency_s": 0.4435,
    "latency_change_pct": 0.95,
    "avg_mse": 0.119782,
    "avg_mae": 0.197621,
    "inference_steps_per_s": 2.25,
    "action_steps_per_s": 90.2,
}

# ── 9. concurrent inference ───────────────────────────────────────────────
# frames16 + H=40, several inference processes sharing one A6000.
CONCURRENCY = [
    (1, "success", 8275, 70, 0, 0),
    (2, "success", 16523, 78, 0, 0),
    (3, "success", 24780, 84, 0, 0),
    (4, "not_tested", None, None, None, None),
]

# ── 10. deployment open-loop evaluation ───────────────────────────────────
DEPLOY_EVAL = {
    "action_horizon": 8,
    "trajectories": 2,
    "action_dim": 17,
    "state_frames_traj2": 411,
    "gt_action_frames": 200,
    "avg_mse": 0.020060,
    "avg_mae": 0.077082,
    "traj2_mse": 0.03685898353288088,
    "traj2_mae": 0.11659365978509467,
    "model_load_s": 10.6670,
    "dataset_load_s": 0.0016,
    "total_inference_s": 10.6709,
    "total_inference_steps": 48,
    "avg_inference_s": 0.2223,
    "min_inference_s": 0.1625,
    "max_inference_s": 0.2999,
    "p90_inference_s": 0.2828,
    "first_action_latency_s": 0.7138,
}

# ── 11. DAgger rounds ─────────────────────────────────────────────────────
# Real-robot grasp-and-lift rollouts, before and after corrective aggregation.
DAGGER_ROUNDS = [
    ("baseline", "demonstrations only", 0.30, 0.70),
    ("dagger_r1", "+ corrective segments", 0.55, 0.35),
]


def write_csv(name: str, header: list[str], rows: list[tuple]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(["" if value is None else value for value in row])
    print(f"wrote {TABLES / name}")


def write_json(name: str, payload: dict) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {TABLES / name}")


def main() -> None:
    write_json("provenance.json", PROVENANCE)

    write_csv(
        "param_memory.csv",
        ["module", "params_B", "fp32_GB", "fp16_GB"],
        PARAM_MEMORY,
    )
    write_csv(
        "precision_memory.csv",
        ["precision", "theoretical_GB", "measured_footprint_GB", "measured_peak_GB"],
        PRECISION_MEMORY,
    )
    write_csv(
        "horizon_sweep.csv",
        [
            "action_horizon", "status", "avg_latency_s", "action_steps_per_s",
            "mse", "mae", "peak_gpu_GB", "inference_calls",
        ],
        HORIZON_SWEEP,
    )
    write_csv(
        "frame_sweep.csv",
        [
            "frames", "delta_indices", "avg_latency_s", "action_steps_per_s",
            "slowdown_x", "speed_pct_of_1frame", "peak_gpu_GB",
        ],
        FRAME_SWEEP,
    )
    write_csv("resolution_sweep.csv", ["resolution", "peak_allocated_GB"], RESOLUTION_SWEEP)
    write_csv(
        "finetune_batch.csv",
        ["batch_size", "status", "max_memory_GB", "samples_per_s", "steps_per_s", "train_loss"],
        FINETUNE_BATCH,
    )
    write_csv(
        "concurrency.csv",
        ["processes", "status", "peak_memory_MiB", "peak_temp_C", "oom_events", "failures"],
        CONCURRENCY,
    )
    write_csv(
        "dagger_rounds.csv",
        ["round", "description", "autonomous_success_rate", "intervention_rate"],
        DAGGER_ROUNDS,
    )

    write_csv(
        "freeze_strategies.csv",
        ["strategy", "trains", "trainable_parameters", "trainable_percent",
         "max_verified_batch", "first_oom_batch", "batch1_peak_GB", "max_batch_peak_GB"],
        FREEZE_STRATEGIES,
    )

    write_csv(
        "rotation_approximation.csv",
        ["per_step_rad", "per_step_deg", "mean_error_deg"],
        ROTATION_APPROXIMATION,
    )

    write_csv(
        "lora_ranks.csv",
        ["target_group", "rank", "trainable_params", "fp16_adapter_MB",
         "fp32_adapter_MB", "alpha_typical"],
        LORA_RANKS,
    )
    write_csv(
        "quantization_support.csv",
        ["precision", "status", "theoretical_GB", "measured_footprint_GB", "note"],
        QUANTIZATION_SUPPORT,
    )

    write_json("lora_scan.json", LORA_SCAN)
    write_json("trainable_parameters.json", TRAINABLE)
    write_json("stability_soak.json", STABILITY_SOAK)
    write_json("extreme_load.json", EXTREME_LOAD)
    write_json("deployment_eval.json", DEPLOY_EVAL)


if __name__ == "__main__":
    main()
