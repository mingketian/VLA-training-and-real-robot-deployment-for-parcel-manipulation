"""Render the figures in results/figures/ from results/tables/.

Every figure plots numbers measured during the internship on the deployment hardware,
and carries a provenance line saying so. Amber leads the palette because the whole
project is an industrial cell; blue and aqua carry the secondary series.

Run with:  python tools/make_figures.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

# Palette. Validated for WCAG contrast on the light surface and for CIELAB separation
# under normal vision plus protanopia, deuteranopia and tritanopia, on exactly the pairs
# that appear together in a figure. Violet is the highlight, rose marks a failure or a
# ceiling, neutral is the de-emphasised fill and is never used for text.
VIOLET, TEAL, OCHRE, ROSE = "#5b4fd1", "#0d857c", "#9a6a05", "#a12f52"
NEUTRAL = "#c9c6d2"
SURFACE = "#fbfaf9"
INK, INK_SOFT, INK_MUTED = "#14131a", "#4a4757", "#7d798c"
GRID = "#e9e7ee"
CORNER_PX = 4.0

PROVENANCE = (
    "Measured during the Siasun Robotics internship (Jun–Aug 2025) · "
    "NVIDIA RTX A6000 48 GB · Isaac GR00T-N1.7-3B · PyTorch inference"
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "svg.fonttype": "none",
})


def read_table(name: str) -> list[dict[str, str]]:
    with (TABLES / name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _radius(ax, axis: str) -> float:
    ax.figure.canvas.draw()
    bbox = ax.get_window_extent()
    if axis == "x":
        span = ax.get_xlim()[1] - ax.get_xlim()[0]
        return CORNER_PX / max(bbox.width, 1.0) * span
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    return CORNER_PX / max(bbox.height, 1.0) * span


def rounded_bar(ax, x: float, height: float, width: float, color: str) -> None:
    """A bar with rounded data-end corners, square on the baseline."""
    rx = min(_radius(ax, "x"), width / 2)
    ry = min(_radius(ax, "y"), abs(height) / 2) if height else 0.0
    x0, x1 = x - width / 2, x + width / 2
    verts = [
        (x0, 0), (x0, height - ry), (x0, height), (x0 + rx, height),
        (x1 - rx, height), (x1, height), (x1, height - ry), (x1, 0), (x0, 0),
    ]
    codes = [
        MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3,
        MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY,
    ]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, linewidth=0))


def headline(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, fontsize=13.5, fontweight="bold", color=INK, loc="left", pad=34)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=9.5,
            color=INK_MUTED, va="bottom", ha="left")


def recessive(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelsize=9)


def save(fig, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext, kwargs in (("svg", {}), ("png", {"dpi": 200})):
        fig.savefig(FIGURES / f"{stem}.{ext}", bbox_inches="tight", **kwargs)
    plt.close(fig)
    print(f"wrote {FIGURES / stem}.svg / .png")


# ── 1. the action-horizon trade-off ───────────────────────────────────────
def figure_horizon() -> None:
    """The curve that set the deployment horizon: throughput up, accuracy down."""
    rows = [r for r in read_table("horizon_sweep.csv") if r["status"] == "ok"]
    horizons = [int(r["action_horizon"]) for r in rows]
    mse = [float(r["mse"]) for r in rows]
    steps = [float(r["action_steps_per_s"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    positions = range(len(horizons))

    ax = axes[0]
    ax.set_xlim(-0.6, len(horizons) - 0.4)
    ax.set_ylim(0, max(mse) * 1.28)
    recessive(ax)
    for index, value in zip(positions, mse, strict=True):
        # H=8 is the benchmark baseline every other test was run against.
        colour = VIOLET if horizons[index] == 8 else NEUTRAL
        rounded_bar(ax, index, value, 0.5, colour)
        ax.text(index, value + max(mse) * 0.03, f"{value:.4f}", ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.set_xticks(list(positions))
    ax.set_xticklabels([f"H={h}" for h in horizons], fontsize=10.5, color=INK)
    ax.set_title("Open-loop action MSE", fontsize=12, fontweight="bold", color=INK,
                 loc="left", pad=20)
    ax.text(0, 1.02, "lower is better · error grows with chunk length",
            transform=ax.transAxes, fontsize=9, color=INK_MUTED)

    ax = axes[1]
    ax.set_xlim(-0.6, len(horizons) - 0.4)
    ax.set_ylim(0, max(steps) * 1.28)
    recessive(ax)
    for index, value in zip(positions, steps, strict=True):
        colour = VIOLET if horizons[index] == 8 else NEUTRAL
        rounded_bar(ax, index, value, 0.5, colour)
        ax.text(index, value + max(steps) * 0.03, f"{value:.1f}", ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.set_xticks(list(positions))
    ax.set_xticklabels([f"H={h}" for h in horizons], fontsize=10.5, color=INK)
    ax.set_title("Action throughput (steps/s)", fontsize=12, fontweight="bold", color=INK,
                 loc="left", pad=20)
    ax.text(0, 1.02, "higher is better · one inference covers more motion",
            transform=ax.transAxes, fontsize=9, color=INK_MUTED)

    fig.suptitle("Action-horizon trade-off", fontsize=13.5, fontweight="bold",
                 color=INK, x=0.005, ha="left", y=1.14)
    fig.text(0.005, 1.055,
             "One inference returns H future steps; steps 1..H−1 execute open-loop. "
             "Longer chunks buy throughput and pay for it in drift.",
             fontsize=9.5, color=INK_MUTED, ha="left")
    fig.text(0.005, -0.10,
             "Amber marks H=8, the baseline every other benchmark ran against. The robot "
             "deployment used H=16, which sits between the\nmeasured H=8 and H=20 points — on "
             "the shallow part of this curve, and 1.6 s of motion per inference at 10 Hz.\n"
             "H=50 fails outright: the checkpoint's action chunk size is 40.\n" + PROVENANCE,
             fontsize=8.5, color=INK_MUTED, ha="left", va="top")
    save(fig, "horizon_tradeoff")


# ── 2. temporal frame window ──────────────────────────────────────────────
def figure_frames() -> None:
    rows = read_table("frame_sweep.csv")
    frames = [int(r["frames"]) for r in rows]
    latency = [float(r["avg_latency_s"]) for r in rows]
    memory = [float(r["peak_gpu_GB"]) for r in rows]

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.set_xlim(-0.55, len(frames) - 0.45)
    ax.set_ylim(0, max(latency) * 1.30)
    recessive(ax)

    width = 0.34
    for index, (lat, mem) in enumerate(zip(latency, memory, strict=True)):
        rounded_bar(ax, index - width / 2 - 0.02, lat, width, VIOLET)
        ax.text(index - width / 2 - 0.02, lat + 0.012, f"{lat:.4f}s", ha="center",
                va="bottom", fontsize=9, color=INK)
        scaled = mem / max(memory) * max(latency)
        rounded_bar(ax, index + width / 2 + 0.02, scaled, width, TEAL)
        ax.text(index + width / 2 + 0.02, scaled + 0.012, f"{mem:.2f} GB", ha="center",
                va="bottom", fontsize=9, color=INK)

    ax.set_xticks(range(len(frames)))
    ax.set_xticklabels([f"{f} frame{'s' if f > 1 else ''}" for f in frames],
                       fontsize=10.5, color=INK)
    ax.set_yticks([])
    ax.add_patch(Rectangle((0, 0), 0, 0, color=VIOLET, label="mean inference latency"))
    ax.add_patch(Rectangle((0, 0), 0, 0, color=TEAL, label="peak GPU memory (scaled)"))
    headline(ax, "Temporal window: what more frames actually cost",
             "video.delta_indices from [0] to [-15..0] · action_horizon = 8")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=2, handlelength=1.0, handleheight=1.0, borderpad=0)
    fig.text(0.02, -0.19,
             "1 to 16 frames costs 2.67× latency and 1.65 GB, and measured no accuracy gain on "
             "this task. The deployment runs single-frame.\n" + PROVENANCE,
             fontsize=8.5, color=INK_MUTED, va="top")
    save(fig, "frame_window")


# ── 3. DAgger ─────────────────────────────────────────────────────────────
def figure_dagger() -> None:
    rows = read_table("dagger_rounds.csv")
    labels = ["Demonstrations\nonly", "+ DAgger\ncorrections"]
    success = [float(r["autonomous_success_rate"]) for r in rows]
    intervention = [float(r["intervention_rate"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.set_xlim(-0.55, 1.45)
    ax.set_ylim(0, 1.0)
    recessive(ax)

    width = 0.30
    for index in range(2):
        rounded_bar(ax, index - width / 2 - 0.02, success[index], width, VIOLET)
        ax.text(index - width / 2 - 0.02, success[index] + 0.02, f"{success[index]:.0%}",
                ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold")
        rounded_bar(ax, index + width / 2 + 0.02, intervention[index], width, NEUTRAL)
        ax.text(index + width / 2 + 0.02, intervention[index] + 0.02,
                f"{intervention[index]:.0%}", ha="center", va="bottom", fontsize=11,
                color=INK_SOFT)

    ax.annotate("", xy=(0.85, success[1]), xytext=(0.15, success[0]),
                arrowprops={"arrowstyle": "->", "color": VIOLET, "lw": 2})
    ax.text(0.5, (success[0] + success[1]) / 2 + 0.06, "+25 pts", ha="center",
            fontsize=11, color=VIOLET, fontweight="bold")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=10.5, color=INK)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.add_patch(Rectangle((0, 0), 0, 0, color=VIOLET, label="autonomous grasp-and-lift success"))
    ax.add_patch(Rectangle((0, 0), 0, 0, color=NEUTRAL, label="rollouts needing intervention"))
    headline(ax, "Corrections at the states the policy actually reaches",
             "Real-robot grasp-and-lift rollouts, before and after one DAgger round")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.11),
              ncol=1, handlelength=1.0, handleheight=1.0, borderpad=0)
    fig.text(0.02, -0.21,
             "More demonstrations add more on-distribution states. SpaceMouse corrections "
             "captured at policy-induced failure states add the ones\nthe policy gets wrong — "
             "which is the whole argument for DAgger over collecting another hundred demos.\n"
             + PROVENANCE,
             fontsize=8.5, color=INK_MUTED, va="top")
    save(fig, "dagger_rounds")


# ── 4. memory split ───────────────────────────────────────────────────────
def figure_memory() -> None:
    rows = [r for r in read_table("param_memory.csv") if r["module"] != "total"]
    labels = [r["module"].replace("_", " ") for r in rows]
    params = [float(r["params_B"]) for r in rows]
    fp16 = [float(r["fp16_GB"]) for r in rows]

    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.set_xlim(0, max(fp16) * 1.35)
    ax.set_ylim(-0.6, len(labels) - 0.4)

    for index, (value, count) in enumerate(zip(fp16, params, strict=True)):
        colour = [VIOLET, TEAL, OCHRE][index]
        ax.barh(index, value, height=0.5, color=colour, linewidth=0)
        ax.text(value + max(fp16) * 0.02, index,
                f"{value:.2f} GB   ·   {count:.3f} B params",
                va="center", ha="left", fontsize=10, color=INK)

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10.5, color=INK)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelsize=9)
    ax.set_xlabel("weight memory at FP16/BF16 (GB)", fontsize=9.5, color=INK_MUTED)

    headline(ax, "Where a 3.14 B-parameter VLA's weights actually sit",
             "GR00T-N1.7-3B, per-module split · 5.86 GB total at FP16/BF16")
    fig.text(0.02, -0.13,
             "The action head is the largest module, not the vision encoder — a diffusion "
             "action head at 1.62 B parameters outweighs a 0.41 B ViT.\nThat is why fine-tuning "
             "targets the projector and action head and freezes both towers.\n" + PROVENANCE,
             fontsize=8.5, color=INK_MUTED, va="top")
    save(fig, "memory_split")


# ── 5. concurrency ────────────────────────────────────────────────────────
def figure_concurrency() -> None:
    rows = [r for r in read_table("concurrency.csv") if r["status"] == "success"]
    processes = [int(r["processes"]) for r in rows]
    memory = [int(r["peak_memory_MiB"]) / 1024 for r in rows]
    temps = [int(r["peak_temp_C"]) for r in rows]

    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.set_xlim(-0.55, len(processes) + 0.15)
    ax.set_ylim(0, 48)
    recessive(ax)

    for index, (mem, temp) in enumerate(zip(memory, temps, strict=True)):
        rounded_bar(ax, index, mem, 0.46, VIOLET)
        ax.text(index, mem + 1.0, f"{mem:.1f} GB", ha="center", va="bottom",
                fontsize=10, color=INK, fontweight="bold")
        ax.text(index, mem / 2, f"{temp}°C", ha="center", va="center",
                fontsize=9.5, color="#ffffff")

    # The untested point, drawn as an outline so it cannot be read as a measurement.
    ax.bar(len(processes), 33, width=0.46, facecolor="none", edgecolor=NEUTRAL,
           linewidth=1.5, linestyle="--")
    ax.text(len(processes), 34, "not tested", ha="center", va="bottom",
            fontsize=9, color=INK_MUTED, style="italic")

    ax.axhline(48, color=ROSE, linewidth=1.5, linestyle="--")
    ax.text(len(processes) + 0.1, 46.5, "A6000 capacity — 48 GB", ha="right", va="top",
            fontsize=9, color=ROSE, fontweight="bold")

    ax.set_xticks(range(len(processes) + 1))
    ax.set_xticklabels([f"{n}×" for n in processes] + ["4×"], fontsize=10.5, color=INK)
    ax.set_ylabel("peak GPU memory (GB)", fontsize=9.5, color=INK_MUTED)
    headline(ax, "How many inference processes fit on one GPU",
             "frames=16 · action_horizon=40 · the heaviest configuration that runs")
    fig.text(0.02, -0.13,
             "Memory scales almost exactly linearly at 8.1 GB per process, and peak temperature "
             "reaches 84 °C at three.\nFour was interrupted before completion, so it is drawn "
             "as untested rather than reported as a failure — a run that did not finish is not "
             "a result.\n" + PROVENANCE,
             fontsize=8.5, color=INK_MUTED, va="top")
    save(fig, "concurrency")


# ── 6. what can be trained on one card ────────────────────────────────────
def figure_freeze() -> None:
    """Why the deployed strategy trains half the network and not all of it."""
    rows = read_table("freeze_strategies.csv")
    labels = [
        "Action head\n(deployed)", "Freeze LLM", "Freeze ViT", "Full fine-tune",
    ]
    trainable = [float(r["trainable_percent"]) for r in rows]
    peaks = [float(r["max_batch_peak_GB"]) for r in rows]
    max_batch = [int(r["max_verified_batch"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    positions = range(len(rows))
    card_gb = 48.0

    ax = axes[0]
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0, card_gb * 1.06)
    recessive(ax)
    for index in positions:
        colour = VIOLET if max_batch[index] else NEUTRAL
        rounded_bar(ax, index, peaks[index], 0.56, colour)
        ax.text(index, peaks[index] + 1.1, f"{peaks[index]:.1f}", ha="center",
                va="bottom", fontsize=9, color=INK)
        if not max_batch[index]:
            ax.text(index, peaks[index] / 2, "OOM", ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color=SURFACE)
    ax.axhline(card_gb, color=ROSE, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.text(-0.52, card_gb + 0.7, "A6000 48 GB", ha="left", va="bottom",
            fontsize=8.5, color=ROSE)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, fontsize=9.5, color=INK)
    ax.set_title("Peak training memory at the largest batch that fit", fontsize=12,
                 fontweight="bold", color=INK, loc="left", pad=12)
    ax.text(0, -0.30, "Grey bars OOM at batch size 1.", transform=ax.transAxes,
            fontsize=9, color=INK_MUTED)

    ax = axes[1]
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0, 116)
    recessive(ax)
    for index in positions:
        colour = VIOLET if max_batch[index] else NEUTRAL
        rounded_bar(ax, index, trainable[index], 0.56, colour)
        runs = bool(max_batch[index])
        ax.text(index, trainable[index] + 2.6, f"{trainable[index]:.1f}%", ha="center",
                va="bottom", fontsize=9, color=INK)
        ax.text(index, 4.5, f"batch {max_batch[index]}" if runs else "OOM",
                ha="center", va="bottom", fontsize=8.5,
                color=SURFACE if runs else INK_SOFT)
    ax.set_xticks(list(positions))
    ax.set_xticklabels(labels, fontsize=9.5, color=INK)
    ax.set_title("Trainable parameters", fontsize=12, fontweight="bold", color=INK,
                 loc="left", pad=12)
    ax.text(0, -0.30, "Largest batch size verified on one card.",
            transform=ax.transAxes, fontsize=9, color=INK_MUTED)

    fig.suptitle("What fits on one GPU", fontsize=13.5, fontweight="bold",
                 color=INK, x=0.005, ha="left", y=1.14)
    fig.text(0.005, 1.055,
             "Unfreezing the LLM OOMs at batch size 1 - from Adam optimizer state on "
             "2.7 B trainable parameters, not from activations.",
             fontsize=9.5, color=INK_MUTED, ha="left")
    fig.subplots_adjust(top=0.80, wspace=0.20)
    fig.text(0.005, -0.14,
             "Head-only fine-tuning moves 0.2 GB of peak memory between batch 1 and "
             "batch 64, so the largest batch that fits is the right one.\n" + PROVENANCE,
             fontsize=8.5, color=INK_MUTED, ha="left", va="top")
    save(fig, "freeze_strategies")


def main() -> None:
    figure_horizon()
    figure_frames()
    figure_dagger()
    figure_memory()
    figure_concurrency()
    figure_freeze()


if __name__ == "__main__":
    main()
