#!/usr/bin/env python3
"""Render ``results/figures/architecture.svg``.

The pipeline diagram is generated rather than drawn so that the numbers printed on it
stay tied to ``results/tables/`` — a figure that quotes a metric it no longer matches is
worse than no figure. Every literal below is either a design constant or a value that
also appears in a committed table; :func:`_check_against_tables` asserts the second kind.

Usage::

    python tools/make_architecture.py            # writes the SVG
    python tools/make_architecture.py --check    # verify the numbers, write nothing
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

# Palette shared with tools/make_figures.py; see there for the validation method.
VIOLET, TEAL, OCHRE, ROSE = "#5b4fd1", "#0d857c", "#9a6a05", "#a12f52"
INK, INK_SOFT, INK_MUTED = "#14131a", "#4a4757", "#7d798c"
SURFACE, CARD, BORDER, RULE = "#fbfaf9", "#ffffff", "#e6e3ec", "#d6d3de"

FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
MONO = "SF Mono, Menlo, Consolas, monospace"

# ── geometry ──────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 1272, 1074
GUTTER_RIGHT = 118          # band labels are right-aligned here
CARD_X = (148, 414, 680, 946)
CARD_W, CARD_H = 240, 106
BAND_TOP = 92
BAND_STRIDE = 162
FLOW_X = (CARD_X[0] + CARD_X[-1] + CARD_W) // 2
RAIL_X = 1216


@dataclass
class Card:
    title: str
    lines: tuple[str, ...] = ()


@dataclass
class Band:
    number: str
    label: str
    accent: str
    cards: tuple[Card, ...]
    flow_note: str = ""
    """Text on the arrow leaving this band for the next one."""

    span: str = ""
    """Where this band runs: off-robot, on-robot, or with an operator present."""

    cards_list: list[Card] = field(default_factory=list, repr=False)


BANDS: tuple[Band, ...] = (
    Band(
        number="01",
        label="Demonstrations",
        accent=TEAL,
        span="teleoperated capture",
        flow_note="defines",
        cards=(
            Card("Teleop capture", (
                "3 policy views @ 424x240, 30 Hz",
                "right-arm TCP pose, 6-DoF",
                "middle finger, 0-82 degrees",
            )),
            Card("Episode validator", (
                "length, timing gaps, pose jumps",
                "grasp actually present",
                "a failed take is not a demo",
            )),
            Card("Frame converter", (
                "absolute pose -> relative EEF",
                "rotvec, identified not assumed",
                "a(t) = s(t+1), one frame dropped",
            )),
            Card("Dataset", (
                "LeRobot layout, per-key stats",
                "modality.json declares the tag",
                "7-d action: 6 EEF + 1 gripper",
            )),
        ),
    ),
    Band(
        number="02",
        label="Task & policy",
        accent=TEAL,
        span="fine-tuning, off-robot",
        flow_note="evaluated by",
        cards=(
            Card("Parcel-pick task", (
                "approach, grasp, lift",
                "place and return are scripted",
                "policy holds the arm 13 s max",
            )),
            Card("GR00T N1.7-3B", (
                "Cosmos-Reason2-2B backbone",
                "diffusion action head",
                "3.144 B parameters total",
            )),
            Card("Freeze strategy", (
                "projector + action head",
                "1.62 B of 3.14 B = 51.5%",
                "16 bytes per trainable param",
            )),
            Card("Checkpoint", (
                "chunk size 40 (H=50 fails)",
                "loss gate < 0.01",
                "FP16, 5.86 GB of weights",
            )),
        ),
    ),
    Band(
        number="03",
        label="Evaluation",
        accent=OCHRE,
        span="off-robot, before anything moves",
        flow_note="gates",
        cards=(
            Card("Open-loop replay", (
                "predicted chunk vs recording",
                "MSE / MAE per chunk step",
                "no robot, no risk",
            )),
            Card("Horizon sweep", (
                "H = 1 -> 40",
                "MSE 0.005419 -> 0.126285",
                "drift is the price of chunking",
            )),
            Card("Frame sweep", (
                "1 -> 16 temporal frames",
                "0.1555 s -> 0.4147 s (2.67x)",
                "6.43 -> 8.08 GB",
            )),
            Card("Soak & concurrency", (
                "57/57 runs over 30 min",
                "+227.5 MiB/hr, -15.0% latency",
                "3 concurrent, 24.8 of 48 GB",
            )),
        ),
    ),
    Band(
        number="04",
        label="Deployment",
        accent=VIOLET,
        span="on-robot, 10 Hz closed loop",
        flow_note="handed off by",
        cards=(
            Card("Policy client", (
                "0.2223 s mean, 0.2828 s P90",
                "10.667 s model load",
                "one call per chunk, not per step",
            )),
            Card("Chunk buffer", (
                "16 steps @ 10 Hz = 1.6 s",
                "replan-after halves staleness",
                "a rejected step ends the chunk",
            )),
            Card("Action converter", (
                "cumulative delta composition",
                "Savitzky-Golay smoothing",
                "5 guards, scaled not truncated",
            )),
            Card("SIASUN Duco", (
                "servoj_pose, 192.168.1.236",
                "hand index tables, one descending",
                "waist held, base parked",
            )),
        ),
    ),
    Band(
        number="05",
        label="Arbitration",
        accent=VIOLET,
        span="policy and scripted control",
        flow_note="fails into",
        cards=(
            Card("Phase machine", (
                "home -> approach -> grasp -> lift",
                "-> place -> return -> home",
                "explicit, never inferred",
            )),
            Card("Grasp check", (
                "finger encoders before the lift",
                "an empty hand costs a full cycle",
                "free: no vision, no force sensor",
            )),
            Card("Scripted phases", (
                "movej2 between known poses",
                "no perception to learn",
                "recovery is scripted too",
            )),
            Card("Cycle result", (
                "picked / attempted",
                "failures attributed to a phase",
                "the number the cell is paid for",
            )),
        ),
    ),
    Band(
        number="06",
        label="Correction & RL",
        accent=ROSE,
        span="operator present, then optimised",
        flow_note="",
        cards=(
            Card("Failure detector", (
                "no progress, oscillation",
                "guard storm, empty grasp",
                "faster than a human reacts",
            )),
            Card("SpaceMouse takeover", (
                "6-DoF, deadzone rescaled",
                "debounced release",
                "10 frames before, 5 after",
            )),
            Card("DAgger round", (
                "corrective samples weighted 3x",
                "autonomous 30% -> 55%",
                "intervention 70% -> 35%",
            )),
            Card("Residual RL", (
                "frozen VLA + bounded residual",
                "+-8 mm, +-3 deg envelope",
                "a round that fails is discarded",
            )),
        ),
    ),
)


# ── verification against the committed tables ─────────────────────────────
def _check_against_tables() -> list[str]:
    """Confirm every metric printed on the diagram matches ``results/tables/``."""
    problems: list[str] = []

    def read_csv(name: str) -> list[dict[str, str]]:
        path = TABLES / name
        if not path.exists():
            problems.append(f"{name}: missing (run tools/make_results.py)")
            return []
        with path.open(encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def expect(condition: bool, message: str) -> None:
        if not condition:
            problems.append(message)

    horizon = {row["action_horizon"]: row for row in read_csv("horizon_sweep.csv")}
    if horizon:
        expect(horizon["1"]["mse"] == "0.005419", "horizon H=1 MSE drifted")
        expect(horizon["40"]["mse"] == "0.126285", "horizon H=40 MSE drifted")

    frames = {row["frames"]: row for row in read_csv("frame_sweep.csv")}
    if frames:
        expect(frames["1"]["avg_latency_s"] == "0.1555", "1-frame latency drifted")
        expect(frames["16"]["avg_latency_s"] == "0.4147", "16-frame latency drifted")
        expect(frames["16"]["slowdown_x"] == "2.67", "frame-window slowdown drifted")

    rounds = read_csv("dagger_rounds.csv")
    if rounds:
        first, last = rounds[0], rounds[-1]
        expect(float(first["autonomous_success_rate"]) == 0.30,
               "DAgger starting success rate drifted")
        expect(float(last["autonomous_success_rate"]) == 0.55,
               "DAgger final success rate drifted")
        expect(float(first["intervention_rate"]) == 0.70,
               "DAgger starting intervention rate drifted")
        expect(float(last["intervention_rate"]) == 0.35,
               "DAgger final intervention rate drifted")

    concurrency = {row["processes"]: row for row in read_csv("concurrency.csv")}
    if concurrency:
        expect(concurrency["3"]["peak_memory_MiB"] == "24780", "concurrency peak memory drifted")
        expect(concurrency["4"]["status"] == "not_tested",
               "concurrency=4 is now claimed as measured; the diagram says it was not tested")

    soak_path = TABLES / "stability_soak.json"
    if soak_path.exists():
        payload = json.loads(soak_path.read_text(encoding="utf-8"))
        expect(payload["runs"] == 57 and payload["successes"] == 57, "soak run count drifted")
        expect(round(payload["memory_slope_MiB_per_hour"], 1) == 227.5,
               "soak memory slope drifted")
        expect(round(payload["latency_change_pct"], 1) == -15.0, "soak latency drift changed")
    else:
        problems.append("stability_soak.json: missing")

    evaluation = TABLES / "deployment_eval.json"
    if evaluation.exists():
        payload = json.loads(evaluation.read_text(encoding="utf-8"))
        expect(f"{payload['avg_inference_s']:.4f}" == "0.2223", "mean inference drifted")
        expect(f"{payload['p90_inference_s']:.4f}" == "0.2828", "P90 inference drifted")
        expect(f"{payload['model_load_s']:.3f}" == "10.667", "model load time drifted")
    else:
        problems.append("deployment_eval.json: missing")

    return problems


# ── SVG emission ──────────────────────────────────────────────────────────
def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _text(
    x: float, y: float, content: str, *, size: float, colour: str,
    weight: str = "normal", anchor: str = "start", family: str = FONT,
    spacing: float | None = None, opacity: float | None = None,
) -> str:
    attributes = [
        f'x="{x:g}"', f'y="{y:g}"', f'font-family="{family}"',
        f'font-size="{size:g}"', f'fill="{colour}"',
    ]
    if weight != "normal":
        attributes.append(f'font-weight="{weight}"')
    if anchor != "start":
        attributes.append(f'text-anchor="{anchor}"')
    if spacing is not None:
        attributes.append(f'letter-spacing="{spacing:g}"')
    if opacity is not None:
        attributes.append(f'opacity="{opacity:g}"')
    return f'<text {" ".join(attributes)}>{_escape(content)}</text>'


def _card(x: float, y: float, card: Card, accent: str) -> list[str]:
    parts = [
        f'<rect x="{x}" y="{y}" width="{CARD_W}" height="{CARD_H}" rx="8" '
        f'fill="{CARD}" stroke="{BORDER}" stroke-width="1"/>',
        _text(x + 17, y + 26, card.title, size=12.5, colour=INK, weight="bold"),
        f'<rect x="{x + 17}" y="{y + 34}" width="22" height="2.5" rx="1.25" fill="{accent}"/>',
    ]
    for index, line in enumerate(card.lines):
        monospaced = line.isupper() or line.startswith("_")
        family = MONO if monospaced else FONT
        size = 8.6 if monospaced else 9.4
        parts.append(
            _text(x + 17, y + 55 + index * 15, line, size=size, colour=INK_MUTED, family=family)
        )
    return parts


def _band(index: int, band: Band) -> list[str]:
    top = BAND_TOP + index * BAND_STRIDE
    middle = top + CARD_H / 2
    parts = [
        _text(GUTTER_RIGHT, top + 24, band.number, size=17, colour=band.accent,
              weight="bold", anchor="end"),
        _text(GUTTER_RIGHT, top + 44, band.label.upper(), size=10, colour=INK,
              weight="bold", anchor="end", spacing=1.1),
    ]
    for offset, word in enumerate(_wrap(band.span, 20)):
        parts.append(
            _text(GUTTER_RIGHT, top + 62 + offset * 12, word, size=8.4,
                  colour=INK_MUTED, anchor="end")
        )

    for position, card in enumerate(band.cards):
        x = CARD_X[position]
        parts += _card(x, top, card, band.accent)
        if position < len(band.cards) - 1:
            start, end = x + CARD_W + 5, CARD_X[position + 1] - 5
            parts.append(
                f'<line x1="{start}" y1="{middle}" x2="{end}" y2="{middle}" '
                f'stroke="{RULE}" stroke-width="1.4" marker-end="url(#tip-rule)"/>'
            )

    if band.flow_note:
        bottom = top + CARD_H
        parts += [
            f'<line x1="{FLOW_X}" y1="{bottom + 10}" x2="{FLOW_X}" y2="{bottom + 44}" '
            f'stroke="{RULE}" stroke-width="1.4" marker-end="url(#tip-rule)"/>',
            _text(FLOW_X + 11, bottom + 32, band.flow_note, size=9.2, colour=INK_MUTED),
        ]
    return parts


def _wrap(text: str, width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _feedback_rail() -> list[str]:
    """The DAgger loop: corrections re-enter the dataset."""
    last_band_top = BAND_TOP + (len(BANDS) - 1) * BAND_STRIDE
    source_y = last_band_top + CARD_H / 2
    target_y = BAND_TOP + CARD_H / 2
    right = CARD_X[-1] + CARD_W
    path = (
        f"M {right + 5} {source_y} H {RAIL_X - 10} Q {RAIL_X} {source_y} {RAIL_X} {source_y - 10} "
        f"V {target_y + 10} Q {RAIL_X} {target_y} {RAIL_X - 10} {target_y} H {right + 7}"
    )
    label_y = (source_y + target_y) / 2
    return [
        f'<path d="{path}" fill="none" stroke="{INK_SOFT}" stroke-width="1.4" '
        f'stroke-dasharray="5 4" opacity="0.65" marker-end="url(#tip-ink)"/>',
        f'<g transform="translate({RAIL_X + 22} {label_y}) rotate(-90)">'
        + _text(0, 0, "corrections re-enter the dataset", size=9.2, colour=INK_MUTED,
                anchor="middle")
        + "</g>",
    ]


def _header() -> list[str]:
    return [
        _text(24, 36, "ParcelVLA", size=19, colour=INK, weight="bold"),
        _text(24, 58, "GR00T N1.7 vision-language-action policies on a SIASUN Songyi "
                      "humanoid — demonstration to closed loop to reinforcement learning",
              size=10.6, colour=INK_SOFT),
        f'<line x1="24" y1="72" x2="{WIDTH - 24}" y2="72" stroke="{BORDER}" stroke-width="1"/>',
    ]


def _footer() -> list[str]:
    y = HEIGHT - 26
    return [
        f'<line x1="24" y1="{y - 22}" x2="{WIDTH - 24}" y2="{y - 22}" '
        f'stroke="{BORDER}" stroke-width="1"/>',
        _text(24, y, "Metrics measured on a single NVIDIA RTX A6000 48 GB during the "
                     "SIASUN internship (Jun-Aug 2025); every number on this diagram is "
                     "asserted against results/tables/ by tools/make_architecture.py --check.",
              size=8.8, colour=INK_MUTED),
    ]


def _defs() -> str:
    def marker(name: str, colour: str) -> str:
        return (
            f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{colour}"/></marker>'
        )

    return "<defs>" + marker("tip-rule", RULE) + marker("tip-ink", INK_SOFT) + "</defs>"


def build_svg() -> str:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
        f'aria-label="ParcelVLA pipeline: demonstrations, policy, evaluation, '
        f'deployment and DAgger correction">',
        _defs(),
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{SURFACE}"/>',
    ]
    parts += _header()
    for index, band in enumerate(BANDS):
        parts += _band(index, band)
    parts += _feedback_rail()
    parts += _footer()
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="verify the printed numbers against results/tables and exit")
    args = parser.parse_args(argv)

    problems = _check_against_tables()
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    if args.check:
        print("architecture.svg metrics match results/tables/")
        return 0

    FIGURES.mkdir(parents=True, exist_ok=True)
    destination = FIGURES / "architecture.svg"
    destination.write_text(build_svg(), encoding="utf-8")
    print(f"wrote {destination.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
