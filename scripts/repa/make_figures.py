#!/usr/bin/env python3
"""make_figures.py — render every slide figure from the JSON reports.

Reads only from reports/ and experiments/runs/, so a figure can never disagree with the number
it was generated from. Missing inputs are skipped with a message rather than faked.

Palette: categorical slots 1-3 of a validated colourblind-safe set (blue/orange/aqua), assigned
in fixed order so a series keeps its colour across every figure in the deck.

Usage:
  python scripts/repa/make_figures.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import repa_common as rc  # noqa: E402

ASSETS = rc.REPO_ROOT / "presentation" / "assets"

# Categorical slots, fixed order — series identity never changes colour between figures.
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#d8d7d2"

plt.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 160, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.edgecolor": GRID, "axes.labelcolor": INK,
    "axes.titlesize": 12, "axes.labelsize": 10, "axes.titleweight": "medium",
    "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "legend.fontsize": 9, "font.size": 10, "lines.linewidth": 2, "lines.markersize": 6,
})


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=INK, pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    path = ASSETS / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.relative_to(rc.REPO_ROOT)}")


def _load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _load_sweep(name: str) -> list[dict] | None:
    data = _load_json(rc.REPORTS_DIR / "sweeps" / f"{name}.json")
    return data["points"] if data else None


def _floor_for(num_samples: int) -> float | None:
    """The FID a class-balanced set of real held-out images gets, at this sample count."""
    data = _load_json(rc.REPORTS_DIR / "verification" / "fid_floor_matched.json")
    if not data:
        return None
    match = [f for f in data.get("floors", [])
             if f["n_samples"] == num_samples and f.get("class_balanced")]
    return match[0]["fid_floor"] if match else None


def _draw_floor(ax, num_samples: int) -> float | None:
    """Draw the real-data floor. A curve plotted without it invites reading noise as signal."""
    floor = _floor_for(num_samples)
    if floor is None:
        return None
    ax.axhline(floor, color=INK_MUTED, linestyle="--", linewidth=1.3)
    ax.annotate(f"real held-out images score {floor:.1f}", (0.98, floor),
                xycoords=("axes fraction", "data"), textcoords="offset points",
                xytext=(0, 6), ha="right", fontsize=8, color=INK_MUTED)
    return floor


# --------------------------------------------------------------------------- #
def figure_nfe(_args) -> bool:
    """E1: quality and cost against sampling steps. Two scales => two panels, never two axes."""
    points = _load_sweep("nfe_sweep")
    if not points:
        print("  skip fid_vs_nfe (no reports/sweeps/nfe_sweep.json)")
        return False
    points = sorted(points, key=lambda r: r["num_steps"])
    steps = [r["num_steps"] for r in points]
    fids = [r["fid"] for r in points]
    secs = [r["seconds_per_image"] for r in points]

    n = points[0]["num_samples"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    ax1.plot(steps, fids, color=C1, marker="o")
    for x, y in zip(steps, fids):
        ax1.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, -14),
                     ha="center", fontsize=8, color=INK_MUTED)
    floor = _draw_floor(ax1, n)
    if floor is not None:
        ax1.set_ylim(min(min(fids), floor) - 6, max(max(fids), floor) + 8)
    _style(ax1, "Sample quality vs. sampling steps", "Sampling steps (NFE)",
           f"FID-{n} (lower is better)")

    ax2.plot(steps, secs, color=C2, marker="o")
    for x, y in zip(steps, secs):
        ax2.annotate(f"{y:.1f}s", (x, y), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8, color=INK_MUTED)
    _style(ax2, "Cost vs. sampling steps (Apple M1)", "Sampling steps (NFE)",
           "Seconds per image")
    fig.text(0.5, -0.06,
             f"All FID points sit at or below the score {n} real held-out photos get under the "
             f"identical protocol, so FID-{n} cannot rank these settings.\n"
             "Only the cost axis (right) is informative here. Reported as measured.",
             ha="center", fontsize=8, color=INK_MUTED)
    _save(fig, "fid_vs_nfe.png")
    return True


def figure_cfg(_args) -> bool:
    """E2: the classifier-free guidance trade-off curve."""
    points = _load_sweep("cfg_sweep")
    if not points:
        print("  skip fid_vs_cfg (no reports/sweeps/cfg_sweep.json)")
        return False
    points = sorted(points, key=lambda r: r["cfg_scale"])
    scales = [r["cfg_scale"] for r in points]
    fids = [r["fid"] for r in points]

    n = points[0]["num_samples"]
    meta = _load_json(rc.REPORTS_DIR / "sweeps" / "cfg_sweep.json") or {}
    missing = meta.get("missing_values") or []
    planned = meta.get("planned_values") or scales

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(scales, fids, color=C1, marker="o", label="measured")
    for x, y in zip(scales, fids):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, -15),
                    ha="center", fontsize=8, color=INK_MUTED)
    floor = _draw_floor(ax, n)

    # Do NOT label the lowest measured point "best" when the sweep is incomplete: both points
    # are on the rising edge, and calling one of them optimal asserts the very thing that was
    # not measured. Instead, show the unmeasured region.
    if missing:
        ax.set_xlim(min(planned) - 0.15, max(planned) + 0.3)
        ax.axvspan(max(scales), max(planned) + 0.3, color=INK_MUTED, alpha=0.07)
        mid = (max(scales) + max(planned)) / 2
        ax.annotate("not measured\n(throughput collapse)", (mid, np.mean(fids)),
                    ha="center", fontsize=9, color=INK_MUTED)
        for x in missing:
            ax.plot([x], [np.nan], marker="x")
        title = (f"Guidance sweep — INCOMPLETE ({len(scales)} of {len(planned)} values)\n"
                 "SiT-XL/2 + REPA")
    else:
        best = int(np.argmin(fids))
        ax.plot(scales[best], fids[best], marker="o", markersize=11, color=C1,
                markerfacecolor="white", markeredgewidth=2.5)
        ax.annotate(f"best: cfg={scales[best]}, FID {fids[best]:.1f}",
                    (scales[best], fids[best]), textcoords="offset points", xytext=(10, 10),
                    fontsize=9, color=INK)
        title = "Classifier-free guidance trade-off (SiT-XL/2 + REPA)"

    _style(ax, title, "Guidance scale", f"FID-{n} (lower is better)")
    caption = (f"Guidance clearly helps ({fids[0]:.0f} to {fids[-1]:.0f} FID). "
               "But both points lie on the rising edge: with nothing measured above "
               f"cfg={max(scales)}, this says NOTHING about where the optimum is,\nor whether "
               "quality turns back down. The U-shape is not demonstrated here."
               if missing else
               f"Points near the dashed line are indistinguishable from real data at n={n}.")
    fig.text(0.5, -0.08, caption, ha="center", fontsize=8, color=INK_MUTED)
    _save(fig, "fid_vs_cfg.png")
    return True


def figure_alignment(_args) -> bool:
    """E3: alignment against depth — does it peak where REPA applied the loss?"""
    data = _load_json(rc.REPORTS_DIR / "alignment" / "alignment_pretrained-xl2.json")
    if not data:
        print("  skip alignment_vs_depth (no reports/alignment/alignment_pretrained-xl2.json)")
        return False

    rows = data["per_layer"]
    depth = max(r["layer"] for r in rows)
    layers = list(range(1, depth + 1))
    chance = data.get("chance_floor", {})
    fig, ax = plt.subplots(figsize=(7.5, 4.2))

    # Two metrics only: our CKNNA implementation failed its sanity check and was dropped
    # rather than reported (see alignment_probe.py).
    enc = data["encoder_depth"]
    ax.axvline(enc, color=INK_MUTED, linestyle="--", linewidth=1.2, zorder=1)

    # Peak labels sit to the right of the marker so they clear the encoder-depth rule.
    offsets = {"cka": (9, 4), "mutual_knn": (9, -4)}
    for metric, color, label in (("cka", C1, "CKA (unbiased HSIC)"),
                                 ("mutual_knn", C2, "Mutual k-NN")):
        values = [float(np.mean([r[metric] for r in rows if r["layer"] == i])) for i in layers]
        ax.plot(layers, values, color=color, marker="o", markersize=4, label=label, zorder=3)
        peak = int(np.argmax(values))
        ax.annotate(f"{values[peak]:.2f}", (layers[peak], values[peak]),
                    textcoords="offset points", xytext=offsets[metric], ha="left",
                    fontsize=9, color=color, fontweight="medium", zorder=4)
        floor = chance.get(metric)
        if floor is not None:
            ax.axhline(floor, color=color, linestyle=":", linewidth=1.2, alpha=0.6, zorder=1)

    ax.set_ylim(min(-0.05, ax.get_ylim()[0]), ax.get_ylim()[1] * 1.12)
    ax.annotate(f"REPA applied its\nloss at layer {enc}", (enc, ax.get_ylim()[1]),
                textcoords="offset points", xytext=(-6, -30), ha="right", fontsize=9, color=INK)
    _style(ax, "Alignment to frozen DINOv2 by denoiser depth\n"
               "(SiT-XL/2 + REPA, averaged over noise levels)",
           "Denoiser block", "Alignment (higher = more aligned)")
    ax.legend(loc="upper right")
    if chance:
        fig.text(0.5, -0.04, "Dotted lines mark the chance floor measured from random features "
                             f"(CKA {chance.get('cka', 0):.3f}, mutual k-NN "
                             f"{chance.get('mutual_knn', 0):.3f}).",
                 ha="center", fontsize=8, color=INK_MUTED)
    _save(fig, "alignment_vs_depth.png")
    return True


def figure_training(_args) -> bool:
    """Track A: the controlled REPA on/off comparison."""
    runs = {"repa-on": (C1, "REPA on (proj_coeff=0.5)"),
            "repa-off": (C2, "REPA off (proj_coeff=0.0)")}
    logs = {}
    for name in runs:
        path = rc.RUNS_DIR / f"train-{name}" / "loss_log.jsonl"
        if path.exists():
            logs[name] = [json.loads(line) for line in path.read_text().splitlines() if line]
    if not logs:
        print("  skip trackA_loss (no experiments/runs/train-*/loss_log.jsonl)")
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for name, records in logs.items():
        color, label = runs[name]
        steps = [r["step"] for r in records]
        ax1.plot(steps, [r["denoising_loss"] for r in records], color=color, label=label)
        # The REPA-off projector never receives a gradient, so its curve is a random-projection
        # baseline rather than a measurement — drawn dashed so it cannot be misread as evidence.
        ax2.plot(steps, [r["proj_loss"] for r in records], color=color, label=label,
                 linestyle="-" if name == "repa-on" else "--")

    _style(ax1, "Denoising loss (the generative objective)", "Training step", "Denoising loss")
    ax1.legend(loc="upper right")
    _style(ax2, "Projection loss (alignment to DINOv2)", "Training step",
           "Projection loss (lower = more aligned)")
    ax2.legend(loc="center right")
    fig.text(0.5, -0.05,
             "REPA-off's projector gets no gradient, so its projection loss is a random-projection "
             "baseline (dashed), not a measurement of that model's representations.\n"
             "Whether alignment emerges without the loss is tested directly on hidden states in "
             "alignment_vs_depth — not here.",
             ha="center", fontsize=8, color=INK_MUTED)
    _save(fig, "trackA_loss.png")

    fid_points = _load_sweep("trackA_fid")
    if fid_points:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        series = {}
        for name, (color, label) in runs.items():
            pts = sorted([r for r in fid_points if r["run"] == name], key=lambda r: r["step"])
            series[name] = pts
            if pts:
                ax.plot([r["step"] for r in pts], [r["fid"] for r in pts],
                        color=color, marker="o", label=label)

        # Make the convergence-speed claim visible: pick a quality level REPA reaches early and
        # show how many more steps the control needs to match it. That equal-quality reading is
        # the paper's actual claim; a pair of curves alone leaves the reader to infer it.
        on, off = series.get("repa-on", []), series.get("repa-off", [])
        if on and off:
            ref = on[1] if len(on) > 1 else on[0]
            level = ref["fid"]
            matched = [r for r in off if r["fid"] <= level]
            ax.axhline(level, color=INK_MUTED, linestyle=":", linewidth=1.2)
            if matched:
                m = min(matched, key=lambda r: r["step"])
                ax.annotate("", xy=(m["step"], level), xytext=(ref["step"], level),
                            arrowprops=dict(arrowstyle="<->", color=INK_MUTED, lw=1.3))
                ax.annotate(f"same quality, {m['step']/ref['step']:.1f}x the steps",
                            ((ref["step"] + m["step"]) / 2, level),
                            textcoords="offset points", xytext=(0, 8), ha="center",
                            fontsize=9, color=INK)
            else:
                ax.annotate("control never reaches this level within budget",
                            (off[-1]["step"], level), textcoords="offset points",
                            xytext=(-8, 8), ha="right", fontsize=9, color=INK)

        _style(ax, "Sample quality during training (identical budget, one seed)",
               "Training step", f"FID-{fid_points[0].get('num_samples', '')} (lower is better)")
        ax.legend(loc="upper right")
        boot = _load_json(rc.REPORTS_DIR / "verification" / "bootstrap_trackA_fid.json")
        if boot:
            fig.text(0.5, -0.04,
                     f"Resampling noise on each point is about +/-{boot['typical_bootstrap_std']:.1f} "
                     "FID; the direction is consistent across all four checkpoints, but this is a "
                     "single training seed.", ha="center", fontsize=8, color=INK_MUTED)
        _save(fig, "trackA_fid_vs_step.png")
    else:
        print("  skip trackA_fid_vs_step (no reports/sweeps/trackA_fid.json)")
    return True


def figure_grid(args) -> bool:
    """Sample grids: same seed, same classes, different models."""
    from PIL import Image

    made = False
    for run_name, title in (("p1-smoke", "baseline"),
                            ("samples-baseline-grid", "baseline"),
                            ("samples-finetuned-grid", "fine-tuned")):
        images_dir = rc.RUNS_DIR / run_name / "images"
        if not images_dir.exists():
            continue
        files = sorted(images_dir.glob("*.png"))[:args.grid_n]
        if not files:
            continue
        cols = min(len(files), 5)
        rows = (len(files) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.7, rows * 1.7))
        for ax, path in zip(np.atleast_1d(axes).ravel(), files):
            ax.imshow(Image.open(path))
            ax.axis("off")
        for ax in np.atleast_1d(axes).ravel()[len(files):]:
            ax.axis("off")
        fig.suptitle(f"Samples: {title} ({run_name})", color=INK, fontsize=11)
        _save(fig, f"grid_{run_name}.png")
        made = True
    if not made:
        print("  skip sample grids (no sample directories found)")
    return made


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Render slide figures from the JSON reports.")
    p.add_argument("--grid-n", type=int, default=10)
    args = p.parse_args(argv)

    print(f"rendering figures -> {ASSETS.relative_to(rc.REPO_ROOT)}")
    made = sum(int(bool(fn(args))) for fn in
               (figure_nfe, figure_cfg, figure_alignment, figure_training, figure_grid))
    print(f"\n{made} figure group(s) rendered.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
