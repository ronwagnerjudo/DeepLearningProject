#!/usr/bin/env python3
"""bootstrap_fid.py — how much of a FID gap is signal, and how much is sampling noise?

Track A shows REPA ahead at all four checkpoints by 7-19 FID. With one seed and 200 samples per
point, the obvious question is whether a gap that size could arise by chance. This resamples
each saved sample set with replacement and recomputes FID, giving a spread for the estimator at
that sample count — so the reported gap can be compared against it instead of eyeballed.

This bounds the *sampling* noise of the FID estimator only. It does not bound seed-to-seed
training variance, which would need repeated training runs we cannot afford; that limitation is
stated in the report rather than glossed.

Usage:
  python scripts/repa/bootstrap_fid.py --sweep trackA_fid --resamples 12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import repa_common as rc  # noqa: E402

rc.enable_mps_fallback()

import numpy as np  # noqa: E402

import eval_fid  # noqa: E402
from common import report_utils as ru  # noqa: E402

REFERENCE = rc.DATA_DIR / "imagenette256" / "val_images.npy"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Bootstrap the FID estimator's sampling noise.")
    p.add_argument("--sweep", default="trackA_fid")
    p.add_argument("--resamples", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = p.parse_args(argv)

    root = rc.RUNS_DIR / args.sweep
    dirs = sorted(d for d in root.iterdir() if d.is_dir() and (d / "samples.npz").exists())
    if not dirs:
        raise SystemExit(f"no saved samples under {root}")

    reference = eval_fid.load_images(REFERENCE)
    scorer = eval_fid.ReferenceFID(reference, "cpu")
    rng = np.random.default_rng(args.seed)

    rows = []
    for d in dirs:
        images = np.load(d / "samples.npz")["arr_0"]
        point = scorer.score(images)
        boots = []
        for _ in range(args.resamples):
            idx = rng.integers(0, len(images), size=len(images))
            boots.append(scorer.score(images[idx]))
        boots_arr = np.array(boots)
        rows.append({"name": d.name, "num_samples": int(len(images)),
                     "fid": round(point, 3),
                     "bootstrap_mean": round(float(boots_arr.mean()), 3),
                     "bootstrap_std": round(float(boots_arr.std(ddof=1)), 3),
                     "bootstrap_min": round(float(boots_arr.min()), 3),
                     "bootstrap_max": round(float(boots_arr.max()), 3),
                     "resamples": args.resamples})
        print(f"  {d.name:24s} FID {point:7.2f}  bootstrap {boots_arr.mean():7.2f} "
              f"+/- {boots_arr.std(ddof=1):5.2f}", flush=True)

    typical_std = float(np.mean([r["bootstrap_std"] for r in rows]))
    print(f"\ntypical bootstrap std across points: {typical_std:.2f} FID")

    sections = {
        "Bootstrap spread": ru.markdown_table(
            ["Point", "n", "FID", "bootstrap mean", "std", "min", "max"],
            [[r["name"], r["num_samples"], r["fid"], r["bootstrap_mean"], r["bootstrap_std"],
              r["bootstrap_min"], r["bootstrap_max"]] for r in rows]),
        "How to read it": (
            f"Each sample set was resampled with replacement {args.resamples} times and rescored, "
            f"giving a spread of about **+/- {typical_std:.1f} FID** for the estimator at this "
            f"sample count.\n\n"
            "A measured gap comfortably larger than that spread is unlikely to be an artefact of "
            "which particular images were drawn. A gap of the same order as the spread should be "
            "treated as suggestive at best.\n\n"
            "**What this does not cover:** seed-to-seed variation in *training*. Establishing "
            "that would require repeating each training arm several times, which is roughly 5 "
            "hours per run on this hardware and out of budget. So the correct claim is about the "
            "direction being consistent across four independent checkpoints, not about a "
            "statistically significant effect size from a single pair of runs."),
    }
    for path in ru.write_report(
            {"timestamp": ru.utc_timestamp(), "sweep": args.sweep, "resamples": args.resamples,
             "typical_bootstrap_std": round(typical_std, 3), "points": rows},
            rc.REPORTS_DIR / "verification", f"bootstrap_{args.sweep}", fmt=args.format,
            md_title=f"FID bootstrap noise — {args.sweep}", md_sections=sections):
        print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
