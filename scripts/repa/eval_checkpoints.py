#!/usr/bin/env python3
"""eval_checkpoints.py — score saved checkpoints by sampling and computing FID.

Serves both experimental tracks:

  Track A — sample every intermediate checkpoint of the REPA-on and REPA-off runs, producing
            FID-vs-training-step curves. The curve is the point: a single endpoint cannot show
            whether one arm converged *faster*, which is the paper's actual claim.

  Track B — score the released SiT-XL/2 against our partially fine-tuned copy of it, using the
            same seed and the same class list so the two sets are paired.

Every checkpoint is sampled with identical noise (same seed) and scored by the same FID
instrument against the same reference batch.

Usage:
  python scripts/repa/eval_checkpoints.py --runs train-repa-on,train-repa-off \
      --model SiT-B/2 --num-samples 200 --name trackA_fid
  python scripts/repa/eval_checkpoints.py --explicit \
      "baseline:0:paper_code/REPA/pretrained_models/last.pt" \
      "finetuned:400:experiments/runs/finetune-xl/ema_finetuned.pt" \
      --model SiT-XL/2 --name finetune_fid
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import repa_common as rc  # noqa: E402

rc.enable_mps_fallback()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import eval_fid  # noqa: E402
import sample_mps  # noqa: E402
from common import report_utils as ru  # noqa: E402

REFERENCE = rc.DATA_DIR / "imagenette256" / "val_images.npy"


def discover(run_names: list[str]) -> list[tuple[str, int, Path]]:
    """Find checkpoint-XXXXXX.pt files under experiments/runs/<run>/."""
    found: list[tuple[str, int, Path]] = []
    for run in run_names:
        run_dir = rc.RUNS_DIR / run
        for path in sorted(run_dir.glob("checkpoint-*.pt")):
            match = re.search(r"checkpoint-(\d+)\.pt$", path.name)
            if match:
                found.append((run.replace("train-", ""), int(match.group(1)), path))
    return found


def parse_explicit(specs: list[str]) -> list[tuple[str, int, Path]]:
    out = []
    for spec in specs:
        name, step, path = spec.split(":", 2)
        out.append((name, int(step), rc.REPO_ROOT / path if not Path(path).is_absolute()
                    else Path(path)))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Sample and score saved checkpoints.")
    p.add_argument("--runs", default=None, help="Comma-separated run dir names under experiments/runs")
    p.add_argument("--explicit", nargs="*", default=None, help="name:step:path triples")
    p.add_argument("--model", default="SiT-B/2")
    p.add_argument("--ckpt-key", default="ema")
    p.add_argument("--encoder-depth", type=int, default=rc.PRETRAINED_ENCODER_DEPTH)
    p.add_argument("--num-samples", type=int, default=200)
    p.add_argument("--num-steps", type=int, default=50)
    p.add_argument("--cfg-scale", type=float, default=1.8)
    p.add_argument("--mode", choices=["ode", "sde"], default="ode")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--dtype", default="fp16", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--class-ids", default="imagenette")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--name", default="checkpoint_fid")
    p.add_argument("--save-grid", type=int, default=0,
                   help="Also save this many PNGs per checkpoint, for slide grids")
    p.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = p.parse_args(argv)

    if not REFERENCE.exists():
        raise SystemExit(f"FID reference not found: {REFERENCE}\nRun prepare_imagenette.py first.")

    targets = (parse_explicit(args.explicit) if args.explicit
               else discover((args.runs or "").split(",")))
    if not targets:
        raise SystemExit("no checkpoints found — pass --runs or --explicit")

    device = rc.pick_device(args.device)
    model_dtype = rc.dtype_from_string(args.dtype)
    torch.set_grad_enabled(False)

    reference = eval_fid.load_images(REFERENCE)
    labels = sample_mps.resolve_class_ids(args.class_ids, args.num_samples, args.seed)
    print(f"device={device}, {len(targets)} checkpoint(s), reference {reference.shape}")
    scorer = eval_fid.ReferenceFID(reference, "cpu")   # embed the reference once

    # Build the architecture once; only the weights change between targets.
    model = rc.build_sit(args.model, input_size=32, num_classes=1000, z_dims=[768],
                         encoder_depth=args.encoder_depth, use_cfg=True, fused_attn=True)
    model = model.to(device).eval()
    vae = rc.load_vae("ema", device)

    points = []
    for name, step, path in targets:
        if not path.exists():
            print(f"  skip {name}@{step}: missing {path}")
            continue
        print(f"\n[{name} step={step}] loading {path.name}")
        state = rc.load_sit_state_dict(path, key=args.ckpt_key,
                                       encoder_depth=args.encoder_depth)
        model.load_state_dict(state, strict=True)
        if model_dtype != torch.float32:
            model = model.to(model_dtype)

        start = time.time()
        images = sample_mps.generate(
            model, vae, labels, device=device, mode=args.mode, num_steps=args.num_steps,
            cfg_scale=args.cfg_scale, batch_size=args.batch_size, seed=args.seed,
            model_dtype=model_dtype,
            on_batch=lambda d, t, s=start: print(f"    {d}/{t}  {time.time()-s:.0f}s", flush=True)
            if d % 40 == 0 else None)
        elapsed = time.time() - start

        out_dir = rc.RUNS_DIR / args.name / f"{name}-{step:06d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / "samples.npz", arr_0=images)
        if args.save_grid:
            grid_dir = rc.RUNS_DIR / f"samples-{name}-grid" / "images"
            grid_dir.mkdir(parents=True, exist_ok=True)
            for i, img in enumerate(images[:args.save_grid]):
                Image.fromarray(img).save(grid_dir / f"{i:06d}.png")

        fid = scorer.score(images)
        is_mean, _ = eval_fid.inception_score(images, "cpu")
        points.append({"run": name, "step": step, "fid": round(fid, 4),
                       "inception_score_mean": round(is_mean, 4) if is_mean else None,
                       "num_samples": len(images), "ckpt": str(path),
                       "seconds_per_image": round(elapsed / max(len(images), 1), 3)})
        print(f"  -> FID-{len(images)} = {fid:.2f}  IS = {is_mean:.2f}")

        # Same reason as run_sweep.py: free the point before loading the next checkpoint, or
        # cached MPS allocations accumulate across the series and the machine starts swapping.
        del images
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

        (rc.REPORTS_DIR / "sweeps").mkdir(parents=True, exist_ok=True)
        (rc.REPORTS_DIR / "sweeps" / f"{args.name}.json").write_text(
            json.dumps({"timestamp": ru.utc_timestamp(), "model": args.model,
                        "num_steps": args.num_steps, "cfg_scale": args.cfg_scale,
                        "seed": args.seed, "device": device, "points": points}, indent=2),
            encoding="utf-8")
        if model_dtype != torch.float32:
            model = model.to(torch.float32)   # reload target expects fp32 weights

    sections = {
        "Results": ru.markdown_table(
            ["Run", "Step", f"FID-{args.num_samples}", "Inception Score"],
            [[p["run"], p["step"], p["fid"],
              f"{p['inception_score_mean']:.2f}" if p["inception_score_mean"] else "—"]
             for p in points]),
        "Setup": (f"Model {args.model}, {args.num_steps} sampling steps, cfg={args.cfg_scale}, "
                  f"seed={args.seed} (identical initial noise for every checkpoint), "
                  f"{len(reference)} reference images."),
    }
    for path in ru.write_report(
            {"timestamp": ru.utc_timestamp(), "points": points},
            rc.REPORTS_DIR / "sweeps", args.name, fmt=args.format,
            md_title=f"Checkpoint evaluation: {args.name}", md_sections=sections):
        print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
