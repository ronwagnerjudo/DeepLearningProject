#!/usr/bin/env python3
"""run_sweep.py — E1 (sampling steps) and E2 (guidance scale) against the paper's claims.

Both sweeps hold one model in memory across all configurations. Reloading a 2.7 GB checkpoint
per point would add ~30s x N for nothing.

E1 — sampling steps. REPA claims its models stay strong at low NFE. On an M1 the cost is linear
     in NFE, so this doubles as the measurement that sizes E2.
E2 — guidance scale. Should reproduce the characteristic U-shape and locate the optimum; the
     paper reports its best FID near cfg=1.8.

Every point writes its images, then is scored by the same FID instrument against the same
reference batch, so the points are comparable to each other (see eval_fid.py on why they are
not comparable to the paper's absolute numbers).

Usage:
  python scripts/repa/run_sweep.py --sweep nfe --values 10,20,50,100 --num-samples 100
  python scripts/repa/run_sweep.py --sweep cfg --values 1.0,1.35,1.8,2.5,4.0 --num-samples 200
"""

from __future__ import annotations

import argparse
import gc
import json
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

DEFAULT_CKPT = rc.PAPER_CODE / "pretrained_models" / "last.pt"
REFERENCE = rc.DATA_DIR / "imagenette256" / "val_images.npy"


class _ModelArgs:
    """Minimal shim so sample_mps.load_model can be reused without argparse."""

    def __init__(self, model: str, ckpt: str, encoder_depth: int, fused_attn: bool = False):
        self.model = model
        self.ckpt = ckpt
        self.num_classes = 1000
        self.encoder_depth = encoder_depth
        self.resolution = 256
        self.projector_embed_dims = "768"
        self.fused_attn = fused_attn
        self.qk_norm = False
        self.legacy = False


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run an NFE or CFG sweep and score each point.")
    p.add_argument("--sweep", choices=["nfe", "cfg"], required=True)
    p.add_argument("--values", required=True, help="Comma-separated sweep values")
    p.add_argument("--num-samples", type=int, default=200)
    p.add_argument("--fixed-cfg", type=float, default=1.8, help="cfg held fixed during an nfe sweep")
    p.add_argument("--fixed-steps", type=int, default=20, help="NFE held fixed during a cfg sweep")
    p.add_argument("--model", default="SiT-XL/2")
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p.add_argument("--ckpt-key", default="ema")
    p.add_argument("--encoder-depth", type=int, default=rc.PRETRAINED_ENCODER_DEPTH)
    p.add_argument("--mode", choices=["ode", "sde"], default="ode")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--dtype", default="fp16", choices=["fp32", "fp16", "bf16"])
    # Upstream generate.py defaults this OFF. Our day-1 benchmark had it marginally FASTER on
    # (1.35 vs 1.42 s/forward), so early runs used it. After several days of sustained load the
    # fused path degraded to 151 s/forward against 3.5 s for the unfused path on identical work
    # - a 44x penalty. Default to upstream's value; the flag keeps the comparison reproducible.
    p.add_argument("--fused-attn", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--class-ids", default="imagenette")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--name", default=None, help="Output stem (default: <sweep>_sweep)")
    p.add_argument("--keep-images", action="store_true", help="Also write PNGs per point")
    p.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = p.parse_args(argv)

    if not REFERENCE.exists():
        raise SystemExit(f"FID reference not found: {REFERENCE}\nRun prepare_imagenette.py first.")

    device = rc.pick_device(args.device)
    model_dtype = rc.dtype_from_string(args.dtype)
    torch.set_grad_enabled(False)

    print(f"device={device} dtype={args.dtype}; loading {args.model} once")
    model = sample_mps.load_model(
        _ModelArgs(args.model, args.ckpt, args.encoder_depth, args.fused_attn), device)
    if model_dtype != torch.float32:
        model = model.to(model_dtype)
    vae = rc.load_vae("ema", device)

    reference = eval_fid.load_images(REFERENCE)
    print(f"FID reference: {reference.shape} (embedding once, reused for every point)")
    # FID on CPU: Inception is cheap here and CPU keeps it reproducible.
    scorer = eval_fid.ReferenceFID(reference, "cpu")

    labels = sample_mps.resolve_class_ids(args.class_ids, args.num_samples, args.seed)
    values = [float(v) for v in args.values.split(",")]
    name = args.name or f"{args.sweep}_sweep"
    out_root = rc.RUNS_DIR / name
    out_root.mkdir(parents=True, exist_ok=True)

    points = []
    for value in values:
        num_steps = int(value) if args.sweep == "nfe" else args.fixed_steps
        cfg_scale = value if args.sweep == "cfg" else args.fixed_cfg
        tag = f"steps{num_steps}_cfg{cfg_scale}"
        print(f"\n[{args.sweep}={value}] sampling {args.num_samples} images "
              f"(steps={num_steps}, cfg={cfg_scale})")

        start = time.time()
        images = sample_mps.generate(
            model, vae, labels, device=device, mode=args.mode, num_steps=num_steps,
            cfg_scale=cfg_scale, batch_size=args.batch_size, seed=args.seed,
            model_dtype=model_dtype,
            on_batch=lambda d, t, s=start: print(
                f"    {d}/{t}  {time.time()-s:.0f}s", flush=True) if d % 40 == 0 else None)
        elapsed = time.time() - start

        point_dir = out_root / tag
        point_dir.mkdir(parents=True, exist_ok=True)
        np.savez(point_dir / "samples.npz", arr_0=images)
        if args.keep_images:
            images_dir = point_dir / "images"
            images_dir.mkdir(exist_ok=True)
            for i, img in enumerate(images):
                Image.fromarray(img).save(images_dir / f"{i:06d}.png")

        fid = scorer.score(images)
        is_mean, is_std = eval_fid.inception_score(images, "cpu")
        point = {"sweep": args.sweep, "value": value, "num_steps": num_steps,
                 "cfg_scale": cfg_scale, "num_samples": len(images),
                 "fid": round(fid, 4),
                 "inception_score_mean": round(is_mean, 4) if is_mean else None,
                 "inception_score_std": round(is_std, 4) if is_std else None,
                 "seconds_total": round(elapsed, 1),
                 "seconds_per_image": round(elapsed / max(len(images), 1), 3),
                 "samples_path": str(point_dir.relative_to(rc.REPO_ROOT))}
        points.append(point)
        print(f"  -> FID-{len(images)} = {fid:.2f}  IS = {is_mean:.2f}  "
              f"({point['seconds_per_image']:.1f}s/img)")

        # Release the point's memory before starting the next one. Without this the sweep
        # degrades monotonically on unified memory (we measured 57 -> 426 s/image across two
        # points) as cached MPS allocations accumulate until the machine starts swapping.
        del images
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

        # Write after every point so a crash costs one configuration, not the sweep.
        (rc.REPORTS_DIR / "sweeps").mkdir(parents=True, exist_ok=True)
        (rc.REPORTS_DIR / "sweeps" / f"{name}.json").write_text(
            json.dumps({"timestamp": ru.utc_timestamp(), "sweep": args.sweep,
                        "model": args.model, "ckpt": str(args.ckpt), "device": device,
                        "dtype": args.dtype, "mode": args.mode, "seed": args.seed,
                        "class_ids": args.class_ids, "points": points}, indent=2),
            encoding="utf-8")

    # Report every point against the matched real-data floor. Without it a reader cannot tell
    # a genuinely good score from one that has simply hit the limit of what FID can resolve at
    # this sample count — which is exactly what happened in our NFE sweep at n=100.
    floor = None
    floor_path = rc.REPORTS_DIR / "verification" / "fid_floor_matched.json"
    if floor_path.exists():
        floors = json.loads(floor_path.read_text()).get("floors", [])
        match = [f for f in floors if f["n_samples"] == args.num_samples and f["class_balanced"]]
        floor = match[0]["fid_floor"] if match else None

    best = min(points, key=lambda r: r["fid"])
    header = "Steps (NFE)" if args.sweep == "nfe" else "CFG scale"
    sections = {
        "Sweep results": ru.markdown_table(
            [header, f"FID-{args.num_samples}", "Inception Score", "s/image"],
            [[p["value"], p["fid"],
              f"{p['inception_score_mean']:.2f} ± {p['inception_score_std']:.2f}"
              if p["inception_score_mean"] else "—",
              p["seconds_per_image"]] for p in points]),
        "Best": f"`{args.sweep}={best['value']}` with FID-{best['num_samples']} = {best['fid']}",
        "Real-data floor": (
            f"A class-balanced set of {args.num_samples} **real** held-out images, scored the "
            f"same way, gets FID = {floor:.2f}. Any point at or below that is not measurably "
            f"distinguishable from real data at this sample count — the metric has run out of "
            f"resolution, and differences between such points are noise."
            if floor is not None else
            "_Run `eval_fid.py --floor <n>` to record the matched real-data floor._"),
        "Caveat": (f"FID computed with torchmetrics at {args.num_samples} samples against "
                   f"{len(reference)} real Imagenette validation images. Not comparable in "
                   f"absolute terms to the paper's ADM/TensorFlow FID-50k."),
    }
    for path in ru.write_report(
            {"timestamp": ru.utc_timestamp(), "sweep": args.sweep, "points": points,
             "best": best, "real_data_floor": floor, "num_samples": args.num_samples},
            rc.REPORTS_DIR / "sweeps", name, fmt=args.format,
            md_title=f"{args.sweep.upper()} sweep — SiT-XL/2 + REPA", md_sections=sections):
        print(f"  wrote {path}")

    print(f"\nBest: {args.sweep}={best['value']} -> FID {best['fid']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
