#!/usr/bin/env python3
"""bench_throughput.py — size the experiment budget from measured, not assumed, throughput.

The smoke test came in at ~26 s/image, roughly 2.5x slower than a FLOP-based estimate. Before
committing to multi-hour sweeps this measures the three knobs that plausibly matter on MPS:

  * batch size        — larger batches amortise per-kernel dispatch overhead
  * fused attention   — timm's F.scaled_dot_product_attention path vs the manual one
                        (upstream generate.py defaults this OFF)
  * compute dtype     — fp32 vs fp16 vs bf16 for the transformer

It times the denoiser forward only (the VAE decode runs once per image, not once per step, so
it is noise at 50 NFE) and projects s/image at a given step count.

Usage:
  python scripts/repa/bench_throughput.py --steps 50
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import repa_common as rc  # noqa: E402

rc.enable_mps_fallback()

import torch  # noqa: E402

from common import report_utils as ru  # noqa: E402

DEFAULT_CKPT = rc.PAPER_CODE / "pretrained_models" / "last.pt"


@dataclass
class BenchReport:
    timestamp: str
    device: str
    model: str
    steps_assumed: int
    results: list[dict] = field(default_factory=list)
    best: dict = field(default_factory=dict)
    baseline_seconds_per_image: float | None = None


def time_config(state_dict, device: str, model_name: str, batch: int, fused_attn: bool,
                dtype_name: str, warmup: int = 2, iters: int = 6) -> dict:
    """Time one denoiser forward at the CFG-doubled batch the sampler actually uses."""
    dtype = rc.dtype_from_string(dtype_name)
    model = rc.build_sit(model_name, input_size=32, num_classes=1000, z_dims=[768],
                         encoder_depth=8, use_cfg=True, fused_attn=fused_attn, qk_norm=False)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device=device, dtype=dtype).eval()

    # cfg_scale > 1 makes the sampler concatenate cond+uncond, so the real forward batch is 2n.
    eff = batch * 2
    x = torch.randn(eff, 4, 32, 32, device=device, dtype=dtype)
    t = torch.rand(eff, device=device, dtype=dtype)
    y = torch.randint(0, 1000, (eff,), device=device)

    with torch.no_grad():
        for _ in range(warmup):
            model(x, t, y)
        if device == "mps":
            torch.mps.synchronize()

        start = time.time()
        for _ in range(iters):
            model(x, t, y)
        if device == "mps":
            torch.mps.synchronize()
        elapsed = time.time() - start

    per_step = elapsed / iters
    del model, x, t, y
    if device == "mps":
        torch.mps.empty_cache()
    return {"batch": batch, "fused_attn": fused_attn, "dtype": dtype_name,
            "seconds_per_forward": round(per_step, 4),
            "seconds_per_image_per_step": round(per_step / batch, 5)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Benchmark SiT forward throughput on this machine.")
    p.add_argument("--model", default="SiT-XL/2")
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p.add_argument("--steps", type=int, default=50, help="NFE to project s/image for")
    p.add_argument("--batches", default="4,8,16")
    p.add_argument("--dtypes", default="fp32,fp16,bf16")
    p.add_argument("--device", default="auto")
    p.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = p.parse_args(argv)

    device = rc.pick_device(args.device)
    torch.set_grad_enabled(False)
    print(f"device={device}, loading checkpoint once...")
    state_dict = rc.load_sit_state_dict(args.ckpt)

    batches = [int(b) for b in args.batches.split(",")]
    dtypes = args.dtypes.split(",")
    results = []

    for batch, fused_attn, dtype_name in itertools.product(batches, (False, True), dtypes):
        label = f"batch={batch:<3} fused_attn={str(fused_attn):<5} dtype={dtype_name}"
        try:
            r = time_config(state_dict, device, args.model, batch, fused_attn, dtype_name)
            r["seconds_per_image"] = round(r["seconds_per_image_per_step"] * args.steps, 3)
            results.append(r)
            print(f"  {label}:  {r['seconds_per_forward']:.3f}s/fwd  "
                  f"-> {r['seconds_per_image']:.2f}s/img @ {args.steps} steps")
        except Exception as exc:  # noqa: BLE001 - report and continue benchmarking
            print(f"  {label}:  FAILED ({type(exc).__name__}: {str(exc)[:80]})")
            results.append({"batch": batch, "fused_attn": fused_attn, "dtype": dtype_name,
                            "error": f"{type(exc).__name__}: {str(exc)[:200]}"})

    ok = [r for r in results if "error" not in r]
    best = min(ok, key=lambda r: r["seconds_per_image"]) if ok else {}
    baseline = next((r["seconds_per_image"] for r in ok
                     if r["batch"] == 4 and not r["fused_attn"] and r["dtype"] == "fp32"), None)

    if best:
        speedup = f"{baseline / best['seconds_per_image']:.2f}x" if baseline else "n/a"
        print(f"\nBest: batch={best['batch']} fused_attn={best['fused_attn']} "
              f"dtype={best['dtype']} -> {best['seconds_per_image']:.2f}s/img "
              f"({speedup} vs the smoke-test config)")

    report = BenchReport(timestamp=ru.utc_timestamp(), device=device, model=args.model,
                         steps_assumed=args.steps, results=results, best=best,
                         baseline_seconds_per_image=baseline)
    sections = {
        "Results": ru.markdown_table(
            ["Batch", "Fused attn", "dtype", "s/forward", f"s/image @ {args.steps} steps"],
            [[r["batch"], r["fused_attn"], r["dtype"], r.get("seconds_per_forward", "—"),
              r.get("seconds_per_image", r.get("error", "—"))] for r in results]),
        "Notes": (
            "Timed on the CFG-doubled forward batch (2x the sample batch), which is what the "
            "sampler actually runs when cfg_scale > 1. VAE decode is excluded: it runs once per "
            "image rather than once per step and is negligible at 50 NFE."),
    }
    for path in ru.write_report(report, rc.REPORTS_DIR / "verification", "throughput",
                                fmt=args.format, md_title="Sampling Throughput Benchmark",
                                md_sections=sections):
        print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
