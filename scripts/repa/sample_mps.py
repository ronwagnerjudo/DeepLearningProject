#!/usr/bin/env python3
"""sample_mps.py — single-device replacement for REPA's generate.py.

Upstream `generate.py` cannot run here at all: it calls `dist.init_process_group("nccl")` and
asserts `torch.cuda.is_available()`. This script does the same job on one device (MPS/CPU/CUDA),
reusing upstream's model and sampler rather than reimplementing them. The only substantive
change is the sampler's accumulation dtype — see samplers_mps.py.

Noise is drawn on the CPU from an explicitly seeded generator, so the same `--seed` gives the
same initial latents on any device. That is what makes baseline-vs-fine-tuned grids comparable.

Usage:
  python scripts/repa/sample_mps.py --num-samples 4 --class-ids imagenette --num-steps 50
  python scripts/repa/sample_mps.py --num-samples 200 --cfg-scale 1.8 --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import repa_common as rc  # noqa: E402

rc.enable_mps_fallback()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import samplers_mps  # noqa: E402
from common import report_utils as ru  # noqa: E402

DEFAULT_CKPT = rc.PAPER_CODE / "pretrained_models" / "last.pt"


@dataclass
class SamplingReport:
    timestamp: str
    model: str
    ckpt: str
    device: str
    dtype: str
    accum_dtype: str
    mode: str
    num_steps: int
    cfg_scale: float
    guidance_low: float
    guidance_high: float
    heun: bool
    num_samples: int
    batch_size: int
    seed: int
    class_ids: str
    seconds_total: float
    seconds_per_image: float
    peak_memory_mb: float | None
    out_dir: str
    class_counts: dict[str, int] = field(default_factory=dict)


def resolve_class_ids(spec: str, num_samples: int, seed: int) -> list[int]:
    """'imagenette' | 'random' | '0,217,482' -> a label per sample, cycled deterministically."""
    if spec == "imagenette":
        pool = rc.IMAGENETTE_INDICES
    elif spec == "random":
        rng = np.random.default_rng(seed)
        return [int(v) for v in rng.integers(0, 1000, size=num_samples)]
    else:
        pool = [int(v) for v in spec.split(",") if v.strip()]
        if not pool:
            raise SystemExit(f"--class-ids {spec!r} parsed to an empty list")
    # Cycle so every class gets a near-equal share regardless of num_samples.
    return [pool[i % len(pool)] for i in range(num_samples)]


def generate(model, vae, labels: list[int], *, device: str, mode: str, num_steps: int,
             cfg_scale: float, guidance_low: float = 0.0, guidance_high: float = 1.0,
             heun: bool = False, path_type: str = "linear", batch_size: int = 4,
             seed: int = 0, model_dtype=None, latent_size: int = 32,
             on_batch=None) -> np.ndarray:
    """Sample images for `labels` and return them as a uint8 (N, H, W, 3) array.

    Factored out of main() so a sweep can hold one model in memory across many configurations
    instead of re-reading a 2.7 GB checkpoint per point.
    """
    model_dtype = model_dtype or torch.float32
    accum_dtype = rc.accumulation_dtype(device)
    sampler = samplers_mps.SAMPLERS[mode]
    noise_gen = torch.Generator(device="cpu").manual_seed(seed)

    out: list[np.ndarray] = []
    for begin in range(0, len(labels), batch_size):
        batch_labels = labels[begin:begin + batch_size]
        z = torch.randn(len(batch_labels), model.in_channels, latent_size, latent_size,
                        generator=noise_gen, dtype=torch.float32).to(device)
        y = torch.tensor(batch_labels, dtype=torch.long, device=device)
        latents = sampler(model=model, latents=z.to(model_dtype), y=y, num_steps=num_steps,
                          heun=heun, cfg_scale=cfg_scale, guidance_low=guidance_low,
                          guidance_high=guidance_high, path_type=path_type,
                          accum_dtype=accum_dtype)
        out.append(rc.decode_latents(vae, latents.to(torch.float32)))
        if on_batch is not None:
            on_batch(min(begin + batch_size, len(labels)), len(labels))
    return np.concatenate(out, axis=0)


def load_model(args, device: str):
    model = rc.build_sit(
        args.model,
        input_size=args.resolution // 8,
        num_classes=args.num_classes,
        z_dims=[int(z) for z in args.projector_embed_dims.split(",")],
        encoder_depth=args.encoder_depth,
        use_cfg=True,
        fused_attn=args.fused_attn,
        qk_norm=args.qk_norm,
    )
    state_dict = rc.load_sit_state_dict(args.ckpt, legacy=args.legacy,
                                        encoder_depth=args.encoder_depth)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"checkpoint does not match {args.model}: {len(missing)} missing / "
            f"{len(unexpected)} unexpected keys.\n  missing[:5]={list(missing)[:5]}\n"
            f"  unexpected[:5]={list(unexpected)[:5]}")
    return model.to(device).eval()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Sample from a REPA SiT model on one device.")
    # model
    p.add_argument("--model", default="SiT-XL/2")
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p.add_argument("--num-classes", type=int, default=1000)
    p.add_argument("--encoder-depth", type=int, default=rc.PRETRAINED_ENCODER_DEPTH)
    p.add_argument("--resolution", type=int, choices=[256, 512], default=256)
    # The released last.pt has a single 768-dim projector (DINOv2-B); generate.py asserts this
    # for the auto-download path. Upstream's "768,1024" default only applies to custom ckpts.
    p.add_argument("--projector-embed-dims", default="768")
    p.add_argument("--fused-attn", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--legacy", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--vae", choices=["ema", "mse"], default="ema")
    # sampling
    p.add_argument("--mode", choices=["ode", "sde"], default="ode")
    p.add_argument("--num-steps", type=int, default=50)
    p.add_argument("--cfg-scale", type=float, default=1.8)
    p.add_argument("--guidance-low", type=float, default=0.0)
    p.add_argument("--guidance-high", type=float, default=1.0)
    p.add_argument("--heun", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--path-type", choices=["linear", "cosine"], default="linear")
    # run
    p.add_argument("--num-samples", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--class-ids", default="imagenette",
                   help="'imagenette', 'random', or a comma-separated list of ImageNet indices")
    p.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    p.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"],
                   help="Transformer compute dtype. The VAE always stays fp32.")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--no-npz", action="store_true", help="Skip writing the stacked .npz")
    p.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = p.parse_args(argv)

    if args.cfg_scale < 1.0:
        raise SystemExit("--cfg-scale must be >= 1.0")

    device = rc.pick_device(args.device)
    accum_dtype = rc.accumulation_dtype(device)
    model_dtype = rc.dtype_from_string(args.dtype)
    torch.set_grad_enabled(False)

    out_dir = Path(args.out_dir) if args.out_dir else (
        rc.RUNS_DIR / f"samples-{args.model.replace('/', '-')}-cfg{args.cfg_scale}"
        f"-steps{args.num_steps}-{args.mode}-seed{args.seed}")
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device} accum_dtype={accum_dtype} model_dtype={args.dtype}")
    print(f"loading {args.model} from {args.ckpt}")
    model = load_model(args, device)
    if model_dtype != torch.float32:
        model = model.to(model_dtype)
    vae = rc.load_vae(args.vae, device)
    n_params = sum(p_.numel() for p_ in model.parameters())
    print(f"  {n_params/1e6:.1f}M parameters")

    labels = resolve_class_ids(args.class_ids, args.num_samples, args.seed)

    print(f"sampling {args.num_samples} images, batch={args.batch_size}, "
          f"steps={args.num_steps}, cfg={args.cfg_scale}, mode={args.mode}")
    start = time.time()

    def progress(done: int, total_n: int) -> None:
        elapsed = time.time() - start
        print(f"  {done}/{total_n}  {elapsed:.1f}s ({elapsed/max(done,1):.2f}s/img)", flush=True)

    images = generate(
        model, vae, labels, device=device, mode=args.mode, num_steps=args.num_steps,
        cfg_scale=args.cfg_scale, guidance_low=args.guidance_low,
        guidance_high=args.guidance_high, heun=args.heun, path_type=args.path_type,
        batch_size=args.batch_size, seed=args.seed, model_dtype=model_dtype,
        latent_size=args.resolution // 8, on_batch=progress)

    written = len(images)
    for i, img in enumerate(images):
        Image.fromarray(img).save(images_dir / f"{i:06d}.png")

    total = time.time() - start
    per_image = total / max(args.num_samples, 1)

    if not args.no_npz:
        np.savez(out_dir / "samples.npz", arr_0=images)
        print(f"  wrote {out_dir/'samples.npz'} shape={images.shape}")

    (out_dir / "labels.json").write_text(json.dumps(labels[:written]), encoding="utf-8")

    counts: dict[str, int] = {}
    for lab in labels[:written]:
        counts[str(lab)] = counts.get(str(lab), 0) + 1

    report = SamplingReport(
        timestamp=ru.utc_timestamp(), model=args.model, ckpt=str(args.ckpt), device=device,
        dtype=args.dtype, accum_dtype=str(accum_dtype), mode=args.mode,
        num_steps=args.num_steps, cfg_scale=args.cfg_scale, guidance_low=args.guidance_low,
        guidance_high=args.guidance_high, heun=args.heun, num_samples=written,
        batch_size=args.batch_size, seed=args.seed, class_ids=args.class_ids,
        seconds_total=round(total, 2), seconds_per_image=round(per_image, 3),
        peak_memory_mb=rc.peak_memory_mb(device), out_dir=str(out_dir), class_counts=counts,
    )
    sections = {
        "Configuration": ru.markdown_table(
            ["Field", "Value"],
            [["Model", args.model], ["Device", device], ["Model dtype", args.dtype],
             ["Sampler accum dtype", str(accum_dtype)], ["Mode", args.mode],
             ["Steps (NFE)", args.num_steps], ["CFG scale", args.cfg_scale],
             ["Samples", written], ["Seed", args.seed]]),
        "Throughput": ru.markdown_table(
            ["Metric", "Value"],
            [["Total seconds", round(total, 2)], ["Seconds/image", round(per_image, 3)],
             ["Peak memory (MB)", report.peak_memory_mb]]),
    }
    for path in ru.write_report(report, out_dir, "sampling", fmt=args.format,
                                md_title="Sampling Run", md_sections=sections):
        print(f"  wrote {path}")

    print(f"\nDone: {written} images in {total:.1f}s ({per_image:.2f}s/img) -> {images_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
