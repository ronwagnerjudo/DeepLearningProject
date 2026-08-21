#!/usr/bin/env python3
"""finetune_xl.py — partial fine-tune of the released SiT-XL/2 + REPA checkpoint.

Full fine-tuning of 683M parameters does not fit in 16 GB: weights, gradients and Adam moments
alone come to ~10.9 GB in fp32 before a single activation. So we freeze the network except its
last few blocks, the final layer, and the REPA projectors — about 90M trainable parameters —
and specialise the model to the 10 Imagenette classes with the alignment loss still active.

Because the frozen blocks' parameters have requires_grad=False and the input latents require no
gradient, autograd never builds a graph for the early blocks at all: their activations are
released as the forward pass proceeds. That, not gradient checkpointing, is what makes this fit.

Output: experiments/runs/finetune-xl/ema_finetuned.pt, plus the loss log, ready for a
baseline-vs-fine-tuned comparison at a fixed seed.

Usage:
  python scripts/repa/finetune_xl.py --steps 400 --train-last-blocks 4
"""

from __future__ import annotations

import argparse
import copy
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

from common import report_utils as ru  # noqa: E402
from train_small import CachedDataset, sample_posterior, update_ema  # noqa: E402

rc.add_paper_code_to_path()
from loss import SILoss  # noqa: E402  (upstream)

DATA = rc.DATA_DIR / "imagenette256"
DEFAULT_CKPT = rc.PAPER_CODE / "pretrained_models" / "last.pt"


@dataclass
class FinetuneReport:
    timestamp: str
    base_ckpt: str
    model: str
    steps: int
    batch_size: int
    grad_accum: int
    effective_batch: int
    learning_rate: float
    proj_coeff: float
    train_last_blocks: int
    trainable_params: int
    total_params: int
    trainable_fraction: float
    seed: int
    device: str
    seconds_total: float
    initial_denoising_loss: float
    final_denoising_loss: float
    initial_proj_loss: float
    final_proj_loss: float
    output_checkpoint: str
    peak_memory_mb: float | None = None
    trainable_modules: list[str] = field(default_factory=list)
    loss_trend: dict = field(default_factory=dict)


def freeze_except_tail(model, train_last_blocks: int) -> tuple[int, int, list[str]]:
    """Freeze everything but the last N blocks, the final layer, and the projectors."""
    for param in model.parameters():
        param.requires_grad_(False)

    trainable_modules: list[str] = []
    depth = len(model.blocks)
    for i in range(depth - train_last_blocks, depth):
        for param in model.blocks[i].parameters():
            param.requires_grad_(True)
        trainable_modules.append(f"blocks.{i}")
    for name, module in (("final_layer", model.final_layer), ("projectors", model.projectors)):
        for param in module.parameters():
            param.requires_grad_(True)
        trainable_modules.append(name)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total, trainable_modules


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Partially fine-tune SiT-XL/2 + REPA.")
    p.add_argument("--model", default="SiT-XL/2")
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--proj-coeff", type=float, default=0.5)
    p.add_argument("--train-last-blocks", type=int, default=4)
    p.add_argument("--encoder-depth", type=int, default=rc.PRETRAINED_ENCODER_DEPTH)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default=str(DATA))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = p.parse_args(argv)

    device = rc.pick_device(args.device)
    out_dir = Path(args.out_dir) if args.out_dir else rc.RUNS_DIR / "finetune-xl"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dataset = CachedDataset(Path(args.data_dir))
    print(f"device={device}, dataset={len(dataset)} samples")

    print(f"loading {args.model} from {args.ckpt}")
    model = rc.build_sit(args.model, input_size=32, num_classes=1000, z_dims=[768],
                         encoder_depth=args.encoder_depth, use_cfg=True, fused_attn=True)
    model.load_state_dict(rc.load_sit_state_dict(args.ckpt, encoder_depth=args.encoder_depth),
                          strict=True)
    model = model.to(device)

    trainable, total, modules = freeze_except_tail(model, args.train_last_blocks)
    print(f"trainable: {trainable/1e6:.1f}M / {total/1e6:.1f}M "
          f"({100*trainable/total:.1f}%) -> {', '.join(modules)}")

    ema = copy.deepcopy(model).eval()
    for param in ema.parameters():
        param.requires_grad_(False)

    loss_fn = SILoss(prediction="v", path_type="linear", weighting="uniform", encoders=[],
                     accelerator=None,
                     latents_scale=torch.tensor([rc.LATENTS_SCALE] * 4).view(1, 4, 1, 1),
                     latents_bias=torch.tensor([rc.LATENTS_BIAS] * 4).view(1, 4, 1, 1))
    optimizer = torch.optim.AdamW([p_ for p_ in model.parameters() if p_.requires_grad],
                                  lr=args.learning_rate)

    order_rng = np.random.default_rng(args.seed)
    log_file = (out_dir / "loss_log.jsonl").open("w", encoding="utf-8")
    effective_batch = args.batch_size * args.grad_accum

    print(f"fine-tuning {args.steps} optimizer steps "
          f"(batch {args.batch_size} x accum {args.grad_accum} = {effective_batch})")
    start = time.time()
    first_d = first_p = None
    last_d = last_p = float("nan")
    d_running = p_running = 0.0

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        d_accum = p_accum = 0.0

        for _ in range(args.grad_accum):
            idx = order_rng.choice(len(dataset), size=args.batch_size, replace=False)
            moments, dino, labels = dataset.batch(idx)
            x = sample_posterior(moments.to(device, torch.float32))
            dino = dino.to(device, torch.float32)
            labels = labels.to(device)

            d_loss, p_loss = loss_fn(model, x, model_kwargs=dict(y=labels), zs=[dino])
            d_mean, p_mean = d_loss.mean(), p_loss.mean()
            ((d_mean + args.proj_coeff * p_mean) / args.grad_accum).backward()
            d_accum += float(d_mean.item()) / args.grad_accum
            p_accum += float(p_mean.item()) / args.grad_accum

        if args.max_grad_norm:
            torch.nn.utils.clip_grad_norm_(
                [p_ for p_ in model.parameters() if p_.requires_grad], args.max_grad_norm)
        optimizer.step()
        update_ema(ema, model, args.ema_decay)

        last_d, last_p = d_accum, p_accum
        if first_d is None:
            first_d, first_p = d_accum, p_accum
        d_running += d_accum
        p_running += p_accum

        if step % args.log_every == 0:
            elapsed = time.time() - start
            record = {"step": step,
                      "denoising_loss": round(d_running / args.log_every, 6),
                      "proj_loss": round(p_running / args.log_every, 6),
                      "seconds": round(elapsed, 1),
                      "seconds_per_step": round(elapsed / step, 3)}
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            print(f"  step {step:4d}  denoise={record['denoising_loss']:.4f}  "
                  f"proj={record['proj_loss']:.4f}  {record['seconds_per_step']:.2f}s/step",
                  flush=True)
            d_running = p_running = 0.0

    log_file.close()
    total_seconds = time.time() - start

    # Single-step losses are near-useless as a before/after: SILoss draws a fresh random timestep
    # each step, so two point estimates differ mostly by which t was sampled. Summarise the
    # logged averages instead, and report the spread so a reader can see whether any drift is
    # larger than the noise.
    logged = [json.loads(line) for line in
              (out_dir / "loss_log.jsonl").read_text().splitlines() if line]
    trend = {}
    if len(logged) >= 4:
        head = max(2, len(logged) // 4)
        for key in ("denoising_loss", "proj_loss"):
            series = [r[key] for r in logged]
            first = sum(series[:head]) / head
            last = sum(series[-head:]) / head
            mean = sum(series) / len(series)
            std = (sum((v - mean) ** 2 for v in series) / (len(series) - 1)) ** 0.5
            trend[key] = {"first_avg": round(first, 5), "last_avg": round(last, 5),
                          "delta": round(last - first, 5), "noise_std": round(std, 5),
                          "delta_in_noise_sds": round((last - first) / std, 2) if std else None}

    # Saved under the 'ema' key so sample_mps.py / alignment_probe.py load it unchanged.
    ckpt_path = out_dir / "ema_finetuned.pt"
    torch.save({"ema": ema.state_dict(), "model": model.state_dict(),
                "step": args.steps, "args": vars(args)}, ckpt_path)
    print(f"saved {ckpt_path}")

    report = FinetuneReport(
        timestamp=ru.utc_timestamp(), base_ckpt=str(args.ckpt), model=args.model,
        steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
        effective_batch=effective_batch, learning_rate=args.learning_rate,
        proj_coeff=args.proj_coeff, train_last_blocks=args.train_last_blocks,
        trainable_params=trainable, total_params=total,
        trainable_fraction=round(trainable / total, 4), seed=args.seed, device=device,
        seconds_total=round(total_seconds, 1),
        initial_denoising_loss=round(first_d, 6), final_denoising_loss=round(last_d, 6),
        initial_proj_loss=round(first_p, 6), final_proj_loss=round(last_p, 6),
        output_checkpoint=rc.repo_relative(ckpt_path),
        peak_memory_mb=rc.peak_memory_mb(device), trainable_modules=modules,
        loss_trend=trend)

    sections = {
        "Setup": ru.markdown_table(
            ["Field", "Value"],
            [["Base checkpoint", "SiT-XL/2 + REPA (4M iters)"],
             ["Trainable", f"{trainable/1e6:.1f}M / {total/1e6:.1f}M "
                           f"({100*trainable/total:.1f}%)"],
             ["Trainable modules", ", ".join(modules)],
             ["Optimizer steps", args.steps],
             ["Effective batch", effective_batch], ["LR", args.learning_rate],
             ["proj_coeff", args.proj_coeff]]),
        "Loss trend": (ru.markdown_table(
            ["Metric", "First quarter", "Last quarter", "Delta", "Noise (1 sd)", "Delta / sd"],
            [[k.replace("_", " "), v["first_avg"], v["last_avg"], v["delta"],
              v["noise_std"], v["delta_in_noise_sds"]] for k, v in trend.items()])
            if trend else "_too few logged points to summarise_") +
        "\n\nAveraged over logged windows rather than compared as single steps: SILoss samples a "
        "fresh random timestep every step, so any two individual step losses differ mostly by "
        "which timestep was drawn.",
        "Why partial": (
            "683M parameters in fp32 need ~2.7 GB for weights, 2.7 GB for gradients and 5.5 GB "
            "for Adam moments — over 10.9 GB before activations, on a 16 GB machine. Freezing "
            "all but the tail keeps the optimiser state small, and because the frozen parameters "
            "carry requires_grad=False autograd builds no graph for the early blocks at all."),
    }
    for path in ru.write_report(report, out_dir, "finetune", fmt=args.format,
                                md_title="Fine-tune: SiT-XL/2 on Imagenette",
                                md_sections=sections):
        print(f"  wrote {path}")
    print(f"\nDone in {total_seconds/60:.1f} min -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
