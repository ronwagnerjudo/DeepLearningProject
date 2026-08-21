#!/usr/bin/env python3
"""train_small.py — the controlled REPA on/off experiment.

Two runs, identical in every respect except `--proj-coeff` (0.5 vs 0.0). That single difference
is REPA. Anything else that differed between the arms would confound the result, so the seed,
data order, learning rate, batch size, step count and even the RNG consumption are shared.

The method itself is upstream's: `SILoss` from `paper_code/REPA/loss.py` computes both the
denoising and projection terms, and `SiT_models` builds the network. This file supplies only the
training loop, which upstream implements with `accelerate` for multi-GPU clusters.

Deviations from the paper's setup, all forced by a 16 GB M1 and all recorded in the run report:
  * SiT-B/2 or S/2 instead of XL/2, and thousands of steps instead of 400K
  * EMA decay defaults to 0.999, not upstream's 0.9999 — at 8K steps a 0.9999 EMA is still
    dominated by the random initialisation and would measure nothing
  * DINOv2 features are read from cache rather than computed per step

Usage:
  python scripts/repa/train_small.py --bench                      # time steps, pick a config
  python scripts/repa/train_small.py --exp-name repa-on  --proj-coeff 0.5
  python scripts/repa/train_small.py --exp-name repa-off --proj-coeff 0.0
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

rc.add_paper_code_to_path()
from loss import SILoss  # noqa: E402  (upstream)

DATA = rc.DATA_DIR / "imagenette256"


@dataclass
class TrainReport:
    timestamp: str
    exp_name: str
    model: str
    proj_coeff: float
    encoder_depth: int
    batch_size: int
    max_train_steps: int
    learning_rate: float
    seed: int
    ema_decay: float
    device: str
    dtype: str
    train_size: int
    seconds_total: float
    seconds_per_step: float
    final_denoising_loss: float
    final_proj_loss: float
    trainable_params: int
    args_fingerprint: dict = field(default_factory=dict)
    checkpoints: list[str] = field(default_factory=list)


class CachedDataset:
    """Memmapped VAE moments + cached DINOv2 features + labels."""

    def __init__(self, data_dir: Path):
        self.moments = np.load(data_dir / "train_moments.npy", mmap_mode="r")
        self.dino = np.load(data_dir / "train_dino.npy", mmap_mode="r")
        self.labels = np.load(data_dir / "train_labels.npy")
        if not (len(self.moments) == len(self.dino) == len(self.labels)):
            raise SystemExit(
                f"dataset size mismatch: moments={len(self.moments)} "
                f"dino={len(self.dino)} labels={len(self.labels)}")

    def __len__(self) -> int:
        return len(self.labels)

    def batch(self, idx: np.ndarray):
        order = np.sort(idx)   # sorted reads are much friendlier to a memmap
        return (torch.from_numpy(np.asarray(self.moments[order])),
                torch.from_numpy(np.asarray(self.dino[order])),
                torch.from_numpy(self.labels[order]).long())


def sample_posterior(moments: torch.Tensor) -> torch.Tensor:
    """Upstream train.py's sample_posterior, with its hard-coded latent scale/bias."""
    mean, std = torch.chunk(moments, 2, dim=1)
    z = mean + std * torch.randn_like(mean)
    return z * rc.LATENTS_SCALE + rc.LATENTS_BIAS


@torch.no_grad()
def update_ema(ema_model, model, decay: float) -> None:
    ema_params = dict(ema_model.named_parameters())
    for name, param in model.named_parameters():
        ema_params[name].mul_(decay).add_(param.detach(), alpha=1 - decay)


def build_everything(args, device: str):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = rc.build_sit(args.model, input_size=32, num_classes=1000, z_dims=[args.z_dim],
                         encoder_depth=args.encoder_depth, use_cfg=True, fused_attn=True)
    model = model.to(device)
    ema = copy.deepcopy(model).eval()
    for param in ema.parameters():
        param.requires_grad_(False)

    loss_fn = SILoss(prediction="v", path_type=args.path_type, weighting=args.weighting,
                     encoders=[], accelerator=None,
                     latents_scale=torch.tensor([rc.LATENTS_SCALE] * 4).view(1, 4, 1, 1),
                     latents_bias=torch.tensor([rc.LATENTS_BIAS] * 4).view(1, 4, 1, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  betas=(args.adam_beta1, args.adam_beta2),
                                  weight_decay=args.adam_weight_decay, eps=args.adam_epsilon)
    return model, ema, loss_fn, optimizer


def run_bench(args, device: str) -> int:
    """Time a handful of steps per candidate config so the budget is set by measurement."""
    dataset = CachedDataset(Path(args.data_dir))
    rows = []
    for model_name in args.bench_models.split(","):
        for batch_size in [int(b) for b in args.bench_batches.split(",")]:
            bench_args = copy.deepcopy(args)
            bench_args.model, bench_args.batch_size = model_name, batch_size
            try:
                model, ema, loss_fn, optimizer = build_everything(bench_args, device)
                rng = np.random.default_rng(0)
                per_step = []
                for step in range(args.bench_steps):
                    idx = rng.choice(len(dataset), size=batch_size, replace=False)
                    moments, dino, labels = dataset.batch(idx)
                    moments = moments.to(device, torch.float32)
                    dino = dino.to(device, torch.float32)
                    labels = labels.to(device)
                    if device == "mps":
                        torch.mps.synchronize()
                    start = time.time()
                    x = sample_posterior(moments)
                    d_loss, p_loss = loss_fn(model, x, model_kwargs=dict(y=labels), zs=[dino])
                    (d_loss.mean() + args.proj_coeff * p_loss.mean()).backward()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    update_ema(ema, model, args.ema_decay)
                    if device == "mps":
                        torch.mps.synchronize()
                    if step >= 2:                      # discard warmup
                        per_step.append(time.time() - start)
                secs = float(np.mean(per_step))
                hours = secs * args.max_train_steps / 3600
                rows.append({"model": model_name, "batch_size": batch_size,
                             "seconds_per_step": round(secs, 3),
                             "hours_for_max_steps": round(hours, 2),
                             "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)})
                print(f"  {model_name} batch={batch_size}: {secs:.3f}s/step "
                      f"-> {hours:.2f}h for {args.max_train_steps} steps")
                del model, ema, optimizer
                if device == "mps":
                    torch.mps.empty_cache()
            except Exception as exc:  # noqa: BLE001
                print(f"  {model_name} batch={batch_size}: FAILED ({type(exc).__name__}: "
                      f"{str(exc)[:90]})")
                rows.append({"model": model_name, "batch_size": batch_size,
                             "error": f"{type(exc).__name__}: {str(exc)[:200]}"})

    for path in ru.write_report(
            {"timestamp": ru.utc_timestamp(), "device": device,
             "max_train_steps_assumed": args.max_train_steps, "results": rows},
            rc.REPORTS_DIR / "verification", "train_throughput", fmt="both",
            md_title="Training Throughput Benchmark",
            md_sections={"Results": ru.markdown_table(
                ["Model", "Batch", "Params (M)", "s/step", f"Hours @ {args.max_train_steps} steps"],
                [[r["model"], r["batch_size"], r.get("params_m", "—"),
                  r.get("seconds_per_step", r.get("error", "—")),
                  r.get("hours_for_max_steps", "—")] for r in rows])}):
        print(f"  wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Small-scale REPA on/off training.")
    p.add_argument("--exp-name", default="bench")
    p.add_argument("--model", default="SiT-B/2")
    p.add_argument("--proj-coeff", type=float, default=0.5,
                   help="0.5 = REPA on (paper default); 0.0 = REPA off (control)")
    p.add_argument("--encoder-depth", type=int, default=rc.PRETRAINED_ENCODER_DEPTH)
    p.add_argument("--z-dim", type=int, default=768)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-train-steps", type=int, default=8000)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.999)
    p.add_argument("--adam-weight-decay", type=float, default=0.0)
    p.add_argument("--adam-epsilon", type=float, default=1e-8)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--path-type", default="linear", choices=["linear", "cosine"])
    p.add_argument("--weighting", default="uniform", choices=["uniform", "lognormal"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default=str(DATA))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--ckpt-every", type=int, default=2000)
    # bench mode
    p.add_argument("--bench", action="store_true", help="Time steps for candidate configs, exit")
    p.add_argument("--bench-models", default="SiT-B/2,SiT-S/2")
    p.add_argument("--bench-batches", default="16,32")
    p.add_argument("--bench-steps", type=int, default=6)
    p.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = p.parse_args(argv)

    device = rc.pick_device(args.device)
    print(f"device={device}")

    if args.bench:
        return run_bench(args, device)

    out_dir = Path(args.out_dir) if args.out_dir else rc.RUNS_DIR / f"train-{args.exp_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = CachedDataset(Path(args.data_dir))
    print(f"dataset: {len(dataset)} samples, dino features {dataset.dino.shape[1:]}")

    model, ema, loss_fn, optimizer = build_everything(args, device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{args.model}: {n_trainable/1e6:.1f}M trainable params, proj_coeff={args.proj_coeff}")

    # The data order must not depend on proj_coeff, so it comes from its own generator.
    order_rng = np.random.default_rng(args.seed)
    log_path = out_dir / "loss_log.jsonl"
    log_file = log_path.open("w", encoding="utf-8")
    checkpoints: list[str] = []

    # Record every knob so the two arms can be diffed and proven identical but for proj_coeff.
    fingerprint = {k: v for k, v in vars(args).items()
                   if k not in {"exp_name", "out_dir", "bench", "bench_models",
                                "bench_batches", "bench_steps", "format"}}
    (out_dir / "args.json").write_text(json.dumps(fingerprint, indent=2, sort_keys=True),
                                       encoding="utf-8")

    print(f"training {args.max_train_steps} steps, batch {args.batch_size}")
    start = time.time()
    d_running, p_running = 0.0, 0.0
    last_d, last_p = float("nan"), float("nan")

    for step in range(1, args.max_train_steps + 1):
        idx = order_rng.choice(len(dataset), size=args.batch_size, replace=False)
        moments, dino, labels = dataset.batch(idx)
        moments = moments.to(device, torch.float32)
        dino = dino.to(device, torch.float32)
        labels = labels.to(device)

        x = sample_posterior(moments)
        d_loss, p_loss = loss_fn(model, x, model_kwargs=dict(y=labels), zs=[dino])
        d_mean, p_mean = d_loss.mean(), p_loss.mean()
        (d_mean + args.proj_coeff * p_mean).backward()
        if args.max_grad_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        update_ema(ema, model, args.ema_decay)

        last_d, last_p = float(d_mean.item()), float(p_mean.item())
        d_running += last_d
        p_running += last_p

        if step % args.log_every == 0:
            elapsed = time.time() - start
            record = {"step": step,
                      "denoising_loss": round(d_running / args.log_every, 6),
                      "proj_loss": round(p_running / args.log_every, 6),
                      "total_loss": round((d_running + args.proj_coeff * p_running)
                                          / args.log_every, 6),
                      "seconds": round(elapsed, 1),
                      "seconds_per_step": round(elapsed / step, 4)}
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            print(f"  step {step:6d}  denoise={record['denoising_loss']:.4f}  "
                  f"proj={record['proj_loss']:.4f}  {record['seconds_per_step']:.3f}s/step",
                  flush=True)
            d_running = p_running = 0.0

        if step % args.ckpt_every == 0 or step == args.max_train_steps:
            ckpt_path = out_dir / f"checkpoint-{step:06d}.pt"
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "step": step, "args": fingerprint}, ckpt_path)
            checkpoints.append(rc.repo_relative(ckpt_path))
            print(f"  saved {ckpt_path.name}", flush=True)

    log_file.close()
    total = time.time() - start

    report = TrainReport(
        timestamp=ru.utc_timestamp(), exp_name=args.exp_name, model=args.model,
        proj_coeff=args.proj_coeff, encoder_depth=args.encoder_depth,
        batch_size=args.batch_size, max_train_steps=args.max_train_steps,
        learning_rate=args.learning_rate, seed=args.seed, ema_decay=args.ema_decay,
        device=device, dtype="fp32", train_size=len(dataset),
        seconds_total=round(total, 1), seconds_per_step=round(total / args.max_train_steps, 4),
        final_denoising_loss=round(last_d, 6), final_proj_loss=round(last_p, 6),
        trainable_params=n_trainable, args_fingerprint=fingerprint, checkpoints=checkpoints)

    sections = {
        "Configuration": ru.markdown_table(
            ["Field", "Value"],
            [["Experiment", args.exp_name], ["Model", args.model],
             ["proj_coeff (REPA)", args.proj_coeff], ["Batch size", args.batch_size],
             ["Steps", args.max_train_steps], ["LR", args.learning_rate],
             ["Seed", args.seed], ["EMA decay", args.ema_decay],
             ["Trainable params", f"{n_trainable/1e6:.1f}M"]]),
        "Outcome": ru.markdown_table(
            ["Metric", "Value"],
            [["Final denoising loss", round(last_d, 5)],
             ["Final projection loss", round(last_p, 5)],
             ["Total time (s)", round(total, 1)],
             ["Seconds/step", round(total / args.max_train_steps, 4)]]),
        "Reading the projection loss": (
            "The projection loss is logged for both arms, but it is only meaningful for the REPA "
            "arm.\n\n"
            "With `proj_coeff=0` the projector receives no gradient at all, so it stays at its "
            "random initialisation for the whole run. Its logged loss is then the alignment of a "
            "*random projection* of the hidden state, which sits near 0 regardless of whether the "
            "hidden states themselves became more semantic. It is a constant-by-construction "
            "baseline, not evidence about representation learning.\n\n"
            "The paper's claim that a denoiser acquires semantic structure on its own therefore "
            "has to be tested on the hidden states directly, bypassing the projector entirely — "
            "which is what `alignment_probe.py` does with CKA and mutual k-NN, and why we run it "
            "on both trained arms."),
    }
    for path in ru.write_report(report, out_dir, "training", fmt=args.format,
                                md_title=f"Training Run: {args.exp_name}", md_sections=sections):
        print(f"  wrote {path}")
    print(f"\nDone in {total/60:.1f} min -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
