#!/usr/bin/env python3
"""alignment_probe.py — does the denoiser's hidden state actually align with DINOv2?

This is the experiment that interrogates REPA's *mechanism* rather than just measuring output
quality. REPA's whole claim is that pulling an intermediate denoiser layer towards a frozen
DINOv2 representation is what accelerates training. The released SiT-XL/2 was trained with that
regulariser applied at `encoder_depth=8`, so if the claim holds we should see alignment peak
near layer 8 and fall away afterwards — measurable directly from the weights, no training needed.

Two metrics, both validated before use:
  * CKA          — standard linear centred kernel alignment, unambiguous, easy to verify
  * mutual k-NN  — fraction of shared nearest neighbours; no kernel algebra to get wrong

The paper reports CKNNA. We implemented it, it failed the sanity check below (independent
random features scored 0.94 rather than ~0), and we removed it rather than report a number we
could not validate — see the extended note beside the metric definitions. Reporting two
independent metrics means the conclusion does not rest on one definition.

Every value is also reported against a measured chance floor: random features of the same shape
compared to the same DINOv2 reference. Finite-sample CKA is biased upward, so "near zero" is
not zero, and the floor is what makes the numbers readable.

Usage:
  python scripts/repa/alignment_probe.py --num-images 256
  python scripts/repa/alignment_probe.py --model SiT-B/2 --ckpt <our checkpoint> --label repa-on
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import repa_common as rc  # noqa: E402

rc.enable_mps_fallback()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import report_utils as ru  # noqa: E402

DEFAULT_CKPT = rc.PAPER_CODE / "pretrained_models" / "last.pt"
DATA = rc.DATA_DIR / "imagenette256"


@dataclass
class AlignmentReport:
    timestamp: str
    label: str
    model: str
    ckpt: str
    encoder_depth: int
    num_images: int
    timesteps: list[float]
    knn_k: int
    device: str
    per_layer: list[dict] = field(default_factory=list)
    projected: list[dict] = field(default_factory=list)
    sanity: dict = field(default_factory=dict)
    peak_layers: dict = field(default_factory=dict)
    chance_floor: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Alignment metrics
# --------------------------------------------------------------------------- #
def _hsic_unbiased(K: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Unbiased HSIC estimator (Song et al. 2012), as used for CKA by Kornblith et al. 2019.

    The zeroed diagonals are the whole point. The naive plug-in estimator keeps them, and for
    high-dimensional features the Gram diagonals dominate both the numerator and the
    normaliser — which makes *independent random features* score ~0.33 rather than ~0. That
    inflation is what our sanity check caught; this estimator removes it.
    """
    n = K.shape[0]
    K, L = K.clone(), L.clone()
    K.fill_diagonal_(0)
    L.fill_diagonal_(0)
    ones = torch.ones(n, 1, dtype=K.dtype, device=K.device)
    term1 = (K * L).sum()
    term2 = (ones.T @ K @ ones) * (ones.T @ L @ ones) / ((n - 1) * (n - 2))
    term3 = 2.0 / (n - 2) * (ones.T @ K @ L @ ones)
    return ((term1 + term2 - term3) / (n * (n - 3))).squeeze()


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Linear CKA between two (n, d) feature matrices, using the unbiased HSIC estimator."""
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    Kx, Ky = X @ X.T, Y @ Y.T
    num = _hsic_unbiased(Kx, Ky)
    den = torch.sqrt(_hsic_unbiased(Kx, Kx) * _hsic_unbiased(Ky, Ky))
    return float((num / den).item()) if den > 0 else float("nan")


def _knn_mask(K: torch.Tensor, k: int) -> torch.Tensor:
    """Boolean mask of the k nearest neighbours per row, by kernel similarity, excluding self."""
    n = K.shape[0]
    sim = K.clone()
    sim.fill_diagonal_(float("-inf"))
    idx = sim.topk(k, dim=1).indices
    mask = torch.zeros(n, n, dtype=torch.bool, device=K.device)
    mask.scatter_(1, idx, True)
    return mask


def mutual_knn(X: torch.Tensor, Y: torch.Tensor, k: int = 10) -> float:
    """Fraction of each point's k nearest neighbours that are shared between the two spaces.

    This is the mutual-nearest-neighbour alignment metric; it has no kernel algebra to get
    subtly wrong and it validates cleanly (identical -> 1.0, independent -> ~k/n).
    """
    Kx, Ky = X @ X.T, Y @ Y.T
    mx, my = _knn_mask(Kx, k), _knn_mask(Ky, k)
    return float(((mx & my).sum(1).float() / k).mean().item())


# NOTE ON CKNNA — the metric REPA itself reports.
#
# We implemented CKNNA as CKA restricted to mutually-k-nearest pairs, i.e.
#     alpha_ij = 1[j in knn_X(i)] * 1[j in knn_Y(i)]
#     CKNNA    = sum(alpha*Kc*Lc) / sqrt(sum(alpha*Kc^2) * sum(alpha*Lc^2))
# and the sanity check below rejected it: independent random features scored 0.94 instead of
# ~0. The failure is structural, not a coding slip — restricting the numerator AND the
# normaliser to the same selected pairs conditions on entries that are large in both kernels,
# so the ratio degenerates towards 1 no matter how unrelated the two spaces are. Normalising
# over all pairs instead fixes the independent case but then breaks the identical case.
#
# Rather than ship a number we cannot validate, we report CKA and mutual k-NN, which both pass
# their checks, and state the substitution plainly. The paper's qualitative claim — that
# alignment peaks near the layer where the loss was applied — is testable with either metric,
# and we report both so the conclusion does not rest on one definition.


def chance_baseline(reference: torch.Tensor, dim: int, k: int, seed: int = 0) -> dict:
    """Alignment of *random* features of the same shape — the floor these metrics can reach.

    Without this, a CKA of 0.3 is uninterpretable: finite-sample CKA is biased upward, and how
    much depends on n and d. Measuring the floor at the probe's own shapes makes every value
    readable against it.
    """
    g = torch.Generator().manual_seed(seed)
    random_feats = torch.randn(reference.shape[0], dim, generator=g, dtype=torch.float64)
    return {"cka": linear_cka(random_feats, reference),
            "mutual_knn": mutual_knn(random_feats, reference, k)}


def run_metric_sanity(n: int = 512, d: int = 256, k: int = 10) -> dict:
    """Confirm the metrics behave before reading anything into their values."""
    g = torch.Generator().manual_seed(0)
    A = torch.randn(n, d, generator=g, dtype=torch.float64)
    B = torch.randn(n, d, generator=g, dtype=torch.float64)
    noisy = A + 0.1 * torch.randn(n, d, generator=g, dtype=torch.float64)

    out = {
        "cka_identical": linear_cka(A, A),
        "cka_independent": linear_cka(A, B),
        "cka_noisy_copy": linear_cka(A, noisy),
        "mutual_knn_identical": mutual_knn(A, A, k),
        "mutual_knn_independent": mutual_knn(A, B, k),
        "mutual_knn_noisy_copy": mutual_knn(A, noisy, k),
    }
    checks = {
        "cka: identical == 1": out["cka_identical"] > 0.99,
        "cka: independent near floor": out["cka_independent"] < 0.15,
        "cka: noisy copy >> independent": out["cka_noisy_copy"] > 5 * out["cka_independent"],
        "knn: identical == 1": out["mutual_knn_identical"] > 0.99,
        "knn: independent near chance": out["mutual_knn_independent"] < 0.1,
        "knn: noisy copy >> independent": (out["mutual_knn_noisy_copy"]
                                           > 5 * out["mutual_knn_independent"]),
    }
    out["checks"] = {name: bool(ok) for name, ok in checks.items()}
    out["all_passed"] = bool(all(checks.values()))
    return out


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
def dino_features(images: np.ndarray, device: str, batch: int = 16) -> torch.Tensor:
    """Frozen DINOv2-B patch tokens, mean-pooled per image (same preprocessing as training)."""
    from torchvision.transforms import Normalize

    encoder = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    del encoder.head
    encoder.head = torch.nn.Identity()
    encoder = encoder.to(device).eval()
    normalize = Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    target = 224 * (images.shape[1] // 256)

    feats = []
    with torch.no_grad():
        for begin in range(0, len(images), batch):
            chunk = torch.from_numpy(np.ascontiguousarray(images[begin:begin + batch]))
            x = chunk.permute(0, 3, 1, 2).to(device, torch.float32) / 255.0
            x = torch.nn.functional.interpolate(normalize(x), target, mode="bicubic")
            tokens = encoder.forward_features(x)["x_norm_patchtokens"]
            feats.append(tokens.mean(1).cpu())
    del encoder
    return torch.cat(feats).to(torch.float64)


def hidden_states_at_t(model, moments: torch.Tensor, labels: torch.Tensor, t_value: float,
                       device: str, batch: int, seed: int = 0):
    """Mean-pooled hidden state after every block, plus the projected zs, at noise level t.

    Path convention follows upstream's linear path: x_t = (1 - t) * x_0 + t * eps, so t=0 is the
    clean latent and t=1 is pure noise.
    """
    depth = len(model.blocks)
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(i):
        def hook(_module, _inputs, output):
            captured[i] = output.detach()
        return hook

    for i, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(make_hook(i)))

    per_layer = [[] for _ in range(depth)]
    projected = []
    gen = torch.Generator(device="cpu").manual_seed(seed)

    with torch.no_grad():
        for begin in range(0, len(moments), batch):
            chunk = moments[begin:begin + batch].to(device, torch.float32)
            mean, std = torch.chunk(chunk, 2, dim=1)          # upstream sample_posterior
            noise = torch.randn(mean.shape, generator=gen, dtype=torch.float32).to(device)
            x0 = (mean + std * noise) * rc.LATENTS_SCALE

            eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32).to(device)
            xt = (1.0 - t_value) * x0 + t_value * eps
            t = torch.full((len(x0),), t_value, device=device, dtype=torch.float32)
            y = labels[begin:begin + batch].to(device)

            _, zs = model(xt, t, y)
            for i in range(depth):
                per_layer[i].append(captured[i].mean(1).float().cpu())
            projected.append(zs[0].mean(1).float().cpu())
            captured.clear()

    for h in handles:
        h.remove()
    return ([torch.cat(layer).to(torch.float64) for layer in per_layer],
            torch.cat(projected).to(torch.float64))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Probe denoiser/DINOv2 representation alignment.")
    p.add_argument("--model", default="SiT-XL/2")
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    p.add_argument("--ckpt-key", default="ema")
    p.add_argument("--encoder-depth", type=int, default=rc.PRETRAINED_ENCODER_DEPTH)
    p.add_argument("--label", default="pretrained-xl2")
    p.add_argument("--num-images", type=int, default=256)
    p.add_argument("--timesteps", default="0.1,0.3,0.5,0.7")
    p.add_argument("--knn-k", type=int, default=10)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", default=str(DATA))
    p.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = p.parse_args(argv)

    device = rc.pick_device(args.device)
    torch.set_grad_enabled(False)

    print("metric sanity check...")
    sanity = run_metric_sanity(k=args.knn_k)
    for key, val in sanity.items():
        if isinstance(val, float):
            print(f"  {key:28s} {val:.4f}")
    for name, ok in sanity["checks"].items():
        print(f"  [{'OK  ' if ok else 'FAIL'}] {name}")
    if not sanity["all_passed"]:
        raise SystemExit("alignment metric sanity check FAILED — implementation is wrong")
    print("  all passed")

    data_dir = Path(args.data_dir)
    images = np.load(data_dir / "val_images.npy", mmap_mode="r")
    labels_all = np.load(data_dir / "val_labels.npy")
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(images), size=min(args.num_images, len(images)), replace=False))
    images = np.asarray(images[pick])
    labels = torch.from_numpy(labels_all[pick]).long()
    print(f"probing on {len(images)} real images from {data_dir.name}")

    print("computing DINOv2 reference features...")
    dino = dino_features(images, device)

    print("encoding images to VAE moments...")
    from diffusers.models import AutoencoderKL
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(device).eval()
    moments = []
    with torch.no_grad():
        for begin in range(0, len(images), 16):
            chunk = torch.from_numpy(np.ascontiguousarray(images[begin:begin + 16]))
            x = chunk.permute(0, 3, 1, 2).to(device, torch.float32) / 127.5 - 1.0
            dist = vae.encode(x)["latent_dist"]
            moments.append(torch.cat([dist.mean, dist.std], dim=1).cpu())
    moments = torch.cat(moments)
    del vae

    print(f"loading {args.model} from {args.ckpt}")
    model = rc.build_sit(args.model, input_size=32, num_classes=1000, z_dims=[768],
                         encoder_depth=args.encoder_depth, use_cfg=True, fused_attn=True)
    state = rc.load_sit_state_dict(args.ckpt, key=args.ckpt_key,
                                   encoder_depth=args.encoder_depth)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()

    chance = chance_baseline(dino, model.x_embedder.proj.out_channels, args.knn_k)
    print(f"chance floor (random features): CKA={chance['cka']:.4f}, "
          f"mutual k-NN={chance['mutual_knn']:.4f}")

    timesteps = [float(t) for t in args.timesteps.split(",")]
    per_layer_rows, projected_rows = [], []

    for t_value in timesteps:
        print(f"t={t_value}: forward pass over {len(images)} images...")
        layers, proj = hidden_states_at_t(model, moments, labels, t_value, device, args.batch)
        for depth_idx, feats in enumerate(layers, start=1):
            per_layer_rows.append({
                "t": t_value, "layer": depth_idx,
                "cka": linear_cka(feats, dino),
                "mutual_knn": mutual_knn(feats, dino, args.knn_k)})
        projected_rows.append({
            "t": t_value,
            "cka": linear_cka(proj, dino),
            "mutual_knn": mutual_knn(proj, dino, args.knn_k)})
        best = max((r for r in per_layer_rows if r["t"] == t_value), key=lambda r: r["cka"])
        print(f"  peak CKA at layer {best['layer']} ({best['cka']:.4f}); "
              f"projected zs CKA = {projected_rows[-1]['cka']:.4f}")

    peak_layers = {}
    for metric in ("cka", "mutual_knn"):
        by_layer: dict[int, list[float]] = {}
        for row in per_layer_rows:
            by_layer.setdefault(row["layer"], []).append(row[metric])
        averaged = {layer: float(np.mean(vals)) for layer, vals in by_layer.items()}
        peak_layers[metric] = int(max(averaged, key=averaged.get))
    print(f"\npeak layer averaged over t: {peak_layers}  (REPA trained alignment at layer "
          f"{args.encoder_depth})")

    report = AlignmentReport(
        timestamp=ru.utc_timestamp(), label=args.label, model=args.model, ckpt=str(args.ckpt),
        encoder_depth=args.encoder_depth, num_images=len(images), timesteps=timesteps,
        knn_k=args.knn_k, device=device, per_layer=per_layer_rows, projected=projected_rows,
        sanity=sanity, peak_layers=peak_layers, chance_floor=chance)

    mean_rows = []
    depth = len({r["layer"] for r in per_layer_rows})
    for layer in range(1, depth + 1):
        vals = [r for r in per_layer_rows if r["layer"] == layer]
        mean_rows.append([layer,
                          f"{np.mean([v['cka'] for v in vals]):.4f}",
                          f"{np.mean([v['mutual_knn'] for v in vals]):.4f}"])
    sections = {
        "Alignment by depth (averaged over t)": ru.markdown_table(
            ["Layer", "CKA", "Mutual k-NN"], mean_rows),
        "Chance floor (random features, same shapes)": ru.markdown_table(
            ["Metric", "Chance value"],
            [["CKA", f"{chance['cka']:.4f}"], ["Mutual k-NN", f"{chance['mutual_knn']:.4f}"]]) +
        "\n\nRead every value above against this floor: finite-sample CKA is biased upward, "
        "so 'near zero' is not zero.",
        "Projected features (the loss target)": ru.markdown_table(
            ["t", "CKA", "Mutual k-NN"],
            [[r["t"], f"{r['cka']:.4f}", f"{r['mutual_knn']:.4f}"] for r in projected_rows]),
        "Peak layer": ru.markdown_table(
            ["Metric", "Peak layer"], [[k, v] for k, v in peak_layers.items()]) +
        f"\n\nREPA applied its alignment loss at layer {args.encoder_depth}.",
        "Metric sanity": ru.markdown_table(
            ["Check", "Value"],
            [[k, f"{v:.4f}"] for k, v in sanity.items() if isinstance(v, float)]
            + [[k, "PASS" if v else "FAIL"] for k, v in sanity["checks"].items()]),
        "Why not CKNNA": (
            "REPA reports CKNNA. Our CKNNA implementation failed its own sanity check "
            "(independent random features scored 0.94 instead of ~0) because restricting both "
            "the numerator and the normaliser to mutually-nearest pairs conditions on entries "
            "that are large in both kernels. Rather than report a number we could not validate, "
            "we report CKA and mutual k-NN, which both pass. The paper's qualitative claim is "
            "testable with either, and we report both so the conclusion does not depend on one "
            "metric's definition."),
    }
    for path in ru.write_report(report, rc.REPORTS_DIR / "alignment",
                                f"alignment_{args.label}", fmt=args.format,
                                md_title=f"Representation Alignment: {args.label}",
                                md_sections=sections):
        print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
