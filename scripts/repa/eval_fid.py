#!/usr/bin/env python3
"""eval_fid.py — FID / Inception Score for generated samples, on this hardware.

The paper evaluates with the ADM (guided-diffusion) TensorFlow suite at 50,000 samples. That is
not runnable here — it is a TensorFlow dependency we will not add to an Apple-Silicon box, and
50k samples at ~17 s/image is 236 hours. We use torchmetrics' pure-PyTorch FID instead, at ~1k
samples, and label every result accordingly.

This means our FID numbers are **not comparable in absolute terms** to the paper's 1.42:
  * different Inception weights and resizing than the TF reference implementation
  * FID is strongly biased upward at small sample counts
They ARE comparable *to each other*, since every configuration here is scored by the same
instrument against the same reference batch. All conclusions rest on those relative comparisons.

Usage:
  python scripts/repa/eval_fid.py --samples experiments/runs/<run>/images --label cfg1.8
  python scripts/repa/eval_fid.py --sanity   # prove the metric responds before trusting it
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
from PIL import Image  # noqa: E402

from common import report_utils as ru  # noqa: E402

DEFAULT_REFERENCE = rc.DATA_DIR / "imagenette256" / "val_images.npy"


@dataclass
class FIDReport:
    timestamp: str
    label: str
    samples_path: str
    reference_path: str
    num_samples: int
    num_reference: int
    fid: float
    inception_score_mean: float | None
    inception_score_std: float | None
    device: str
    implementation: str = "torchmetrics FrechetInceptionDistance (feature=2048)"
    caveat: str = ("Not comparable in absolute terms to the paper's ADM/TensorFlow FID-50k. "
                   "Valid only for relative comparison against runs scored the same way.")
    extra: dict = field(default_factory=dict)


def load_images(path: Path, limit: int | None = None) -> np.ndarray:
    """Load a sample set from a directory of PNGs, a .npz (arr_0), or an .npy array."""
    if path.is_dir():
        files = sorted(path.glob("*.png"))
        if limit:
            files = files[:limit]
        if not files:
            raise SystemExit(f"no PNGs in {path}")
        return np.stack([np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8) for f in files])
    if path.suffix == ".npz":
        arr = np.load(path)["arr_0"]
    elif path.suffix == ".npy":
        arr = np.load(path, mmap_mode="r")
    else:
        raise SystemExit(f"unsupported sample source: {path}")
    return np.asarray(arr[:limit] if limit else arr)


def _feed(metric, images: np.ndarray, device: str, real: bool, batch: int = 32) -> None:
    for begin in range(0, len(images), batch):
        chunk = np.ascontiguousarray(images[begin:begin + batch])
        t = torch.from_numpy(chunk).permute(0, 3, 1, 2).contiguous().to(device)
        metric.update(t, real=real)


class ReferenceFID:
    """FID against a fixed reference batch, with the reference features computed once.

    Every evaluation here scores against the same ~3.9k Imagenette validation images. Rebuilding
    those Inception features per call dominates the cost when a sweep or a checkpoint series has
    a dozen points. `reset_real_features=False` is torchmetrics' supported way to keep the real
    side across resets, so the reference is embedded once per process and reused.
    """

    def __init__(self, reference: np.ndarray, device: str, batch: int = 32):
        from torchmetrics.image.fid import FrechetInceptionDistance

        self.device, self.batch = device, batch
        self._fid = FrechetInceptionDistance(
            feature=2048, normalize=False, reset_real_features=False).to(device)
        _feed(self._fid, reference, device, real=True, batch=batch)
        self.num_reference = len(reference)

    def score(self, samples: np.ndarray) -> float:
        self._fid.reset()          # clears the fake side only
        _feed(self._fid, samples, self.device, real=False, batch=self.batch)
        return float(self._fid.compute().item())


_IS_METRIC: dict[str, object] = {}


def inception_score(samples: np.ndarray, device: str, batch: int = 32) -> tuple[float, float]:
    """Inception Score, reusing one metric instance per device.

    Rebuilding InceptionScore per call re-instantiates a ~200 MB network every time. In a sweep
    that runs it once per configuration those allocations accumulate on unified memory and the
    machine eventually swaps, so the metric is cached and reset instead.
    """
    from torchmetrics.image.inception import InceptionScore

    metric = _IS_METRIC.get(device)
    if metric is None:
        metric = InceptionScore(normalize=False).to(device)
        _IS_METRIC[device] = metric
    metric.reset()

    for begin in range(0, len(samples), batch):
        chunk = np.ascontiguousarray(samples[begin:begin + batch])
        t = torch.from_numpy(chunk).permute(0, 3, 1, 2).contiguous().to(device)
        metric.update(t)
    mean, std = metric.compute()
    return float(mean.item()), float(std.item())


def compute_fid(samples: np.ndarray, reference: np.ndarray, device: str,
                batch: int = 32, with_is: bool = True) -> tuple[float, float | None, float | None]:
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.inception import InceptionScore

    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    _feed(fid, reference, device, real=True, batch=batch)
    _feed(fid, samples, device, real=False, batch=batch)
    score = float(fid.compute().item())
    del fid

    is_mean = is_std = None
    if with_is:
        inception = InceptionScore(normalize=False).to(device)
        for begin in range(0, len(samples), batch):
            chunk = np.ascontiguousarray(samples[begin:begin + batch])
            t = torch.from_numpy(chunk).permute(0, 3, 1, 2).contiguous().to(device)
            inception.update(t)
        m, s = inception.compute()
        is_mean, is_std = float(m.item()), float(s.item())
        del inception

    return score, is_mean, is_std


def matched_floor(reference_path: Path, device: str, n: int,
                  labels_path: Path | None = None, balanced: bool = True) -> dict:
    """FID of N *real* images scored exactly the way a generated run is scored.

    This is the number that makes every other FID here readable, and getting the protocol right
    matters more than it looks. Two mismatches will each make a generator appear to beat real
    data:

      1. Asymmetry. A run scores N generated images against the *full* ~3.9k reference. Scoring
         N real against N real instead shrinks both sides and inflates the small-sample bias
         (115.5 at n=100, versus ~96 with the correct asymmetric protocol).

      2. Class balance. `resolve_class_ids('imagenette')` cycles the 10 classes, so a generated
         set is exactly balanced. A uniformly random real draw is not, and that imbalance alone
         moves FID relative to the near-balanced reference. So we draw the held-out real images
         balanced too.

    The held-out images are excluded from the reference so the two sides stay disjoint.
    """
    ref = load_images(reference_path)
    rng = np.random.default_rng(0)

    if balanced and labels_path and labels_path.exists():
        labels = np.load(labels_path)
        classes = sorted(set(labels.tolist()))
        per_class = n // len(classes)
        picked: list[int] = []
        for cls in classes:
            members = np.flatnonzero(labels == cls)
            picked.extend(rng.choice(members, size=min(per_class, len(members)),
                                     replace=False).tolist())
        held_idx = np.sort(np.array(picked))
    else:
        balanced = False
        held_idx = np.sort(rng.permutation(len(ref))[:n])

    mask = np.ones(len(ref), dtype=bool)
    mask[held_idx] = False
    held_out = np.asarray(ref[held_idx])
    remainder = np.asarray(ref[np.flatnonzero(mask)])
    fid, _, _ = compute_fid(held_out, remainder, device, with_is=False)
    return {"n_samples": int(len(held_out)), "n_reference": int(len(remainder)),
            "class_balanced": bool(balanced), "fid_floor": fid}


def run_sanity(reference_path: Path, device: str, n: int = 500) -> dict:
    """Prove the metric responds before trusting it on real comparisons.

    Three cases, all against the same reference half:
      real-vs-real   -> should be small (not 0: FID is biased at finite sample counts)
      noise          -> should be enormous
      heavy blur     -> should sit clearly between the two
    A metric that scores all three alike is broken and every downstream number is meaningless.
    """
    ref = load_images(reference_path)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(ref))
    half_a = np.asarray(ref[np.sort(idx[:n])])
    half_b = np.asarray(ref[np.sort(idx[n:2 * n])])

    results = {}
    fid_rr, _, _ = compute_fid(half_a, half_b, device, with_is=False)
    results["real_vs_real"] = fid_rr
    print(f"  real-vs-real (n={n} each): FID = {fid_rr:.2f}")

    noise = rng.integers(0, 256, size=half_a.shape, dtype=np.uint8)
    fid_noise, _, _ = compute_fid(noise, half_b, device, with_is=False)
    results["uniform_noise"] = fid_noise
    print(f"  uniform noise:             FID = {fid_noise:.2f}")

    blurred = np.stack([
        np.asarray(Image.fromarray(img).resize((16, 16), Image.BILINEAR)
                   .resize((256, 256), Image.BILINEAR), dtype=np.uint8) for img in half_a])
    fid_blur, _, _ = compute_fid(blurred, half_b, device, with_is=False)
    results["heavy_blur"] = fid_blur
    print(f"  heavy blur:                FID = {fid_blur:.2f}")

    ok = fid_rr < fid_blur < fid_noise
    results["ordering_correct"] = ok
    print(f"  ordering real < blur < noise: {'OK' if ok else 'FAILED'}")
    if not ok:
        raise SystemExit("FID sanity check FAILED — metric does not discriminate; do not trust it")
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Compute FID/IS for a sample set.")
    p.add_argument("--samples", help="Directory of PNGs, or a .npz/.npy of uint8 HWC images")
    p.add_argument("--reference", default=str(DEFAULT_REFERENCE))
    p.add_argument("--label", default="unnamed")
    p.add_argument("--limit-samples", type=int, default=None)
    p.add_argument("--limit-reference", type=int, default=None)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-is", action="store_true", help="Skip Inception Score")
    p.add_argument("--sanity", action="store_true", help="Run the metric sanity check and exit")
    p.add_argument("--sanity-n", type=int, default=500,
                   help="Samples per side for --sanity. Run it at the same n as your experiments: "
                        "real-vs-real at that n is the FLOOR of the FID scale, and generated "
                        "sets can only be judged against it.")
    p.add_argument("--sanity-label", default="fid_sanity")
    p.add_argument("--floor", type=int, nargs="*", default=None,
                   help="Compute the matched FID floor at these sample counts and exit: N real "
                        "images scored against the rest of the reference, i.e. the same protocol "
                        "a run is scored with.")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = p.parse_args(argv)

    # Inception on MPS is flaky and this is cheap either way; CPU keeps results reproducible.
    device = "cpu" if args.device == "auto" else rc.pick_device(args.device)
    reference_path = Path(args.reference)
    if not reference_path.exists():
        raise SystemExit(f"reference batch not found: {reference_path}\n"
                         "Run scripts/repa/prepare_imagenette.py first.")

    if args.floor:
        print("Matched FID floor — real images scored the same way a run is scored")
        labels_path = reference_path.parent / "val_labels.npy"
        rows = []
        for n in args.floor:
            for balanced in (True, False):
                result = matched_floor(reference_path, device, n, labels_path, balanced)
                rows.append(result)
                kind = "class-balanced" if result["class_balanced"] else "random draw   "
                print(f"  n={result['n_samples']:5d} {kind} vs {result['n_reference']} "
                      f"reference: FID = {result['fid_floor']:.2f}")
        for path in ru.write_report(
                {"timestamp": ru.utc_timestamp(), "device": device, "floors": rows},
                rc.REPORTS_DIR / "verification", "fid_floor_matched", fmt=args.format,
                md_title="Matched FID Floor",
                md_sections={"Floors": ru.markdown_table(
                    ["Samples", "Draw", "Reference images", "FID floor"],
                    [[r["n_samples"],
                      "class-balanced" if r["class_balanced"] else "random",
                      r["n_reference"], f"{r['fid_floor']:.2f}"] for r in rows]),
                    "Why this number": (
                        "Every FID we report scores N generated images against the full "
                        "Imagenette validation reference. This table scores N *real* images the "
                        "same way, so it is the best score a generator could plausibly reach at "
                        "that sample count — the floor of the scale, which is nowhere near zero."
                        "\n\nTwo protocol details each shift the floor enough to make a model "
                        "look like it beat real data if you get them wrong: the comparison must "
                        "be asymmetric (N against the *full* reference, not N against N — the "
                        "symmetric version reads 115.5 at n=100), and the real draw must be "
                        "class-balanced, because our generated sets cycle the 10 classes exactly "
                        "while a uniform random draw does not.")}):
            print(f"  wrote {path}")
        return 0

    if args.sanity:
        print(f"FID sanity check at n={args.sanity_n} (does the metric actually discriminate?)")
        results = run_sanity(reference_path, device, n=args.sanity_n)
        floor = results["real_vs_real"]
        for path in ru.write_report(
                {"timestamp": ru.utc_timestamp(), "device": device,
                 "n_per_side": args.sanity_n, **results},
                rc.REPORTS_DIR / "verification", args.sanity_label, fmt=args.format,
                md_title=f"FID Sanity Check (n={args.sanity_n})",
                md_sections={"Results": ru.markdown_table(
                    ["Case", "FID"], [[k, f"{v:.2f}"] for k, v in results.items()
                                      if isinstance(v, float)]),
                    "Interpretation": (
                        f"Ordering holds: real < blur < noise, so the metric discriminates and "
                        f"relative comparisons using it are meaningful.\n\n"
                        f"**The real-vs-real value is the floor of this FID scale.** At "
                        f"n={args.sanity_n}, two disjoint halves of the *same real dataset* score "
                        f"{floor:.1f} — not 0 — because FID is strongly biased upward at small "
                        f"sample counts. A generated set scoring near {floor:.1f} is therefore "
                        f"doing as well as this instrument can resolve, and none of these numbers "
                        f"can be compared to the paper's FID-50k of 1.42.")}):
            print(f"  wrote {path}")
        return 0

    if not args.samples:
        raise SystemExit("--samples is required (or use --sanity)")

    samples = load_images(Path(args.samples), args.limit_samples)
    reference = load_images(reference_path, args.limit_reference)
    print(f"samples={samples.shape} reference={reference.shape} device={device}")

    fid, is_mean, is_std = compute_fid(samples, reference, device, args.batch,
                                       with_is=not args.no_is)
    print(f"FID-{len(samples)} = {fid:.3f}"
          + (f"   IS = {is_mean:.3f} +/- {is_std:.3f}" if is_mean is not None else ""))

    report = FIDReport(
        timestamp=ru.utc_timestamp(), label=args.label, samples_path=str(args.samples),
        reference_path=str(reference_path), num_samples=len(samples),
        num_reference=len(reference), fid=round(fid, 4),
        inception_score_mean=round(is_mean, 4) if is_mean is not None else None,
        inception_score_std=round(is_std, 4) if is_std is not None else None,
        device=device)

    out_dir = Path(args.out_dir) if args.out_dir else rc.REPORTS_DIR / "fid"
    sections = {
        "Result": ru.markdown_table(
            ["Metric", "Value"],
            [[f"FID-{len(samples)}", round(fid, 3)],
             ["Inception Score", f"{is_mean:.3f} ± {is_std:.3f}" if is_mean else "—"],
             ["Samples", len(samples)], ["Reference images", len(reference)]]),
        "Caveat": report.caveat,
    }
    for path in ru.write_report(report, out_dir, f"fid_{args.label}", fmt=args.format,
                                md_title=f"FID: {args.label}", md_sections=sections):
        print(f"  wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
