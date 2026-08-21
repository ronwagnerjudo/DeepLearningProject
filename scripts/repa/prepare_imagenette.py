#!/usr/bin/env python3
"""prepare_imagenette.py — build the training/eval dataset for our REPA experiments.

Imagenette is 10 *real* ImageNet-1k classes (~9.5k train / ~3.9k val). That matters: because the
labels are genuine ImageNet indices, the released SiT-XL/2 generates the same classes our
fine-tune targets and our FID reference is drawn from, so paper-baseline / fine-tuned / real all
share one label space.

Produces, under data/imagenette256/:
  train_images.npy  (N,256,256,3) uint8   dhariwal center-crop, upstream's own transform
  train_moments.npy (N,8,32,32)  float16  SD-VAE posterior mean+std, upstream's storage format
  train_dino.npy    (N,256,768)  float16  frozen DINOv2-B patch tokens
  train_labels.npy  (N,)         int64    ImageNet-1k class indices
  val_images.npy / val_labels.npy         real images, used as the FID reference batch
  meta.json

Caching the DINOv2 features is what makes training feasible here: it lifts the frozen encoder
out of the training step entirely, which is otherwise ~40% of each iteration.

Usage:
  python scripts/repa/prepare_imagenette.py
  python scripts/repa/prepare_imagenette.py --limit-train 500   # quick pipeline check
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import repa_common as rc  # noqa: E402

rc.enable_mps_fallback()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from common import report_utils as ru  # noqa: E402

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz"
IMAGENETTE_BYTES = 1_557_161_267
CLASS_INDEX_URL = ("https://s3.amazonaws.com/deep-learning-models/image-models/"
                   "imagenet_class_index.json")

# Upstream preprocessing (dataset_tools.py) and train.py encode with sd-vae-ft-mse, while
# generate.py decodes with sd-vae-ft-ema by default. We keep that split so our latents match
# what the paper's pipeline produces; verify_vae_encoders_match() checks the encoders are in
# fact identical between the two fine-tunes, which is what makes it safe.
VAE_FOR_ENCODING = "mse"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def download_imagenette(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    tgz = dest_dir / "imagenette2.tgz"
    extracted = dest_dir / "imagenette2"
    if extracted.exists():
        print(f"already extracted at {extracted}")
        return extracted

    if not tgz.exists() or tgz.stat().st_size != IMAGENETTE_BYTES:
        print(f"downloading Imagenette ({IMAGENETTE_BYTES/1e9:.2f} GB)...")
        start, last = time.time(), -10

        def progress(blocks, size, total):
            nonlocal last
            pct = int(100 * blocks * size / total) if total > 0 else 0
            if pct >= last + 10:
                last = pct
                print(f"  {min(pct,100):3d}%  {time.time()-start:5.0f}s", flush=True)

        urllib.request.urlretrieve(IMAGENETTE_URL, tgz, reporthook=progress)

    print("extracting...")
    with tarfile.open(tgz, "r:gz") as tar:
        tar.extractall(dest_dir, filter="data")
    return extracted


def verify_class_mapping(cache: Path) -> dict:
    """Check our hard-coded wnid -> ImageNet index table against the canonical mapping.

    A silent off-by-one here would mean the pretrained model generates different classes than
    our FID reference contains, which would look like a bad model rather than a bad label map.
    """
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CLASS_INDEX_URL, cache)
    canonical = json.loads(cache.read_text())          # {"0": ["n01440764","tench"], ...}
    wnid_to_idx = {v[0]: int(k) for k, v in canonical.items()}

    mismatches = []
    for wnid, (idx, name) in rc.IMAGENETTE_CLASSES.items():
        actual = wnid_to_idx.get(wnid)
        if actual != idx:
            mismatches.append(f"{wnid} ({name}): we say {idx}, canonical says {actual}")
    if mismatches:
        raise SystemExit("Imagenette class-index mapping is WRONG:\n  " + "\n  ".join(mismatches))
    print(f"class mapping verified against {CLASS_INDEX_URL.rsplit('/', 1)[-1]} "
          f"({len(rc.IMAGENETTE_CLASSES)} classes)")
    return wnid_to_idx


def verify_vae_encoders_match() -> bool:
    """Confirm sd-vae-ft-mse and sd-vae-ft-ema share an encoder.

    Upstream encodes training data with -mse but decodes samples with -ema. That is only sound
    if the two fine-tunes differ solely in the decoder; this checks rather than assumes it.
    """
    from diffusers.models import AutoencoderKL

    mse = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
    ema = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema")
    mse_enc = dict(mse.encoder.state_dict())
    ema_enc = dict(ema.encoder.state_dict())
    identical = (mse_enc.keys() == ema_enc.keys()
                 and all(torch.equal(mse_enc[k], ema_enc[k]) for k in mse_enc))
    print(f"sd-vae-ft-mse vs -ema encoders identical: {identical}")
    del mse, ema
    return identical


def collect_files(root: Path, split: str) -> tuple[list[Path], list[int]]:
    paths, labels = [], []
    split_dir = root / split
    for wnid in sorted(rc.IMAGENETTE_CLASSES):
        idx = rc.IMAGENETTE_CLASSES[wnid][0]
        files = sorted((split_dir / wnid).glob("*.JPEG"))
        if not files:
            raise SystemExit(f"no images found in {split_dir/wnid}")
        paths.extend(files)
        labels.extend([idx] * len(files))
    return paths, labels


def build_images(paths: list[Path], out_path: Path, resolution: int) -> np.ndarray:
    """Dhariwal center-crop every image, streamed into a memmapped .npy."""
    sys.path.insert(0, str(rc.PAPER_CODE / "preprocessing"))
    from dataset_tools import make_transform  # upstream's own transform, not a reimplementation

    transform = make_transform("center-crop-dhariwal", resolution, resolution)
    arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8,
                                    shape=(len(paths), resolution, resolution, 3))
    for i, path in enumerate(paths):
        img = Image.open(path).convert("RGB")
        arr[i] = transform(np.array(img))
        if (i + 1) % 1000 == 0:
            print(f"  cropped {i+1}/{len(paths)}", flush=True)
    arr.flush()
    return arr


def encode_vae_moments(images: np.ndarray, out_path: Path, device: str, batch: int) -> None:
    """Store cat([posterior.mean, posterior.std]) — exactly upstream's StabilityVAEEncoder format."""
    from diffusers.models import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{VAE_FOR_ENCODING}")
    vae = vae.to(device).eval()
    n, res = len(images), images.shape[1]
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16,
                                    shape=(n, 8, res // 8, res // 8))
    start = time.time()
    with torch.no_grad():
        for begin in range(0, n, batch):
            chunk = torch.from_numpy(np.ascontiguousarray(images[begin:begin + batch]))
            x = chunk.permute(0, 3, 1, 2).to(device, torch.float32)
            x = x / 127.5 - 1.0                       # upstream encode_pixels
            dist = vae.encode(x)["latent_dist"]
            out[begin:begin + batch] = torch.cat([dist.mean, dist.std], dim=1).cpu().numpy()
            if (begin // batch) % 20 == 0:
                done = min(begin + batch, n)
                print(f"  vae {done}/{n}  {time.time()-start:.0f}s", flush=True)
    out.flush()
    del vae


def encode_dino_features(images: np.ndarray, out_path: Path, device: str, batch: int,
                         model_config: str = "b") -> int:
    """Cache frozen DINOv2 patch tokens, replicating train.py's preprocess_raw_image exactly.

    Order matters and is easy to get wrong: for DINOv2 upstream normalises *then* interpolates
    (for CLIP it is the other way round). At 256px the target is 224, giving 16x16 = 256 patch
    tokens, which is exactly the SiT token count at patch size 2 — that 1:1 correspondence is
    what the projection loss requires.
    """
    from torchvision.transforms import Normalize

    encoder = torch.hub.load("facebookresearch/dinov2", f"dinov2_vit{model_config}14")
    del encoder.head
    encoder.head = torch.nn.Identity()
    encoder = encoder.to(device).eval()

    normalize = Normalize(IMAGENET_MEAN, IMAGENET_STD)
    n, res = len(images), images.shape[1]
    target = 224 * (res // 256)

    out = None
    start = time.time()
    with torch.no_grad():
        for begin in range(0, n, batch):
            chunk = torch.from_numpy(np.ascontiguousarray(images[begin:begin + batch]))
            x = chunk.permute(0, 3, 1, 2).to(device, torch.float32)
            x = x / 255.0
            x = normalize(x)
            x = torch.nn.functional.interpolate(x, target, mode="bicubic")
            feats = encoder.forward_features(x)["x_norm_patchtokens"]
            if out is None:
                out = np.lib.format.open_memmap(
                    out_path, mode="w+", dtype=np.float16,
                    shape=(n, feats.shape[1], feats.shape[2]))
            out[begin:begin + batch] = feats.cpu().numpy()
            if (begin // batch) % 20 == 0:
                done = min(begin + batch, n)
                print(f"  dino {done}/{n}  {time.time()-start:.0f}s", flush=True)
    out.flush()
    dim = int(out.shape[-1])
    del encoder
    return dim


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build the Imagenette-256 dataset for REPA.")
    p.add_argument("--raw-dir", default=str(rc.DATA_DIR / "raw"))
    p.add_argument("--out-dir", default=str(rc.DATA_DIR / "imagenette256"))
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--vae-batch", type=int, default=16)
    p.add_argument("--dino-batch", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.add_argument("--limit-train", type=int, default=None, help="Subsample train (pipeline check)")
    p.add_argument("--limit-val", type=int, default=None)
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = p.parse_args(argv)

    device = rc.pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}")

    root = download_imagenette(Path(args.raw_dir))
    verify_class_mapping(Path(args.raw_dir) / "imagenet_class_index.json")
    encoders_match = verify_vae_encoders_match()

    meta: dict = {"resolution": args.resolution, "device": device,
                  "vae_for_encoding": f"stabilityai/sd-vae-ft-{VAE_FOR_ENCODING}",
                  "vae_encoders_identical_mse_ema": encoders_match,
                  "classes": {w: {"index": i, "name": n}
                              for w, (i, n) in rc.IMAGENETTE_CLASSES.items()},
                  "flip_augmentation": False}

    # ---- train split: images + VAE moments + DINOv2 features ----
    paths, labels = collect_files(root, "train")
    if args.limit_train:
        keep = np.linspace(0, len(paths) - 1, args.limit_train).astype(int)
        paths = [paths[i] for i in keep]
        labels = [labels[i] for i in keep]
    print(f"train: {len(paths)} images")
    np.save(out_dir / "train_labels.npy", np.array(labels, dtype=np.int64))

    images = build_images(paths, out_dir / "train_images.npy", args.resolution)
    print("encoding VAE moments...")
    encode_vae_moments(images, out_dir / "train_moments.npy", device, args.vae_batch)
    print("encoding DINOv2 features...")
    dim = encode_dino_features(images, out_dir / "train_dino.npy", device, args.dino_batch)
    meta["train_size"] = len(paths)
    meta["dino_dim"] = dim

    # ---- val split: images only, used as the FID reference batch ----
    if not args.skip_val:
        vpaths, vlabels = collect_files(root, "val")
        if args.limit_val:
            keep = np.linspace(0, len(vpaths) - 1, args.limit_val).astype(int)
            vpaths = [vpaths[i] for i in keep]
            vlabels = [vlabels[i] for i in keep]
        print(f"val: {len(vpaths)} images")
        np.save(out_dir / "val_labels.npy", np.array(vlabels, dtype=np.int64))
        build_images(vpaths, out_dir / "val_images.npy", args.resolution)
        meta["val_size"] = len(vpaths)

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    sizes = {f.name: f"{f.stat().st_size/1e6:.0f} MB" for f in sorted(out_dir.glob("*.npy"))}
    sections = {
        "Classes": ru.markdown_table(
            ["WNID", "ImageNet index", "Name"],
            [[w, i, n] for w, (i, n) in sorted(rc.IMAGENETTE_CLASSES.items(),
                                               key=lambda kv: kv[1][0])]),
        "Artifacts": ru.markdown_table(["File", "Size"], [[k, v] for k, v in sizes.items()]),
        "Provenance": (
            f"- Source: {IMAGENETTE_URL}\n"
            f"- Crop: upstream `make_transform('center-crop-dhariwal', {args.resolution}, "
            f"{args.resolution})` imported from `paper_code/REPA/preprocessing/dataset_tools.py`\n"
            f"- VAE: stabilityai/sd-vae-ft-{VAE_FOR_ENCODING}, stored as cat([mean, std]) "
            f"matching upstream's `StabilityVAEEncoder._run_vae_encoder`\n"
            f"- DINOv2: dinov2_vitb14 patch tokens, preprocessing copied from train.py's "
            f"`preprocess_raw_image` (normalise, then bicubic resize to 224)\n"
            f"- No flip augmentation (both A/B arms share the data, so the comparison is "
            f"unaffected)"),
    }
    for path in ru.write_report(meta, rc.REPORTS_DIR / "data", "dataset_imagenette256",
                                fmt=args.format, md_title="Dataset: Imagenette-256",
                                md_sections=sections):
        print(f"  wrote {path}")
    print(f"\nDone -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
