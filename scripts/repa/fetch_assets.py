#!/usr/bin/env python3
"""fetch_assets.py — download and verify the external assets REPA needs.

Three assets, none of which live in git:
  * last.pt          SiT-XL/2 + REPA @ 4M iterations (~2.73 GB, Dropbox)
  * sd-vae-ft-ema    Stable Diffusion VAE used to decode latents (~335 MB, HuggingFace)
  * dinov2_vitb14    Frozen DINOv2-B target encoder (~330 MB, torch.hub)

Writes an asset manifest (URL, byte size, sha256) to reports/assets/ so a later run can prove
it used the same weights.

Usage:
  python scripts/repa/fetch_assets.py                # all three
  python scripts/repa/fetch_assets.py --only ckpt    # just the checkpoint
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import repa_common as rc  # noqa: E402
from common import report_utils as ru  # noqa: E402

# Mirrors utils.download_model() in the REPA clone, and the path it expects.
CKPT_URL = ("https://www.dl.dropboxusercontent.com/scl/fi/cxedbs4da5ugjq5wg3zrg/last.pt"
            "?rlkey=8otgrdkno0nd89po3dpwngwcc&st=apcc645o&dl=0")
CKPT_PATH = rc.PAPER_CODE / "pretrained_models" / "last.pt"
CKPT_EXPECTED_BYTES = 2_733_044_564


@dataclass
class AssetManifest:
    timestamp: str
    assets: list[dict] = field(default_factory=list)


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def download_checkpoint(force: bool = False) -> dict:
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if CKPT_PATH.exists() and not force:
        size = CKPT_PATH.stat().st_size
        if size == CKPT_EXPECTED_BYTES:
            print(f"checkpoint already present ({size:,} bytes) — skipping download")
        else:
            print(f"WARNING: existing checkpoint is {size:,} bytes, expected "
                  f"{CKPT_EXPECTED_BYTES:,}. Re-downloading.")
            CKPT_PATH.unlink()

    if not CKPT_PATH.exists():
        tmp = CKPT_PATH.with_suffix(".part")
        print(f"downloading {CKPT_EXPECTED_BYTES/1e9:.2f} GB -> {CKPT_PATH}")
        start = time.time()
        last_pct = -5

        def progress(blocks, block_size, total):
            nonlocal last_pct
            if total <= 0:
                return
            pct = int(100 * blocks * block_size / total)
            if pct >= last_pct + 5:
                last_pct = pct
                mb = blocks * block_size / 1e6
                print(f"  {min(pct,100):3d}%  {mb:8.0f} MB  {time.time()-start:5.0f}s", flush=True)

        urllib.request.urlretrieve(CKPT_URL, tmp, reporthook=progress)
        tmp.rename(CKPT_PATH)
        print(f"done in {time.time()-start:.0f}s")

    size = CKPT_PATH.stat().st_size
    if size != CKPT_EXPECTED_BYTES:
        raise SystemExit(f"checkpoint size mismatch: got {size:,}, expected "
                         f"{CKPT_EXPECTED_BYTES:,}. Delete it and retry.")

    print("hashing checkpoint (~30s)...")
    digest = _sha256(CKPT_PATH)
    print(f"  sha256 {digest}")
    return {"name": "last.pt (SiT-XL/2 + REPA, 4M iters)", "url": CKPT_URL,
            "path": str(CKPT_PATH.relative_to(rc.REPO_ROOT)), "bytes": size, "sha256": digest}


def verify_checkpoint_contents() -> dict:
    """Open the checkpoint and confirm it holds the EMA weights our model expects."""
    import torch

    print("inspecting checkpoint contents...")
    blob = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)
    keys = sorted(blob.keys()) if isinstance(blob, dict) else ["<raw state_dict>"]
    ema = blob["ema"] if isinstance(blob, dict) and "ema" in blob else blob
    n_params = sum(v.numel() for v in ema.values() if hasattr(v, "numel"))
    print(f"  top-level keys: {keys}")
    print(f"  ema tensors: {len(ema)}, parameters: {n_params/1e6:.1f}M")
    del blob, ema
    return {"top_level_keys": keys, "ema_param_count": n_params}


def download_vae(kind: str = "ema") -> dict:
    print(f"fetching stabilityai/sd-vae-ft-{kind} ...")
    vae = rc.load_vae(kind, device="cpu")
    n = sum(p.numel() for p in vae.parameters())
    print(f"  ok, {n/1e6:.1f}M parameters")
    return {"name": f"stabilityai/sd-vae-ft-{kind}", "url":
            f"https://huggingface.co/stabilityai/sd-vae-ft-{kind}", "params": n}


def download_dinov2(model_config: str = "b") -> dict:
    """Fetch the frozen target encoder the same way upstream utils.load_encoders does."""
    import torch

    print(f"fetching DINOv2 vit{model_config}14 via torch.hub ...")
    encoder = torch.hub.load("facebookresearch/dinov2", f"dinov2_vit{model_config}14")
    n = sum(p.numel() for p in encoder.parameters())
    print(f"  ok, {n/1e6:.1f}M parameters, embed_dim={encoder.embed_dim}")
    return {"name": f"dinov2_vit{model_config}14", "url":
            "https://github.com/facebookresearch/dinov2", "params": n,
            "embed_dim": int(encoder.embed_dim)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download REPA's external assets.")
    parser.add_argument("--only", choices=["ckpt", "vae", "dinov2"], action="append",
                        help="Fetch only these (repeatable). Default: all three.")
    parser.add_argument("--force", action="store_true", help="Re-download the checkpoint.")
    parser.add_argument("--skip-verify", action="store_true",
                        help="Skip opening the 2.7 GB checkpoint to inspect its keys.")
    parser.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = parser.parse_args(argv)

    wanted = set(args.only or ["ckpt", "vae", "dinov2"])
    assets: list[dict] = []

    if "ckpt" in wanted:
        entry = download_checkpoint(force=args.force)
        if not args.skip_verify:
            entry.update(verify_checkpoint_contents())
        assets.append(entry)
    if "vae" in wanted:
        assets.append(download_vae())
    if "dinov2" in wanted:
        assets.append(download_dinov2())

    manifest = AssetManifest(timestamp=ru.utc_timestamp(), assets=assets)
    rows = [[a.get("name", "?"), a.get("bytes", "—"), (a.get("sha256") or "—")[:16],
             a.get("params", "—")] for a in assets]
    sections = {
        "Assets": ru.markdown_table(["Asset", "Bytes", "sha256 (first 16)", "Params"], rows),
        "Notes": ("Downloaded by `scripts/repa/fetch_assets.py`. The checkpoint lives at the path "
                  "upstream's `utils.download_model()` expects, so paper code paths keep working."),
    }
    written = ru.write_report(manifest, rc.REPORTS_DIR / "assets", "assets",
                              fmt=args.format, md_title="External Asset Manifest",
                              md_sections=sections)
    for p in written:
        print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
