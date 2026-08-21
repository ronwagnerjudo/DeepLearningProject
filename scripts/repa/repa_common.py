"""Shared helpers for the REPA reproduction scripts.

Centralizes the things that must be *identical* across sampling, probing, training and
fine-tuning: how the SiT model is constructed, how the released checkpoint is loaded, which
device/dtype policy we use on Apple Silicon, and the Imagenette class mapping.

Nothing here reimplements the paper. The model, loss and sampler all come from
`paper_code/REPA/` (a read-only clone); this module only wires them up for a single MPS device.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_CODE = REPO_ROOT / "paper_code" / "REPA"
DATA_DIR = REPO_ROOT / "data"
RUNS_DIR = REPO_ROOT / "experiments" / "runs"
REPORTS_DIR = REPO_ROOT / "reports"

# Stable Diffusion VAE scaling factor. Upstream hard-codes this in both train.py and
# generate.py as latents_scale=0.18215, latents_bias=0.
LATENTS_SCALE = 0.18215
LATENTS_BIAS = 0.0

# The released checkpoint (`last.pt`) is SiT-XL/2 aligned against DINOv2-B, so it has a single
# projector with z_dim 768. generate.py asserts exactly this when --ckpt is omitted.
PRETRAINED_Z_DIMS = [768]
PRETRAINED_ENCODER_DEPTH = 8

# Imagenette = 10 real ImageNet-1k classes. Index values are asserted against the canonical
# wnid->index mapping by prepare_imagenette.py rather than trusted blindly (see
# verify_imagenette_indices below).
IMAGENETTE_CLASSES: dict[str, tuple[int, str]] = {
    "n01440764": (0, "tench"),
    "n02102040": (217, "English springer"),
    "n02979186": (482, "cassette player"),
    "n03000684": (491, "chain saw"),
    "n03028079": (497, "church"),
    "n03394916": (566, "French horn"),
    "n03417042": (569, "garbage truck"),
    "n03425413": (571, "gas pump"),
    "n03445777": (574, "golf ball"),
    "n03888257": (701, "parachute"),
}
IMAGENETTE_INDICES = sorted(idx for idx, _ in IMAGENETTE_CLASSES.values())


def add_paper_code_to_path() -> None:
    """Make `models`, `samplers`, `loss`, `utils` importable from the read-only REPA clone."""
    if not PAPER_CODE.exists():
        raise SystemExit(
            f"REPA clone not found at {PAPER_CODE}.\n"
            "Run: git clone https://github.com/sihyun-yu/REPA.git paper_code/REPA"
        )
    p = str(PAPER_CODE)
    if p not in sys.path:
        sys.path.insert(0, p)


def enable_mps_fallback() -> None:
    """Let unimplemented MPS ops silently fall back to CPU instead of hard-failing.

    Must be set before torch is imported to take effect reliably.
    """
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def pick_device(requested: str = "auto") -> str:
    """Resolve 'auto' -> cuda / mps / cpu. Explicit values are returned as-is."""
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def accumulation_dtype(device: str):
    """Sampler accumulation dtype.

    Upstream `samplers.py` integrates the ODE/SDE in float64. Metal has no float64 at all, so
    on MPS we must integrate in float32. This is a real numerical deviation from the paper's
    code, not a cosmetic one, so it is centralized here and reported in every run's metadata.
    """
    import torch

    return torch.float32 if device == "mps" else torch.float64


def build_sit(model_name: str, *, input_size: int = 32, num_classes: int = 1000,
              z_dims: list[int] | None = None, encoder_depth: int = PRETRAINED_ENCODER_DEPTH,
              use_cfg: bool = True, fused_attn: bool = False, qk_norm: bool = False,
              **extra):
    """Construct a SiT exactly as upstream generate.py/train.py do, with one bug fix.

    Upstream's `SiT_S_*` constructors forget to pass `decoder_hidden_size`, so it keeps the
    class default of 768 while `hidden_size` is 384 and the model dies in FinalLayer with
    "mat1 and mat2 shapes cannot be multiplied (Nx384 and 768x1536)". We pass the correct
    value for the S variants; XL/L/B are unaffected because they set it themselves.
    """
    add_paper_code_to_path()
    from models.sit import SiT_models

    if model_name not in SiT_models:
        raise SystemExit(f"Unknown model {model_name!r}. Options: {sorted(SiT_models)}")

    if model_name.startswith("SiT-S/") and "decoder_hidden_size" not in extra:
        extra["decoder_hidden_size"] = 384

    return SiT_models[model_name](
        input_size=input_size,
        num_classes=num_classes,
        use_cfg=use_cfg,
        z_dims=list(z_dims or PRETRAINED_Z_DIMS),
        encoder_depth=encoder_depth,
        fused_attn=fused_attn,
        qk_norm=qk_norm,
        **extra,
    )


def load_sit_state_dict(ckpt_path: str | Path, *, key: str = "ema", legacy: bool = False,
                        encoder_depth: int = PRETRAINED_ENCODER_DEPTH) -> dict:
    """Load a SiT state dict from a REPA checkpoint.

    `weights_only=False` is required: torch >= 2.6 defaults it to True, and `last.pt` carries
    non-tensor objects (optimizer/arg state) that trip the safe unpickler.
    """
    import torch

    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = blob[key] if isinstance(blob, dict) and key in blob else blob
    if legacy:
        add_paper_code_to_path()
        from utils import load_legacy_checkpoints

        state_dict = load_legacy_checkpoints(state_dict=state_dict, encoder_depth=encoder_depth)
    return state_dict


def load_vae(vae_kind: str = "ema", device: str = "cpu"):
    """Load the SD VAE upstream uses. Kept in fp32 on purpose.

    Half-precision VAE decoding is a well-known source of NaN/black images, and the decode is a
    negligible share of sampling cost, so there is nothing to gain by casting it down.
    """
    from diffusers.models import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{vae_kind}")
    return vae.to(device).eval()


def decode_latents(vae, latents):
    """Latents -> uint8 HWC numpy, matching generate.py's post-processing exactly."""
    import torch

    with torch.no_grad():
        images = vae.decode(latents.to(torch.float32) / LATENTS_SCALE).sample
        images = (images + 1.0) / 2.0
        images = torch.clamp(255.0 * images, 0, 255)
        return images.permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()


def repo_relative(path: str | Path) -> str:
    """Repo-relative path for reports, falling back to absolute when outside the repo.

    Path.relative_to raises rather than returning an absolute path, which would otherwise turn
    a finished run into a crash purely because its output directory sat elsewhere.
    """
    path = Path(path)
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def dtype_from_string(name: str):
    import torch

    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[name]


def peak_memory_mb(device: str) -> float | None:
    """Best-effort peak allocation, in MB, for the run report."""
    import torch

    try:
        if device == "mps":
            return torch.mps.driver_allocated_memory() / 1e6
        if device == "cuda":
            return torch.cuda.max_memory_allocated() / 1e6
    except Exception:
        pass
    return None
