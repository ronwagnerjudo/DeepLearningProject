#!/usr/bin/env python3
"""verify_sampler_port.py — prove samplers_mps.py is a faithful port of upstream.

Two things are checked, both on CPU with a small randomly-initialised SiT so it runs in seconds:

  1. **Equivalence.** Our port at accum_dtype=float64 must reproduce upstream's
     `euler_sampler` / `euler_maruyama_sampler` exactly. If this fails, the port changed the
     method and every downstream number is suspect.

  2. **Cost of the float32 fallback.** MPS cannot do float64, so on Apple Silicon we integrate
     in float32. This measures the resulting deviation on identical inputs, which is the honest
     way to report "what our hardware constraint cost us" rather than hand-waving it.

Usage:
  python scripts/repa/verify_sampler_port.py
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import repa_common as rc  # noqa: E402
import samplers_mps  # noqa: E402
from common import report_utils as ru  # noqa: E402

rc.add_paper_code_to_path()
import samplers as upstream_samplers  # noqa: E402


@dataclass
class PortVerification:
    timestamp: str
    torch_version: str
    equivalence: list[dict] = field(default_factory=list)
    fp32_deviation: list[dict] = field(default_factory=list)
    passed: bool = False


def _tiny_model(seed: int = 0):
    """A small SiT with deterministic random weights — we are testing the integrator, not quality.

    num_classes must stay 1000: upstream's samplers hard-code the CFG null token as label index
    1000, so a model with a smaller label table indexes out of range the moment cfg_scale > 1.

    The zero-initialised layers MUST be perturbed. SiT's `initialize_weights` zero-inits
    `final_layer.linear` and every adaLN modulation output, so a freshly-built model returns a
    velocity of exactly 0 — the sampler would then integrate nothing, return its input unchanged,
    and any comparison between two samplers would "pass" while testing nothing at all.
    """
    torch.manual_seed(seed)
    model = rc.build_sit("SiT-S/2", input_size=8, num_classes=1000, z_dims=[768], encoder_depth=4)

    with torch.no_grad():
        for module in [model.final_layer.linear, model.final_layer.adaLN_modulation[-1]]:
            module.weight.normal_(0, 0.05)
            module.bias.normal_(0, 0.05)
        for block in model.blocks:
            block.adaLN_modulation[-1].weight.normal_(0, 0.05)
            block.adaLN_modulation[-1].bias.normal_(0, 0.05)

    model.eval()
    # Fail loudly rather than silently re-introducing a vacuous test.
    probe = model(torch.randn(2, model.in_channels, 8, 8), torch.rand(2),
                  torch.randint(0, 1000, (2,)))[0]
    if probe.abs().max().item() == 0.0:
        raise AssertionError("test model still outputs all zeros — the comparison would be vacuous")
    return model


def _inputs(model, batch: int = 2, seed: int = 1234):
    torch.manual_seed(seed)
    latents = torch.randn(batch, model.in_channels, 8, 8)
    y = torch.randint(0, 1000, (batch,))
    return latents, y


def check_equivalence(cfg_scale: float, mode: str, num_steps: int, heun: bool) -> dict:
    """Upstream vs. our port, both in float64 on CPU. Expect an exact match."""
    model = _tiny_model()
    latents, y = _inputs(model)
    kwargs = dict(latents=latents, y=y, num_steps=num_steps, cfg_scale=cfg_scale,
                  guidance_low=0.0, guidance_high=1.0, path_type="linear")

    up_fn = {"ode": upstream_samplers.euler_sampler,
             "sde": upstream_samplers.euler_maruyama_sampler}[mode]
    ours_fn = samplers_mps.SAMPLERS[mode]

    torch.manual_seed(99)
    ref = up_fn(model=model, heun=heun, **kwargs)
    torch.manual_seed(99)
    got = ours_fn(model=model, heun=heun, accum_dtype=torch.float64, **kwargs)

    max_abs = (ref - got).abs().max().item()
    return {"mode": mode, "cfg_scale": cfg_scale, "num_steps": num_steps, "heun": heun,
            "max_abs_diff": max_abs, "exact": max_abs == 0.0}


def check_fp32_deviation(cfg_scale: float, mode: str, num_steps: int) -> dict:
    """float64 vs float32 accumulation, our port both times, on CPU.

    Only meaningful for the deterministic ODE sampler. The SDE sampler draws noise with
    `torch.randn_like(x_cur)`, whose dtype follows the accumulator, and float32 vs float64
    normals consume the RNG differently — so an SDE comparison measures divergent random
    draws, not precision, and would wildly overstate the cost. We report ODE only and say so.
    """
    model = _tiny_model()
    latents, y = _inputs(model)
    kwargs = dict(latents=latents, y=y, num_steps=num_steps, cfg_scale=cfg_scale,
                  guidance_low=0.0, guidance_high=1.0, path_type="linear")
    fn = samplers_mps.SAMPLERS[mode]

    torch.manual_seed(99)
    ref64 = fn(model=model, accum_dtype=torch.float64, **kwargs)
    torch.manual_seed(99)
    got32 = fn(model=model, accum_dtype=torch.float32, **kwargs)

    diff = (ref64 - got32.to(torch.float64)).abs()
    scale = ref64.abs().mean().item()
    return {"mode": mode, "cfg_scale": cfg_scale, "num_steps": num_steps,
            "max_abs_diff": diff.max().item(), "mean_abs_diff": diff.mean().item(),
            "mean_abs_value": scale,
            "relative_error": diff.mean().item() / scale if scale else float("nan")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify the MPS sampler port.")
    parser.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = parser.parse_args(argv)

    print("1) Equivalence vs upstream (float64, CPU) — expect exact zeros")
    equivalence = []
    for mode in ("ode", "sde"):
        for cfg_scale in (1.0, 1.8):
            for heun in ((False, True) if mode == "ode" else (False,)):
                r = check_equivalence(cfg_scale, mode, num_steps=8, heun=heun)
                equivalence.append(r)
                flag = "OK  " if r["exact"] else "FAIL"
                print(f"   {flag} {mode} cfg={cfg_scale} heun={heun}: "
                      f"max|diff|={r['max_abs_diff']:.3e}")

    print("\n2) Cost of the float32 fallback that MPS forces on us (ODE only — see docstring)")
    deviation = []
    for cfg_scale in (1.0, 1.8):
        for num_steps in (8, 50):
            r = check_fp32_deviation(cfg_scale, "ode", num_steps=num_steps)
            deviation.append(r)
            print(f"   ode cfg={cfg_scale} steps={num_steps}: "
                  f"mean|diff|={r['mean_abs_diff']:.3e} (rel {r['relative_error']:.2e}), "
                  f"max|diff|={r['max_abs_diff']:.3e}")

    passed = all(r["exact"] for r in equivalence)
    report = PortVerification(timestamp=ru.utc_timestamp(), torch_version=torch.__version__,
                              equivalence=equivalence, fp32_deviation=deviation, passed=passed)

    sections = {
        "Equivalence vs upstream (float64, CPU)": ru.markdown_table(
            ["Mode", "CFG", "Steps", "Heun", "max|diff|", "Exact"],
            [[r["mode"], r["cfg_scale"], r["num_steps"], r["heun"],
              f"{r['max_abs_diff']:.3e}", r["exact"]] for r in equivalence]),
        "Cost of float32 accumulation (MPS constraint)": ru.markdown_table(
            ["Mode", "CFG", "Steps", "mean|diff|", "max|diff|", "Relative error"],
            [[r["mode"], r["cfg_scale"], r["num_steps"], f"{r['mean_abs_diff']:.3e}",
              f"{r['max_abs_diff']:.3e}", f"{r['relative_error']:.2e}"] for r in deviation]),
        "Interpretation": (
            "Upstream `samplers.py` integrates in float64. Metal has no float64 at all, so on MPS "
            "we integrate in float32. Row set 1 shows the port is otherwise identical to upstream "
            "(exact zeros across ODE/SDE, with and without CFG and Heun); row set 2 quantifies the "
            "precision actually given up.\n\n"
            "The float32 deviation is reported for the **ODE sampler only**, and that is "
            "deliberate. The SDE sampler draws its noise with `torch.randn_like(x_cur)`, so the "
            "noise dtype follows the accumulator — float32 and float64 normals consume the RNG "
            "differently and produce entirely different noise sequences. An SDE float32-vs-float64 "
            "comparison therefore measures divergent random draws rather than lost precision, and "
            "reporting it as a precision figure would overstate the cost by orders of magnitude."),
    }
    written = ru.write_report(report, rc.REPORTS_DIR / "verification", "sampler_port",
                              fmt=args.format, md_title="Sampler Port Verification",
                              md_sections=sections)
    for p in written:
        print(f"  wrote {p}")

    print(f"\n{'PASS' if passed else 'FAIL'}: port {'matches' if passed else 'DIVERGES FROM'} "
          f"upstream at float64.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
