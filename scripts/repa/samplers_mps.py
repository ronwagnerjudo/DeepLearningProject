"""samplers_mps.py — Apple-Silicon port of REPA's ODE/SDE samplers.

Why this file exists
--------------------
`paper_code/REPA/samplers.py` integrates the probability-flow ODE (and the SDE) with the state
held in **float64**. Metal/MPS has no float64 support whatsoever — `tensor.to(torch.float64)`
on an MPS tensor raises outright — so upstream's samplers cannot run on this hardware at all.

This is a line-by-line port whose *only* change is that the accumulation dtype is a parameter.
Everything else — step schedule, CFG interleaving, the Heun correction, the score conversion,
the final Euler-Maruyama step — is upstream's, and `get_score_from_velocity` / `compute_diffusion`
are imported from the clone rather than copied so they cannot silently drift.

The step schedule itself is kept in float64 on the CPU regardless of device, so only the state
accumulation is affected. `verify_sampler_port.py` proves the port reproduces upstream bit-for-bit
at accum_dtype=float64, and measures what the float32 fallback actually costs.
"""

from __future__ import annotations

import torch

import repa_common as rc

rc.add_paper_code_to_path()
from samplers import compute_diffusion, get_score_from_velocity  # noqa: E402  (upstream)

# Upstream uses label index `num_classes` (1000) as the null/unconditional token for CFG.
NULL_CLASS = 1000


def _cfg_active(cfg_scale: float, t_cur: float, guidance_low: float, guidance_high: float) -> bool:
    return cfg_scale > 1.0 and guidance_low <= t_cur <= guidance_high


@torch.no_grad()
def euler_sampler(
        model,
        latents,
        y,
        num_steps: int = 20,
        heun: bool = False,
        cfg_scale: float = 1.0,
        guidance_low: float = 0.0,
        guidance_high: float = 1.0,
        path_type: str = "linear",   # not used, kept for signature compatibility
        accum_dtype=None,
        progress=None,
):
    """Port of upstream `euler_sampler` with a configurable accumulation dtype."""
    accum_dtype = accum_dtype or torch.float64
    if cfg_scale > 1.0:
        y_null = torch.full_like(y, NULL_CLASS)
    _dtype = latents.dtype
    # Step schedule stays float64 on CPU: it costs nothing and keeps dt exact.
    t_steps = torch.linspace(1, 0, num_steps + 1, dtype=torch.float64)
    x_next = latents.to(accum_dtype)
    device = x_next.device

    for i, (t_cur_t, t_next_t) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        t_cur, t_next = float(t_cur_t), float(t_next_t)
        x_cur = x_next
        use_cfg = _cfg_active(cfg_scale, t_cur, guidance_low, guidance_high)

        if use_cfg:
            model_input = torch.cat([x_cur] * 2, dim=0)
            y_cur = torch.cat([y, y_null], dim=0)
        else:
            model_input = x_cur
            y_cur = y

        time_input = torch.full((model_input.size(0),), t_cur, device=device, dtype=accum_dtype)
        d_cur = model(
            model_input.to(dtype=_dtype), time_input.to(dtype=_dtype), y=y_cur
        )[0].to(accum_dtype)
        if use_cfg:
            d_cur_cond, d_cur_uncond = d_cur.chunk(2)
            d_cur = d_cur_uncond + cfg_scale * (d_cur_cond - d_cur_uncond)
        x_next = x_cur + (t_next - t_cur) * d_cur

        if heun and (i < num_steps - 1):
            if use_cfg:
                model_input = torch.cat([x_next] * 2)
                y_cur = torch.cat([y, y_null], dim=0)
            else:
                model_input = x_next
                y_cur = y
            time_input = torch.full((model_input.size(0),), t_next, device=device,
                                    dtype=accum_dtype)
            d_prime = model(
                model_input.to(dtype=_dtype), time_input.to(dtype=_dtype), y=y_cur
            )[0].to(accum_dtype)
            if use_cfg:
                d_prime_cond, d_prime_uncond = d_prime.chunk(2)
                d_prime = d_prime_uncond + cfg_scale * (d_prime_cond - d_prime_uncond)
            x_next = x_cur + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)

        if progress is not None:
            progress(i + 1, num_steps)

    return x_next


@torch.no_grad()
def euler_maruyama_sampler(
        model,
        latents,
        y,
        num_steps: int = 20,
        heun: bool = False,   # not used, kept for signature compatibility
        cfg_scale: float = 1.0,
        guidance_low: float = 0.0,
        guidance_high: float = 1.0,
        path_type: str = "linear",
        accum_dtype=None,
        progress=None,
):
    """Port of upstream `euler_maruyama_sampler` with a configurable accumulation dtype."""
    accum_dtype = accum_dtype or torch.float64
    if cfg_scale > 1.0:
        y_null = torch.full_like(y, NULL_CLASS)
    _dtype = latents.dtype
    t_steps = torch.linspace(1.0, 0.04, num_steps, dtype=torch.float64)
    t_steps = torch.cat([t_steps, torch.tensor([0.0], dtype=torch.float64)])
    x_next = latents.to(accum_dtype)
    device = x_next.device

    def _step(t_cur: float, t_next: float, x_cur, last: bool):
        dt = t_next - t_cur
        use_cfg = _cfg_active(cfg_scale, t_cur, guidance_low, guidance_high)
        if use_cfg:
            model_input = torch.cat([x_cur] * 2, dim=0)
            y_cur = torch.cat([y, y_null], dim=0)
        else:
            model_input = x_cur
            y_cur = y

        time_input = torch.full((model_input.size(0),), t_cur, device=device, dtype=accum_dtype)
        diffusion = compute_diffusion(t_cur)

        v_cur = model(
            model_input.to(dtype=_dtype), time_input.to(dtype=_dtype), y=y_cur
        )[0].to(accum_dtype)
        s_cur = get_score_from_velocity(v_cur, model_input, time_input, path_type=path_type)
        d_cur = v_cur - 0.5 * diffusion * s_cur
        if use_cfg:
            d_cur_cond, d_cur_uncond = d_cur.chunk(2)
            d_cur = d_cur_uncond + cfg_scale * (d_cur_cond - d_cur_uncond)

        if last:
            # Final step is deterministic: upstream returns the mean, no noise injected.
            return x_cur + dt * d_cur
        eps_i = torch.randn_like(x_cur)
        deps = eps_i * abs(dt) ** 0.5
        return x_cur + d_cur * dt + (diffusion ** 0.5) * deps

    for i, (t_cur_t, t_next_t) in enumerate(zip(t_steps[:-2], t_steps[1:-1])):
        x_next = _step(float(t_cur_t), float(t_next_t), x_next, last=False)
        if progress is not None:
            progress(i + 1, num_steps)

    x_next = _step(float(t_steps[-2]), float(t_steps[-1]), x_next, last=True)
    if progress is not None:
        progress(num_steps, num_steps)
    return x_next


SAMPLERS = {"ode": euler_sampler, "sde": euler_maruyama_sampler}
