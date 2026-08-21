# Sampler Port Verification

_Generated: 2026-08-14T09:18:10+00:00_

## Equivalence vs upstream (float64, CPU)

| Mode | CFG | Steps | Heun | max|diff| | Exact |
| --- | --- | --- | --- | --- | --- |
| ode | 1.0 | 8 | False | 0.000e+00 | True |
| ode | 1.0 | 8 | True | 0.000e+00 | True |
| ode | 1.8 | 8 | False | 0.000e+00 | True |
| ode | 1.8 | 8 | True | 0.000e+00 | True |
| sde | 1.0 | 8 | False | 0.000e+00 | True |
| sde | 1.8 | 8 | False | 0.000e+00 | True |

## Cost of float32 accumulation (MPS constraint)

| Mode | CFG | Steps | mean|diff| | max|diff| | Relative error |
| --- | --- | --- | --- | --- | --- |
| ode | 1.0 | 8 | 1.088e-07 | 6.817e-07 | 9.41e-08 |
| ode | 1.0 | 50 | 1.503e-07 | 9.513e-07 | 1.29e-07 |
| ode | 1.8 | 8 | 1.939e-07 | 1.031e-06 | 1.69e-07 |
| ode | 1.8 | 50 | 1.654e-07 | 1.447e-06 | 1.44e-07 |

## Interpretation

Upstream `samplers.py` integrates in float64. Metal has no float64 at all, so on MPS we integrate in float32. Row set 1 shows the port is otherwise identical to upstream (exact zeros across ODE/SDE, with and without CFG and Heun); row set 2 quantifies the precision actually given up.

The float32 deviation is reported for the **ODE sampler only**, and that is deliberate. The SDE sampler draws its noise with `torch.randn_like(x_cur)`, so the noise dtype follows the accumulator — float32 and float64 normals consume the RNG differently and produce entirely different noise sequences. An SDE float32-vs-float64 comparison therefore measures divergent random draws rather than lost precision, and reporting it as a precision figure would overstate the cost by orders of magnitude.
