# FID Sanity Check

_Generated: 2026-08-14T10:11:40+00:00_

## Results

| Case | FID |
| --- | --- |
| real_vs_real | 56.38 |
| uniform_noise | 437.12 |
| heavy_blur | 363.86 |

## Interpretation

real-vs-real is small but non-zero (FID is biased upward at finite sample counts), noise is enormous, blur sits between. The metric discriminates, so relative comparisons using it are meaningful.
