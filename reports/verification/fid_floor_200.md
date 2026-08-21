# FID Sanity Check (n=200)

_Generated: 2026-08-15T08:51:39+00:00_

## Results

| Case | FID |
| --- | --- |
| real_vs_real | 87.74 |
| uniform_noise | 441.28 |
| heavy_blur | 397.08 |

## Interpretation

Ordering holds: real < blur < noise, so the metric discriminates and relative comparisons using it are meaningful.

**The real-vs-real value is the floor of this FID scale.** At n=200, two disjoint halves of the *same real dataset* score 87.7 — not 0 — because FID is strongly biased upward at small sample counts. A generated set scoring near 87.7 is therefore doing as well as this instrument can resolve, and none of these numbers can be compared to the paper's FID-50k of 1.42.
