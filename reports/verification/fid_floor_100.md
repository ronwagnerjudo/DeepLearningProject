# FID Sanity Check (n=100)

_Generated: 2026-08-15T09:13:21+00:00_

## Results

| Case | FID |
| --- | --- |
| real_vs_real | 115.50 |
| uniform_noise | 433.00 |
| heavy_blur | 426.91 |

## Interpretation

Ordering holds: real < blur < noise, so the metric discriminates and relative comparisons using it are meaningful.

**The real-vs-real value is the floor of this FID scale.** At n=100, two disjoint halves of the *same real dataset* score 115.5 — not 0 — because FID is strongly biased upward at small sample counts. A generated set scoring near 115.5 is therefore doing as well as this instrument can resolve, and none of these numbers can be compared to the paper's FID-50k of 1.42.
