# CFG sweep — SiT-XL/2 + REPA

_Generated: 2026-08-21T11:29:32+00:00_

## Sweep results

| CFG scale | FID-200 | Inception Score | s/image |
| --- | --- | --- | --- |
| 1.8 | 69.1772 | 7.79 ± 0.90 | 11.569 |
| 2.5 | 70.3902 | 7.57 ± 0.80 | 14.51 |
| 4.0 | 76.7792 | 7.41 ± 0.83 | 11.942 |

## Best

`cfg=1.8` with FID-200 = 69.1772

## Real-data floor

A class-balanced set of 200 **real** held-out images, scored the same way, gets FID = 72.11. Any point at or below that is not measurably distinguishable from real data at this sample count — the metric has run out of resolution, and differences between such points are noise.

## Caveat

FID computed with torchmetrics at 200 samples against 3925 real Imagenette validation images. Not comparable in absolute terms to the paper's ADM/TensorFlow FID-50k.
