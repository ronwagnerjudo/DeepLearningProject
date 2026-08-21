# Sampling Throughput Benchmark

_Generated: 2026-08-19T14:01:04+00:00_

## Results

| Batch | Fused attn | dtype | s/forward | s/image @ 20 steps |
| --- | --- | --- | --- | --- |
| 4 | False | fp16 | 3.4563 | 17.282 |
| 4 | True | fp16 | 151.7088 | 758.544 |

## Notes

Timed on the CFG-doubled forward batch (2x the sample batch), which is what the sampler actually runs when cfg_scale > 1. VAE decode is excluded: it runs once per image rather than once per step and is negligible at 50 NFE.
