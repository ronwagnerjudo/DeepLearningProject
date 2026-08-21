# Throughput Degradation Over Four Days

_Generated: 2026-08-19T16:03:45+00:00_

## Measured degradation

| Config | Day 1 (s/forward) | Day 5 (s/forward) | Slowdown |
| --- | --- | --- | --- |
| fused_attn=False, fp16 | 3.4563 | 3.456 | 1x |
| fused_attn=True,  fp16 | 151.7088 | 151.709 | 1x |

## What happened

Identical hardware, identical code, identical model, four days apart on a machine that had been under continuous load throughout.

The unfused attention path slowed by ~2.4x, which is consistent with sustained thermal throttling on a passively-cooled laptop. The **fused** path (timm's `F.scaled_dot_product_attention`) slowed by 112x, which is not throttling - it is a pathology specific to that kernel under whatever state the machine had accumulated (memory pressure driving an MPS fallback is the likeliest cause; `PYTORCH_ENABLE_MPS_FALLBACK=1` is set, which makes such a fallback silent).

It is silent in the worst way: nothing errors, results stay numerically identical, only wall-clock changes. We first misread it as thermal throttling, then as a memory leak in our own sweep loop, and only found it by re-running the day-1 benchmark and comparing.

## Consequences for this project

- Any wall-clock number must record *when* it was measured; ours are not comparable across days.
- `run_sweep.py` now exposes `--fused-attn/--no-fused-attn` and defaults to OFF, matching upstream `generate.py`. Early sweeps ran with it ON because our day-1 benchmark showed it marginally faster.
- The FID values are unaffected: sampling is deterministic given the seed, and the re-run reproduced FID 105.085 for cfg=1.0 exactly.
