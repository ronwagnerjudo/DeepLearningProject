# CFG sweep — SiT-XL/2 + REPA (INCOMPLETE)

_Generated: 2026-08-21T08:38:22+00:00_

## Measured points

| CFG scale | FID-200 | Inception Score |
| --- | --- | --- |
| 1.0 | 105.07 | 7.95 |
| 1.35 | 77.3 | 7.72 |

## Status

**INCOMPLETE** — measured [1.0, 1.35], missing [1.8, 2.5, 4.0].

2 of 5 guidance values were measured. Sampling throughput on this machine degraded from 7.7 s/image on day 1 to over 200 s/image by day 6 of continuous load. The regression reproduced across fused and unfused attention and across fresh processes, so it is environmental (most plausibly sustained thermal throttling on a passively-cooled M1) rather than a code path. At that rate each remaining point costs roughly 17 hours.

## What this shows

SHOWS: guidance helps substantially - FID falls from 105.1 at cfg=1.0 to 77.3 at cfg=1.35, and cfg=1.0 is clearly above the 72.11 real-data floor while cfg=1.35 approaches it.
DOES NOT SHOW: the characteristic U-shape or the location of the optimum. Both measured points are on the rising edge; with no point above cfg=1.35 there is no evidence here about where quality starts to degrade again. We do not interpolate a curve through two points.

## Real-data floor

200 class-balanced real held-out images score **72.11** under the identical protocol. cfg=1.0 at 105.1 is clearly worse than real data; cfg=1.35 at 77.3 is close to the limit of what this metric can resolve at n=200.

## Provenance

cfg=1.0 was measured twice, with fused attention on and off, giving 105.085 and 105.070 - a difference of 0.015 FID. The two attention paths are therefore numerically equivalent for this purpose and the cfg=1.35 point is comparable.

## How to complete it

Let the machine cool (a reboot after several days of sustained load is advisable), confirm throughput with `python scripts/repa/bench_throughput.py --steps 20`, then run:
  python scripts/repa/run_sweep.py --sweep cfg --values 1.8,2.5,4.0 --num-samples 200 --fixed-steps 20 --batch-size 4 --dtype fp16 --no-fused-attn --name cfg_sweep_rest
and merge the points. At a healthy 8 s/image this is about 1.3 hours.
