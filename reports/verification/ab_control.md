# A/B Control Verification

_Generated: 2026-08-15T17:20:11+00:00_

## Result

**PASS** — compared 20 settings; 1 differ.

## Differences

| Setting | train-repa-on | train-repa-off | Expected? |
| --- | --- | --- | --- |
| proj_coeff | 0.5 | 0.0 | yes |

## Why this matters

Track A attributes any difference in loss, alignment or FID between these two runs to the REPA objective. That inference is only valid if the alignment coefficient is the sole difference — seed, data order, learning rate, batch size, step count, EMA decay and model size all included. This check enforces that mechanically instead of relying on the runs having been launched carefully.
