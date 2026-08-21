# Matched FID Floor

_Generated: 2026-08-15T11:12:15+00:00_

## Floors

| Samples | Draw | Reference images | FID floor |
| --- | --- | --- | --- |
| 100 | class-balanced | 3825 | 92.90 |
| 100 | random | 3825 | 96.24 |
| 200 | class-balanced | 3725 | 72.11 |
| 200 | random | 3725 | 73.72 |

## Why this number

Every FID we report scores N generated images against the full Imagenette validation reference. This table scores N *real* images the same way, so it is the best score a generator could plausibly reach at that sample count — the floor of the scale, which is nowhere near zero.

Two protocol details each shift the floor enough to make a model look like it beat real data if you get them wrong: the comparison must be asymmetric (N against the *full* reference, not N against N — the symmetric version reads 115.5 at n=100), and the real draw must be class-balanced, because our generated sets cycle the 10 classes exactly while a uniform random draw does not.
