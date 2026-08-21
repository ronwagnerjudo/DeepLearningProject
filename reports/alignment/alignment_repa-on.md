# Representation Alignment: repa-on

_Generated: 2026-08-16T02:23:20+00:00_

## Alignment by depth (averaged over t)

| Layer | CKA | Mutual k-NN |
| --- | --- | --- |
| 1 | 0.2642 | 0.1480 |
| 2 | 0.3819 | 0.2238 |
| 3 | 0.4487 | 0.2750 |
| 4 | 0.4746 | 0.3289 |
| 5 | 0.4430 | 0.3324 |
| 6 | 0.4952 | 0.3285 |
| 7 | 0.5462 | 0.3191 |
| 8 | 0.6734 | 0.4684 |
| 9 | 0.5299 | 0.3184 |
| 10 | 0.4566 | 0.2422 |
| 11 | 0.3986 | 0.1746 |
| 12 | 0.3958 | 0.0602 |

## Chance floor (random features, same shapes)

| Metric | Chance value |
| --- | --- |
| CKA | -0.0142 |
| Mutual k-NN | 0.0383 |

Read every value above against this floor: finite-sample CKA is biased upward, so 'near zero' is not zero.

## Projected features (the loss target)

| t | CKA | Mutual k-NN |
| --- | --- | --- |
| 0.5 | 0.8551 | 0.5703 |

## Peak layer

| Metric | Peak layer |
| --- | --- |
| cka | 8 |
| mutual_knn | 8 |

REPA applied its alignment loss at layer 8.

## Metric sanity

| Check | Value |
| --- | --- |
| cka_identical | 1.0000 |
| cka_independent | -0.0017 |
| cka_noisy_copy | 0.9903 |
| mutual_knn_identical | 1.0000 |
| mutual_knn_independent | 0.0219 |
| mutual_knn_noisy_copy | 0.8617 |
| cka: identical == 1 | PASS |
| cka: independent near floor | PASS |
| cka: noisy copy >> independent | PASS |
| knn: identical == 1 | PASS |
| knn: independent near chance | PASS |
| knn: noisy copy >> independent | PASS |

## Why not CKNNA

REPA reports CKNNA. Our CKNNA implementation failed its own sanity check (independent random features scored 0.94 instead of ~0) because restricting both the numerator and the normaliser to mutually-nearest pairs conditions on entries that are large in both kernels. Rather than report a number we could not validate, we report CKA and mutual k-NN, which both pass. The paper's qualitative claim is testable with either, and we report both so the conclusion does not depend on one metric's definition.
