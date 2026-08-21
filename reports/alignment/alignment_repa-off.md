# Representation Alignment: repa-off

_Generated: 2026-08-16T02:27:34+00:00_

## Alignment by depth (averaged over t)

| Layer | CKA | Mutual k-NN |
| --- | --- | --- |
| 1 | 0.1644 | 0.1043 |
| 2 | 0.1798 | 0.1043 |
| 3 | 0.1958 | 0.1113 |
| 4 | 0.2366 | 0.1188 |
| 5 | 0.2698 | 0.1242 |
| 6 | 0.2782 | 0.1223 |
| 7 | 0.3021 | 0.1332 |
| 8 | 0.3150 | 0.1391 |
| 9 | 0.3278 | 0.1309 |
| 10 | 0.3198 | 0.1301 |
| 11 | 0.3056 | 0.1332 |
| 12 | 0.3111 | 0.0559 |

## Chance floor (random features, same shapes)

| Metric | Chance value |
| --- | --- |
| CKA | -0.0142 |
| Mutual k-NN | 0.0383 |

Read every value above against this floor: finite-sample CKA is biased upward, so 'near zero' is not zero.

## Projected features (the loss target)

| t | CKA | Mutual k-NN |
| --- | --- | --- |
| 0.5 | 0.2992 | 0.1387 |

## Peak layer

| Metric | Peak layer |
| --- | --- |
| cka | 9 |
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
