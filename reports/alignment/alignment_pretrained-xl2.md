# Representation Alignment: pretrained-xl2

_Generated: 2026-08-15T08:48:30+00:00_

## Alignment by depth (averaged over t)

| Layer | CKA | Mutual k-NN |
| --- | --- | --- |
| 1 | 0.1666 | 0.0742 |
| 2 | 0.1763 | 0.0596 |
| 3 | 0.2039 | 0.0473 |
| 4 | 0.2550 | 0.0502 |
| 5 | 0.3182 | 0.0531 |
| 6 | 0.3988 | 0.0721 |
| 7 | 0.3948 | 0.1039 |
| 8 | 0.8476 | 0.7175 |
| 9 | 0.6445 | 0.0911 |
| 10 | 0.5031 | 0.0657 |
| 11 | 0.4658 | 0.0572 |
| 12 | 0.4220 | 0.0529 |
| 13 | 0.4349 | 0.0462 |
| 14 | 0.5047 | 0.0464 |
| 15 | 0.3827 | 0.0472 |
| 16 | 0.6098 | 0.0539 |
| 17 | 0.5214 | 0.0482 |
| 18 | 0.4678 | 0.0580 |
| 19 | 0.2791 | 0.0573 |
| 20 | 0.2456 | 0.0553 |
| 21 | 0.3409 | 0.0488 |
| 22 | 0.4217 | 0.0502 |
| 23 | 0.4139 | 0.0404 |
| 24 | 0.3381 | 0.0420 |
| 25 | 0.4101 | 0.0415 |
| 26 | 0.4222 | 0.0521 |
| 27 | 0.4235 | 0.0525 |
| 28 | 0.3384 | 0.0479 |

## Chance floor (random features, same shapes)

| Metric | Chance value |
| --- | --- |
| CKA | -0.0007 |
| Mutual k-NN | 0.0379 |

Read every value above against this floor: finite-sample CKA is biased upward, so 'near zero' is not zero.

## Projected features (the loss target)

| t | CKA | Mutual k-NN |
| --- | --- | --- |
| 0.1 | 0.9714 | 0.8324 |
| 0.3 | 0.9705 | 0.8121 |
| 0.5 | 0.9606 | 0.7648 |
| 0.7 | 0.9127 | 0.6410 |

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
