# DINOv2 gap: checks that need no training

All numbers are read from stored metrics and score files (LODO: 5 targets x seeds 0-2). HTER in %.

## 1. Does stopping earlier help?

Mean over the 15 LODO runs at each periodic test evaluation (test sets capped at 1000 videos, threshold = that iteration's source-dev EER threshold).

| model | iteration | held-out HTER | unseen I/N/W HTER | held-out AUC | unseen AUC |
|---|---|---|---|---|---|
| DINOv2 | 500 | 10.26 | 15.29 | 95.64 | 95.63 |
| DINOv2 | 1000 | 9.61 | 13.63 | 95.88 | 95.50 |
| DINOv2 | 1500 | 8.77 | 12.48 | 96.02 | 95.42 |
| DINOv2 | 2000 | 8.55 | 13.10 | 95.91 | 95.42 |
| DINOv2 | 2500 | 9.01 | 12.66 | 95.97 | 95.58 |
| DINOv2 | 3000 | 8.60 | 12.51 | 95.78 | 95.66 |
| DINOv2 | 3500 | 8.75 | 12.70 | 95.91 | 95.80 |
| DINOv2 | 4000 | 8.71 | 13.29 | 95.92 | 95.81 |
| FLIP | 500 | 17.70 | 14.29 | 93.74 | 96.34 |
| FLIP | 1000 | 18.11 | 13.20 | 93.33 | 97.14 |
| FLIP | 1500 | 18.44 | 12.00 | 93.56 | 97.53 |
| FLIP | 2000 | 17.97 | 10.43 | 93.51 | 97.69 |
| FLIP | 2500 | 17.95 | 9.76 | 93.59 | 97.97 |
| FLIP | 3000 | 18.05 | 8.67 | 93.62 | 97.97 |
| FLIP | 3500 | 18.02 | 8.63 | 93.53 | 98.15 |
| FLIP | 4000 | 17.91 | 8.25 | 93.53 | 98.13 |

Iteration with the lowest unseen HTER, counted over the 15 DINOv2 runs: {1000: 2, 1500: 4, 2000: 3, 2500: 2, 3000: 1, 3500: 3}

## 2. Averaging FLIP and DINOv2 scores

### LODO (same split and seed for both models; no dev scores are stored, so threshold-free metrics)

| test sets | scores | AUC | HTER at test-EER threshold | TPR@FPR=1% |
|---|---|---|---|---|
| held-out (C/M/O/L/S) | DINOv2 | 95.53 | 7.05 | 57.77 |
| held-out (C/M/O/L/S) | FLIP | 93.37 | 11.90 | 42.79 |
| held-out (C/M/O/L/S) | mean of both | 96.03 | 6.38 | 48.76 |
| unseen (I/N/W) | DINOv2 | 95.60 | 8.93 | 66.67 |
| unseen (I/N/W) | FLIP | 98.12 | 5.67 | 77.25 |
| unseen (I/N/W) | mean of both | 98.34 | 5.51 | 77.98 |

Held-out AUC per target:

| target | DINOv2 | FLIP | mean of both |
|---|---|---|---|
| C | 89.05 | 90.01 | 90.05 |
| L | 93.70 | 97.84 | 97.80 |
| M | 97.35 | 87.63 | 95.49 |
| O | 97.57 | 91.35 | 96.79 |
| S | 99.97 | 100.00 | 100.00 |

### Production ONNX models (HTER at the EER threshold of the pooled source-dev scores)

| scores | dev threshold | C | M | O | L | S | CA | I | N | W | mean I/N/W | mean AUC I/N/W |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FLIP | 0.608 | 0.83 | 2.93 | 2.74 | 3.11 | 0.00 | 2.16 | 11.50 | 6.00 | 7.10 | 8.20 | 98.15 |
| DINOv2 | 0.833 | 5.83 | 0.42 | 0.90 | 5.96 | 0.00 | 3.72 | 16.25 | 0.00 | 13.55 | 9.93 | 94.41 |
| mean of both | 0.653 | 1.50 | 1.26 | 1.35 | 4.28 | 0.00 | 1.89 | 11.00 | 2.00 | 9.35 | 7.45 | 98.36 |

### Real-world set (stored ONNX scores, 30 % calibration / 70 % test, 20 splits, test parts only)

| scores | AUC | HTER, EER threshold from calibration | attacks accepted at <= 5 % real rejected | real rejected at <= 5 % attacks accepted |
|---|---|---|---|---|
| FLIP | 94.47 ± 0.30 | 10.34 ± 0.13 | 13.76 ± 0.59 | 39.41 ± 6.83 |
| DINOv2 | 94.43 ± 0.27 | 10.58 ± 0.21 | 18.35 ± 1.15 | 31.07 ± 5.49 |
| mean of both | 95.51 ± 0.26 | 9.83 ± 0.21 | 13.83 ± 0.65 | 21.52 ± 3.89 |

## 3. Ranking or threshold?

LODO, best checkpoint, mean over targets and seeds. 'Lost to threshold transfer' is the part of the HTER that a threshold fitted to the test set itself would remove.

| test set | model | HTER at dev threshold | HTER at own EER threshold | lost to threshold transfer | AUC |
|---|---|---|---|---|---|
| I | DINOv2 | 14.68 | 13.07 | 1.62 | 92.84 |
| I | FLIP | 10.51 | 9.04 | 1.47 | 96.27 |
| N | DINOv2 | 3.82 | 1.91 | 1.91 | 99.66 |
| N | FLIP | 7.20 | 1.13 | 6.07 | 99.93 |
| W | DINOv2 | 17.41 | 11.82 | 5.59 | 94.31 |
| W | FLIP | 8.18 | 6.83 | 1.35 | 98.18 |
| held-out | DINOv2 | 9.01 | 7.05 | 1.96 | 95.53 |
| held-out | FLIP | 18.23 | 11.90 | 6.33 | 93.37 |
