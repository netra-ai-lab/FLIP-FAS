# Real-world evaluation (frozen production models, source-dev thresholds)

Unique images: real 49891, fake 2922. Selected seeds: FLIP 1, DINOv2 2 (lowest source-dev HTER).

| model | main HTER | APCER (attacks accepted) | BPCER (real rejected) | AUC | TPR@FPR1% | deepfake APCER | deepfake AUC | public APCER |
|---|---|---|---|---|---|---|---|---|
| FLIP (seed 1) | 9.52 | 12.54 | 6.50 | 94.51 | 8.78 | 100.00 | 14.96 | 23.08 |
| FLIP mean ± std, 3 seeds | 8.99 ± 0.55 | 11.67 ± 0.75 | 6.31 ± 0.70 | 94.99 ± 0.47 | 8.16 ± 1.55 | 100.00 ± 0.00 | 18.85 ± 3.52 | 21.54 ± 1.43 |
| DINOv2 (seed 2) | 11.58 | 18.39 | 4.78 | 94.94 | 29.75 | 100.00 | 65.06 | 20.77 |
| DINOv2 mean ± std, 3 seeds | 12.50 ± 1.10 | 19.97 ± 3.26 | 5.03 ± 1.44 | 94.92 ± 0.28 | 33.69 ± 8.23 | 100.00 ± 0.00 | 61.22 ± 12.61 | 28.80 ± 11.36 |

## Per source (selected seeds): BPCER for real sources, APCER for attack sources

| source | n | FLIP | DINOv2 |
|---|---|---|---|
| fake/cbc | 42 | 7.14 | 9.52 |
| fake/dataset | 182 | 16.48 | 13.74 |
| fake/dataset2 | 208 | 28.85 | 26.92 |
| fake/fake | 1317 | 14.27 | 20.05 |
| fake/kyc | 7 | 0.00 | 0.00 |
| fake/spoof_ipad | 24 | 0.00 | 20.83 |
| fake/spoof_phone | 141 | 1.42 | 6.38 |
| fake/tpdne | 993 | 100.00 | 100.00 |
| fake/true | 6 | 0.00 | 0.00 |
| real/cbc | 17380 | 6.34 | 5.13 |
| real/dataset2 | 37 | 10.81 | 5.41 |
| real/hard | 46 | 36.96 | 15.22 |
| real/kyc | 3063 | 13.45 | 6.43 |
| real/true | 29361 | 5.82 | 4.38 |
