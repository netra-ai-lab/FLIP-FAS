# Official benchmark protocols (data already on disk)

## 1. CelebA-Spoof intra-dataset test (67,165 images, official list)

Higher AUC and acceptance are better, lower EER is better. `*` = not trained on CelebA-Spoof.

| model | AUC % | EER % | real accepted at 1 % attacks accepted | real accepted at 0.1 % attacks accepted |
|---|---|---|---|---|
| Official FLIP-MCL (no MSU) | 99.93 | 1.14 | 98.8 | 95.8 |
| Official FLIP-MCL (no OULU) | 99.89 | 1.17 | 98.6 | 90.6 |
| Official FLIP-MCL (no Replay) | 99.85 | 1.40 | 98.2 | 81.4 |
| Our new FLIP | 99.84 | 1.57 | 97.8 | 86.8 |
| Official FLIP-MCL (no CASIA) | 99.81 | 1.61 | 97.8 | 70.6 |
| Our DINOv2 | 98.22 | 4.97 | 41.0 | 4.7 |
| hairymax | 97.76 | 7.71 | 67.3 | 30.9 |
| MVP-FAS (no OULU) | 96.35 | 8.37 | 28.2 | 0.4 |
| MVP-FAS (no CASIA) | 93.38 | 11.47 | 4.6 | 0.2 |
| MVP-FAS (no Replay) | 93.16 | 11.80 | 5.7 | 0.2 |
| MVP-FAS (no MSU) | 92.86 | 12.33 | 3.6 | 0.2 |
| ResNet-18 | 91.99 | 13.23 | 4.5 | 0.4 |
| MiniFASNet * | 83.68 | 25.04 | 18.2 | 5.8 |
| Tiny ViT | 59.22 | 43.74 | 2.8 | 0.6 |

## 2. OULU-NPU protocols 1-4 (ACER %, lower is better)

Threshold from each protocol's Dev list, error on its Test list. Protocols 3 and 4: mean ± std over 6 folds.
`+` = the model was trained on OULU-NPU, so the held-out conditions are not new to it. Unofficial copy of the data (background blacked out), so not comparable with published numbers.

| model | Protocol 1 | Protocol 2 | Protocol 3 | Protocol 4 |
|---|---|---|---|---|
| Our DINOv2 + | 0.4 | 1.5 | 1.9 ± 1.8 | 0.8 ± 1.2 |
| MVP-FAS (no Replay) + | 0.6 | 1.7 | 2.2 ± 1.5 | 0.8 ± 1.2 |
| Our new FLIP + | 0.8 | 1.5 | 1.8 ± 2.2 | 1.3 ± 1.2 |
| Official FLIP-MCL (no MSU) + | 0.8 | 2.1 | 2.7 ± 3.3 | 1.7 ± 2.8 |
| MVP-FAS (no MSU) + | 1.2 | 3.1 | 3.5 ± 1.9 | 2.5 ± 2.0 |
| Official FLIP-MCL (no CASIA) + | 1.7 | 2.5 | 4.2 ± 2.1 | 3.8 ± 3.8 |
| MVP-FAS (no CASIA) + | 1.0 | 5.1 | 5.6 ± 3.3 | 2.9 ± 4.4 |
| Official FLIP-MCL (no Replay) + | 8.3 | 4.2 | 4.3 ± 1.7 | 8.3 ± 6.7 |
| MVP-FAS (no OULU) | 7.5 | 16.4 | 13.4 ± 0.8 | 6.7 ± 5.7 |
| Official FLIP-MCL (no OULU) | 12.3 | 13.3 | 13.0 ± 6.9 | 13.8 ± 11.1 |
| MiniFASNet | 16.7 | 23.1 | 22.2 ± 4.5 | 17.1 ± 7.8 |
| ResNet-18 | 21.5 | 36.9 | 32.3 ± 4.7 | 27.9 ± 8.8 |
| hairymax | 39.4 | 31.9 | 31.2 ± 4.7 | 40.0 ± 6.8 |
| Tiny ViT | 55.2 | 51.8 | 56.0 ± 13.7 | 55.4 ± 18.0 |

APCER / BPCER % behind those ACER values:

| model | Protocol 1 | Protocol 2 | Protocol 3 | Protocol 4 |
|---|---|---|---|---|
| Our new FLIP | 0.0 / 1.7 | 0.3 / 2.8 | 0.8 / 2.8 | 0.0 / 2.5 |
| Our DINOv2 | 0.0 / 0.8 | 0.0 / 3.1 | 0.8 / 3.1 | 0.0 / 1.7 |
| Official FLIP-MCL (no OULU) | 0.4 / 24.2 | 15.6 / 11.1 | 14.0 / 11.9 | 0.8 / 26.7 |
| Official FLIP-MCL (no CASIA) | 0.0 / 3.3 | 1.1 / 3.9 | 4.4 / 3.9 | 0.0 / 7.5 |
| Official FLIP-MCL (no MSU) | 0.0 / 1.7 | 0.3 / 3.9 | 1.0 / 4.4 | 0.0 / 3.3 |
| Official FLIP-MCL (no Replay) | 0.0 / 16.7 | 4.7 / 3.6 | 5.0 / 3.6 | 0.0 / 16.7 |
| MVP-FAS (no OULU) | 0.8 / 14.2 | 23.6 / 9.2 | 14.6 / 12.2 | 1.7 / 11.7 |
| MVP-FAS (no CASIA) | 1.2 / 0.8 | 4.2 / 6.1 | 4.6 / 6.7 | 4.2 / 1.7 |
| MVP-FAS (no MSU) | 0.8 / 1.7 | 3.1 / 3.1 | 3.6 / 3.3 | 1.7 / 3.3 |
| MVP-FAS (no Replay) | 0.4 / 0.8 | 1.1 / 2.2 | 2.4 / 1.9 | 0.8 / 0.8 |
| MiniFASNet | 2.5 / 30.8 | 26.1 / 20.0 | 25.1 / 19.2 | 3.3 / 30.8 |
| ResNet-18 | 14.6 / 28.3 | 50.0 / 23.9 | 37.9 / 26.7 | 30.8 / 25.0 |
| hairymax | 7.9 / 70.8 | 29.7 / 34.2 | 28.1 / 34.4 | 9.2 / 70.8 |
| Tiny ViT | 82.1 / 28.3 | 57.5 / 46.1 | 69.3 / 42.8 | 78.3 / 32.5 |
