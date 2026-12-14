# Leaderboard: our models against outside models

Lower error is better everywhere; higher AUC is better. Our models are in bold. Built by `python -m custom.leaderboard` from stored scores.

## Overall

Rank on each board (1 = best). Sorted by the real-world rank.

| Model | Real-world | CelebA-Spoof test | Public unseen (N, W) | OULU-NPU | What it is |
|---|---|---|---|---|---|
| Official FLIP-MCL | 1 (6.2 % HTER) | 1 (1.4 % EER) | 2 (3.6 % HTER) | 4 (6.3 % ACER) | paper checkpoint, CLIP ViT-B/16 |
| MVP-FAS | 2 (7.4 % HTER) | 5 (11.5 % EER) | 3 (4.1 % HTER) | 3 (3.7 % ACER) | paper checkpoint, CLIP ViT-B/16 |
| **Our new FLIP** | 3 (8.9 % HTER) | 2 (1.6 % EER) | 1 (3.6 % HTER) | 2 (1.4 % ACER) | ours, CLIP ViT-B/16 |
| **Our DINOv2** | 4 (10.8 % HTER) | 3 (5.0 % EER) | 5 (6.8 % HTER) | 1 (1.2 % ACER) | ours, DINOv2 ViT-B/14 |
| MiniFASNet | 5 (10.9 % HTER) | 7 (25.0 % EER) | 4 (5.3 % HTER) | 5 (19.7 % ACER) | Silent-Face, 0.9 M parameters |
| ResNet-18 | 6 (17.8 % HTER) | 6 (13.2 % EER) | 6 (11.1 % HTER) | 6 (29.7 % ACER) | public CelebA-Spoof model |
| hairymax | 7 (22.2 % HTER) | 4 (7.7 % EER) | 7 (13.0 % HTER) | 7 (35.6 % ACER) | public CelebA-Spoof model, 0.5 M parameters |
| Tiny ViT | 8 (37.7 % HTER) | 8 (43.7 % EER) | 8 (37.0 % HTER) | 8 (54.6 % ACER) | public CelebA-Spoof model, 0.5 M parameters |

## Board 1: our real-world data

Hold-out part: 35,903 images (34,885 real, 1,018 attack), 70 % of persons/sessions. Each model's threshold is set on the other 30 % and applied here unchanged. No model was trained on this data.

| Rank | Model | AUC % | HTER % | Attacks accepted % | Real faces rejected % | Attacks accepted % when 5 % of real faces are rejected |
|---|---|---|---|---|---|---|
| 1 | Official FLIP-MCL | 97.38 | 6.24 | 6.5 | 6.0 | 6.9 |
| 2 | MVP-FAS | 96.04 | 7.39 | 7.9 | 6.9 | 11.3 |
| 3 | **Our new FLIP** | 95.82 | **8.94** | 9.7 | 8.2 | 12.8 |
| 4 | **Our DINOv2** | 94.24 | **10.85** | 12.0 | 9.7 | 19.4 |
| 5 | MiniFASNet | 95.19 | 10.93 | 11.6 | 10.3 | 16.5 |
| 6 | ResNet-18 | 88.52 | 17.81 | 18.3 | 17.3 | 31.0 |
| 7 | hairymax | 85.82 | 22.18 | 21.4 | 22.9 | 45.1 |
| 8 | Tiny ViT | 67.69 | 37.74 | 37.4 | 38.1 | 66.3 |

## Board 2: CelebA-Spoof official test (standard benchmark)

67,165 images, the dataset's official intra-dataset test list. `*` = not trained on CelebA-Spoof.

| Rank | Model | AUC % | EER % | Real faces accepted % at 1 % attacks accepted | Real faces accepted % at 0.1 % attacks accepted |
|---|---|---|---|---|---|
| 1 | Official FLIP-MCL | 99.85 | 1.40 | 98.2 | 81.4 |
| 2 | **Our new FLIP** | 99.84 | **1.57** | 97.8 | 86.8 |
| 3 | **Our DINOv2** | 98.22 | **4.97** | 41.0 | 4.7 |
| 4 | hairymax | 97.76 | 7.71 | 67.3 | 30.9 |
| 5 | MVP-FAS | 93.38 | 11.47 | 4.6 | 0.2 |
| 6 | ResNet-18 | 91.99 | 13.23 | 4.5 | 0.4 |
| 7 | MiniFASNet * | 83.68 | 25.04 | 18.2 | 5.8 |
| 8 | Tiny ViT | 59.22 | 43.74 | 2.8 | 0.6 |

## Board 3: public datasets no model was trained on

HTER % at the threshold from our development split. I = Replay-Attack, N = NUAA, W = in-the-wild set. Ranked by the mean of N and W, the two sets every model can be tested on fairly.

| Rank | Model | N | W | Mean N, W | I |
|---|---|---|---|---|---|
| 1 | **Our new FLIP** | 0.4 | 6.7 | **3.6** | 11.5 |
| 2 | Official FLIP-MCL | 0.4 | 6.9 | 3.6 | 18.5 |
| 3 | MVP-FAS | 0.8 | 7.3 | 4.1 | trained on it |
| 4 | MiniFASNet | 4.0 | 6.6 | 5.3 | 12.9 |
| 5 | **Our DINOv2** | 0.0 | 13.5 | **6.8** | 16.2 |
| 6 | ResNet-18 | 6.0 | 16.2 | 11.1 | 33.4 |
| 7 | hairymax | 8.0 | 17.9 | 13.0 | 17.1 |
| 8 | Tiny ViT | 32.7 | 41.4 | 37.0 | 34.8 |

## Board 4: OULU-NPU protocols 1-4 (internal comparison only)

ACER %. `+` = trained on OULU-NPU, so the test is not new to the model. Our copy of the data is not the official release, so these numbers cannot be compared with published ones.

| Rank | Model | Protocol 1 | Protocol 2 | Protocol 3 | Protocol 4 | Mean |
|---|---|---|---|---|---|---|
| 1 | **Our DINOv2** + | 0.4 | 1.5 | 1.9 | 0.8 | **1.2** |
| 2 | **Our new FLIP** + | 0.8 | 1.5 | 1.8 | 1.3 | **1.4** |
| 3 | MVP-FAS + | 1.0 | 5.1 | 5.6 | 2.9 | 3.7 |
| 4 | Official FLIP-MCL + | 8.3 | 4.2 | 4.3 | 8.3 | 6.3 |
| 5 | MiniFASNet | 16.7 | 23.1 | 22.2 | 17.1 | 19.7 |
| 6 | ResNet-18 | 21.5 | 36.9 | 32.3 | 27.9 | 29.7 |
| 7 | hairymax | 39.4 | 31.9 | 31.2 | 40.0 | 35.6 |
| 8 | Tiny ViT | 55.2 | 51.8 | 56.0 | 55.4 | 54.6 |

## Notes

- Our new FLIP = full precision, 1,500 steps, seed 0 (`runs/Production/production_fp32_i1500/seed0`). Our DINOv2 = the exported DINOv2 model.
- Official FLIP-MCL and MVP-FAS each publish four checkpoints. The one used here is the one that scored best on the 30 % real-world part (FLIP-MCL: trained without Replay-Attack; MVP-FAS: trained without CASIA). All four of each are in `results/benchmarks/summary.md`.
- Outside-model numbers are our reproduction with our pipeline, not the authors' reported numbers.
- Standard cross-dataset test (train on three of OULU / CASIA / Replay / MSU, test on the fourth) is missing: it needs the officially licensed copies of those datasets.
