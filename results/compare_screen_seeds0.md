# Recipe comparison (LODO, best checkpoint, HTER % at source-dev threshold, seeds 0)

| recipe | held-out C | held-out M | held-out O | held-out L | held-out S | **primary: mean held-out** | unseen I | unseen N | unseen W | secondary: mean unseen | held-out AUC | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flip_fp16 (E0) | 5.50 | 20.86 | 49.58 | 7.34 | 4.55 | **17.57** | 11.72 | 6.40 | 8.14 | 8.75 | 93.95 | 5 |
| dino_ft (E1) | 8.00 | 7.93 | 8.99 | 12.73 | 1.14 | **7.76 (-9.81)** | 14.32 | 1.42 | 15.59 | 10.44 | 95.43 | 5 |
| dino_aug (E2) | 25.00 | 5.04 | 15.97 | 9.85 | 1.70 | **11.51 (-6.05)** | 13.28 | 3.60 | 16.33 | 11.07 | 95.76 | 5 |
| dino_apl (E3) | 10.17 | 5.43 | 11.04 | 12.95 | 1.70 | **8.26 (-9.31)** | 14.88 | 2.02 | 22.61 | 13.17 | 96.04 | 5 |
| dino_proto (E4) | 7.33 | 10.44 | 13.02 | 9.36 | 7.39 | **9.51 (-8.06)** | 15.22 | 1.39 | 18.65 | 11.76 | 96.18 | 5 |
