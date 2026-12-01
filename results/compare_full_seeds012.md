# Recipe comparison (LODO, best checkpoint, HTER % at source-dev threshold, seeds 0 1 2)

| recipe | held-out C | held-out M | held-out O | held-out L | held-out S | **primary: mean held-out** | unseen I | unseen N | unseen W | secondary: mean unseen | held-out AUC | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flip_fp16 (E0) | 6.33 | 21.83 | 48.72 | 6.70 | 7.58 | **18.23** | 10.51 | 7.20 | 8.18 | 8.63 | 93.37 | 15 |
| dino_ft (E1) | 13.06 | 7.65 | 9.06 | 12.26 | 3.03 | **9.01 (-9.22)** | 14.68 | 3.82 | 17.41 | 11.97 | 95.53 | 15 |
