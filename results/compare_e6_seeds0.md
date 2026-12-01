# Recipe comparison (LODO, best checkpoint, HTER % at source-dev threshold, seeds 0)

| recipe | held-out C | held-out M | held-out O | held-out L | held-out S | **primary: mean held-out** | unseen I | unseen N | unseen W | secondary: mean unseen | held-out AUC | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dino_ft (E1) | 8.00 | 7.93 | 8.99 | 12.73 | 1.14 | **7.76** | 14.32 | 1.42 | 15.59 | 10.44 | 95.43 | 5 |
| ViT-L teacher (E6t) | 11.00 | 8.35 | 12.36 | 5.81 | 0.00 | **7.50 (-0.25)** | 18.38 | 1.20 | 13.43 | 11.00 | 95.54 | 5 |
| dino_kd (E6) | 11.17 | 4.60 | 14.69 | 11.24 | 1.14 | **8.57 (+0.81)** | 14.53 | 0.80 | 18.29 | 11.21 | 95.29 | 5 |
