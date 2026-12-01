# Recipe comparison (LODO, best checkpoint, HTER % at source-dev threshold, seeds 0)

| recipe | held-out C | held-out M | held-out O | held-out L | held-out S | **primary: mean held-out** | unseen I | unseen N | unseen W | secondary: mean unseen | held-out AUC | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dino_ft (E1) | 8.00 | 7.93 | 8.99 | 12.73 | 1.14 | **7.76** | 14.32 | 1.42 | 15.59 | 10.44 | 95.43 | 5 |
| dino_lpft (E5a) | 14.17 | 2.09 | 9.51 | 9.68 | 2.84 | **7.66 (-0.10)** | 14.40 | 2.57 | 19.21 | 12.06 | 95.83 | 5 |
| dino_llrd (E5b) | 12.00 | 7.11 | 10.76 | 11.42 | 6.25 | **9.51 (+1.75)** | 15.50 | 7.20 | 16.29 | 13.00 | 95.42 | 5 |
| dino_lora (E5c) | 11.67 | 5.43 | 15.07 | 7.00 | 1.14 | **8.06 (+0.30)** | 14.97 | 1.68 | 14.71 | 10.46 | 95.58 | 5 |
