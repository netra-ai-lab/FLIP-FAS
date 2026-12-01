# Weight averaging screen (LODO, HTER % at the source-dev threshold)

Decision rule: keep if mean held-out HTER improves on dino_ft (E1), mean of 3 single-seed models by > 1.5 pp and mean unseen (I/N/W) HTER is not worse.

| model | held-out C | held-out M | held-out O | held-out L | held-out S | **mean held-out** | unseen I | unseen N | unseen W | mean unseen | held-out AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| FLIP fp16 (E0), mean of 3 seeds | 6.33 | 21.83 | 48.72 | 6.70 | 7.58 | **18.23** | 10.51 | 7.20 | 8.18 | 8.63 | 93.37 |
| dino_ft (E1), mean of 3 single-seed models | 13.06 | 7.65 | 9.06 | 12.26 | 3.03 | **9.01** | 14.68 | 3.82 | 17.41 | 11.97 | 95.53 |
| dino_ft seed soup | 12.50 | 5.85 | 10.52 | 10.63 | 1.70 | **8.24 (-0.77)** | 15.30 | 1.60 | 15.83 | 10.91 | 96.09 |
