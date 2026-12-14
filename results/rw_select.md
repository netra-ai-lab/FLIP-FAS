# Real-world development part (30 % of persons/sessions, fixed): recipe selection

15487 images (14966 real, 521 attack). The other 70 % is not read here.

| model | AUC | EER (HTER at own EER threshold) | TPR@FPR=1 % |
|---|---|---|---|
| ours FLIP seed0 | 96.51 | 8.33 | 31.4 |
| ours FLIP seed1 (frozen) | 95.49 | 9.33 | 17.5 |
| ours FLIP seed2 | 96.12 | 8.92 | 21.0 |
| ours DINOv2 soup (ONNX) | 94.77 | 9.77 | 28.5 |
| official FLIP-MCL noC | 97.63 | 7.11 | 49.3 |
| official FLIP-MCL noM | 98.03 | 6.74 | 42.3 |
| official FLIP-MCL noI | 98.14 | 5.42 | 46.8 |
| official FLIP-MCL noO | 97.77 | 7.14 | 47.5 |
| MiniFASNet | 95.37 | 10.18 | 24.8 |
| **stored crops s0** | 96.79 | 8.09 | 43.5 |
| **stored crops s1** | 97.04 | 7.26 | 43.0 |
| **stored crops s2** | 97.17 | 8.07 | 47.8 |
| **aligned crops s0** | 97.70 | 6.93 | 62.2 |
| **aligned crops s1** | 97.60 | 6.75 | 49.9 |
| **aligned crops s2** | 96.83 | 8.81 | 54.9 |
| **DINOv2 aligned 4000** | 95.11 | 9.95 | 43.2 |
| **DINOv2 aligned 4000, images aligned too** | 91.70 | 14.22 | 50.2 |
| **DINOv2 aligned 1500** | 95.20 | 10.33 | 60.4 |
| **FLIP DataComp-XL** | 96.86 | 8.19 | 36.7 |
| **FLIP LAION-2B** | 95.42 | 12.48 | 54.4 |
| **FLIP SigLIP2** | 95.66 | 11.45 | 41.6 |
| **FLIP soup normal** | 97.26 | 7.26 | 50.2 |
| **FLIP soup aligned** | 97.48 | 7.26 | 50.4 |
| **FLIP blend official 25** | 97.51 | 7.09 | 41.4 |
| **FLIP blend official 50** | 97.78 | 6.41 | 50.2 |
| **FLIP blend official 75** | 98.01 | 6.08 | 47.6 |
| **FLIP mixed crops** | 97.12 | 7.50 | 35.0 |
| **FLIP from official** | 97.04 | 7.69 | 34.7 |
| **FLIP teacher** | 96.76 | 7.92 | 24.8 |
| **FLIP from official + teacher** | 97.83 | 6.60 | 25.3 |
