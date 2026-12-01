# Real-world set: thresholds calibrated on 30 % of it, evaluated on the other 70 %

Main group only. Split by person/session ID, 20 random splits, mean ± std over splits. Per split about 15402 calibration images (455 attacks) and 35987 test images (1083 attacks).
Scores are the stored ONNX scores of the frozen models; only the threshold changes.

| model | threshold rule | threshold | HTER (test) | APCER: attacks accepted | BPCER: real rejected |
|---|---|---|---|---|---|
| FLIP | source-dev threshold (no calibration) | 0.583 | 9.53 ± 0.37 | 12.70 ± 0.70 | 6.37 ± 0.07 |
| DINOv2 | source-dev threshold (no calibration) | 0.832 | 12.19 ± 0.52 | 20.06 ± 1.04 | 4.32 ± 0.06 |
| FLIP | EER on calibration | 0.845 | 10.34 ± 0.13 | 10.64 ± 0.93 | 10.05 ± 0.79 |
| DINOv2 | EER on calibration | 0.957 | 10.58 ± 0.21 | 10.66 ± 1.38 | 10.50 ± 1.03 |
| FLIP | real rejected <= 5 % on calibration | 0.383 | 9.40 ± 0.33 | 13.76 ± 0.59 | 5.04 ± 0.21 |
| DINOv2 | real rejected <= 5 % on calibration | 0.879 | 11.69 ± 0.54 | 18.35 ± 1.15 | 5.02 ± 0.22 |
| FLIP | attacks accepted <= 5 % on calibration | 0.992 | 22.14 ± 2.83 | 4.87 ± 1.18 | 39.41 ± 6.83 |
| DINOv2 | attacks accepted <= 5 % on calibration | 0.979 | 17.98 ± 2.22 | 4.89 ± 1.09 | 31.07 ± 5.49 |
