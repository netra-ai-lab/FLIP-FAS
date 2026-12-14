# Real-world set: does crop style drive the comparison?

Median share of the image side filled by the detected face, stored crops (label 1 = real):

| label, source | median face fill | no face found |
|---|---|---|
| (0, 'fake') | 0.53 | 1.1 % |
| (0, 'spoof_phone') | 0.72 | 6.4 % |
| (1, 'cbc') | 0.95 | 0.3 % |
| (1, 'kyc') | 0.91 | 0.5 % |
| (1, 'true') | 0.91 | 0.2 % |

Crop tightness alone, used as a liveness score: AUC 87.46, HTER 21.61 (30/70 protocol, test parts).

Same images re-cropped to one rule (face fills 0.92 of the side) for real and attack alike:

| model | AUC stored crops | AUC same crop rule | HTER stored crops | HTER same crop rule |
|---|---|---|---|---|
| ours_FLIP | 94.47 | 94.47 | 10.34 | 11.04 |
| ours_DINOv2 | 94.43 | 93.52 | 10.58 | 12.66 |
| flip_official_noI | 97.64 | 97.51 | 5.99 | 6.29 |
| flip_official_noM | 97.47 | 97.90 | 6.76 | 6.21 |
| mvpfas_noC | 96.29 | 97.23 | 7.18 | 6.42 |
| MiniFASNet | 95.22 | 95.85 | 10.67 | 10.82 |
