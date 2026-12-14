# Outside pretrained models, scored with our pipeline

Video-level scores (mean P(real) over a video's frames), test splits in full, metrics from custom/evaluate.py.
`*` = the model was trained on this dataset, so the cell is not a fair test. `~` = the model got our ready-made face crop, not its own crop rule (no un-cropped frames exist for that set).
N and W are the cleanest public comparison: nobody trained on them and every model gets its own crop.

## Models

| model | what it is | parameters (M) | CPU ms per face (4 threads) | published threshold on P(real) |
|---|---|---|---|---|
| ours_FLIP | our frozen production FLIP (deploy/FLIP/model.onnx) | 86 | 210.3 | 0.583 |
| ours_DINOv2 | our frozen production DINOv2 (deploy/DINOv2/model.onnx) | 86 | 245.8 | 0.832 |
| flip_official_noC | FLIP-MCL paper checkpoint, MCIO 0-shot, C left out (trained on the other three + CelebA-Spoof) | 149.6 | about as ours_FLIP (same CLIP ViT-B/16) | 0.500 |
| flip_official_noM | FLIP-MCL paper checkpoint, MCIO 0-shot, M left out (trained on the other three + CelebA-Spoof) | 149.6 | about as ours_FLIP (same CLIP ViT-B/16) | 0.500 |
| flip_official_noI | FLIP-MCL paper checkpoint, MCIO 0-shot, I left out (trained on the other three + CelebA-Spoof) | 149.6 | about as ours_FLIP (same CLIP ViT-B/16) | 0.500 |
| flip_official_noO | FLIP-MCL paper checkpoint, MCIO 0-shot, O left out (trained on the other three + CelebA-Spoof) | 149.6 | about as ours_FLIP (same CLIP ViT-B/16) | 0.500 |
| mvpfas_noC | MVP-FAS (ICCV 2025) Protocol 1 checkpoint, C left out; no licence file, evaluation only | 154.1 | about as ours_FLIP (same CLIP ViT-B/16) | 0.500 |
| mvpfas_noM | MVP-FAS (ICCV 2025) Protocol 1 checkpoint, M left out; no licence file, evaluation only | 154.1 | about as ours_FLIP (same CLIP ViT-B/16) | 0.500 |
| mvpfas_noI | MVP-FAS (ICCV 2025) Protocol 1 checkpoint, I left out; no licence file, evaluation only | 154.1 | about as ours_FLIP (same CLIP ViT-B/16) | 0.500 |
| mvpfas_noO | MVP-FAS (ICCV 2025) Protocol 1 checkpoint, O left out; no licence file, evaluation only | 154.1 | about as ours_FLIP (same CLIP ViT-B/16) | 0.500 |
| MiniFASNet | Silent-Face-Anti-Spoofing, Apache-2.0; training data not published; crops 2.7x and 4x the face box | 0.9 | 26.1 | 0.500 |
| hairymax_bin | hairymax/Face-AntiSpoofing bin; MiniFASNet-style net trained on CelebA-Spoof; crop 1.5x | 0.5 | 3.5 | 0.500 |
| hairymax_print-replay | hairymax/Face-AntiSpoofing print-replay; MiniFASNet-style net trained on CelebA-Spoof; crop 1.5x | 0.5 | 8.8 | 0.500 |
| resnet18_celeba | HF haroonx02/face-antispoofing-resnet18; ~5 % of CelebA-Spoof; crop 1.6x; non-commercial licence | 11.2 | 4.2 | 0.669 |
| tinyvit_celeba | HF hoangnguyenduc3009/face-liveness-vit, Apache-2.0; CelebA-Spoof; expected crop not documented; inference.py transform | 0.5 | 4.2 | 0.880 |
| tinyvit_celeba_gray | HF hoangnguyenduc3009/face-liveness-vit, Apache-2.0; CelebA-Spoof; expected crop not documented; README transform (grayscale) | 0.5 | 3.5 | 0.880 |

## Public test sets

### AUC % (threshold-free)

| model | C | M | O | L | S | CA | I | N | W | mean N, W |
|---|---|---|---|---|---|---|---|---|---|---|
| ours_FLIP | 100.0* | 99.5* | 99.6* | 99.7* | 100.0* | 99.9* | 95.9 | 100.0 | 98.6 | 99.3 |
| ours_DINOv2 | 97.5* | 100.0* | 99.8* | 98.3* | 100.0* | 98.7* | 86.7 | 100.0 | 96.6 | 98.3 |
| flip_official_noC | 92.4 | 100.0* | 99.4* | 98.3 | 99.9 | 99.9* | 99.7* | 100.0 | 97.5 | 98.7 |
| flip_official_noM | 91.4* | 97.9 | 99.8* | 98.0 | 100.0 | 99.9* | 100.0* | 100.0 | 97.0 | 98.5 |
| flip_official_noI | 92.8* | 100.0* | 99.5* | 97.5 | 100.0 | 99.9* | 95.9 | 100.0 | 98.2 | 99.1 |
| flip_official_noO | 91.9* | 100.0* | 96.1 | 98.0 | 99.9 | 99.9* | 100.0* | 100.0 | 97.0 | 98.5 |
| mvpfas_noC | 96.3 | 100.0* | 99.3* | 97.6 | 100.0 | 91.1 | 100.0* | 99.9 | 98.7 | 99.3 |
| mvpfas_noM | 95.9* | 94.8 | 99.1* | 96.4 | 100.0 | 90.4 | 100.0* | 99.8 | 95.3 | 97.6 |
| mvpfas_noI | 97.5* | 97.9* | 99.7* | 94.8 | 100.0 | 90.8 | 98.6 | 100.0 | 96.7 | 98.3 |
| mvpfas_noO | 96.1* | 100.0* | 95.7 | 97.9 | 99.9 | 95.1 | 100.0* | 100.0 | 98.3 | 99.2 |
| MiniFASNet | 93.3~ | 90.1~ | 87.7~ | 89.7~ | 85.2~ | 84.0 | 97.1 | 100.0 | 98.9 | 99.5 |
| hairymax_bin | 88.3~ | 87.3~ | 78.7~ | 88.2~ | 86.8~ | 97.7* | 97.4 | 100.0 | 89.0 | 94.5 |
| hairymax_print-replay | 91.0~ | 92.0~ | 79.6~ | 86.7~ | 79.7~ | 98.1* | 92.5 | 99.6 | 89.2 | 94.4 |
| resnet18_celeba | 54.6~ | 90.9~ | 76.1~ | 80.2~ | 75.4~ | 93.7* | 78.4 | 99.7 | 89.5 | 94.6 |
| tinyvit_celeba | 61.5 | 44.5 | 57.7 | 51.5 | 60.1 | 58.4* | 65.4 | 84.5 | 65.2 | 74.9 |
| tinyvit_celeba_gray | 50.8 | 51.0 | 60.9 | 59.8 | 69.8 | 81.9* | 75.5 | 80.4 | 63.1 | 71.8 |

### HTER % at each test set's own EER threshold (paper protocol, optimistic)

| model | C | M | O | L | S | CA | I | N | W | mean N, W |
|---|---|---|---|---|---|---|---|---|---|---|
| ours_FLIP | 0.0* | 2.5* | 3.2* | 2.3* | 0.0* | 1.5* | 10.5 | 0.0 | 4.8 | 2.4 |
| ours_DINOv2 | 6.7* | 0.4* | 0.7* | 4.8* | 0.0* | 4.0* | 18.6 | 0.0 | 10.1 | 5.0 |
| flip_official_noC | 11.2 | 0.0* | 2.8* | 5.7 | 2.4 | 1.5* | 2.0* | 0.4 | 8.2 | 4.3 |
| flip_official_noM | 14.2* | 9.6 | 1.2* | 6.7 | 0.6 | 1.2* | 0.0* | 0.0 | 9.4 | 4.7 |
| flip_official_noI | 9.8* | 2.1* | 3.8* | 6.1 | 0.0 | 1.2* | 12.5 | 0.0 | 7.9 | 3.9 |
| flip_official_noO | 11.5* | 0.0* | 10.8 | 5.7 | 1.1 | 1.0* | 0.0* | 0.0 | 11.2 | 5.6 |
| mvpfas_noC | 8.8 | 0.0* | 3.8* | 6.1 | 0.0 | 14.4 | 0.0* | 0.8 | 6.4 | 3.6 |
| mvpfas_noM | 12.5* | 15.9 | 3.3* | 10.4 | 0.0 | 14.7 | 0.0* | 4.1 | 10.5 | 7.3 |
| mvpfas_noI | 7.0* | 4.6* | 1.6* | 10.7 | 0.0 | 14.6 | 4.6 | 0.4 | 6.7 | 3.5 |
| mvpfas_noO | 9.8* | 0.0* | 9.8 | 6.0 | 0.6 | 9.9 | 0.0* | 0.0 | 6.0 | 3.0 |
| MiniFASNet | 10.3~ | 17.6~ | 19.8~ | 17.2~ | 20.8~ | 24.5 | 10.0 | 0.0 | 6.4 | 3.2 |
| hairymax_bin | 19.7~ | 19.2~ | 27.4~ | 18.4~ | 20.9~ | 8.0* | 7.5 | 0.0 | 20.9 | 10.5 |
| hairymax_print-replay | 16.3~ | 17.2~ | 28.7~ | 20.3~ | 30.3~ | 7.3* | 14.3 | 3.3 | 19.8 | 11.5 |
| resnet18_celeba | 46.7~ | 17.2~ | 28.6~ | 22.5~ | 29.2~ | 10.7* | 30.0 | 5.0 | 16.1 | 10.5 |
| tinyvit_celeba | 43.0 | 54.4 | 44.4 | 49.9 | 46.5 | 44.8* | 36.1 | 20.2 | 42.1 | 31.2 |
| tinyvit_celeba_gray | 46.7 | 48.1 | 41.1 | 42.5 | 30.5 | 25.5* | 28.9 | 29.7 | 40.9 | 35.3 |

### HTER % at our rule: EER threshold of the pooled source-dev split (C, M, O, L, S, CA dev)

| model | C | M | O | L | S | CA | I | N | W | mean N, W |
|---|---|---|---|---|---|---|---|---|---|---|
| ours_FLIP | 0.8* | 2.9* | 2.7* | 3.1* | 0.0* | 2.2* | 11.5 | 6.0 | 7.1 | 6.5 |
| ours_DINOv2 | 5.8* | 0.4* | 0.9* | 6.0* | 0.0* | 3.7* | 16.2 | 0.0 | 13.5 | 6.8 |
| flip_official_noC | 9.7 | 1.2* | 3.0* | 7.5 | 4.0 | 1.8* | 7.0* | 6.0 | 14.5 | 10.3 |
| flip_official_noM | 5.0* | 27.9 | 2.8* | 7.7 | 5.1 | 1.5* | 2.8* | 0.0 | 14.8 | 7.4 |
| flip_official_noI | 6.0* | 3.8* | 6.2* | 5.9 | 0.6 | 5.1* | 18.5 | 0.4 | 6.9 | 3.6 |
| flip_official_noO | 5.7* | 2.5* | 10.7 | 7.4 | 4.0 | 1.9* | 0.5* | 0.0 | 10.4 | 5.2 |
| mvpfas_noC | 7.7 | 0.0* | 6.4* | 6.3 | 1.2 | 21.4 | 0.0* | 0.8 | 7.3 | 4.1 |
| mvpfas_noM | 5.0* | 13.3 | 4.6* | 9.3 | 0.0 | 17.6 | 0.0* | 2.1 | 8.2 | 5.2 |
| mvpfas_noI | 5.2* | 6.2* | 1.8* | 9.4 | 0.0 | 14.5 | 13.4 | 2.0 | 7.5 | 4.8 |
| mvpfas_noO | 5.7* | 1.2* | 14.0 | 11.3 | 5.7 | 16.5 | 0.0* | 2.0 | 5.0 | 3.5 |
| MiniFASNet | 19.7~ | 23.5~ | 33.6~ | 29.8~ | 27.6~ | 25.7 | 12.9 | 4.0 | 6.6 | 5.3 |
| hairymax_bin | 33.8~ | 23.5~ | 30.9~ | 30.2~ | 22.6~ | 10.3* | 14.2 | 2.0 | 20.0 | 11.0 |
| hairymax_print-replay | 35.5~ | 15.1~ | 29.6~ | 30.4~ | 37.6~ | 9.4* | 17.1 | 8.0 | 17.9 | 13.0 |
| resnet18_celeba | 45.0~ | 17.2~ | 34.5~ | 33.3~ | 29.0~ | 14.8* | 33.4 | 6.0 | 16.2 | 11.1 |
| tinyvit_celeba | 49.8 | 53.6 | 44.3 | 50.3 | 40.2 | 44.4* | 34.8 | 32.7 | 41.4 | 37.0 |
| tinyvit_celeba_gray | 48.8 | 53.9 | 43.9 | 42.5 | 36.9 | 25.9* | 37.5 | 28.8 | 43.7 | 36.3 |

### HTER % at the model's published threshold

| model | C | M | O | L | S | CA | I | N | W | mean N, W |
|---|---|---|---|---|---|---|---|---|---|---|
| ours_FLIP | 1.0* | 2.1* | 3.0* | 3.1* | 0.0* | 2.2* | 11.1 | 6.0 | 6.8 | 6.4 |
| ours_DINOv2 | 5.8* | 0.4* | 0.9* | 6.0* | 0.0* | 3.7* | 16.2 | 0.0 | 13.5 | 6.8 |
| flip_official_noC | 7.3 | 0.0* | 3.7* | 6.0 | 1.8 | 3.1* | 10.2* | 2.0 | 9.3 | 5.6 |
| flip_official_noM | 5.3* | 17.9 | 1.3* | 6.6 | 0.6 | 3.1* | 6.0* | 0.0 | 10.0 | 5.0 |
| flip_official_noI | 5.3* | 6.2* | 9.2* | 6.1 | 2.3 | 3.8* | 16.8 | 0.0 | 7.0 | 3.5 |
| flip_official_noO | 5.7* | 5.0* | 10.7 | 7.5 | 8.0 | 1.7* | 0.5* | 2.0 | 12.4 | 7.2 |
| mvpfas_noC | 6.2 | 1.2* | 4.8* | 7.7 | 0.0 | 42.6 | 0.0* | 4.0 | 7.3 | 5.7 |
| mvpfas_noM | 5.0* | 17.9 | 3.2* | 11.3 | 0.0 | 41.2 | 0.0* | 2.0 | 10.3 | 6.2 |
| mvpfas_noI | 5.7* | 11.2* | 3.9* | 15.0 | 2.8 | 47.1 | 26.9 | 4.0 | 11.0 | 7.5 |
| mvpfas_noO | 5.7* | 1.2* | 14.4 | 10.8 | 4.5 | 13.4 | 0.0* | 2.0 | 5.4 | 3.7 |
| MiniFASNet | 16.7~ | 22.2~ | 30.7~ | 30.8~ | 24.2~ | 26.3 | 14.6 | 4.0 | 6.4 | 5.2 |
| hairymax_bin | 28.0~ | 25.6~ | 28.7~ | 31.2~ | 24.2~ | 11.5* | 15.5 | 2.0 | 19.9 | 11.0 |
| hairymax_print-replay | 25.5~ | 16.8~ | 27.7~ | 33.0~ | 31.0~ | 11.5* | 16.1 | 3.7 | 20.1 | 11.9 |
| resnet18_celeba | 45.5~ | 18.0~ | 36.3~ | 32.3~ | 29.4~ | 14.1* | 32.4 | 10.0 | 17.1 | 13.5 |
| tinyvit_celeba | 38.8 | 47.4 | 49.0 | 46.7 | 44.7 | 45.8* | 55.2 | 25.5 | 41.6 | 33.6 |
| tinyvit_celeba_gray | 50.0 | 53.8 | 46.5 | 46.2 | 50.7 | 30.0* | 28.1 | 47.3 | 42.1 | 44.7 |

### Real faces accepted when at most 1 % of attacks are accepted (TPR@FPR=1 %)

| model | C | M | O | L | S | CA | I | N | W | mean N, W |
|---|---|---|---|---|---|---|---|---|---|---|
| ours_FLIP | 100.0* | 80.0* | 93.3* | 94.6* | 100.0* | 98.2* | 36.2 | 100.0 | 90.3 | 95.2 |
| ours_DINOv2 | 48.3* | 100.0* | 99.2* | 88.2* | 100.0* | 54.8* | 2.5 | 100.0 | 79.4 | 89.7 |
| flip_official_noC | 0.0 | 100.0* | 94.7* | 84.1 | 97.7 | 97.9* | 95.0* | 100.0 | 80.0 | 90.0 |
| flip_official_noM | 0.0* | 77.5 | 98.3* | 84.4 | 98.9 | 98.6* | 100.0* | 100.0 | 80.6 | 90.3 |
| flip_official_noI | 0.0* | 97.5* | 91.4* | 86.9 | 100.0 | 98.0* | 41.2 | 100.0 | 83.2 | 91.6 |
| flip_official_noO | 0.0* | 100.0* | 48.6 | 79.3 | 97.7 | 99.0* | 100.0* | 100.0 | 80.6 | 90.3 |
| mvpfas_noC | 23.3 | 100.0* | 86.4* | 82.2 | 100.0 | 1.5 | 100.0* | 96.0 | 87.1 | 91.5 |
| mvpfas_noM | 20.0* | 72.5 | 76.9* | 79.6 | 100.0 | 0.8 | 100.0* | 96.0 | 84.5 | 90.3 |
| mvpfas_noI | 23.3* | 92.5* | 97.5* | 81.2 | 100.0 | 1.8 | 82.5 | 100.0 | 83.2 | 91.6 |
| mvpfas_noO | 40.0* | 100.0* | 24.2 | 79.9 | 98.9 | 7.9 | 100.0* | 100.0 | 91.0 | 95.5 |
| MiniFASNet | 11.7~ | 55.0~ | 16.4~ | 26.1~ | 23.9~ | 16.8 | 61.3 | 100.0 | 90.3 | 95.2 |
| hairymax_bin | 8.3~ | 45.0~ | 7.8~ | 27.4~ | 23.9~ | 59.2* | 67.5 | 100.0 | 38.1 | 69.0 |
| hairymax_print-replay | 30.0~ | 32.5~ | 10.0~ | 30.6~ | 27.3~ | 71.0* | 26.2 | 92.0 | 23.2 | 57.6 |
| resnet18_celeba | 11.7~ | 35.0~ | 9.2~ | 1.6~ | 0.0~ | 11.6* | 7.5 | 96.0 | 26.5 | 61.2 |
| tinyvit_celeba | 0.0 | 0.0 | 0.3 | 1.9 | 1.1 | 2.0* | 5.0 | 16.0 | 3.2 | 9.6 |
| tinyvit_celeba_gray | 3.3 | 0.0 | 3.1 | 2.9 | 1.1 | 7.8* | 17.5 | 8.0 | 17.4 | 12.7 |

## Private real-world set (70 % test parts, 20 splits, mean ± std)

Main group, split by person/session; thresholds are fitted on the 30 % calibration part only. Every outside model got the stored 160x160 crop (`~`). Our two models use their stored scores (not re-scored).

| model | AUC | HTER, EER threshold from calibration | HTER at published threshold | attacks accepted at <= 5 % real rejected | real rejected at <= 5 % attacks accepted |
|---|---|---|---|---|---|
| ours_FLIP | 94.47 ± 0.30 | 10.34 ± 0.13 | 9.53 ± 0.37 | 13.76 ± 0.59 | 39.41 ± 6.83 |
| ours_DINOv2 | 94.43 ± 0.27 | 10.58 ± 0.21 | 12.19 ± 0.52 | 18.35 ± 1.15 | 31.07 ± 5.49 |
| flip_official_noC | 97.21 ± 0.16 | 7.54 ± 0.24 | 8.82 ± 0.33 | 10.12 ± 0.54 | 10.82 ± 1.34 |
| flip_official_noM | 97.47 ± 0.19 | 6.76 ± 0.21 | 7.77 ± 0.34 | 8.62 ± 0.42 | 10.24 ± 2.75 |
| flip_official_noI | 97.64 ± 0.17 | 5.99 ± 0.18 | 8.56 ± 0.31 | 6.73 ± 0.41 | 7.86 ± 1.72 |
| flip_official_noO | 97.27 ± 0.15 | 7.12 ± 0.14 | 7.47 ± 0.35 | 9.09 ± 0.47 | 12.44 ± 2.12 |
| mvpfas_noC | 96.29 ± 0.16 | 7.18 ± 0.22 | 8.07 ± 0.21 | 11.19 ± 0.40 | 11.60 ± 2.78 |
| mvpfas_noM | 95.74 ± 0.14 | 8.33 ± 0.38 | 8.87 ± 0.25 | 20.25 ± 1.16 | 11.60 ± 1.51 |
| mvpfas_noI | 93.97 ± 0.14 | 10.26 ± 0.48 | 9.78 ± 0.15 | 39.14 ± 1.61 | 16.09 ± 1.45 |
| mvpfas_noO | 95.78 ± 0.13 | 9.05 ± 0.14 | 8.91 ± 0.21 | 17.25 ± 0.90 | 16.41 ± 2.22 |
| MiniFASNet | 95.22 ± 0.20 | 10.67 ± 0.17 | 11.31 ± 0.32 | 16.69 ± 0.75 | 29.01 ± 5.31 |
| hairymax_bin | 85.39 ± 0.50 | 22.41 ± 0.31 | 22.54 ± 0.50 | 46.97 ± 0.96 | 64.67 ± 3.78 |
| hairymax_print-replay | 86.02 ± 0.46 | 22.40 ± 0.30 | 22.03 ± 0.46 | 45.23 ± 1.13 | 62.92 ± 4.67 |
| resnet18_celeba | 88.53 ± 0.50 | 17.83 ± 0.21 | 17.56 ± 0.39 | 30.76 ± 0.99 | 73.11 ± 5.48 |
| tinyvit_celeba | 67.88 ± 0.37 | 37.79 ± 0.20 | 34.41 ± 0.32 | 64.93 ± 0.88 | 93.10 ± 0.97 |
| tinyvit_celeba_gray | 72.28 ± 0.57 | 32.45 ± 0.27 | 46.57 ± 0.19 | 71.42 ± 1.27 | 88.94 ± 1.88 |
