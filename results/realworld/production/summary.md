# Production models: real-world accuracy and speed (2026-12-01)

Deployed artefacts: `deploy/FLIP/model.onnx` (FLIP-MCL CLIP ViT-B/16 image encoder, production seed 1, thr 0.583) and
`deploy/DINOv2/model.onnx` (DINOv2 ViT-B/14-reg4, production 3-seed soup, thr 0.832). Input 224x224 RGB face crop,
output P(real). Thresholds chosen on source dev; nothing tuned on the real-world set. Real-world set scored once.

## Accuracy, real-world set (main group: in-house real vs in-house attacks)
| model | HTER | APCER | BPCER | AUC | TPR@FPR1% | deepfake APCER | public APCER |
|---|---|---|---|---|---|---|---|
| FLIP (ONNX) | **9.48** | **12.61** | 6.35 | 94.47 | 8.45 | 100.00 | 23.33 |
| DINOv2 soup (ONNX) | 12.10 | 19.88 | **4.32** | 94.42 | 23.61 | 100.00 | 28.72 |
| ref: FLIP seed 1, PyTorch (2026-11-25) | 9.52 | 12.54 | 6.50 | 94.51 | 8.78 | 100.00 | 23.08 |
| ref: DINOv2 seed 2, PyTorch (2026-11-25) | 11.58 | 18.39 | 4.78 | 94.94 | 29.75 | 100.00 | 20.77 |

## Speed per face, batch 1 (median ms), Xeon E5-2697 v4 / RTX 4070 Ti SUPER
| model | ONNX CPU 4 thr | ONNX CPU 36 thr | PyTorch CPU 4 thr | ONNX CPU 4 thr incl. decode+resize | ONNX GPU b1 | ONNX GPU b64 |
|---|---|---|---|---|---|---|
| FLIP | 210 | 212 | 189 | 210 | 3.7 | 549 img/s |
| DINOv2 | 246 | 258 | 291 | 252 | 3.4 | 408 img/s |

Size: both ~86M parameters, ~330 MB fp32 ONNX. Details: accuracy.json, speed.json, scores_<model>.csv.
