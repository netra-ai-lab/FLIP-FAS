# Face liveness models (ONNX)

| folder | model | threshold | status |
|---|---|---|---|
| `FLIP_v2/` | FLIP-MCL CLIP ViT-B/16, full precision, 1,500 steps, average of 3 seeds (`runs/Production/production_fp32_i1500_soup_a100`) | 0.795 | newest, best fully-own model |
| `FLIP/` | FLIP-MCL CLIP ViT-B/16, fp16 recipe, seed 1 | 0.583 | previous |
| `DINOv2/` | DINOv2 ViT-B/14-reg4, 3-seed average | 0.832 | previous |

`model.json` in each folder has the threshold, input format, parity check and the SHA-256 of the source checkpoint.

## Use

Needs `onnxruntime` (or `onnxruntime-gpu`), `opencv-python`, `numpy`, `pillow`. No PyTorch.

```bash
python deploy/predict.py photo.jpg                     # image: real / spoof / no_face + p_real
python deploy/predict.py clip.mp4                      # video: 16 evenly spaced frames, mean p_real
python deploy/predict.py clip.mp4 --every 5            # video: every 5th frame
python deploy/predict.py folder/ --json results.json   # all images and videos in a folder
python deploy/predict.py face.jpg --no-detect          # input is already a face crop
python deploy/predict.py clip.mp4 --per-frame --device cuda
python deploy/predict.py x.jpg --model deploy/FLIP     # another model folder
```

```python
import sys; sys.path.insert(0, "deploy")
from predict import Liveness
lv = Liveness()                          # deploy/FLIP_v2, CPU
lv.predict_image(cv2.imread("a.jpg"))    # {'label': 'real', 'p_real': 0.97, 'threshold': 0.795, 'box': [...], ...}
lv.predict_video("clip.mp4", frames=16)  # {'label': ..., 'p_real': mean, 'frames_scored': 16, ...}
```

Pipeline: YuNet face detector (`face_detection_yunet_2023mar.onnx`, largest face) -> square crop of
1.2 x the larger side of the face box, black padding outside the image -> 224 x 224 bicubic, RGB, ImageNet
mean/std -> `p_real`. Real if `p_real >= threshold`. A video is decided on the mean `p_real` of the frames
with a face; `no_face` if none has one.

Checked on 2026-12-14: the predictor matches the training pipeline (max difference 0.00005 on 200 public test
crops; 0.0 on Replay-Attack frames once the same JPEG step as the stored crops is applied). CPU, 8 threads:
about 6 s for a 16-frame video including decoding and detection.

## Web app for testing

```bash
../.venv/bin/python deploy/webapp/app.py                  # then open http://127.0.0.1:8000
../.venv/bin/python deploy/webapp/app.py --device cuda    # faster (uses GPU 0)
```

Upload images and videos (drag and drop, several at once) or use the webcam (live score, plus a
"Check for 3 seconds" button that decides on the average like a video). Switch model and move the
threshold in the header; all results are relabelled at once. Listens on this computer only; uploads and
webcam frames are scored in memory and not stored.

### Evaluate a folder

The "Evaluate a folder" tab takes a folder path on this computer and scores every image and video in it.
Labels come from folder names: the first folder below the pasted path named like `real`, `live`, `genuine`,
`bonafide` or `true` marks real faces, and one named like `fake`, `spoof`, `attack`, `print`, `replay`, `mask`,
`photo` or `screen` marks attacks (word lists: `REAL_WORDS` / `ATTACK_WORDS` in `webapp/app.py`). That folder
and the one below it form the group in the breakdown (e.g. `fake/print`).

It shows HTER, APCER, BPCER, accuracy, AUC, EER, ISO ACER (worst attack group), the ROC curve, the score
distribution, the confusion matrix, operating points (real accepted at 10 % ... 0.1 % attacks accepted), a
per-group table and the worst errors with thumbnails, and can download per-file scores (CSV) and the metrics
(JSON). Every number follows the threshold slider. Tick "already face crops" for folders of face crops.
Speed on the GPU: about 100 images per second, or 0.7 s per video at 8 frames.
