"""Face liveness (anti-spoofing) on images and videos with an exported ONNX model. No PyTorch needed.

  python deploy/predict.py photo.jpg                       # one image
  python deploy/predict.py a.jpg b.png clip.mp4 folder/     # several inputs, folders are scanned
  python deploy/predict.py clip.mp4 --frames 16             # video: score 16 evenly spaced frames, average them
  python deploy/predict.py clip.mp4 --every 5               # video: score every 5th frame instead
  python deploy/predict.py face.jpg --no-detect             # input is already a face crop
  python deploy/predict.py clip.mp4 --json out.json --per-frame

Pipeline (the same as for the training data):
  1. find the largest face with YuNet (face_detection_yunet_2023mar.onnx, next to this file or in custom/assets);
  2. crop a square of 1.2 x the larger side of the face box, centred on it, black padding outside the image;
  3. resize to 224 x 224 (bicubic), RGB, scale to [0, 1], normalise with the mean/std in model.json;
  4. the model returns p_real = P(real face); decide "real" if p_real >= the threshold in model.json.
A video is decided on the mean p_real of its frames that contain a face (as in the evaluation).

Requirements: onnxruntime (or onnxruntime-gpu), opencv-python, numpy, pillow.
Use as a library:  from predict import Liveness;  lv = Liveness();  lv.predict_image(bgr)  /  lv.predict_video(path)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".webm", ".m4v"}


class Liveness:
    def __init__(self, model_dir=HERE / "FLIP_v2", detector=None,
                 device="cpu", threads=None, threshold=None, crop_scale=1.2, min_face_score=0.6):
        model_dir = Path(model_dir)
        if detector is None:  # next to this file (Hugging Face download) or in the repository's custom/assets
            cands = [HERE / "face_detection_yunet_2023mar.onnx", HERE.parent / "custom/assets/face_detection_yunet_2023mar.onnx"]
            detector = next((c for c in cands if c.exists()), cands[0])
        self.meta = json.loads((model_dir / "model.json").read_text())
        self.threshold = float(self.meta["threshold"] if threshold is None else threshold)
        self.mean = np.array(self.meta["input"]["mean"], np.float32).reshape(1, 1, 3)
        self.std = np.array(self.meta["input"]["std"], np.float32).reshape(1, 1, 3)
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        if device == "cuda" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"), so, providers=providers)
        self.input = self.sess.get_inputs()[0].name
        self.detector_path, self.min_face_score = str(detector), min_face_score
        self.det = self.new_detector()
        self.crop_scale = crop_scale

    # ------------------------------------------------------------------ face
    def new_detector(self):
        """A separate YuNet instance (one per thread: cv2 detectors are not thread-safe)."""
        return cv2.FaceDetectorYN.create(self.detector_path, "", (320, 320), self.min_face_score, 0.3, 5000)

    def detect(self, bgr, det=None):
        """(x, y, w, h, score) of the largest confident face, or None."""
        det = det or self.det
        h, w = bgr.shape[:2]
        s = 640 / max(h, w) if max(h, w) > 640 else 1.0      # detect on a downscaled copy
        small = cv2.resize(bgr, (round(w * s), round(h * s))) if s != 1.0 else bgr
        det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = det.detect(small)
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: r[2] * r[3] * r[-1])
        return tuple(float(v) / s for v in f[:4]) + (float(f[-1]),)

    def crop(self, bgr, box):
        """Square crop, side = crop_scale x max(w, h), black padding outside the image, 224 bicubic (RGB PIL)."""
        x, y, w, h = box[:4]
        cx, cy, side = x + w / 2, y + h / 2, max(w, h) * self.crop_scale
        l, t, s = int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(side))
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return img.crop((l, t, l + s, t + s)).resize((224, 224), Image.BICUBIC)

    # ------------------------------------------------------------------ model
    def _tensor(self, face_rgb):
        a = np.asarray(face_rgb.resize((224, 224), Image.BICUBIC), np.float32) / 255.0
        return ((a - self.mean) / self.std).transpose(2, 0, 1)

    def score_faces(self, faces_rgb, batch=16):
        """p_real for a list of 224x224 RGB PIL face crops."""
        out = []
        for i in range(0, len(faces_rgb), batch):
            x = np.stack([self._tensor(f) for f in faces_rgb[i:i + batch]]).astype(np.float32)
            out.append(self.sess.run(None, {self.input: x})[0])
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def _result(self, p, **extra):
        if p is None:
            return {"label": "no_face", "p_real": None, "threshold": self.threshold, **extra}
        return {"label": "real" if p >= self.threshold else "spoof", "p_real": round(float(p), 4),
                "threshold": round(self.threshold, 4), **extra}

    # ------------------------------------------------------------------ public API
    def predict_image(self, bgr, detect=True):
        """bgr: OpenCV image (H, W, 3, uint8). Returns {label, p_real, threshold, box}."""
        if not detect:
            face = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            return self._result(self.score_faces([face])[0], box=None)
        box = self.detect(bgr)
        if box is None:
            return self._result(None, box=None)
        return self._result(self.score_faces([self.crop(bgr, box)])[0], box=[round(v, 1) for v in box[:4]],
                            face_score=round(box[4], 3))

    def predict_video(self, path, frames=16, every=None, detect=True, per_frame=False):
        """Score `frames` evenly spaced frames (or every `every`-th frame) and decide on their mean p_real."""
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise IOError(f"cannot open video: {path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if every:
            want = None
        elif total > 0:
            want = set(np.linspace(0, total - 1, min(frames, total)).round().astype(int).tolist())
        else:
            want = None
            every = 1        # unknown length: read all frames, subsample below
        faces, idx, boxes, i = [], [], [], -1
        while True:
            ok, fr = cap.read()  # sequential read: frame seeking is unreliable for many codecs
            if not ok:
                break
            i += 1
            if (want is not None and i not in want) or (want is None and i % every):
                continue
            if detect:
                box = self.detect(fr)
                if box is None:
                    continue
                faces.append(self.crop(fr, box))
                boxes.append([round(v, 1) for v in box[:4]])
            else:
                faces.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                boxes.append(None)
            idx.append(i)
            if want is not None and len(want) and i >= max(want):
                break
        cap.release()
        if total <= 0 and not every and len(faces) > frames:   # unknown length: keep `frames` evenly spaced
            keep = np.linspace(0, len(faces) - 1, frames).round().astype(int)
            faces, idx, boxes = [faces[k] for k in keep], [idx[k] for k in keep], [boxes[k] for k in keep]
        p = self.score_faces(faces)
        res = self._result(float(p.mean()) if len(p) else None, frames_scored=int(len(p)),
                           frames_in_video=total if total > 0 else i + 1)
        if len(p):
            res["p_real_min"], res["p_real_max"] = round(float(p.min()), 4), round(float(p.max()), 4)
            res["frames_real_share"] = round(float((p >= self.threshold).mean()), 3)
        if per_frame:
            res["per_frame"] = [{"frame": f, "p_real": round(float(s), 4), "box": b} for f, s, b in zip(idx, p, boxes)]
        return res


def expand(inputs):
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_EXT | VIDEO_EXT)
        else:
            yield p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="image files, video files or folders")
    ap.add_argument("--model", default=str(HERE / "FLIP_v2"), help="folder with model.onnx + model.json")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for the model")
    ap.add_argument("--threshold", type=float, default=None, help="override the threshold in model.json")
    ap.add_argument("--frames", type=int, default=16, help="video: number of evenly spaced frames to score")
    ap.add_argument("--every", type=int, default=None, help="video: score every N-th frame instead of --frames")
    ap.add_argument("--no-detect", action="store_true", help="inputs are already face crops")
    ap.add_argument("--per-frame", action="store_true", help="video: include each scored frame in the output")
    ap.add_argument("--json", help="also write all results to this JSON file")
    a = ap.parse_args()

    lv = Liveness(a.model, device=a.device, threads=a.threads, threshold=a.threshold)
    results = []
    for p in expand(a.inputs):
        ext = p.suffix.lower()
        try:
            if ext in VIDEO_EXT:
                r = {"file": str(p), "type": "video",
                     **lv.predict_video(p, a.frames, a.every, not a.no_detect, a.per_frame)}
            elif ext in IMAGE_EXT:
                bgr = cv2.imread(str(p))
                if bgr is None:
                    raise IOError("cannot read image")
                r = {"file": str(p), "type": "image", **lv.predict_image(bgr, not a.no_detect)}
            else:
                r = {"file": str(p), "type": "unknown", "error": f"unsupported file type: {ext}"}
        except Exception as e:  # keep going on bad files
            r = {"file": str(p), "error": str(e)}
        results.append(r)
        if "error" in r:
            print(f"{p}: ERROR {r['error']}")
        else:
            pr = "-" if r["p_real"] is None else f"{r['p_real']:.3f}"
            extra = f"  ({r['frames_scored']} frames)" if r.get("type") == "video" else ""
            print(f"{p}: {r['label']:7s} p_real {pr}{extra}")
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1))
    return 0 if all("error" not in r for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
