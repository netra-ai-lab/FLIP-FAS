"""Local web app to try the liveness models on images, videos and the webcam.

  ../.venv/bin/python deploy/webapp/app.py                 # http://127.0.0.1:8000, CPU
  ../.venv/bin/python deploy/webapp/app.py --device cuda   # faster
  ../.venv/bin/python deploy/webapp/app.py --port 8080

Listens on 127.0.0.1 only (this machine). Uploaded files are processed in memory or in a temporary file that
is deleted right after scoring; nothing is stored.
"""
import argparse
import base64
import io
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

HERE = Path(__file__).resolve().parent
DEPLOY = HERE.parent
sys.path.insert(0, str(DEPLOY))
from predict import IMAGE_EXT, VIDEO_EXT, Liveness  # noqa: E402

app = FastAPI(title="Liveness test")
CFG = {"device": "cpu", "threads": None}
_models, _lock = {}, threading.Lock()


def model_dirs():
    return sorted(p.parent.name for p in DEPLOY.glob("*/model.onnx"))


def get(name):
    if name not in model_dirs():
        raise HTTPException(404, f"unknown model {name}")
    with _lock:
        if name not in _models:
            _models[name] = Liveness(DEPLOY / name, device=CFG["device"], threads=CFG["threads"])
        return _models[name]


def thumb(face_rgb, size=160):
    b = io.BytesIO()
    face_rgb.resize((size, size)).save(b, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def score_bgr(lv, bgr):
    t0 = time.perf_counter()
    box = lv.detect(bgr)
    if box is None:
        return {"label": "no_face", "p_real": None, "box": None, "ms": round(1000 * (time.perf_counter() - t0))}
    face = lv.crop(bgr, box)
    p = float(lv.score_faces([face])[0])
    return {"label": "real" if p >= lv.threshold else "spoof", "p_real": round(p, 4),
            "box": [round(v, 1) for v in box[:4]], "face_score": round(box[4], 3), "face": thumb(face),
            "width": bgr.shape[1], "height": bgr.shape[0], "ms": round(1000 * (time.perf_counter() - t0))}


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/api/models")
def models():
    out = []
    for n in model_dirs():
        m = json.loads((DEPLOY / n / "model.json").read_text())
        out.append({"name": n, "threshold": m["threshold"], "arch": m.get("arch"), "source": m.get("source_run")})
    return {"models": out, "default": "FLIP_v2" if "FLIP_v2" in model_dirs() else out[0]["name"],
            "device": CFG["device"]}


@app.post("/api/image")
async def image(file: UploadFile = File(...), model: str = Form("FLIP_v2")):
    lv = get(model)
    bgr = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "cannot read the image")
    return {"type": "image", "name": file.filename, "threshold": lv.threshold, **score_bgr(lv, bgr)}


@app.post("/api/video")
async def video(file: UploadFile = File(...), model: str = Form("FLIP_v2"), frames: int = Form(16)):
    lv = get(model)
    ext = Path(file.filename or "v.mp4").suffix.lower() or ".mp4"
    fd, tmp = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(await file.read())
        t0 = time.perf_counter()
        cap = cv2.VideoCapture(tmp)
        if not cap.isOpened():
            raise HTTPException(400, "cannot read the video")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = max(1, min(int(frames), 64))
        want = set(np.linspace(0, max(total - 1, 0), min(frames, max(total, 1))).round().astype(int).tolist()) \
            if total > 0 else None
        rows, i = [], -1
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            i += 1
            if want is not None and i not in want:
                continue
            if want is None and i % 5:      # unknown length: every 5th frame
                continue
            box = lv.detect(fr)
            if box is None:
                rows.append({"frame": i, "p_real": None})
                continue
            face = lv.crop(fr, box)
            rows.append({"frame": i, "p_real": round(float(lv.score_faces([face])[0]), 4), "face": face})
            if want is not None and i >= max(want):
                break
        cap.release()
    finally:
        os.unlink(tmp)
    ps = [r["p_real"] for r in rows if r["p_real"] is not None]
    p = float(np.mean(ps)) if ps else None
    with_face = [r for r in rows if r["p_real"] is not None]
    shown = [with_face[k] for k in sorted(set(np.linspace(0, len(with_face) - 1, min(6, len(with_face)))
                                               .round().astype(int).tolist()))] if with_face else []
    return {"type": "video", "name": file.filename, "threshold": lv.threshold,
            "label": "no_face" if p is None else ("real" if p >= lv.threshold else "spoof"),
            "p_real": None if p is None else round(p, 4), "frames_scored": len(ps), "frames_sampled": len(rows),
            "frames_in_video": total if total > 0 else i + 1, "fps": round(fps, 1),
            "per_frame": [{"frame": r["frame"], "t": round(r["frame"] / fps, 2) if fps else None,
                           "p_real": r["p_real"]} for r in rows],
            "faces": [{"frame": r["frame"], "p_real": r["p_real"], "img": thumb(r["face"], 120)} for r in shown],
            "ms": round(1000 * (time.perf_counter() - t0))}


@app.post("/api/frame")
async def frame(file: UploadFile = File(...), model: str = Form("FLIP_v2")):
    """One webcam frame (JPEG from the browser)."""
    lv = get(model)
    bgr = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "bad frame")
    r = score_bgr(lv, bgr)
    r.pop("face", None)
    return JSONResponse({"threshold": lv.threshold, **r})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    CFG.update(device=a.device, threads=a.threads)
    print(f"Liveness test app: http://{a.host}:{a.port}  (models: {', '.join(model_dirs())}; {a.device})", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
