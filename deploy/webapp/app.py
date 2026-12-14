"""Local web app to try the liveness models on images, videos and the webcam.

  ../.venv/bin/python deploy/webapp/app.py                 # http://127.0.0.1:8000, CPU
  ../.venv/bin/python deploy/webapp/app.py --device cuda   # faster
  ../.venv/bin/python deploy/webapp/app.py --port 8080

Listens on 127.0.0.1 only (this machine). Uploaded files are processed in memory or in a temporary file that
is deleted right after scoring; nothing is stored. The "Evaluate a folder" tab reads a folder on this computer,
takes each file's label from its folder names (real/..., fake/..., see REAL_WORDS / ATTACK_WORDS) and computes
the metrics in the browser; results stay in memory until the next evaluation.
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
from PIL import Image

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


# ---------------------------------------------------------------------------------------------- folder evaluation
# Labels come from folder names: the top-most folder (below the pasted path) whose name is a real or an attack
# word decides the label, and that folder plus the next one form the group, e.g. fake/print, real/office.
REAL_WORDS = {"real", "live", "living", "genuine", "bonafide", "bona-fide", "bona_fide", "true", "client", "pos",
              "positive", "human", "authentic", "real_video", "real_videos", "real_images", "live_video"}
ATTACK_WORDS = {"fake", "spoof", "spoofs", "spoofing", "attack", "attacks", "false", "print", "prints", "replay",
                "replays", "mask", "masks", "photo", "screen", "neg", "negative", "imposter", "impostor", "deepfake",
                "fake_video", "fake_videos", "fake_images", "spoof_video", "presentation_attack", "pa"}
JOBS, JOBS_LOCK = {}, threading.Lock()


def label_of(rel_parts):
    for k, part in enumerate(rel_parts[:-1]):
        w = part.lower().replace(" ", "_")
        if w in REAL_WORDS or w.rstrip("s") in REAL_WORDS:
            return 1, "/".join(rel_parts[k:min(k + 2, len(rel_parts) - 1)])
        if w in ATTACK_WORDS or w.rstrip("s") in ATTACK_WORDS:
            return 0, "/".join(rel_parts[k:min(k + 2, len(rel_parts) - 1)])
    return None, (rel_parts[0] if len(rel_parts) > 1 else "(top folder)")


def scan(root, limit):
    files = []
    for p in sorted(root.rglob("*")):
        ext = p.suffix.lower()
        if p.is_file() and (ext in IMAGE_EXT or ext in VIDEO_EXT) and not any(x.startswith(".") for x in p.parts):
            rel = p.relative_to(root).parts
            lab, grp = label_of(rel)
            files.append({"path": str(p), "rel": "/".join(rel), "type": "video" if ext in VIDEO_EXT else "image",
                          "label": lab, "group": grp})
            if limit and len(files) >= limit:
                break
    return files


def run_eval(job):
    lv, files, frames, crops = job["lv"], job["files"], job["frames"], job["crops"]
    local = threading.local()

    def faces_of(f):
        """-> (list of 224 RGB PIL faces, frames looked at, error)"""
        det = getattr(local, "det", None)
        if det is None:
            det = local.det = lv.new_detector()
        if f["type"] == "image":
            bgr = cv2.imread(f["path"])
            if bgr is None:
                return [], 0, "cannot read"
            if crops:
                return [Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))], 1, None
            box = lv.detect(bgr, det)
            return ([lv.crop(bgr, box)] if box else []), 1, None
        cap = cv2.VideoCapture(f["path"])
        if not cap.isOpened():
            return [], 0, "cannot read"
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        want = set(np.linspace(0, max(total - 1, 0), min(frames, max(total, 1))).round().astype(int).tolist()) \
            if total > 0 else None
        out, i, seen = [], -1, 0
        while True:
            if not cap.grab():                 # grab() skips the colour conversion of frames we do not use
                break
            i += 1
            if (want is not None and i not in want) or (want is None and i % 5):
                continue
            ok, fr = cap.retrieve()
            if not ok:
                continue
            seen += 1
            if crops:
                out.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
            else:
                box = lv.detect(fr, det)
                if box:
                    out.append(lv.crop(fr, box))
            if want is not None and i >= max(want):
                break
        cap.release()
        return out, seen, None

    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    def counted(f):
        r = faces_of(f)
        with JOBS_LOCK:
            job["read"] += 1
            job["elapsed"] = time.time() - t0
        return r

    job["read"] = 0
    with ThreadPoolExecutor(job["workers"]) as ex:
        chunk = 64 if all(f["type"] == "image" for f in files) else 16
        for s0 in range(0, len(files), chunk):
            if job["cancel"]:
                job["state"] = "cancelled"
                return
            part = files[s0:s0 + chunk]
            got = list(ex.map(counted, part))
            flat = [fc for fs, _, _ in got for fc in fs]
            ps = lv.score_faces(flat, batch=32) if flat else np.zeros(0)
            k = 0
            for f, (fs, seen, err) in zip(part, got):
                n = len(fs)
                f["p_real"] = round(float(ps[k:k + n].mean()), 5) if n else None
                f["frames"] = n if f["type"] == "video" else None
                f["frames_seen"] = seen if f["type"] == "video" else None
                f["status"] = err or ("ok" if n else "no_face")
                k += n
            job["done"] = s0 + len(part)
            job["elapsed"] = time.time() - t0
    job["state"] = "done"
    job["elapsed"] = time.time() - t0


@app.post("/api/eval/start")
async def eval_start(path: str = Form(...), model: str = Form("FLIP_v2"), frames: int = Form(8),
                     crops: bool = Form(False), limit: int = Form(0)):
    root = Path(path.strip().strip('"').strip("'")).expanduser()
    if not root.is_dir():
        raise HTTPException(400, f"not a folder on this computer: {root}")
    lv = get(model)
    files = scan(root, max(0, int(limit)))
    if not files:
        raise HTTPException(400, "no images or videos found in this folder")
    jid = base64.urlsafe_b64encode(os.urandom(6)).decode()
    job = {"id": jid, "root": str(root), "model": model, "threshold": lv.threshold, "frames": max(1, min(int(frames), 64)),
           "crops": bool(crops), "files": files, "done": 0, "state": "running", "cancel": False, "elapsed": 0.0,
           "lv": lv, "workers": min(16, os.cpu_count() or 4), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with JOBS_LOCK:
        for j in JOBS.values():            # one evaluation at a time
            j["cancel"] = True
        JOBS.clear()
        JOBS[jid] = job
    threading.Thread(target=lambda: _guard(job), daemon=True).start()
    n_lab = sum(f["label"] is not None for f in files)
    return {"id": jid, "total": len(files), "labelled": n_lab,
            "real": sum(f["label"] == 1 for f in files), "attack": sum(f["label"] == 0 for f in files)}


def _guard(job):
    try:
        run_eval(job)
    except Exception as e:  # report instead of dying silently
        job["state"], job["error"] = "error", repr(e)[:500]


@app.get("/api/eval/status/{jid}")
def eval_status(jid: str, results: int = 0):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404, "unknown evaluation")
    out = {k: job[k] for k in ("id", "root", "model", "threshold", "frames", "crops", "done", "state", "elapsed",
                               "started")}
    out["total"], out["error"] = len(job["files"]), job.get("error")
    out["done"] = max(out["done"], job.get("read", 0) - 1) if job["state"] == "running" else out["done"]
    if results:
        out["files"] = [{k: f.get(k) for k in ("rel", "type", "label", "group", "p_real", "frames", "frames_seen",
                                               "status")} for f in job["files"]]
    return out


@app.post("/api/eval/cancel/{jid}")
def eval_cancel(jid: str):
    if jid in JOBS:
        JOBS[jid]["cancel"] = True
    return {"ok": True}


@app.get("/api/eval/file/{jid}/{idx}")
def eval_file(jid: str, idx: int):
    """Thumbnail of one evaluated image (only files of this evaluation can be read)."""
    job = JOBS.get(jid)
    if not job or not 0 <= idx < len(job["files"]):
        raise HTTPException(404)
    f = job["files"][idx]
    if f["type"] == "image":
        bgr = cv2.imread(f["path"])
    else:
        cap = cv2.VideoCapture(f["path"])
        ok, bgr = cap.read()
        cap.release()
        bgr = bgr if ok else None
    if bgr is None:
        raise HTTPException(404)
    h, w = bgr.shape[:2]
    s = 200 / max(h, w)
    ok, buf = cv2.imencode(".jpg", cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s)))))
    from fastapi.responses import Response
    return Response(buf.tobytes(), media_type="image/jpeg")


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
