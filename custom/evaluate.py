"""Video-level evaluation + FAS metrics (label 1 = real/bona fide, score = P(real))."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve


@torch.no_grad()
def predict(model, loader, device="cuda", amp=True, should_stop=None):
    """Return per-video DataFrame: video_idx, label, score (mean P(real) over frames), n_frames.
    should_stop(): optional callable; when it returns True the loop raises checkpoint.Interrupted."""
    model.eval()
    probs, labels, vids = [], [], []
    for x, y, v in loader:
        if should_stop is not None and should_stop():
            from custom.checkpoint import Interrupted
            raise Interrupted()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model.forward_eval(x.to(device, non_blocking=True))
        probs.append(F.softmax(logits.float(), 1)[:, 1].cpu())
        labels.append(y)
        vids.append(v)
    df = pd.DataFrame(dict(video_idx=torch.cat(vids).numpy(), label=torch.cat(labels).numpy(),
                           score=torch.cat(probs).numpy()))
    out = df.groupby("video_idx").agg(label=("label", "mean"), score=("score", "mean"),
                                      n_frames=("score", "size")).reset_index()
    out["label"] = out.label.round().astype(int)
    return out


def eer_threshold(scores, labels):
    """Threshold at the equal error rate (where FPR == FNR), plus the EER."""
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float(min(thr[i], 1.0)), float((fpr[i] + fnr[i]) / 2)


def at_threshold(scores, labels, thr):
    scores, labels = np.asarray(scores), np.asarray(labels)
    pred_real = scores >= thr
    spoof, real = labels == 0, labels == 1
    apcer = float(pred_real[spoof].mean()) if spoof.any() else float("nan")   # attacks accepted
    bpcer = float((~pred_real[real]).mean()) if real.any() else float("nan")  # bona fide rejected
    acc = float((pred_real == real).mean())
    return dict(APCER=apcer, BPCER=bpcer, ACER=float(np.nanmean([apcer, bpcer])), ACC=acc)


def compute_metrics(scores, labels, dev_thr=None):
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    m = dict(n_videos=len(labels), n_real=int((labels == 1).sum()), n_spoof=int((labels == 0).sum()))
    both = m["n_real"] > 0 and m["n_spoof"] > 0
    if both:
        m["AUC"] = float(roc_auc_score(labels, scores))
        thr_eer, eer = eer_threshold(scores, labels)
        m["EER"] = eer
        m["thr_eer"] = thr_eer
        m["HTER_eerthr"] = at_threshold(scores, labels, thr_eer)["ACER"]  # paper protocol (optimistic)
        fpr, tpr, _ = roc_curve(labels, scores)
        ok = tpr[fpr <= 0.01]
        m["TPR@FPR1"] = float(ok[-1]) if len(ok) else 0.0
    if dev_thr is not None:
        r = at_threshold(scores, labels, dev_thr)
        m.update(r)
        m["HTER_devthr"] = r["ACER"]                                       # honest number
        m["thr_dev"] = float(dev_thr)
    return m


def plot_roc_hist(scores, labels, title, path, dev_thr=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores, labels = np.asarray(scores), np.asarray(labels)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    if (labels == 0).any() and (labels == 1).any():
        fpr, tpr, _ = roc_curve(labels, scores)
        ax[0].plot(fpr, tpr)
        ax[0].plot([0, 1], [0, 1], "--", color="gray", lw=0.8)
        ax[0].set_xscale("symlog", linthresh=0.01)
    ax[0].set(xlabel="APCER (spoof accepted)", ylabel="1 - BPCER (real accepted)", title=f"ROC {title}")
    bins = np.linspace(0, 1, 41)
    ax[1].hist(scores[labels == 1], bins, alpha=0.6, label="real")
    ax[1].hist(scores[labels == 0], bins, alpha=0.6, label="spoof")
    if dev_thr is not None:
        ax[1].axvline(dev_thr, color="k", ls="--", label=f"dev thr {dev_thr:.3f}")
    ax[1].set(xlabel="P(real)", ylabel="videos", title="score histogram")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
