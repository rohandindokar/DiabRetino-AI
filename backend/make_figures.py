"""
Flagship-focused evaluation figures for DiabRetino.

INFERENCES ONLY - no retraining. Loads the trained flagship checkpoint
(weights/hybrid_vit_cnn.pth), runs it over the held-out validation split
(plain single-view inference, exactly as regen_report.py measured the 74.6%
number, so the figures cross-check against the saved report), and renders:

  01  training curve   (from the checkpoint's stored epoch history)
  02  confusion matrix
  03  per-class P/R/F1
  04  ROC curves + AUC
  05  reference sample outputs with Grad-CAM overlays
  06  class distribution

Run: python make_figures.py   ->   reports/figures/*.png
"""
import sys
import json
import base64
import io
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms
from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_recall_fscore_support, roc_curve, auc)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.models.architectures import build_model
from app.models.preprocessing import NORM_MEAN, NORM_STD, preprocess_image
from app.models.gradcam import generate_attention_artifacts
import train as _train

TRAIN_CSV, TRAIN_IMAGES = _train.TRAIN_CSV, _train.TRAIN_IMAGES
WEIGHTS_DIR, REPORTS_DIR = _train.WEIGHTS_DIR, _train.REPORTS_DIR
CLASS_NAMES, NUM_CLASSES = _train.CLASS_NAMES, _train.NUM_CLASSES
stratified_split, get_device = _train.stratified_split, _train.get_device

FIG = REPORTS_DIR / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.25,
                    "font.size": 10, "axes.spines.top": False,
                    "axes.spines.right": False})
CLASS_COLORS = ["#10b981", "#eab308", "#f97316", "#ef4444", "#a855f7"]


def short_label(c):
    return {"No_DR": "NoDR", "Mild": "Mild", "Moderate": "Mod",
            "Severe": "Sev", "Proliferate_DR": "PrDR"}.get(c, c[:3])


def load_flagship(device):
    m = build_model("hybrid_vit_cnn", num_classes=NUM_CLASSES,
                   pretrained=False).to(device)
    wrapper = torch.load(WEIGHTS_DIR / "hybrid_vit_cnn.pth",
                         map_location=device, weights_only=False)
    st = wrapper["state_dict"] if "state_dict" in wrapper else wrapper
    m.load_state_dict(st, strict=False)
    m.eval()
    return m, wrapper   # keep the wrapper so the training history is available


def main():
    device = get_device()
    df = pd.read_csv(TRAIN_CSV)
    _, val_df = stratified_split(df, val_frac=0.2)
    model, state = load_flagship(device)
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])

    # ---- plain single-view inference over the held-out val (matches regen) ----
    imgs, pils, labels = [], [], []
    for _, row in val_df.iterrows():
        p = TRAIN_IMAGES / f"{row['id_code']}.png"
        if not p.exists():
            p = TRAIN_IMAGES / f"{row['id_code']}.jpg"
        if not p.exists():
            continue
        pil = Image.open(p).convert("RGB")
        pils.append(pil)
        imgs.append(tfm(pil))
        labels.append(int(row["diagnosis"]))
    tensor = torch.stack(imgs).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), 1).cpu().numpy()
    y_true = np.array(labels)
    y_pred = probs.argmax(1)
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1s, _sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)),
        average=None, zero_division=0)
    prf = (prec, rec, f1s)
    f1_macro = float(np.mean(f1s))
    print(f"FLAGSHIP live eval (plain inference): acc={acc:.4f} "
          f"macroF1={f1_macro:.4f}  [n={len(y_true)}]")

    # ---- Figure 01: training curve (from stored history) ----
    history = state.get("history", {})
    if history.get("val_acc"):
        fig, ax = plt.subplots(figsize=(7.2, 4))
        xs = range(1, len(history["val_acc"]) + 1)
        ax.plot(xs, history["val_acc"], color=CLASS_COLORS[0], lw=2.2,
                marker="o", ms=4, label="held-out val accuracy")
        ax.fill_between(xs, 0, history["val_acc"], alpha=0.12, color=CLASS_COLORS[0])
        ax.set_xlabel("Epoch"); ax.set_ylabel("Validation accuracy")
        ax.set_title("Flagship training progress")
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(FIG / "01_training_curve.png"); plt.close(fig)
        print("[+] 01_training_curve.png")

    # ---- Figure 02: confusion matrix ----
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
    ax.set_xticks(range(5), [short_label(c) for c in CLASS_NAMES], fontsize=9)
    ax.set_yticks(range(5), [short_label(c) for c in CLASS_NAMES], fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix (held-out, n={len(y_true)})\n"
                 f"accuracy {acc*100:.1f}%  ·  macro F1 {f1_macro*100:.1f}%",
                 fontweight="bold")
    tot = cm.sum()
    for i in range(5):
        for j in range(5):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > tot * 0.45 else "#111827",
                        fontsize=10, fontweight="bold")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(FIG / "02_confusion_matrix.png"); plt.close(fig)
    print("[+] 02_confusion_matrix.png")

    # ---- Figure 03: per-class P/R/F1 ----
    fig, ax = plt.subplots(figsize=(7.2, 4))
    x = np.arange(5); w = 0.26
    ax.bar(x - w, prf[0], w, label="Precision", color="#38bdf8")
    ax.bar(x, prf[1], w, label="Recall", color="#a855f7")
    ax.bar(x + w, prf[2], w, label="F1 score", color="#10b981")
    ax.axhline(acc, color="#eab308", ls="--", lw=1.2,
               label=f"Overall accuracy {acc*100:.1f}%")
    for i, (p, r, f) in enumerate(zip(prf[0], prf[1], prf[2])):
        ax.text(i - w, p + 1, f"{p*100:.0f}", ha="center", fontsize=8, color="#0284c7")
        ax.text(i, r + 1, f"{r*100:.0f}", ha="center", fontsize=8, color="#9333ea")
        ax.text(i + w, f + 1, f"{f*100:.0f}", ha="center", fontsize=8, color="#059669")
    ax.set_xticks(x, [short_label(c) for c in CLASS_NAMES])
    ax.set_ylim(0, 1.12); ax.set_ylabel("%")
    ax.set_title("Per-class performance (held-out validation)")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "03_per_class_prf.png"); plt.close(fig)
    print("[+] 03_per_class_prf.png")

    # ---- Figure 04: ROC curves (one-vs-rest) ----
    aucs = []
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for c in range(NUM_CLASSES):
        fpr, tpr, _ = roc_curve((y_true == c).astype(int), probs[:, c])
        a = auc(fpr, tpr); aucs.append(a)
        ax.plot(fpr, tpr, color=CLASS_COLORS[c], lw=2,
                label=f"{CLASS_NAMES[c].replace('_', ' ')}  AUC={a:.3f}")
    ax.plot([0, 1], [0, 1], color="#6b7280", ls="--", lw=1, label="Chance")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves (one-vs-rest) - macro AUC = {np.mean(aucs):.3f}")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "04_roc_curves.png"); plt.close(fig)
    print("[+] 04_roc_curves.png")

    # ---- Figure 05: reference sample outputs with Grad-CAM overlays ----
    sdir = REPORTS_DIR.parent / "app" / "samples"
    samples = [
        ("stage_0_no_dr.png", 0, "No DR - normal"),
        ("stage_1_mild.png", 1, "Mild - microaneurysms"),
        ("stage_2_moderate.png", 2, "Moderate - exudates"),
        ("stage_3_severe.png", 3, "Severe - blot hemorrhages"),
        ("stage_4_proliferative.png", 4, "Proliferative - neovascularization"),
    ]
    tfm_single = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.4))
    fig.patch.set_facecolor("#0b1220")
    for i, (fn, expected, label) in enumerate(samples):
        p = sdir / fn
        pil = Image.open(p).convert("RGB")
        with torch.no_grad():
            sp = torch.softmax(model(tfm_single(pil).unsqueeze(0).to(device)), 1)[0].cpu().numpy()
        pred = int(np.argmax(sp))
        arts = generate_attention_artifacts(model, model.get_last_conv_layer(),
                                             tfm_single(pil).unsqueeze(0).to(device),
                                             pil, pred)
        overlay = Image.open(io.BytesIO(
            base64.b64decode(arts["overlay_base64"].split(",", 1)[1])))
        axes[0, i].imshow(pil.resize((380, 380)))
        axes[0, i].set_title(f"{label}\nactual={expected}  pred={pred}",
                             color="white", fontsize=9, pad=4)
        axes[1, i].imshow(overlay)
        axes[1, i].set_title(f"{sp[pred]*100:.0f}% conf - attention",
                              color="white", fontsize=9, pad=4)
        for axc in (axes[0, i], axes[1, i]):
            axc.set_facecolor("#111827"); axc.axis("off")
    axes[0, 0].set_ylabel("Fundus input", color="#e6edf5", fontsize=11)
    axes[1, 0].set_ylabel("Grad-CAM overlay", color="#e6edf5", fontsize=11)
    fig.suptitle("Reference sample outputs (flagship, plain inference)",
                 color="#e6edf5", fontsize=13)
    fig.tight_layout(); fig.savefig(FIG / "05_sample_outputs.png"); plt.close(fig)
    print("[+] 05_sample_outputs.png")

    # ---- Figure 06: class distribution ----
    counts = df["diagnosis"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = [c for c in CLASS_NAMES]
    ys = [100 * int(counts.get(i, 0)) / len(df) for i in range(NUM_CLASSES)]
    bars = ax.bar(range(NUM_CLASSES), ys, color=CLASS_COLORS)
    for b, v in zip(bars, ys):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%",
                ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(NUM_CLASSES), [short_label(c) for c in CLASS_NAMES])
    ax.set_ylabel("% of training set")
    ax.set_title(f"Class distribution - {len(df)} training images")
    ax.set_ylim(0, max(ys) * 1.25)
    fig.tight_layout(); fig.savefig(FIG / "06_class_distribution.png"); plt.close(fig)
    print("[+] 06_class_distribution.png")

    # ---- Figure 07: precision-recall curves (one-vs-rest) ----
    from sklearn.metrics import precision_recall_curve, average_precision_score
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    aps = []
    for c in range(NUM_CLASSES):
        prec_v, rec_v, _ = precision_recall_curve((y_true == c).astype(int), probs[:, c])
        ap = average_precision_score((y_true == c).astype(int), probs[:, c])
        aps.append(ap)
        ax.plot(rec_v, prec_v, color=CLASS_COLORS[c], lw=2,
                label=f"{CLASS_NAMES[c].replace('_', ' ')}  AP={ap:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"Precision-recall curves (one-vs-rest)\n"
                 f"macro avg. precision = {np.mean(aps):.3f}")
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(FIG / "07_precision_recall_curves.png"); plt.close(fig)
    print("[+] 07_precision_recall_curves.png")

    # ---- Figure 08: calibration (reliability) diagram ----
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    for c in range(NUM_CLASSES):
        prob_val, frac_pos = calibration_curve(
            (y_true == c).astype(int), probs[:, c], n_bins=10, strategy="quantile")
        ax.plot(frac_pos, prob_val, color=CLASS_COLORS[c], lw=2,
                marker="o", ms=4, label=CLASS_NAMES[c].replace("_", " "))
    ax.plot([0, 1], [0, 1], color="#6b7280", ls="--", lw=1.5, label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency of positive class")
    ax.set_title("Calibration - one-vs-rest\n(diagonal = well-calibrated)")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(FIG / "08_calibration_curves.png"); plt.close(fig)
    print("[+] 08_calibration_curves.png")

    # ---- Figure 09: confidence analysis - accuracy binned by confidence ----
    conf = probs.max(1)
    pred_correct = (y_pred == y_true).astype(int)
    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    edges = np.array(bins)
    acc_bins, cnt_bins = [], []
    for b in range(len(bins) - 1):
        in_bin = (conf >= bins[b]) & (conf < bins[b + 1])
        n = int(in_bin.sum())
        acc_bins.append(float(pred_correct[in_bin].mean()) if n else 0.0)
        cnt_bins.append(n)
    xs = np.arange(len(bins) - 1)
    ax.bar(xs, acc_bins, color=["#38bdf8", "#6366f1", "#a855f7",
                                "#f97316", "#ef4444"], alpha=0.85,
           width=0.6, label="Accuracy in confidence bin")
    for i, (a, n) in enumerate(zip(acc_bins, cnt_bins)):
        ax.text(i, a + 0.02, f"{a*100:.0f}%\n(n={n})", ha="center",
                fontsize=8, color="#111827")
    ax.set_xticks(xs, [f"{int(bins[i]*100)}-{int(bins[i+1]*100)}%"
                       for i in range(len(bins) - 1)])
    ax.set_ylabel("Accuracy"); ax.set_xlabel("Max predicted probability bin")
    ax.set_ylim(0, 1.12)
    ax.set_title("Accuracy vs. model confidence\n(does the model know what it knows?)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "09_confidence_analysis.png"); plt.close(fig)
    print("[+] 09_confidence_analysis.png")

    # ---- Figure 10: error case study - top misclassifications + Grad-CAM ----
    wrong = np.argsort(pred_correct)   # errors first
    show = wrong[:4]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6))
    fig.patch.set_facecolor("#0b1220")
    for i, idx in enumerate(show):
        pil = pils[idx]
        img_t = tfm_single(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            sp = torch.softmax(model(img_t), 1)[0].cpu().numpy()
        pred_i = int(np.argmax(sp)); true_i = int(y_true[idx])
        arts = generate_attention_artifacts(model, model.get_last_conv_layer(),
                                             img_t, pil, pred_i)
        overlay = Image.open(io.BytesIO(
            base64.b64decode(arts["overlay_base64"].split(",", 1)[1])))
        axes[0, i].imshow(pil)
        axes[0, i].set_title(
            f"actual={short_label(CLASS_NAMES[true_i])}\npred={short_label(CLASS_NAMES[pred_i])}",
            color="white", fontsize=9, pad=4)
        axes[1, i].imshow(overlay)
        axes[1, i].set_title(
            f"conf {sp[pred_i]*100:.0f}%  (rank {true_i + 1} = {sp[true_i]*100:.0f}%)",
            color="white", fontsize=8, pad=4)
        for axc in (axes[0, i], axes[1, i]):
            axc.set_facecolor("#111827"); axc.axis("off")
    axes[0, 0].set_ylabel("Fundus input", color="#e6edf5", fontsize=11)
    axes[1, 0].set_ylabel("Grad-CAM overlay", color="#e6edf5", fontsize=11)
    fig.suptitle(
        f"Error case study - 4 lowest-ranked true labels  "
        f"({int(wrong.sum())} of {len(wrong)} held-out misclassified)",
        color="#e6edf5", fontsize=12, fontweight="bold")
    fig.tight_layout(); fig.savefig(FIG / "10_error_case_study.png"); plt.close(fig)
    print("[+] 10_error_case_study.png")

    # ---- Figure 11: probability distributions on the reference scans ----
    sdir = REPORTS_DIR.parent / "app" / "samples"
    ref_files = [
        ("stage_0_no_dr.png", 0, "No DR"), ("stage_1_mild.png", 1, "Mild"),
        ("stage_2_moderate.png", 2, "Moderate"), ("stage_3_severe.png", 3, "Severe"),
        ("stage_4_proliferative.png", 4, "Proliferative"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(15, 4.2), sharey=True)
    for i, (fn, expected, label) in enumerate(ref_files):
        p = sdir / fn
        pil = Image.open(p).convert("RGB")
        with torch.no_grad():
            sp = torch.softmax(
                model(tfm_single(pil).unsqueeze(0).to(device)), 1)[0].cpu().numpy()
        xx = np.arange(NUM_CLASSES)
        axes[i].bar(xx, sp, color=CLASS_COLORS, alpha=0.9, width=0.6)
        axes[i].bar(xx[expected], sp[expected], color="white", width=0.6,
                    hatch="//", edgecolor="#111827")  # highlight the true stage
        axes[i].set_xticks(xx, [short_label(c) for c in CLASS_NAMES], fontsize=8)
        axes[i].set_title(f"{label}\nactual={expected}  pred={int(np.argmax(sp))}",
                          fontsize=9, fontweight="bold")
        axes[i].set_ylim(0, 1.0)
        axes[i].grid(alpha=0.25, axis="y")
    axes[0].set_ylabel("Predicted probability")
    fig.suptitle("5-class probability distribution on each reference scan "
                 "(hatched = true stage)", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(FIG / "11_reference_probabilities.png"); plt.close(fig)
    print("[+] 11_reference_probabilities.png")

    # ---- headline numbers for the report ----
    headline = {
        "model": "hybrid_vit_cnn (flagship)",
        "eval": "held-out validation, plain single-view inference (matches regen_report.py)",
        "accuracy": round(acc, 4),
        "macro_f1": round(f1_macro, 4),
        "macro_auc": round(float(np.mean(aucs)), 4),
        "per_class": {CLASS_NAMES[i]: {"precision": round(float(prf[0][i]), 4),
                                       "recall": round(float(prf[1][i]), 4),
                                       "f1": round(float(prf[2][i]), 4),
                                       "support": int((y_true == i).sum())}
                      for i in range(NUM_CLASSES)},
        "confusion_matrix": cm.tolist(),
        "val_size": int(len(y_true)),
        "training_curve": history.get("val_acc", []),
    }
    (REPORTS_DIR / "flagship_eval.json").write_text(json.dumps(headline, indent=2))
    print(f"\nAll figures -> {FIG}\nheadline -> {REPORTS_DIR / 'flagship_eval.json'}")


if __name__ == "__main__":
    main()
