"""
Builds the runnable, self-contained Jupyter notebook that reproduces the
shipped DiabRetino pipeline (c872eb1 flagship: SE-ResNet18 + ViT hybrid,
AdamW + ReduceLROnPlateau + class-weighted CE, plain single-view inference).

No personal names, no machine-specific paths.

Run: python build_notebook.py  ->  notebook/DiabRetino.ipynb
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "notebook" / "DiabRetino.ipynb"
OUT.parent.mkdir(exist_ok=True)


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "source": t.splitlines(keepends=True),
            "execution_count": None, "outputs": []}


cells = []

cells.append(md("""# Diabetic Retinopathy Severity Grading

End-to-end pipeline for ICDR 5-stage diabetic retinopathy classification:

- **Flagship model**: SE-ResNet18 (local lesion texture) + Vision Transformer
  (global vascular context), fused through a learned gate.
- **Training**: ImageNet-pretrained fine-tuning with class-weighted cross
  entropy, Mixup-style augmentation, and a reduce-on-plateau LR schedule.
- **Inference**: plain single-view (224x224) classification + **Grad-CAM**
  explainability + clinical report.

Self-contained and runnable. Assumptions:

- APTOS 2019 dataset at `../data/` (`train_images/`, `train.csv`)
- project backend at `../backend/` (provides the `app` package)
- PyTorch (CUDA if available), torchvision, scikit-learn, pandas, matplotlib

Set `BACKEND` / `DATA_DIR` in the next cell to your layout, then run all
cells top to bottom."""))

cells.append(code("""import os, sys, json, time, base64, io
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------- paths (edit for your layout) ----------
BACKEND = os.path.abspath('../backend')   # folder that contains app/
DATA_DIR = os.path.abspath('../data')     # folder with train_images/ and train.csv
sys.path.insert(0, BACKEND)

from app.models.architectures import build_model, SINGLE_MODELS
from app.models.preprocessing import (preprocess_image, NORM_MEAN, NORM_STD,
                                      ben_graham_enhancement, crop_fundus_circle)
from app.models.gradcam import generate_attention_artifacts
from app.core.config import CLASSES, CLASS_DISPLAY_NAMES, SEVERITY_METADATA

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 5
CLASS_NAMES = list(CLASSES)
CLASS_COLORS = ['#10b981', '#eab308', '#f97316', '#ef4444', '#a855f7']

print('device:', DEVICE)
print('BACKEND:', BACKEND, '| data exists:', os.path.isdir(DATA_DIR))
"""))

cells.append(md("""## 1. Data

APTOS 2019: `train.csv` maps each fundus image id to a 0-4 ICDR diagnosis
(No_DR, Mild, Moderate, Severe, Proliferative). A **stratified 80/20 split**
keeps every class represented in both training and held-out validation.
Class weights use inverse-frequency to correct the No_DR bias."""))

cells.append(code("""from sklearn.model_selection import train_test_split

df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
df['diagnosis'] = df['diagnosis'].astype(int)
print('total train images:', len(df))
print(df['diagnosis'].value_counts().sort_index().to_string())

parts = []
for label, grp in df.groupby('diagnosis'):
    t, v = train_test_split(grp, test_size=0.2, random_state=42,
                             stratify=grp[['diagnosis']])
    parts.append((t, v))
train_df = pd.concat([p[0] for p in parts]).reset_index(drop=True)
val_df   = pd.concat([p[1] for p in parts]).reset_index(drop=True)
print(f'train split: {len(train_df)}   val split: {len(val_df)}')

def img_path(id_code):
    for ext in ('.png', '.jpg'):
        p = os.path.join(DATA_DIR, 'train_images', str(id_code) + ext)
        if os.path.isfile(p):
            return p
    return None

# inverse-frequency class weights (matches the shipped recipe)
counts = df['diagnosis'].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
total = float(counts.sum())
weight_list = [total / (NUM_CLASSES * max(1.0, float(c))) for c in counts.tolist()]
class_weight = torch.tensor(weight_list, dtype=torch.float32, device=DEVICE)
print('class weights:', [round(w, 3) for w in weight_list])
"""))

cells.append(code("""# augmentation + ImageNet normalization (matches the shipped dataset)
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])

class APTOSDataset(Dataset):
    def __init__(self, frame, split):
        self.frame = frame.reset_index(drop=True)
        self.tf = train_transform if split == 'train' else val_transform
    def __len__(self):
        return len(self.frame)
    def __getitem__(self, i):
        row = self.frame.iloc[i]
        p = img_path(row['id_code'])
        return self.tf(Image.open(p).convert('RGB')), int(row['diagnosis'])

BATCH = 8
train_dl = DataLoader(APTOSDataset(train_df, 'train'), batch_size=BATCH,
                      shuffle=True, num_workers=0,
                      pin_memory=(DEVICE.type == 'cuda'))
val_dl   = DataLoader(APTOSDataset(val_df, 'val'), batch_size=BATCH,
                      shuffle=False, num_workers=0,
                      pin_memory=(DEVICE.type == 'cuda'))
print('train batches:', len(train_dl), ' val batches:', len(val_dl))
"""))

cells.append(md("""## 2. Model

Flagship = **SE-ResNet18** (local lesion texture) + **Vision Transformer**
(global context), fused through a learned gate. Source lives in
`backend/app/models/architectures.py`; here we instantiate it."""))

cells.append(code("""model = build_model('hybrid_vit_cnn', num_classes=NUM_CLASSES,
                    pretrained=True).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print('flagship parameters: %.2fM' % (n_params / 1e6))
x = torch.randn(2, 3, 224, 224).to(DEVICE)
with torch.no_grad():
    print('sample logits:', tuple(model(x).shape))
"""))

cells.append(md("""## 3. Training

Transfer-learning recipe: **class-weighted cross-entropy**, **Mixup**-style
data augmentation, and a **reduce-on-plateau** LR scheduler over ~15 epochs.
Set `EPOCHS` below - on a 4 GB consumer GPU each epoch takes a few minutes."""))

cells.append(code("""def mixup(x, y, lam):
    x2, y2 = x.flip(0), y.flip(0)
    oh1 = torch.zeros(x.size(0), NUM_CLASSES, device=x.device).scatter_(1, y.unsqueeze(1), 1.0)
    oh2 = torch.zeros(x.size(0), NUM_CLASSES, device=x.device).scatter_(1, y2.unsqueeze(1), 1.0)
    return lam * x + (1 - lam) * x2, lam * oh1 + (1 - lam) * oh2

EPOCHS = 15
model = model.train()
criterion = nn.CrossEntropyLoss(weight=class_weight)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3)
scaler = torch.cuda.amp.GradScaler() if DEVICE.type == 'cuda' else None

history = {}
for epoch in range(1, EPOCHS + 1):
    model.train()
    run, seen = 0.0, 0
    for xb, yb in train_dl:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        x, soft_y = mixup(xb, yb, float(np.random.beta(0.2, 0.2)))
        if scaler:
            with torch.cuda.amp.autocast():
                loss = criterion(model(x), soft_y)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
        else:
            loss = criterion(model(x), soft_y)
            loss.backward(); optimizer.step()
        run += loss.item() * yb.size(0); seen += yb.size(0)
    # validation accuracy
    model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for xb, yb in val_dl:
            xb = xb.to(DEVICE)
            y_prob.append(torch.softmax(model(xb), 1).cpu())
            y_true.append(yb)
    y_true = torch.cat(y_true).numpy(); y_prob = torch.cat(y_prob)
    val_acc = float((y_prob.argmax(1).numpy() == y_true).mean())
    scheduler.step(val_acc)
    history['val_acc'] = history.get('val_acc', []) + [val_acc]
    print(f'epoch {epoch:02d}/{EPOCHS}  loss={run/seen:.4f}  val_acc={val_acc:.3f}')
    if val_acc > history.get('_best', 0):
        history['_best'] = val_acc
        os.makedirs(os.path.join(BACKEND, 'weights'), exist_ok=True)
        torch.save({'state_dict': model.state_dict(), 'history': history},
                   os.path.join(BACKEND, 'weights', 'hybrid_vit_cnn.pth'))
print('best val accuracy:', history.get('_best', 0))
"""))

cells.append(md("""## 4. Evaluation & Figures

Re-loads the trained flagship and, using **plain single-view inference**
(the same way the reported 74.6% was measured), produces: the confusion
matrix, per-class P/R/F1, ROC curves, and reference-sample outputs with
Grad-CAM overlays. Figures are saved to `backend/reports/figures/`."""))

cells.append(code("""model = build_model('hybrid_vit_cnn', num_classes=NUM_CLASSES,
                    pretrained=False).to(DEVICE)
st = torch.load(os.path.join(BACKEND, 'weights', 'hybrid_vit_cnn.pth'),
                map_location=DEVICE, weights_only=False)
st = st['state_dict'] if 'state_dict' in st else st
model.load_state_dict(st, strict=False)
model.eval()

# plain single-view inference over the held-out split
val_imgs, val_lbl = [], []
for _, row in val_df.iterrows():
    p = img_path(row['id_code'])
    if not p:
        continue
    val_imgs.append(val_transform(Image.open(p).convert('RGB')))
    val_lbl.append(int(row['diagnosis']))
tensor = torch.stack(val_imgs).to(DEVICE)
with torch.no_grad():
    probs = torch.softmax(model(tensor), 1).cpu().numpy()
y_true = np.array(val_lbl); y_pred = probs.argmax(1)

from sklearn.metrics import (confusion_matrix, accuracy_score,
                             precision_recall_fscore_support, roc_curve, auc)
acc = float(accuracy_score(y_true, y_pred))
prec, rec, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
print(f'held-out accuracy: {acc:.4f}   macro F1: {f1.mean():.4f}')
"""))

cells.append(code("""os.makedirs(os.path.join(BACKEND, 'reports', 'figures'), exist_ok=True)

# Figure 1 - confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
short = {'No_DR': 'NoDR', 'Mild': 'Mild', 'Moderate': 'Mod',
         'Severe': 'Sev', 'Proliferate_DR': 'PrDR'}
plt.figure(figsize=(5.6, 4.8))
im = plt.imshow(cm, cmap='Blues', vmin=0, vmax=max(1, cm.max()))
plt.xticks(range(5), [short[c] for c in CLASS_NAMES], fontsize=9)
plt.yticks(range(5), [short[c] for c in CLASS_NAMES], fontsize=9)
plt.xlabel('Predicted'); plt.ylabel('Actual')
plt.title(f'Confusion matrix (held-out, n={len(y_true)})\\n'
          f'accuracy {acc*100:.1f}%  macro F1 {f1.mean()*100:.1f}%', fontweight='bold')
tot = cm.sum()
for i in range(5):
    for j in range(5):
        if cm[i, j]:
            plt.text(j, i, str(cm[i, j]), ha='center', va='center',
                     color='white' if cm[i, j] > tot*0.45 else '#111827',
                     fontsize=10, fontweight='bold')
plt.colorbar(im, fraction=0.046, pad=0.04); plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(BACKEND, 'reports', 'figures', '02_confusion_matrix.png'))
plt.show()
"""))

cells.append(code("""# Figure 2 - per-class P/R/F1
plt.figure(figsize=(7.2, 4))
xx = np.arange(5); w = 0.26
plt.bar(xx - w, prec*100, w, label='Precision', color='#38bdf8')
plt.bar(xx, rec*100, w, label='Recall', color='#a855f7')
plt.bar(xx + w, f1*100, w, label='F1 score', color='#10b981')
plt.axhline(acc*100, color='#eab308', ls='--', lw=1.2,
            label=f'Overall accuracy {acc*100:.1f}%')
plt.xticks(xx, [short[c] for c in CLASS_NAMES])
plt.ylim(0, 112); plt.ylabel('%'); plt.title('Per-class performance')
plt.legend(frameon=False, loc='lower right'); plt.grid(alpha=0.25); plt.tight_layout()
plt.savefig(os.path.join(BACKEND, 'reports', 'figures', '03_per_class_prf.png'))
plt.show()

# Figure 3 - ROC curves (one-vs-rest)
plt.figure(figsize=(6.2, 5.2))
aucs = []
for c in range(NUM_CLASSES):
    fpr, tpr, _ = roc_curve((y_true == c).astype(int), probs[:, c])
    a = auc(fpr, tpr); aucs.append(a)
    plt.plot(fpr, tpr, color=CLASS_COLORS[c], lw=2,
             label=f\"{CLASS_NAMES[c].replace('_', ' ')}  AUC={a:.3f}\")
plt.plot([0, 1], [0, 1], color='#6b7280', ls='--', lw=1, label='Chance')
plt.xlabel('False positive rate'); plt.ylabel('True positive rate')
plt.title(f'ROC curves (one-vs-rest) - macro AUC = {np.mean(aucs):.3f}')
plt.legend(loc='lower right', frameon=False); plt.grid(alpha=0.25); plt.tight_layout()
plt.savefig(os.path.join(BACKEND, 'reports', 'figures', '04_roc_curves.png'))
plt.show()
print('per-class AUC:', [round(a, 3) for a in aucs], ' macro:', round(float(np.mean(aucs)), 3))
"""))

cells.append(code("""# Figure 4 - reference sample outputs with Grad-CAM overlays
sdir = os.path.join(BACKEND, 'app', 'samples')
samples = [('stage_0_no_dr.png', 0, 'No DR'), ('stage_1_mild.png', 1, 'Mild'),
           ('stage_2_moderate.png', 2, 'Moderate'), ('stage_3_severe.png', 3, 'Severe'),
           ('stage_4_proliferative.png', 4, 'Proliferative')]
fig, axes = plt.subplots(2, 5, figsize=(13, 5.4))
fig.patch.set_facecolor('#0b1220')
for i, (fn, expected, label) in enumerate(samples):
    p = os.path.join(sdir, fn)
    pil = Image.open(p).convert('RGB')
    t = val_transform(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        sp = torch.softmax(model(t), 1)[0].cpu().numpy()
    pred = int(np.argmax(sp))
    arts = generate_attention_artifacts(model, model.get_last_conv_layer(),
                                        t, pil, pred)
    overlay = Image.open(io.BytesIO(base64.b64decode(arts['overlay_base64'].split(',', 1)[1])))
    axes[0, i].imshow(pil.resize((380, 380)))
    axes[0, i].set_title(f'{label}  actual={expected}  pred={pred}',
                          color='white', fontsize=9, pad=4)
    axes[1, i].imshow(overlay)
    axes[1, i].set_title(f'{sp[pred]*100:.0f}% conf - attention',
                         color='white', fontsize=9, pad=4)
    for ax in (axes[0, i], axes[1, i]):
        ax.set_facecolor('#111827'); ax.axis('off')
axes[0, 0].set_ylabel('Fundus input', color='#e6edf5', fontsize=11)
axes[1, 0].set_ylabel('Grad-CAM overlay', color='#e6edf5', fontsize=11)
fig.suptitle('Reference sample outputs (flagship, plain inference)',
             color='#e6edf5', fontsize=13)
fig.tight_layout()
plt.savefig(os.path.join(BACKEND, 'reports', 'figures', '05_sample_outputs.png'))
plt.show()
"""))

cells.append(code("""# persist headline numbers for the report document
out = {
    'model': 'hybrid_vit_cnn (flagship)',
    'accuracy': round(acc, 4),
    'macro_f1': round(float(f1.mean()), 4),
    'macro_auc': round(float(np.mean(aucs)), 4),
    'per_class': {CLASS_NAMES[i]: {'precision': round(float(prec[i]), 4),
                                    'recall': round(float(rec[i]), 4),
                                    'f1': round(float(f1[i]), 4),
                                    'support': int((y_true == i).sum())}
                   for i in range(NUM_CLASSES)},
    'confusion_matrix': cm.tolist(),
    'val_size': int(len(y_true)),
}
with open(os.path.join(BACKEND, 'reports', 'flagship_eval.json'), 'w') as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
"""))

cells.append(md("""## 5. Optional ensemble

The ensemble averages the softmax outputs of the flagship plus the SE-ResNet18
and ViT comparison models (each with a trained checkpoint in
`backend/weights/`), weighted by the square of each model's held-out accuracy
so the strongest model dominates. See `backend/train.py`
(`evaluate_ensemble`) for the canonical implementation."""))

cells.append(code("""def load_trained(name):
    m = build_model(name, num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
    ck = os.path.join(BACKEND, 'weights', name + '.pth')
    if os.path.isfile(ck):
        s = torch.load(ck, map_location=DEVICE, weights_only=False)
        m.load_state_dict(s.get('state_dict', s), strict=False)
    m.eval()
    return m

accs = {}
for n in SINGLE_MODELS:
    m = load_trained(n)
    with torch.no_grad():
        pr = torch.softmax(m(tensor), 1).cpu().numpy()
    accs[n] = float(accuracy_score(y_true, pr.argmax(1)))
w = [a ** 2 for a in accs.values()]
s = sum(w) or 1.0
print('held-out accuracy per model:', {n: round(a, 3) for n, a in accs.items()})
print('accuracy-squared weights:',
      {n: round(a / s, 3) for n, a in zip(SINGLE_MODELS, w)})
"""))

cells.append(md("""## Notes

- Held-out validation accuracy reflects generalisation. **Severe** and
  **Proliferative** stages are the rarest and most visually overlapping
  classes, so they drive the lowest per-class recall - expect that when
  reading the confusion matrix.
- This tool is for research / education. It supports - and does not replace -
  an ophthalmologist.

**References**
- Wilkinson et al., ICDR disease severity scale, *Ophthalmology* 2003
- Hu et al., Squeeze-and-Excitation Networks, CVPR 2018
- Dosovitskiy et al., An Image is Worth 16x16 Words (ViT), ICLR 2021
- Selvaraju et al., Grad-CAM, ICCV 2017
- APTOS 2019 Kaggle competition dataset (3,662 retinal scans)"""))

nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                        "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}},
    "nbformat": 4, "nbformat_minor": 5}

OUT.write_text(json.dumps(nb, indent=1))
print(f"Wrote {OUT}  ({OUT.stat().st_size // 1024} KB, {len(cells)} cells)")
