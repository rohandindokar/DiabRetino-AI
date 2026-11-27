"""
Builds a FULLY STANDALONE Jupyter notebook for DiabRetino.

The notebook is self-contained: it inlines all model / Grad-CAM /
preprocessing code (no `backend` or `app` imports) and ships its own assets
(checkpoint, saved metrics, 5 reference fundus images) in notebook/assets/.
It needs no external `data/` directory and no backend install - it does
evaluation, figures, live reference predictions and Grad-CAM entirely by
itself.

Run:  python build_notebook.py
Writes:  notebook/DiabRetino.ipynb
         notebook/assets/hybrid_vit_cnn.pth
         notebook/assets/flagship_eval.json
         notebook/assets/stage_0_no_dr.png ... stage_4_proliferative.png
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent            # backend/
ROOT = HERE.parent
NOTEBOOK_DIR = ROOT / "notebook"
ASSETS = NOTEBOOK_DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

# ---- copy the bundled assets -------------------------------------------- #
shutil.copy(HERE / "weights" / "hybrid_vit_cnn.pth", ASSETS / "hybrid_vit_cnn.pth")
shutil.copy(HERE / "reports" / "flagship_eval.json", ASSETS / "flagship_eval.json")
for img in (HERE / "app" / "samples").glob("stage_*.png"):
    shutil.copy(img, ASSETS / img.name)
print(f"assets: {sorted(p.name for p in ASSETS.iterdir())}")


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "source": t.splitlines(keepends=True),
            "execution_count": None, "outputs": []}


cells = []

# ---------------------------------------------------------------- title
cells.append(md("""# Diabetic Retinopathy Severity Grading - **Standalone Notebook**

This notebook is **fully self-contained**. It bundles everything it needs in
`assets/` next to it:

- `hybrid_vit_cnn.pth` - the trained flagship model (SE-ResNet18 + Vision
  Transformer, 74.6% held-out accuracy)
- `flagship_eval.json` - saved held-out evaluation metrics
- `stage_0_no_dr.png` ... `stage_4_proliferative.png` - the 5 ICDR reference scans

All model, preprocessing and Grad-CAM code is **inlined below** - it does not
import the project backend and does not need a dataset directory. You can copy
just this notebook + `assets/` anywhere and run it.

**Only external packages needed:** `torch`, `torchvision`, `numpy`, `Pillow`,
`scikit-learn`, `matplotlib`, `pandas` (pandas is optional, used in the
optional training section).

Run all cells top to bottom. Sections 1-6 need no data; section 7 (training)
needs the APTOS dataset if you want to reproduce the model."""))

# ---------------------------------------------------------------- setup
cells.append(code("""import os, sys, json, base64, io
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision import transforms

# assets live next to this notebook
import os.path as _p
HERE = _p.abspath(_p.dirname(_p.abspath('__file__')))
ASSETS = os.path.join(HERE, 'assets')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 5
CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']
CLASS_COLORS = ['#10b981', '#eab308', '#f97316', '#ef4444', '#a855f7']
SHORT = {'No_DR': 'NoDR', 'Mild': 'Mild', 'Moderate': 'Mod',
         'Severe': 'Sev', 'Proliferate_DR': 'PrDR'}

print('device:', DEVICE)
print('assets:', sorted(os.listdir(ASSETS)) if os.path.isdir(ASSETS)
      else 'MISSING - this notebook must sit next to an assets/ folder')
"""))

# ---------------------------------------------------------------- architectures
cells.append(md("""## 1. Model architectures (inlined)

SE-ResNet18 (local lesion texture) + Vision Transformer (global vascular
context), fused through a learned gate into the flagship. Source:
`backend/app/models/architectures.py`."""))

cells.append(code("""import torchvision.models as tv_models


class SEBlock(nn.Module):
    \"\"\"Channel-recalibration: global-pool -> reduce -> expand -> sigmoid.\"\"\"
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        r = max(1, in_channels // reduction)
        self.fc1 = nn.Linear(in_channels, r, bias=True)
        self.fc2 = nn.Linear(r, in_channels, bias=True)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        b, c, _, _ = x.shape
        s = self.avg_pool(x).view(b, c)
        s = torch.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).view(b, c, 1, 1)
        return x * s


class SEResNet18(nn.Module):
    \"\"\"ResNet18 with a SE attention block after each residual stage.\"\"\"
    def __init__(self, num_classes=5, pretrained=True):
        super().__init__()
        w = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        base = tv_models.resnet18(weights=w)
        self.conv1, self.bn1, self.relu, self.maxpool = base.conv1, base.bn1, base.relu, base.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = base.layer1, base.layer2, base.layer3, base.layer4
        self.se1, self.se2, self.se3, self.se4 = SEBlock(64), SEBlock(128), SEBlock(256), SEBlock(512)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(nn.Linear(512, 128), nn.ReLU(inplace=True),
                                 nn.Dropout(0.3), nn.Linear(128, num_classes))

    def features(self, x):
        x = self.maxpool(self.bn1(self.relu(self.conv1(x))))
        x = self.se1(self.layer1(x)); x = self.se2(self.layer2(x))
        x = self.se3(self.layer3(x)); x = self.se4(self.layer4(x))
        return x

    def forward(self, x):
        return self.fc(torch.flatten(self.avgpool(self.features(x)), 1))

    def get_last_conv_layer(self):
        return self.layer4


class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=192):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


class VisionTransformerDR(nn.Module):
    def __init__(self, num_classes=5, img_size=224, patch_size=16, embed_dim=192,
                 depth=4, num_heads=6, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)
        n = self.patch_embed.n_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_drop = nn.Dropout(dropout)
        enc = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads,
                                         dim_feedforward=int(embed_dim * mlp_ratio),
                                         dropout=dropout, activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(nn.Linear(embed_dim, 64), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(64, num_classes))

    def forward(self, x):
        b = x.shape[0]
        toks = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(b, -1, -1), toks), dim=1) + self.pos_embed
        x = self.pos_drop(x)
        x = self.transformer(x)
        x = self.norm(x)
        return self.head(x[:, 0])

    def get_last_conv_layer(self):
        return None


class HybridViTAttentionCNN(nn.Module):
    \"\"\"Flagship: gated fusion of SE-ResNet18 (512-d) + ViT (192-d) features.\"\"\"
    CNN_DIM, VIT_DIM = 512, 192

    def __init__(self, num_classes=5, pretrained=True):
        super().__init__()
        self.cnn = SEResNet18(num_classes=num_classes, pretrained=pretrained)
        self.cnn.fc = nn.Identity()
        self.vit = VisionTransformerDR(num_classes=num_classes, embed_dim=self.VIT_DIM)
        self.vit.head = nn.Identity()
        fused = self.CNN_DIM + self.VIT_DIM
        self.gate = nn.Sequential(nn.Linear(fused, fused), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Linear(fused, 128), nn.BatchNorm1d(128), nn.Mish(),
            nn.Dropout(0.3), nn.Linear(128, num_classes))

    def _vit_features(self, x):
        b = x.shape[0]
        toks = self.vit.patch_embed(x)
        seq = torch.cat((self.vit.cls_token.expand(b, -1, -1), toks), dim=1) + self.vit.pos_embed
        seq = self.vit.transformer(self.vit.pos_drop(seq))
        return self.vit.norm(seq)[:, 0]

    def forward(self, x):
        cnn_vec = torch.flatten(self.cnn.avgpool(self.cnn.features(x)), 1)
        vit_vec = self._vit_features(x)
        fused = torch.cat([cnn_vec, vit_vec], dim=1)
        fused = fused * self.gate(fused)
        return self.classifier(fused)

    def get_last_conv_layer(self):
        return self.cnn.get_last_conv_layer()


def build_model(name='hybrid_vit_cnn', num_classes=5, pretrained=True):
    if name in ('hybrid_vit_cnn', 'hybrid', 'default'):
        return HybridViTAttentionCNN(num_classes=num_classes, pretrained=pretrained)
    if name == 'se_resnet18':
        return SEResNet18(num_classes=num_classes, pretrained=pretrained)
    if name == 'vit_dr':
        return VisionTransformerDR(num_classes=num_classes)
    raise ValueError('Unknown model ' + name)

m = build_model('hybrid_vit_cnn', pretrained=False)
print('flagship parameters: %.2fM' % (sum(p.numel() for p in m.parameters()) / 1e6))
"""))

# ---------------------------------------------------------------- preprocessing
cells.append(md("""## 2. Preprocessing (inlined)

Plain square resize + ImageNet normalisation, matching how the model was
trained (no circular crop / Ben Graham at inference)."""))

cells.append(code("""NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])

def to_tensor(pil):
    \"\"\"(1,3,224,224) model input from a PIL image.\"\"\"
    return inference_transform(pil).unsqueeze(0)

# optional Ben Graham enhancement + circular crop (used only if you want it)
from PIL import ImageFilter
def crop_fundus_circle(img, tol=18):
    g = np.array(img.convert('L'))
    mask = g > tol
    if not mask.any():
        return img
    r_ = np.any(mask, axis=1); c_ = np.any(mask, axis=0)
    ymin, ymax = np.where(r_)[0][[0, -1]]; xmin, xmax = np.where(c_)[0][[0, -1]]
    pad = int(min(ymax - ymin, xmax - xmin) * 0.02)
    return img.crop((max(0, xmin - pad), max(0, ymin - pad),
                     min(g.shape[1], xmax + pad), min(g.shape[0], ymax + pad)))

def ben_graham_enhancement(img, sigma=9.0):
    work = img.resize((512, 512), Image.Resampling.BILINEAR)
    blur = work.filter(ImageFilter.GaussianBlur(radius=sigma))
    o = np.array(work, dtype=np.float32); b = np.array(blur, dtype=np.float32)
    out = np.clip(4.0 * o - 4.0 * b + 128.0, 0, 255).astype('uint8')
    h, w, _ = out.shape; y, x = np.ogrid[:h, :w]; r = min(h, w) // 2 * 0.96
    out[((x - w // 2) ** 2 + (y - h // 2) ** 2) > r ** 2] = 0
    return Image.fromarray(out)
print('preprocessing ready')
"""))

# ---------------------------------------------------------------- grad-cam
cells.append(md("""## 3. Grad-CAM explainability (inlined)"""))

cells.append(code("""def _colormap(name='turbo'):
    if hasattr(matplotlib, 'colormaps'):
        return matplotlib.colormaps[name]
    return matplotlib.cm.get_cmap(name)


class GradCAM:
    def __init__(self, model, target_layer):
        self.model, self.target_layer = model, target_layer
        self.gradients = self.activations = None
        self._h1 = target_layer.register_forward_hook(self._fwd)
        self._h2 = target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, m, inp, out):
        self.activations = out.detach()

    def _bwd(self, m, gi, go):
        self.gradients = go[0].detach()

    def remove(self):
        self._h1.remove(); self._h2.remove()

    def generate(self, input_tensor, target_class=None):
        self.model.eval(); self.model.zero_grad()
        x = input_tensor.clone().requires_grad_(True)
        out = self.model(x)
        target_class = int(torch.argmax(out, 1).item()) if target_class is None else target_class
        out[0, target_class].backward()
        if self.gradients is None or self.activations is None:
            return self._fallback(input_tensor)
        w = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((w * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(input_tensor.shape[2], input_tensor.shape[3]),
                            mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        lo, hi = cam.min(), cam.max()
        return (cam - lo) / (hi - lo) if hi - lo > 1e-7 else np.zeros_like(cam)

    def _fallback(self, input_tensor):
        h, w = input_tensor.shape[2], input_tensor.shape[3]
        y, x = np.ogrid[:h, :w]
        d = np.sqrt((x - w // 2) ** 2 + (y - h // 2) ** 2)
        heat = np.exp(-d / (h / 3.2))
        return (heat - heat.min()) / (heat.max() - heat.min() + 1e-7)


def overlay_heatmap(base, heatmap, alpha=0.55, size=380):
    base = base.resize((size, size)).convert('RGB')
    base_arr = np.array(base, dtype=np.float32) / 255.0
    heat = Image.fromarray((heatmap * 255).astype('uint8')).resize((size, size), Image.BILINEAR)
    colored = _colormap('turbo')(np.array(heat, dtype=np.float32) / 255.0)[:, :, :3]
    blended = np.clip((1 - alpha) * base_arr + alpha * colored * 255.0, 0, 255).astype('uint8')
    return Image.fromarray(blended)


def make_overlay(model, target_layer, pil, pred_class, size=380):
    x = to_tensor(pil).to(DEVICE)
    cam = GradCAM(model, target_layer)
    try:
        heat = cam.generate(x, target_class=pred_class)
    finally:
        cam.remove()
    return overlay_heatmap(pil, heat, size=size)
print('Grad-CAM ready')
"""))

# ---------------------------------------------------------------- load model
cells.append(md("""## 4. Load the trained flagship model

Loads the bundled checkpoint. The wrapper stores `{"state_dict": ...,
"history": ...}`; we unwrap the `state_dict` for the model."""))

cells.append(code("""model = build_model('hybrid_vit_cnn', num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
state = torch.load(os.path.join(ASSETS, 'hybrid_vit_cnn.pth'),
                   map_location=DEVICE, weights_only=False)
state_dict = state['state_dict'] if 'state_dict' in state else state
res = model.load_state_dict(state_dict, strict=False)
model.eval()
print('loaded checkpoint - missing keys:', len(res.missing_keys),
      '| unexpected:', len(res.unexpected_keys))
history = state.get('history', {})
print('stored training epochs:', len(history.get('val_acc', [])))
"""))

# ---------------------------------------------------------------- figures from metrics
cells.append(md("""## 5. Evaluation figures (from bundled metrics - **no data needed**)

Plots the training curve, confusion matrix and per-class P/R/F1 from the
saved `flagship_eval.json` (held-out accuracy 74.6%, macro-F1 53.7%)."""))

cells.append(code("""ev = json.load(open(os.path.join(ASSETS, 'flagship_eval.json')))
cm = np.array(ev['confusion_matrix'])
figs = os.path.join(HERE, 'figures'); os.makedirs(figs, exist_ok=True)
print('headlines: acc=%.1f%%  macroF1=%.1f%%  macroAUC=%.3f' %
      (ev['accuracy']*100, ev['macro_f1']*100, ev['macro_auc']))

# 5a - training curve
tc = ev.get('training_curve') or []
if tc:
    plt.figure(figsize=(7, 4))
    xs = range(1, len(tc) + 1)
    plt.plot(xs, tc, color=CLASS_COLORS[0], lw=2.2, marker='o', ms=4,
             label='held-out val accuracy')
    plt.fill_between(xs, 0, tc, alpha=0.12, color=CLASS_COLORS[0])
    plt.xlabel('Epoch'); plt.ylabel('val accuracy')
    plt.title('Flagship training progress'); plt.grid(alpha=0.25); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(figs, '01_training_curve.png')); plt.show()

# 5b - confusion matrix
plt.figure(figsize=(5.6, 4.8))
im = plt.imshow(cm, cmap='Blues', vmin=0, vmax=max(1, cm.max()))
plt.xticks(range(5), [SHORT[c] for c in CLASS_NAMES], fontsize=9)
plt.yticks(range(5), [SHORT[c] for c in CLASS_NAMES], fontsize=9)
plt.xlabel('Predicted'); plt.ylabel('Actual')
plt.title('Confusion matrix (held-out, n=%d)\\nacc %.1f%%  macro F1 %.1f%%'
          % (ev['val_size'], ev['accuracy']*100, ev['macro_f1']*100), fontweight='bold')
tot = cm.sum()
for i in range(5):
    for j in range(5):
        if cm[i, j]:
            plt.text(j, i, str(cm[i, j]), ha='center', va='center',
                     color='white' if cm[i, j] > tot*0.45 else '#111827',
                     fontsize=10, fontweight='bold')
plt.colorbar(im, fraction=0.046, pad=0.04); plt.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(os.path.join(figs, '02_confusion_matrix.png')); plt.show()

# 5c - per-class P/R/F1
pc = ev['per_class']
P = [pc[c]['precision']*100 for c in CLASS_NAMES]
R = [pc[c]['recall']*100 for c in CLASS_NAMES]
f1s = [pc[c]['f1']*100 for c in CLASS_NAMES]
plt.figure(figsize=(7, 4))
xx = np.arange(5); w = 0.26
plt.bar(xx - w, P, w, label='Precision', color='#38bdf8')
plt.bar(xx, R, w, label='Recall', color='#a855f7')
plt.bar(xx + w, f1s, w, label='F1', color='#10b981')
plt.xticks(xx, [SHORT[c] for c in CLASS_NAMES]); plt.ylim(0, 115); plt.ylabel('%')
plt.title('Per-class performance'); plt.grid(alpha=0.25)
plt.legend(frameon=False, loc='lower right'); plt.tight_layout()
plt.savefig(os.path.join(figs, '03_per_class_prf.png')); plt.show()
print('figures written to', figs)
"""))

# ---------------------------------------------------------------- live reference predictions + grad-cam
cells.append(md("""## 6. Live reference predictions + Grad-CAM

Runs the loaded model on the 5 bundled reference scans and renders each
prediction with its attention overlay - this is the "does it work" test."""))

cells.append(code("""refs = [('stage_0_no_dr.png', 0, 'No DR'), ('stage_1_mild.png', 1, 'Mild'),
        ('stage_2_moderate.png', 2, 'Moderate'), ('stage_3_severe.png', 3, 'Severe'),
        ('stage_4_proliferative.png', 4, 'Proliferative')]

# probabilities for the 5 reference scans
ref_probs = []
for fn, expected, label in refs:
    pil = Image.open(os.path.join(ASSETS, fn)).convert('RGB')
    with torch.no_grad():
        sp = torch.softmax(model(to_tensor(pil).to(DEVICE)), 1)[0].cpu().numpy()
    ref_probs.append(sp)

# 6a - probability distribution per reference scan
fig, axes = plt.subplots(1, 5, figsize=(15, 4.2), sharey=True)
for i, ((fn, expected, label), sp) in enumerate(zip(refs, ref_probs)):
    axes[i].bar(range(5), sp, color=CLASS_COLORS, alpha=0.9, width=0.6)
    axes[i].set_xticks(range(5), [SHORT[c] for c in CLASS_NAMES], fontsize=8)
    axes[i].set_title(f'{label}\\nactual={expected}  pred={int(sp.argmax())}',
                      fontsize=9, fontweight='bold')
    axes[i].grid(alpha=0.25, axis='y')
axes[0].set_ylabel('predicted probability')
fig.suptitle('5-class probability distribution on each reference scan',
             fontsize=12, fontweight='bold')
plt.tight_layout(); plt.savefig(os.path.join(figs, '04_reference_probabilities.png')); plt.show()

# 6b - input + Grad-CAM overlay for each reference scan
tl = model.get_last_conv_layer()
fig, axes = plt.subplots(2, 5, figsize=(13, 5.4))
fig.patch.set_facecolor('#0b1220')
for i, ((fn, expected, label), sp) in enumerate(zip(refs, ref_probs)):
    pil = Image.open(os.path.join(ASSETS, fn)).convert('RGB')
    pred = int(sp.argmax())
    axes[0, i].imshow(pil.resize((380, 380)))
    axes[0, i].set_title(f'{label}  actual={expected}  pred={pred}',
                          color='white', fontsize=9, pad=4)
    axes[1, i].imshow(make_overlay(model, tl, pil, pred))
    axes[1, i].set_title(f'{sp[pred]*100:.0f}% conf - attention', color='white', fontsize=9, pad=4)
    for ax in (axes[0, i], axes[1, i]):
        ax.set_facecolor('#111827'); ax.axis('off')
axes[0, 0].set_ylabel('Fundus input', color='#e6edf5', fontsize=11)
axes[1, 0].set_ylabel('Grad-CAM overlay', color='#e6edf5', fontsize=11)
fig.suptitle('Reference sample outputs (flagship, plain inference)',
             color='#e6edf5', fontsize=13)
fig.tight_layout(); plt.savefig(os.path.join(figs, '05_sample_outputs.png')); plt.show()

correct = sum(int(sp.argmax()) == expected for (fn, expected, _), sp in zip(refs, ref_probs))
print(f'reference accuracy: {correct}/5 correctly graded')
"""))

# ---------------------------------------------------------------- optional training
cells.append(md("""## 7. (Optional) Training recipe - needs the APTOS dataset

This is the full recipe that produced the model. It only runs if you point
`DATA_DIR` at an APTOS 2019 checkout (`train_images/` + `train.csv`);
sections 1-6 above work without it."""))

cells.append(code("""# Only execute this cell if you have the dataset locally.
DATA_DIR = os.environ.get('DIABRETINO_DATA_DIR', '')   # <- set to your data folder
if not DATA_DIR:
    print('Set DATA_DIR to your APTOS dataset folder to run training. '
          'The loaded model and all figures in sections 5-6 need no data.')
else:
    from torch.utils.data import Dataset, DataLoader
    from sklearn.model_selection import train_test_split
    import pandas as pd

    class APTOSDataset(Dataset):
        def __init__(self, frame, image_dir, train):
            self.df = frame.reset_index(drop=True)
            self.image_dir = image_dir
            t = [transforms.Resize((224, 224))]
            if train:
                t += [transforms.ColorJitter(0.2, 0.2, 0.2),
                      transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)]
            t += [transforms.ToTensor(), transforms.Normalize(NORM_MEAN, NORM_STD)]
            self.tf = transforms.Compose(t)
        def __len__(self):
            return len(self.df)
        def __getitem__(self, i):
            row = self.df.iloc[i]
            p = os.path.join(self.image_dir, str(row['id_code']) + '.png')
            if not os.path.isfile(p):
                p = os.path.join(self.image_dir, str(row['id_code']) + '.jpg')
            return self.tf(Image.open(p).convert('RGB')), int(row['diagnosis'])

    df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
    parts = [train_test_split(g, test_size=0.2, random_state=42, stratify=g[['diagnosis']])
             for _, g in df.groupby('diagnosis')]
    train_df, val_df = (pd.concat([t for t, _ in parts]).reset_index(drop=True),
                        pd.concat([v for _, v in parts]).reset_index(drop=True))
    train_dl = DataLoader(APTOSDataset(train_df, os.path.join(DATA_DIR, 'train_images'), True),
                          batch_size=8, shuffle=True, num_workers=0)
    val_dl = DataLoader(APTOSDataset(val_df, os.path.join(DATA_DIR, 'train_images'), False),
                        batch_size=8, num_workers=0)

    counts = df['diagnosis'].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
    total = float(counts.sum())
    cls_w = torch.tensor([total / (NUM_CLASSES * max(1.0, float(c))) for c in counts.tolist()],
                         dtype=torch.float32, device=DEVICE)
    model = build_model('hybrid_vit_cnn', pretrained=True).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = nn.CrossEntropyLoss(weight=cls_w)

    for epoch in range(1, 16):
        model.train(); run = seen = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
            run += loss.item() * yb.size(0); seen += yb.size(0)
        model.eval(); y_t, y_p = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                y_p.append(model(xb.to(DEVICE)).argmax(1).cpu()); y_t.append(yb)
        val_acc = float((torch.cat(y_p).numpy() == torch.cat(y_t).numpy()).mean())
        sched.step(val_acc)
        print(f'epoch {epoch:02d}/15  loss={run/seen:.4f}  val_acc={val_acc:.3f}')
"""))

# ---------------------------------------------------------------- notes
cells.append(md("""## Notes & references

- Held-out validation reflects generalisation. **Severe** and **Proliferative**
  are the rarest, most overlapping classes, so they drive the lowest per-class
  recall - expected when reading the confusion matrix.
- This tool is for research / education. It supports - and does not replace -
  an ophthalmologist.

**References**
- Wilkinson et al., ICDR disease severity scale, *Ophthalmology* 2003
- Hu et al., Squeeze-and-Excitation Networks, CVPR 2018
- Dosovitskiy et al., ViT, ICLR 2021
- Selvaraju et al., Grad-CAM, ICCV 2017
- APTOS 2019 Kaggle competition dataset"""))

nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}},
    "nbformat": 4, "nbformat_minor": 5}

out = NOTEBOOK_DIR / "DiabRetino.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(f"Wrote {out}  ({out.stat().st_size//1024} KB, {len(cells)} cells)")
