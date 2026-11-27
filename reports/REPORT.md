# DiabRetino — Diabetic Retinopathy Severity Grading
### Evaluation Report · Flagship Model Diagnostics & Reference Data

*Dataset: APTOS 2019 Diabetic Retinopathy (3,662 train / 733 held-out) ·
Device: NVIDIA RTX 3050 (4 GB) · Framework: PyTorch ·
Flagship: **SE-ResNet18 + Vision Transformer hybrid** (learned-gate fusion)*

> All figures in this report live in the `figures/` folder next to this file
> (relative links), so they render in GitHub, a browser, or a markdown
> viewer. Every chart is produced by **inference only** — no retraining.

---

## 1. Summary

DiabRetino grades a retinal (fundus) photograph into one of the five **ICDR**
severity stages — No_DR, Mild, Moderate, Severe, Proliferative DR — and issues
a printable clinical report with a Grad-CAM attention map.

The **flagship** model fuses a Squeeze-and-Excitation ResNet18 (local lesion
texture) with a Vision Transformer (global vascular context) through a learned
gate. It is fine-tuned from ImageNet weights with class-weighted cross
entropy and reduce-on-plateau learning-rate scheduling, then evaluated on a
**held-out 20% split** with plain single-view inference.

The live evaluation below reproduces the saved report value exactly,
confirming the shipped checkpoint, code, and this document agree.

**Headline results (held-out 20% validation, n = 733):**

| Metric | Value |
| --- | ---: |
| **Accuracy** | **74.6%** |
| Macro F1 | 53.7% |
| Macro AUC | 0.903 |

The strong AUC (0.90) against a middling macro-F1 (54%) is the signature of a
well-calibrated model on an **imbalanced** dataset: it ranks severity very
well, but the rare high-severity classes are hard to recall precisely.

---

## 2. Class distribution

The training set is heavily imbalanced — No_DR is nearly half, Proliferative
DR under 8%:

![Class distribution](figures/06_class_distribution.png)

| Class | Count | % |
| --- | ---: | ---: |
| No_DR | 1,805 | 49.3% |
| Mild | 370 | 10.1% |
| Moderate | 999 | 27.3% |
| Severe | 193 | 5.3% |
| Proliferate_DR | 295 | 8.1% |

Inverse-frequency class weights are applied so the rare, high-severity classes
contribute more to the loss without suppressing the majority class.

---

## 3. Training progress

![Training curve](figures/01_training_curve.png)

The checkpoint stores a 14-epoch held-out validation curve ending at
**0.746**, matching the independent live evaluation.

---

## 4. Flagship model

### Confusion matrix

Rows = actual, columns = predicted. The No_DR diagonal is very strong (357/373
≈ 96%); remaining error concentrates in the two adjacent severities
(Mild↔Moderate) and, most, the rare **Proliferative** stage, which the model
frequently folds back into Severe or Moderate.

![Flagship confusion matrix](figures/02_confusion_matrix.png)

### Per-class precision / recall / F1

![Per-class P/R/F1](figures/03_per_class_prf.png)

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| No_DR | 0.95 | 0.99 | 0.97 | 361 |
| Mild | 0.51 | 0.61 | 0.55 | 74 |
| Moderate | 0.66 | 0.57 | 0.61 | 200 |
| Severe | 0.32 | 0.69 | 0.44 | 39 |
| Proliferate_DR | 0.40 | 0.07 | 0.12 | 59 |

### ROC curves

One-vs-rest ROC curves for all five stages. The macro AUC of **0.903** shows
excellent overall separability, driven largely by the clean No_DR vs.
pathological boundary; the Severe/Proliferative curves are the weaker ones.

![ROC curves](figures/04_roc_curves.png)

### Precision–recall curves

Complementary to the ROC: on this imbalanced data, the average-precision
scores per class show No_DR is near-perfect while the rare stages are weak.

![Precision-recall curves](figures/07_precision_recall_curves.png)

### Calibration

Does the model's stated confidence match its realised accuracy? The reliability
curves sit near the diagonal for No_DR/Mild/Moderate but over-confident for the
rare stages.

![Calibration curves](figures/08_calibration_curves.png)

### Confidence analysis

Accuracy binned by the model's maximum predicted probability. The model "knows
what it knows": when it is ≥80% confident it is right 87–99% of the time; in
the 40–60% band it is right only ~54% of the time.

![Confidence analysis](figures/09_confidence_analysis.png)

> **Clinical note:** in practice a Severe→Proliferative miss is far less
> consequential than a No_DR→Severe one, because both the Severe and
> Proliferative stages warrant urgent referral. The high No_DR precision (0.95)
> is therefore the most operationally important figure.

---

## 5. Reference ICDR fundus scans

The built-in reference set the site uses for one-click testing, spanning all
five stages. Each panel shows the input fundus (top) and the model's Grad-CAM
attention overlay (bottom) for the live prediction — 4 of 5 stages are
correctly graded (Proliferative is called Moderate, the known weak case).

![Reference sample outputs with Grad-CAM](figures/05_sample_outputs.png)

### 5-class probability distributions on each reference scan

The full probability the model assigns to every stage on the reference set —
a direct view of where it is and isn't certain.

![Reference probabilities](figures/11_reference_probabilities.png)

---

## 6. Error case study

The held-out errors, with their Grad-CAM maps. The dominant failure mode is
the rare high-severity stages (Severe / Proliferative) being folded back into
the adjacent Moderate class — consistent with the confusion matrix.

![Error case study](figures/10_error_case_study.png)

---

## 7. Reproducing every figure

All charts above are generated by `backend/make_figures.py` from the trained
checkpoint and the saved dataset — **no retraining**:

```bash
cd backend
python make_figures.py
# -> reports/figures/01_training_curve.png  ... 11_reference_probabilities.png
# -> reports/flagship_eval.json
```

## 8. The full standalone notebook

`notebook/DiabRetino.ipynb` is a **fully self-contained** notebook: it
inlines all model / Grad-CAM / preprocessing code and ships its own assets
(the trained checkpoint, saved metrics, and the 5 reference scans) in
`notebook/assets/`. It runs end-to-end with **no dependency on the backend or
a dataset folder** — evaluation, every figure, live reference predictions and
Grad-CAM overlays are produced entirely from its bundled assets. Copy the
`notebook/` folder anywhere and open it; a training cell is included
(offline) for those who want to reproduce the model from the APTOS dataset.
It contains **no personal names or machine-specific paths**.

---

*Research / educational screening tool — supports, and does not replace, an
ophthalmologist.*
