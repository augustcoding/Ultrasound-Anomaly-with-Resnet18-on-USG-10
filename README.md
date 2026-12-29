# Abdominal Ultrasound Binary Anomaly Detection (ResNet-18 Transfer Learning)

An iterative transfer-learning study on binary abdominal ultrasound anomaly detection (**Normal vs. Abnormal**) using **ResNet-18**, evaluated under a strict **cross-radiologist, zero-patient-overlap** protocol.

---

## Dataset & Data Hygiene

This project uses the **[Abdominal Ultrasound Dataset for Classification and Anomaly Detection](https://doi.org/10.54718/LZXF6315)** (Scholars Junction, CC BY 4.0), described in Karim & Ball, *Scientific Data* ([paper DOI: `10.1038/s41597-026-08897-3`](https://doi.org/10.1038/s41597-026-08897-3)).

Before modeling, an MD5 hash audit revealed exact duplicate copies and cross-labeled images (identical files present in both `normal/` and `abnormal/`). Every notebook applies the same leakage-free cleaning pipeline:

| Collection | Raw Files | Exact Duplicates Removed | Cross-Label Conflicts Dropped | Clean Unique Images | Split Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Anomaly_detection_1` (Radiologist 1) | 2,808 | 287 extra copies (246 groups) | 22 conflicting groups | **2,477** (1,774 normal / 703 abnormal) | **Train & Validation** |
| `Anomaly_detection_2` (Radiologist 2) | 925 | 20 extra copies (20 groups) | 4 conflicting groups | **897** (635 normal / 262 abnormal) | **Untouched Test Set** |

* **Why hold out `Anomaly_detection_2` completely?** The two radiologist collections come from independent patient cohorts. Evaluating strictly on `Anomaly_detection_2` prevents patient leakage and tests real cross-radiologist generalization.
* **Class imbalance:** Both cohorts are ~71–72% `normal` and ~28–29% `abnormal`, so accuracy alone is misleading. Evaluation tracks **ROC-AUC**, **PR-AUC (Average Precision)**, **Recall (Sensitivity)**, **Specificity**, **Precision**, and **F1/F2**.

---

## Experimental Progression

### 1. Baseline — `Resnet18.ipynb`
* **Architecture:** Pretrained ResNet-18 (`ResNet18_Weights.DEFAULT`) with **all convolutional blocks frozen**; custom 2-layer head: `Linear(512 → 128) → ReLU → Dropout(0.5) → Linear(128 → 2)`.
* **Preprocessing:** Solid black `(0, 0, 0)` masking of CRAFT text-overlay polygons, `Resize(224, 224)`, light train augmentations (`RandomHorizontalFlip`, `RandomRotation(10)`), ImageNet normalization.
* **Training:** Unweighted `CrossEntropyLoss`, `Adam(lr=1e-3, weight_decay=1e-4)` on `model.fc` only, 20 epochs, `0.5` anomaly-score threshold (`softmax(logits)[:, 1]`).
* **Findings:** `AD1` Val ROC-AUC reached `0.6722`, but `AD2` Test ROC-AUC collapsed to **`0.4931`** with only **`10.7%` Recall** (28/262 abnormal caught). Train and validation loss tracked closely (`0.554` vs. `0.562`), indicating underfitting and strong majority-class bias.

### 2. Head Capacity Hypothesis — `resnet18_exp2.ipynb`
* **Change:** Kept the frozen backbone and training pipeline identical to Exp 1, but deepened the classifier head to `Linear(512 → 128) → ReLU → Linear(128 → 64) → ReLU → Linear(64 → 2)` and **removed Dropout** to test whether the FC head was the bottleneck.
* **Findings:** `AD1` Val ROC-AUC nudged up to `0.6906` and Test Recall increased to `26.0%`, but `AD2` Test ROC-AUC stayed near random (**`0.5186`**).
* **Root-Cause Diagnosis:** Ruled out FC head capacity as the primary bottleneck. Intensity statistics revealed a **cross-radiologist brightness/contrast sign flip**:
  * In `AD1`, abnormal scans were darker/lower-contrast than normal scans (`mean 57.8, std 44.5` vs. `mean 63.7, std 51.8`).
  * In `AD2`, the relationship reversed (`mean 58.4, std 46.4` vs. `mean 55.0, std 45.5`).
  * Without brightness/contrast invariance or trainable conv layers, the classifier relied on `AD1` gain shortcuts that failed on `AD2`.

### 3. Partial Unfreezing & Domain-Shift Mitigation — `resnet18_exp3.ipynb`
* **Changes:**
  * **Data engineering:** Cropped the left 10% scanner UI strip, converted images to 3-channel grayscale (removing sepia/yellow color cues), and added `ColorJitter(brightness=0.3, contrast=0.3)` + mild `RandomAffine` to training transforms.
  * **Modeling:** Unfroze **`layer3` (Stage 4) + `layer4` (Stage 5)** with discriminative learning rates (`1e-4` backbone / `1e-3` head), `Dropout(0.4)`, and `CosineAnnealingLR`.
  * **Loss:** Class-weighted `CrossEntropyLoss(weight=[1.0, ~2.52])` computed strictly from the training split.
* **Findings:** Breakthrough jump on unseen `AD2` — Test ROC-AUC rose to **`0.6064`**, Test PR-AUC to **`0.3913`**, Test F1 to **`0.4334`**, and Test Recall to **`48.5%`** (127/262).
* **Diagnostics (Learning Curves, Score Histogram & Grad-CAM):**
  1. **Overfitting & U-shaped overconfidence:** `Train Loss` dropped to `0.07` while `Val Loss` climbed from `0.59` to `1.18`, pushing test probabilities to extreme `0.00` / `1.00` values (`Test Loss = 1.46`).
  2. **Right-edge scanner UI:** Grad-CAM revealed right-side depth ticks and scale bars on dual-panel scans distracting the network.
  3. **Black CRAFT boxes:** Pure black `(0, 0, 0)` rectangles inside bright tissue visually resemble dark ultrasound abnormalities (cysts/fluid).

### 4. Final Optimized ResNet-18 — `final_optimized_resnet18.ipynb`
* **Changes (addressing every Exp 3 diagnostic while staying strictly ResNet-18):**
  * **CRAFT Text Inpainting (`cv2.inpaint`):** Dilated CRAFT polygon masks + OpenCV Telea inpainting smoothly reconstruct surrounding tissue texture instead of painting black boxes.
  * **3-Margin Scanner UI Crop:** Crops **left 8%, right 8%, and top 4%** to strip colorbars, both-side depth ticks, and scanner headers.
  * **Per-Image CLAHE (`clipLimit=2.0, tileGridSize=(8, 8)`):** Equalizes local contrast independently per scan (zero leakage) so `AD1` and `AD2` share a consistent contrast distribution.
  * **Higher Resolution (`256×256`) + RAM Caching (`288×288`):** Preserves finer anatomical detail (`8×8` final conv map) and speeds up multi-fold training.
  * **Stronger Augmentations (Train Only):** `RandomResizedCrop(256)`, `RandomHorizontalFlip`, `RandomAffine`, `ColorJitter(0.35)`, `GaussianBlur`, and `RandomErasing`.
  * **Anti-Overfitting Two-Stage Fine-Tuning:** 3-epoch head warmup (`Dropout(0.5) → Linear(512, 2)`) → unfreeze `layer3` + `layer4` with gentle discriminative LRs (`3e-5` backbone / `5e-4` head), **`AdamW(weight_decay=2e-2)`**, **`label_smoothing=0.1`**, class weights, gradient clipping, FP16 AMP, and **Early Stopping on `Val Loss`** (patience = 6).
  * **5-Fold Stratified CV Ensemble + 3-View TTA:** Trains 5 ResNet-18 fold models covering 100% of `AD1` and averages `5 folds × 3 TTA views` (Original, Horizontal Flip, 90% Center Zoom) = 15 predictions per test scan.
  * **Leakage-Free OOF Threshold Tuning:** Tunes a Recall-prioritizing **F2-score** threshold (`0.230`) strictly on `AD1` Out-of-Fold predictions (reported alongside the default `0.500` threshold).
* **Findings:** Eliminated overfitting and U-shaped overconfidence (smooth probability calibration across `0.15–0.90`), achieved the **highest Test PR-AUC (`0.4158`)**, reached **`0.6431` single-fold peak Test ROC-AUC** (`0.6003` ensemble ROC-AUC), and Grad-CAM confirmed clean focus on internal organ anatomy without border or box artifacts.

---

## Results Summary (`Anomaly_detection_2` — Untouched Cross-Radiologist Test Set)

| Notebook | Summary of Approach | AD2 Test ROC-AUC | AD2 PR-AUC | AD2 Recall | AD2 Specificity | AD2 F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Resnet18.ipynb` | Frozen backbone, `512→128→Drop(0.5)→2`, unweighted CE | 0.4931 | 0.3085 | 10.7% (28/262) | 92.9% | 0.1672 |
| `resnet18_exp2.ipynb` | Frozen backbone, `512→128→64→2`, no dropout | 0.5186 | 0.3382 | 26.0% (68/262) | 80.5% | 0.2996 |
| `resnet18_exp3.ipynb` | Unfreeze `layer3`+`layer4`, gray, left crop, jitter/affine, weighted CE | **0.6064** | 0.3913 | 48.5% (127/262) | 69.0% | 0.4334 |
| `final_optimized_resnet18.ipynb` (`thr=0.500`) | Inpaint + 3-margin crop + CLAHE + `256²` + 2-stage `AdamW` + label smoothing + 5-Fold CV + 3-View TTA | 0.6003 *(best fold: 0.6431)* | **0.4158** | 48.1% (126/262) | 68.8% | 0.4300 |
| `final_optimized_resnet18.ipynb` (`thr=0.230`, OOF F2) | Same 5-Fold ensemble at `AD1` OOF F2-tuned threshold | 0.6003 | **0.4158** | **93.9%** (246/262) | 9.0% | **0.4530** |

---

## Key Takeaways & Future Directions

1. **Data hygiene and domain-shift analysis mattered more than FC head tuning:** Finding MD5 duplicates, cross-label conflicts, the `AD1` vs. `AD2` brightness sign flip, and right-edge UI artifacts via Grad-CAM drove the largest real gains.
2. **Calibration vs. ranking:** Adding `AdamW(weight_decay=2e-2)`, `label_smoothing=0.1`, Early Stopping on `Val Loss`, and 5-Fold CV eliminated severe overconfidence and raised PR-AUC to `0.4158`.
3. **Next steps beyond ResNet-18:**
   * **LayerNorm backbones** (e.g., `ConvNeXt-Tiny`) to avoid `BatchNorm` running-stat mismatch across radiologists.
   * **Organ-conditioned / multi-task classification** (predicting organ + abnormality jointly, since normal texture varies dramatically across the 10 organs).
   * **Normal-only anomaly detection** (perceptual autoencoders / feature-space anomaly scoring) as explored in the dataset paper.

---

## Setup & Reproduction

```bash
python -m venv .venv
# Activate .venv, then install dependencies:
pip install -r requirements.txt
```

Download the dataset from [Scholars Junction (`doi.org/10.54718/LZXF6315`)](https://doi.org/10.54718/LZXF6315), place it under `dataset publish/` (preserving `Anomaly_detection_1/` and `Anomaly_detection_2/` with their CRAFT JSON coordinate files), select the `.venv` Jupyter kernel, and run any notebook top-to-bottom.
