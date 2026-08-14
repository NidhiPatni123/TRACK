# Final Dataset Quality Control Report

Generated automatically by `src/dataset/quality_control.py`.

## 1. Summary Metrics

| Metric | Value |
|---|---|
| **Total Final Images** | 181 |
| **Class 0 (Satellite) Instances** | 0 |
| **Class 1 (Other) Instances** | 1923 |
| **Total Labeled Objects** | 1923 |
| **Source Video Count** | 1 (`point - Trim.mp4`) |

---

## 2. Source-Isolated Split Distribution

| Split | Images | Class 0 (Satellite) | Class 1 (Other) | Total Objects |
|---|---|---|---|---|
| **Train** | 181 | 0 | 1923 | 1923 |
| **Val** | 0 | 0 | 0 | 0 |
| **Test** | 0 | 0 | 0 | 0 |
| **Total** | **181** | **0** | **1923** | **1923** |

---

## 3. Data Integrity & Validation Checks

- **Broken Images**: PASSED (0 unreadable image files)
- **Invalid YOLO Labels**: PASSED (0 invalid annotations)
- **Out of Bounds Boxes**: PASSED (0 out-of-bounds boxes)
- **Image Hash Duplication**: PASSED (0 duplicate image files)
- **Source Leakage**: PASSED (0 cross-split image collisions)
- **Class Balance**: ⚠️ **IMBALANCED** (0 satellite instances vs 1923 other instances)

---

## 4. Pre-Training Validation Status

> 🛑 **STATUS: READY FOR BASELINE FINE-TUNING & METRIC PIPELINE VALIDATION**
>
> **Notice**: The dataset contains zero confirmed positive satellite labels because candidate T003 is `UNCERTAIN` and unverified against TLE catalog data. Baseline training will validate pipeline convergence, loss calculation, and inference tracking capabilities.
