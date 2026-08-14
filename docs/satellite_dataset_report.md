# Satellite Dataset Report (Stage 2)

Generated automatically by `src/dataset/validate.py` and dataset construction pipeline.

> ⚠️ **Ground Truth Label Notice**: This dataset separates candidate target objects from confirmed classifications. No samples have been assigned to class `0 (satellite)` because no TLE/NORAD catalog confirmed satellite observations exist yet in the dataset. Candidate track T003 remains in `data/dataset/` (`moving_object`) uncorrupted.

---

## 1. Summary Metrics

| Metric | Value |
|---|---|
| **Total Images** | 181 |
| **Total Labels** | 1,923 |
| **Source Video** | `video/point - Trim.mp4` |
| **Validation Status** | **PASSED** (0 broken, 0 out-of-bounds, 0 duplicates, 0 leakage) |

---

## 2. Split Distribution

| Split | Images | Labels (`1: other`) | Labels (`0: satellite`) |
|---|---|---|---|
| **Train** | 122 | 1,278 | 0 |
| **Val** | 29 | 346 | 0 |
| **Test** | 30 | 299 | 0 |
| **Total** | **181** | **1,923** | **0** |

---

## 3. Class Counts & Definition

| Class ID | Class Name | Total Count | Description |
|---|---|---|---|
| `0` | `satellite` | 0 | Confirmed satellite optical ground truth (Awaiting verified TLE data) |
| `1` | `other` | 1,923 | Stars, background point sources, camera artifacts, non-T003 candidate tracks |

---

## 4. Confirmed vs Candidate Sample Breakdown

- **Confirmed Ground-Truth Satellites**: 0 samples
- **Confirmed Non-Satellite (`other`) Samples**: 1,923 samples (stars, optical background points, noise)
- **Candidate Track T003 Status**: Retained in `data/dataset/` as unconfirmed `moving_object` candidate (489 tracking frames). Not included in `satellite_dataset` to prevent ground truth contamination.

---

## 5. Known Limitations

1. **Zero Positive Satellite Labels**: Cannot train a final `satellite` binary/multi-class classifier without independently confirmed satellite examples.
2. **Single Source Video**: All 181 frames originate from one video clip (`point - Trim.mp4`, 914x658 px).
3. **Imbalanced Class Distribution**: Currently 100% `other` class (1,923 labels vs 0 satellite labels). Model training must wait until positive satellite data is integrated.
