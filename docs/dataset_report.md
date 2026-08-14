# Dataset Report — SAT-TRACK-AI moving_object

Generated automatically. Class `0 = moving_object` corresponds to T003 candidate.

> ⚠️ T003 is classified as **LIKELY_SATELLITE** based on motion evidence, but is
> NOT independently confirmed as a satellite. Label used: `moving_object`.

## Summary

| Metric | Value |
|---|---|
| Total images | 132 |
| Positive images (with label) | 62 |
| Negative images (background) | 70 |
| Valid labels verified | 132 |
| Label errors | 0 |

## Split Distribution

| Split | Positive | Negative | Total |
|---|---|---|---|
| Train | 43 | 55 | 98 |
| Val   | 9  | 7  | 16 |
| Test  | 10 | 8 | 18 |
| **Total** | **62** | **70** | **132** |

## Split Strategy

Temporal split — no data leakage:
- **Train**: T003 frames 0–340 (first 70% of trajectory) + neg frames 489–826 (first 70%)
- **Val**: T003 frames 341–408 (next 15%) + neg frames 827–893 (next 15%)
- **Test**: T003 frames 409–488 (last 15%) + neg frames 894–952 (last 15%)
- Off-target negatives (Neg-B): all assigned to train

## Class Distribution

| Class | Count |
|---|---|
| 0: moving_object | 62 |
| (background/empty) | 70 |

## Positive Sample Details

- Source: T003 track (frames 0–488, detected in 489 frames)
- Sampling: every 8 frames ≈ varied positions
- Bbox: actual tracker bbox + 4px padding each side (min 15px)
- Mean T003 bbox: ~5×5px → padded to ~15×15px

## Negative Sample Details

- **Neg-A**: Frames 489–952 (T003 absent from scene), sampled every 9 frames
- **Neg-B**: T003-present frames with T003 region zeroed out, every 20 frames

## Image Resolution

914 × 658 px (original video resolution)
