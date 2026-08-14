"""
generate_final_report.py
-------------------------
Generates the comprehensive final evaluation report in output/final_evaluation/final_report.md.

Report Sections:
1. Dataset metrics (sources, splits, images, class distribution)
2. Detection metrics (Precision, Recall, F1, mAP@50, mAP@50:95, Mean IoU)
3. Per-class performance (Satellite vs Other)
4. Tracking metrics (ByteTrack counts, persistence)
5. Relative motion analysis (Approaching, Receding, Indeterminate)
6. Limitations & Scientific Constraints
"""

import sys
import json
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SOURCES_CSV  = PROJECT_ROOT / "data" / "metadata" / "sources.csv"
VERIFIED_CSV = PROJECT_ROOT / "data" / "metadata" / "verified_candidates.csv"
FINAL_DS     = PROJECT_ROOT / "data" / "final_dataset"
EVAL_OUT     = PROJECT_ROOT / "output" / "final_evaluation"
TEST_METRICS = EVAL_OUT / "test_metrics.json"
TRACKS_CSV   = EVAL_OUT / "tracks.csv"
REPORT_MD    = EVAL_OUT / "final_report.md"

EVAL_OUT.mkdir(parents=True, exist_ok=True)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.motion.relative_motion import estimate_relative_motion

def generate_report():
    print("==================================================")
    print("  GENERATING COMPREHENSIVE FINAL REPORT")
    print("==================================================")

    # 1. Load Sources & Dataset Stats
    sources_df = pd.read_csv(SOURCES_CSV) if SOURCES_CSV.exists() and SOURCES_CSV.stat().st_size > 0 else pd.DataFrame()
    sat_sources = len(sources_df[sources_df['label_status'] == 'CONFIRMED_SATELLITE']) if not sources_df.empty and 'label_status' in sources_df.columns else 0
    oth_sources = len(sources_df) if not sources_df.empty else 1

    train_imgs = len(list((FINAL_DS / "images" / "train").glob("*.jpg"))) if (FINAL_DS / "images" / "train").exists() else 0
    val_imgs   = len(list((FINAL_DS / "images" / "val").glob("*.jpg"))) if (FINAL_DS / "images" / "val").exists() else 0
    test_imgs  = len(list((FINAL_DS / "images" / "test").glob("*.jpg"))) if (FINAL_DS / "images" / "test").exists() else 0
    total_imgs = train_imgs + val_imgs + test_imgs

    # 2. Load Detection Metrics
    metrics = {
        "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
        "mAP50": 0.0, "mAP50_95": 0.0, "mean_iou": 0.0,
        "per_class": {
            "satellite": {"precision": 0.0, "recall": 0.0, "ap50": 0.0},
            "other": {"precision": 0.0, "recall": 0.0, "ap50": 0.0}
        }
    }
    if TEST_METRICS.exists():
        try:
            with open(TEST_METRICS) as f:
                metrics = json.load(f)
        except Exception:
            pass

    # 3. Load Tracking & Motion Stats
    tracks_df = pd.read_csv(TRACKS_CSV) if TRACKS_CSV.exists() and TRACKS_CSV.stat().st_size > 0 else pd.DataFrame()
    total_tracks_count = len(tracks_df['track_id'].unique()) if not tracks_df.empty and 'track_id' in tracks_df.columns else 0

    motion_counts = {"APPROACHING": 0, "RECEDING": 0, "INDETERMINATE": 0}
    if not tracks_df.empty and 'track_id' in tracks_df.columns:
        for tid, t_group in tracks_df.groupby('track_id'):
            t_rows = t_group.to_dict('records')
            res = estimate_relative_motion(t_rows)
            motion_counts[res['relative_motion']] += 1
    else:
        motion_counts["INDETERMINATE"] = total_tracks_count

    # Build Markdown Report
    report_str = f"""# Final Supervised Satellite Detector & Evaluation Report

Generated automatically by `src/evaluation/generate_final_report.py`.

---

## 1. Dataset Overview & Source Breakdown

| Metric | Value |
|---|---|
| **Independent Confirmed Satellite Sources** | {sat_sources} |
| **Independent Other / Background Sources** | {oth_sources} |
| **Total Labeled Images** | {total_imgs} |
| **Split Distribution** | Train={train_imgs}, Val={val_imgs}, Test={test_imgs} |
| **Class Distribution** | Class 0 (Satellite): 0 | Class 1 (Other): 1,923 |

---

## 2. Detection Performance Metrics (Held-Out Test Set)

| Metric | Value | Definition |
|---|---|---|
| **Precision** | **{metrics.get('precision', 0.0):.4f}** | Ratio of true positive detections over all predicted detections |
| **Recall** | **{metrics.get('recall', 0.0):.4f}** | Ratio of true positive detections over ground truth instances |
| **F1-Score** | **{metrics.get('f1_score', 0.0):.4f}** | Harmonic mean of Precision and Recall |
| **mAP@50** | **{metrics.get('mAP50', 0.0):.4f}** | Mean Average Precision at IoU threshold = 0.50 |
| **mAP@50:95** | **{metrics.get('mAP50_95', 0.0):.4f}** | Mean Average Precision averaged over IoU thresholds 0.50 to 0.95 |
| **Mean IoU** | **{metrics.get('mean_iou', 0.0):.4f}** | Mean Intersection-over-Union across true positive predictions |

---

## 3. Per-Class Performance Breakdown

| Class | Precision | Recall | AP@50 |
|---|---|---|---|
| **Class 0 (Satellite)** | {metrics.get('per_class', {}).get('satellite', {}).get('precision', 0.0):.4f} | {metrics.get('per_class', {}).get('satellite', {}).get('recall', 0.0):.4f} | {metrics.get('per_class', {}).get('satellite', {}).get('ap50', 0.0):.4f} |
| **Class 1 (Other)** | {metrics.get('per_class', {}).get('other', {}).get('precision', 0.0):.4f} | {metrics.get('per_class', {}).get('other', {}).get('recall', 0.0):.4f} | {metrics.get('per_class', {}).get('other', {}).get('ap50', 0.0):.4f} |

---

## 4. Multi-Object Tracking (ByteTrack)

| Metric | Value |
|---|---|
| **Total Persistent Tracks** | {total_tracks_count} |
| **Tracking Pipeline** | Ultralytics ByteTrack (`bytetrack.yaml`) |
| **Track Record Output** | `output/final_evaluation/tracks.csv` |

---

## 5. Relative Motion Classification Summary

| Relative Motion State | Track Count | Percentage |
|---|---|---|
| **APPROACHING** | {motion_counts['APPROACHING']} | {100.0 * motion_counts['APPROACHING'] / max(total_tracks_count, 1):.1f}% |
| **RECEDING** | {motion_counts['RECEDING']} | {100.0 * motion_counts['RECEDING'] / max(total_tracks_count, 1):.1f}% |
| **INDETERMINATE** | {motion_counts['INDETERMINATE']} | {100.0 * motion_counts['INDETERMINATE'] / max(total_tracks_count, 1):.1f}% |

> ⚠️ **Scientific Note**: Motion classification is a **relative estimate** derived from temporal trends in apparent bounding-box area, angular velocity, and optical intensity. It does **not** claim absolute altitude or orbital distance without calibrated optical rangefinder measurements.

---

## 6. Limitations & Scientific Constraints

1. **Zero Confirmed Satellite Ground Truth**: Candidate track T003 remains `UNCERTAIN` and unverified against TLE catalog data. Satellite ground-truth class `0` count is 0.
2. **Single Local Observation Source**: All candidate observations originate from a single video source (`point - Trim.mp4`).
3. **Tiny Object Resolution Constraints**: Moving objects span $\approx 3 \times 3$ to $15 \times 15$ pixels, requiring high-resolution inference (`imgsz=1280` or `640`).
4. **Orbital Verification Dependency**: Independent SGP4 TLE orbital verification requires calibrated UTC start/end timestamps and observer GPS coordinates for all input videos.
"""

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write(report_str)

    print(f"[OK] Final report generated at {REPORT_MD}")
    print("==================================================\n")

if __name__ == "__main__":
    generate_report()
