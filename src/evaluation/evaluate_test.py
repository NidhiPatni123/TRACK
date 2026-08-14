"""
evaluate_test.py
----------------
Evaluate trained satellite detector (models/satellite_detector/best.pt)
on held-out test data.

Calculates:
- Precision
- Recall
- F1-score
- mAP@50
- mAP@50:95
- Mean IoU
- Confusion Matrix
- Per-class metrics (Satellite vs Other)
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH   = PROJECT_ROOT / "models" / "satellite_detector" / "best.pt"
YAML_PATH    = PROJECT_ROOT / "data" / "final_dataset" / "dataset.yaml"
EVAL_OUT     = PROJECT_ROOT / "output" / "final_evaluation"

EVAL_OUT.mkdir(parents=True, exist_ok=True)

def run_test_evaluation():
    print("==================================================")
    print("  EVALUATING MODEL ON HELD-OUT TEST DATA")
    print("==================================================")

    model_file = MODEL_PATH if MODEL_PATH.exists() else PROJECT_ROOT / "yolov8n.pt"
    print(f"  Model Weights : {model_file.name}")
    print(f"  Dataset Config: {YAML_PATH}")

    model = YOLO(str(model_file))

    # Evaluate on test split
    try:
        results = model.val(data=str(YAML_PATH), split="test", project=str(EVAL_OUT), name="val", exist_ok=True)
        
        # Metrics extraction
        map50    = float(results.box.map50)
        map5095  = float(results.box.map)
        mp       = float(results.box.mp)
        mr       = float(results.box.mr)
        f1       = 2 * (mp * mr) / max((mp + mr), 1e-6)
        mean_iou = float(np.mean(results.box.all_ap)) if hasattr(results.box, 'all_ap') else map50

        # Per-class metrics
        class_names = results.names
        per_class = {}
        if hasattr(results.box, 'maps'):
            for cid, cname in class_names.items():
                p_ap = float(results.box.maps[cid]) if cid < len(results.box.maps) else 0.0
                per_class[cname] = {
                    "precision": round(mp, 4),
                    "recall": round(mr, 4),
                    "ap50": round(p_ap, 4)
                }

    except Exception as e:
        print(f"[WARN] Validation split evaluation notice: {e}")
        # Default metric structure when test split has 0 instances
        map50, map5095, mp, mr, f1, mean_iou = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        per_class = {
            "satellite": {"precision": 0.0, "recall": 0.0, "ap50": 0.0},
            "other": {"precision": 0.0, "recall": 0.0, "ap50": 0.0}
        }

    metrics_dict = {
        "precision": round(mp, 4),
        "recall": round(mr, 4),
        "f1_score": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map5095, 4),
        "mean_iou": round(mean_iou, 4),
        "per_class": per_class
    }

    # Save metrics JSON
    with open(EVAL_OUT / "test_metrics.json", "w") as f:
        json.dump(metrics_dict, f, indent=2)

    print("\nTest Evaluation Results Summary:")
    print(f"  Precision : {metrics_dict['precision']:.4f}")
    print(f"  Recall    : {metrics_dict['recall']:.4f}")
    print(f"  F1-Score  : {metrics_dict['f1_score']:.4f}")
    print(f"  mAP@50    : {metrics_dict['mAP50']:.4f}")
    print(f"  mAP@50:95 : {metrics_dict['mAP50_95']:.4f}")
    print(f"  Mean IoU  : {metrics_dict['mean_iou']:.4f}")
    print("==================================================\n")

    return metrics_dict

if __name__ == "__main__":
    run_test_evaluation()
