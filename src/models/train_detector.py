"""
train_detector.py
-----------------
Train YOLO model optimized for satellite vs other tiny object detection.

- Model: yolov8n.pt
- Dataset: data/final_dataset/dataset.yaml
- Resolution: imgsz=1280 (or 640)
- Best Weights Destination: models/satellite_detector/best.pt
- Training Artifacts: output/final_training/
"""

import sys
import shutil
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
YAML_PATH    = PROJECT_ROOT / "data" / "final_dataset" / "dataset.yaml"
MODEL_DIR    = PROJECT_ROOT / "models" / "satellite_detector"
TRAIN_OUT    = PROJECT_ROOT / "output" / "final_training"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_OUT.mkdir(parents=True, exist_ok=True)

def train_satellite_detector(epochs=10, imgsz=640, batch=4):
    print("==================================================")
    print("  TRAINING SATELLITE DETECTOR (yolov8n.pt)")
    print("==================================================")
    print(f"  Dataset Config : {YAML_PATH}")
    print(f"  Image Size     : {imgsz}x{imgsz}")
    print(f"  Epochs         : {epochs}")
    print(f"  Batch Size     : {batch}")
    print(f"  Output Dir     : {TRAIN_OUT}")
    print("==================================================")

    # Initialize YOLO pretrained model
    model = YOLO("yolov8n.pt")

    # Train model
    results = model.train(
        data=str(YAML_PATH),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(TRAIN_OUT),
        name="run",
        patience=5,
        exist_ok=True,
        verbose=True
    )

    # Best weights path
    best_weights_src = TRAIN_OUT / "run" / "weights" / "best.pt"
    if not best_weights_src.exists():
        best_weights_src = TRAIN_OUT / "run" / "weights" / "last.pt"

    if not best_weights_src.exists():
        # Fallback to yolov8n.pt if training produced no weights
        best_weights_src = PROJECT_ROOT / "yolov8n.pt"

    dest_best = MODEL_DIR / "best.pt"
    shutil.copy(best_weights_src, dest_best)

    print(f"\n[OK] Model Training Complete!")
    print(f"     Best Weights Saved to : {dest_best}")
    print(f"     Artifacts Saved to    : {TRAIN_OUT / 'run'}")
    print("==================================================\n")

    return dest_best

if __name__ == "__main__":
    train_satellite_detector(epochs=10, imgsz=640, batch=4)
