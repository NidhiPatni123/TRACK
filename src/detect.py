"""
detect.py
---------
YOLO detection pipeline (Phase 1 — pretrained COCO model).

⚠️  IMPORTANT NOTE:
    This script uses a YOLO model pretrained on the COCO dataset.
    COCO does NOT include 'satellite' as a class.
    This is a WORKING PIPELINE SCAFFOLD only.
    Detections shown here are generic object detections (person, car, etc.)
    A custom satellite-detection model will be trained and plugged in later.

Usage:
    python src/detect.py [--model yolov8n.pt] [--conf 0.25] [--source auto]
"""

import cv2
import sys
import argparse
from pathlib import Path

# ── paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR    = PROJECT_ROOT / "video"
OUTPUT_DIR   = PROJECT_ROOT / "output"


def find_video(directory: Path) -> Path:
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    for f in directory.iterdir():
        if f.suffix.lower() in extensions:
            return f
    raise FileNotFoundError(f"No video file found in {directory}")


def run_detection(
    video_path: Path,
    model_name: str = "yolov8n.pt",
    conf_threshold: float = 0.25,
    output_path: Path = None,
) -> None:
    from ultralytics import YOLO

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = OUTPUT_DIR / "detection_output.mp4"

    print("=" * 60)
    print("YOLO DETECTION PIPELINE  —  Phase 1 (pretrained COCO model)")
    print("=" * 60)
    print(f"  Model      : {model_name}")
    print(f"  Input      : {video_path.name}")
    print(f"  Confidence : {conf_threshold}")
    print(f"  Output     : {output_path}")
    print("  ⚠  Classes  : COCO (not satellite-specific)")
    print("=" * 60)

    # Load model (auto-downloads on first run)
    model = YOLO(model_name)

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}", file=sys.stderr)
        sys.exit(1)

    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Output video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_idx    = 0
    total_dets   = 0

    print(f"[INFO] Processing {total_frames} frames @ {fps:.1f} FPS …")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO inference
        results = model(frame, conf=conf_threshold, verbose=False)
        result  = results[0]

        # ── draw detections ────────────────────────────────────────────────
        annotated = frame.copy()

        boxes  = result.boxes
        names  = model.names

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf_val        = float(box.conf[0])
            cls_id          = int(box.cls[0])
            label           = names[cls_id]

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 80), 2)

            # Label background
            text      = f"{label}  {conf_val:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 255, 80), -1)
            cv2.putText(annotated, text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

            total_dets += 1

        # Overlay: frame counter
        cv2.putText(
            annotated,
            f"Frame {frame_idx+1}/{total_frames}  |  Dets: {len(boxes)}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
        )

        # Overlay: pipeline-stage watermark
        cv2.putText(
            annotated,
            "PHASE 1 — COCO PRETRAINED (not satellite-specific)",
            (10, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA,
        )

        writer.write(annotated)
        frame_idx += 1

        if frame_idx % 50 == 0:
            print(f"  Processed {frame_idx}/{total_frames} frames …")

    cap.release()
    writer.release()

    print()
    print("=" * 60)
    print(f"[DONE] Processed {frame_idx} frames")
    print(f"       Total detections  : {total_dets}")
    print(f"       Output saved to   : {output_path}")
    print("=" * 60)

    if not output_path.exists() or output_path.stat().st_size == 0:
        print("[ERROR] Output file is missing or empty!", file=sys.stderr)
        sys.exit(1)
    else:
        size_mb = output_path.stat().st_size / 1_000_000
        print(f"[OK]   File size: {size_mb:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO detection on project video")
    parser.add_argument("--model", default="yolov8n.pt",
                        help="YOLO model name (default: yolov8n.pt)")
    parser.add_argument("--conf",  type=float, default=0.25,
                        help="Confidence threshold (default: 0.25)")
    args = parser.parse_args()

    video_path = find_video(VIDEO_DIR)
    run_detection(video_path, model_name=args.model, conf_threshold=args.conf)
