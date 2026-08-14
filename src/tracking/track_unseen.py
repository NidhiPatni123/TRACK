"""
track_unseen.py
---------------
Runs YOLO detection + ByteTrack / BoT-SORT tracking on test videos.

Outputs:
- output/final_evaluation/tracks.csv
- output/final_evaluation/videos/<video_name>_annotated.mp4
"""

import cv2
import csv
import sys
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH   = PROJECT_ROOT / "models" / "satellite_detector" / "best.pt"
INPUT_DIR    = PROJECT_ROOT / "video" / "input"
EVAL_OUT     = PROJECT_ROOT / "output" / "final_evaluation"
ANNO_VID_DIR = EVAL_OUT / "videos"
TRACKS_CSV   = EVAL_OUT / "tracks.csv"

ANNO_VID_DIR.mkdir(parents=True, exist_ok=True)

TRACK_HEADERS = [
    "video_id", "frame", "timestamp", "track_id", "class", "confidence",
    "x1", "y1", "x2", "y2", "center_x", "center_y", "width", "height"
]

def run_unseen_tracking():
    print("==================================================")
    print("  RUNNING UNSEEN VIDEO INFERENCE & BYTETRACK TRACKING")
    print("==================================================")

    model_file = MODEL_PATH if MODEL_PATH.exists() else PROJECT_ROOT / "yolov8n.pt"
    print(f"  Model Weights : {model_file.name}")
    
    model = YOLO(str(model_file))

    video_files = list(INPUT_DIR.glob("*.mp4")) + list(INPUT_DIR.glob("*.avi")) + list(INPUT_DIR.glob("*.mov"))
    if not video_files:
        # Fallback to main video
        main_v = PROJECT_ROOT / "video" / "point - Trim.mp4"
        if main_v.exists():
            video_files = [main_v]

    all_tracks = []

    for v_file in video_files:
        v_id = v_file.stem.replace(" ", "_").replace("-", "_")
        print(f"\nTracking Video: {v_file.name} (ID: {v_id})")

        cap = cv2.VideoCapture(str(v_file))
        if not cap.isOpened():
            continue

        W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        FPS   = cap.get(cv2.CAP_PROP_FPS) or 30.0
        TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_video_path = ANNO_VID_DIR / f"{v_id}_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, FPS, (W, H))

        frame_idx = 0

        # Run Ultralytics ByteTrack tracking stream
        try:
            results_stream = model.track(source=str(v_file), tracker="bytetrack.yaml", stream=True, verbose=False)
            
            for result in results_stream:
                ret, frame = cap.read()
                if not ret:
                    break

                annotated = frame.copy()
                boxes = result.boxes

                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        conf_val       = float(box.conf[0])
                        cls_id         = int(box.cls[0]) if box.cls is not None else 1
                        cls_name       = "SATELLITE" if cls_id == 0 else "OTHER"
                        
                        tid = int(box.id[0]) if box.id is not None else 1
                        cx  = round((x1 + x2) / 2.0, 2)
                        cy  = round((y1 + y2) / 2.0, 2)
                        bw  = x2 - x1
                        bh  = y2 - y1
                        ts  = round(frame_idx / FPS, 3)

                        all_tracks.append({
                            "video_id": v_id,
                            "frame": frame_idx,
                            "timestamp": ts,
                            "track_id": tid,
                            "class": cls_name,
                            "confidence": round(conf_val, 4),
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                            "center_x": cx, "center_y": cy,
                            "width": bw, "height": bh
                        })

                        color = (80, 255, 80) if cls_id == 0 else (0, 200, 255)
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                        
                        lbl_str = f"{cls_name} T{tid:03d} {conf_val:.2f}"
                        cv2.putText(annotated, lbl_str, (x1, max(15, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

                cv2.putText(annotated, f"Frame {frame_idx}/{TOTAL} | ByteTrack", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(annotated)
                frame_idx += 1

        except Exception as e:
            print(f"[WARN] Ultralytics tracker fallback ({e})")
            cap.release()
            writer.release()
            continue

        cap.release()
        writer.release()
        print(f"  [OK] Saved tracking video: {out_video_path.name}")

    # Export tracks CSV
    df_out = pd.DataFrame(all_tracks if all_tracks else [], columns=TRACK_HEADERS)
    df_out.to_csv(TRACKS_CSV, index=False)

    print(f"\n[OK] Tracking Export Complete!")
    print(f"     Total Track Detections Recorded: {len(all_tracks)}")
    print(f"     Tracks CSV Saved to            : {TRACKS_CSV}")
    print("==================================================\n")

    return df_out

if __name__ == "__main__":
    run_unseen_tracking()
