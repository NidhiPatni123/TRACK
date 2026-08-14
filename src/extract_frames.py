"""
extract_frames.py
-----------------
Extracts frames from the project video into data/frames/.

Usage:
    python src/extract_frames.py [--every N] [--max M]

Arguments:
    --every N   Save every Nth frame (default: 10)
    --max   M   Maximum number of frames to save (default: unlimited)
"""

import cv2
import sys
import argparse
from pathlib import Path

# ── paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR    = PROJECT_ROOT / "video"
FRAMES_DIR   = PROJECT_ROOT / "data" / "frames"


def find_video(directory: Path) -> Path:
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    for f in directory.iterdir():
        if f.suffix.lower() in extensions:
            return f
    raise FileNotFoundError(f"No video file found in {directory}")


def extract_frames(video_path: Path, every: int = 10, max_frames: int = None) -> None:
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}", file=sys.stderr)
        sys.exit(1)

    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps     = cap.get(cv2.CAP_PROP_FPS)
    saved   = 0
    idx     = 0

    print(f"[INFO] Video   : {video_path.name}")
    print(f"[INFO] Frames  : {total}  |  FPS: {fps:.2f}")
    print(f"[INFO] Saving every {every} frame(s) -> {FRAMES_DIR}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if idx % every == 0:
            out_path = FRAMES_DIR / f"frame_{idx:06d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved += 1

            if saved % 20 == 0:
                print(f"  Saved {saved} frames so far (frame index {idx})...")

            if max_frames and saved >= max_frames:
                print(f"[INFO] Reached max_frames={max_frames}, stopping.")
                break

        idx += 1

    cap.release()
    print(f"\n[DONE] Extracted {saved} frames → {FRAMES_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract frames from video")
    parser.add_argument("--every", type=int, default=10,
                        help="Save every Nth frame (default: 10)")
    parser.add_argument("--max",   type=int, default=None,
                        help="Maximum frames to save (default: unlimited)")
    args = parser.parse_args()

    video_path = find_video(VIDEO_DIR)
    extract_frames(video_path, every=args.every, max_frames=args.max)
