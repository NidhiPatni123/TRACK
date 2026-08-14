"""
video_info.py
-------------
Reads the project video and prints metadata:
  - filename, width, height, FPS, total frames, duration
"""

import cv2
import sys
from pathlib import Path

# ── locate the video ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR    = PROJECT_ROOT / "video"

def find_video(directory: Path) -> Path:
    """Return the first video file found in the given directory."""
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    for f in directory.iterdir():
        if f.suffix.lower() in extensions:
            return f
    raise FileNotFoundError(f"No video file found in {directory}")


def print_video_info(video_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}", file=sys.stderr)
        sys.exit(1)

    width       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps         = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration     = total_frames / fps if fps > 0 else 0.0

    cap.release()

    print("=" * 50)
    print("VIDEO INFORMATION")
    print("=" * 50)
    print(f"  File       : {video_path.name}")
    print(f"  Full path  : {video_path}")
    print(f"  Width      : {width} px")
    print(f"  Height     : {height} px")
    print(f"  FPS        : {fps:.2f}")
    print(f"  Frames     : {total_frames}")
    print(f"  Duration   : {duration:.2f} s  ({duration/60:.2f} min)")
    print("=" * 50)


if __name__ == "__main__":
    video_path = find_video(VIDEO_DIR)
    print_video_info(video_path)
