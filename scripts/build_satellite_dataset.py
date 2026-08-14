"""
build_satellite_dataset.py
--------------------------
Build the Stage 2 dataset for distinguishing 'satellite' (0) vs 'other' (1).

STRICT GROUND TRUTH RULES:
1. Do NOT label T003 as a confirmed satellite (class 0 = satellite count remains 0).
2. T003 is excluded from satellite labels to avoid fabricating ground truth.
3. Non-T003 detections (stars, background noise points, camera artifacts, non-target tracks)
   are extracted and assigned class 1 ('other').
4. Temporal splits (70/15/15) are strictly maintained to prevent data leakage.

Structure:
  data/satellite_dataset/
    images/train, val, test
    labels/train, val, test
"""

import cv2
import csv
import shutil
from pathlib import Path
from collections import defaultdict

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH   = PROJECT_ROOT / "video" / "point - Trim.mp4"
MOT_CSV      = PROJECT_ROOT / "output" / "tracks" / "motion_candidates.csv"
DS_ROOT      = PROJECT_ROOT / "data" / "satellite_dataset"

SPLITS = ["train", "val", "test"]
SPLIT_DIRS = {sp: {
    "images": DS_ROOT / "images" / sp,
    "labels": DS_ROOT / "labels" / sp,
} for sp in SPLITS}

# Reset / prepare output directories
if DS_ROOT.exists():
    shutil.rmtree(DS_ROOT)

for sp in SPLITS:
    SPLIT_DIRS[sp]["images"].mkdir(parents=True, exist_ok=True)
    SPLIT_DIRS[sp]["labels"].mkdir(parents=True, exist_ok=True)

TARGET_TID   = 3    # Candidate moving object track (unconfirmed satellite)
CLASS_SAT    = 0    # Satellite (confirmed ground truth) - Currently 0 samples
CLASS_OTHER  = 1    # Other (stars, background points, cloud/camera artifacts, non-T003 tracks)

BBOX_PAD     = 4    # Padding around bounding box
MIN_BBOX     = 15   # Minimum bounding box size in pixels

# Temporal split boundaries (matching 70% / 15% / 15%)
# Window 1 (frames 0..488):
W1_TRAIN_END = 340
W1_VAL_END   = 408

# Window 2 (frames 489..952):
W2_TRAIN_END = 813
W2_VAL_END   = 883

def assign_split(frame_num):
    if frame_num <= 488:
        if frame_num <= W1_TRAIN_END:
            return "train"
        elif frame_num <= W1_VAL_END:
            return "val"
        else:
            return "test"
    else:
        if frame_num <= W2_TRAIN_END:
            return "train"
        elif frame_num <= W2_VAL_END:
            return "val"
        else:
            return "test"

# Load candidate tracks
tracks_by_frame = defaultdict(list)
non_t003_track_ids = set()

with open(MOT_CSV) as f:
    for row in csv.DictReader(f):
        tid = int(row['track_id'])
        entry = {
            'track_id': tid,
            'frame': int(row['frame']),
            'x1': int(row['x1']), 'y1': int(row['y1']),
            'x2': int(row['x2']), 'y2': int(row['y2']),
            'cx': float(row['center_x']), 'cy': float(row['center_y']),
            'w': int(row['width']), 'h': int(row['height']),
        }
        if tid != TARGET_TID:
            tracks_by_frame[entry['frame']].append(entry)
            non_t003_track_ids.add(tid)

print(f"Loaded {len(non_t003_track_ids)} non-T003 tracks across {len(tracks_by_frame)} frames.")

# Video metadata
cap = cv2.VideoCapture(str(VIDEO_PATH))
W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
TOTAL_FRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

def make_yolo_box(x1, y1, x2, y2, img_w, img_h, pad=BBOX_PAD, min_side=MIN_BBOX):
    x1p = max(0, x1 - pad)
    y1p = max(0, y1 - pad)
    x2p = min(img_w, x2 + pad)
    y2p = min(img_h, y2 + pad)
    bw  = max(min_side, x2p - x1p)
    bh  = max(min_side, y2p - y1p)
    cx  = (x1p + x2p) / 2.0
    cy  = (y1p + y2p) / 2.0
    if cx - bw / 2.0 < 0:
        cx = bw / 2.0
    elif cx + bw / 2.0 > img_w:
        cx = img_w - bw / 2.0
    if cy - bh / 2.0 < 0:
        cy = bh / 2.0
    elif cy + bh / 2.0 > img_h:
        cy = img_h - bh / 2.0
    return (cx / img_w, cy / img_h, bw / img_w, bh / img_h)

# Sampling strategy: sample every 6th frame containing non-T003 detections
# plus every 10th frame in the background window
sample_frames = sorted([f for f in tracks_by_frame.keys() if f % 6 == 0] +
                       [f for f in range(489, TOTAL_FRAMES, 12)])
sample_frames = sorted(list(set(sample_frames)))

counts = {"train": 0, "val": 0, "test": 0}
labels_written = {"train": 0, "val": 0, "test": 0}
class_counts = {CLASS_SAT: 0, CLASS_OTHER: 0}

frame_idx = 0
needed_set = set(sample_frames)

print(f"Extracting {len(sample_frames)} frames for satellite_dataset...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    if frame_idx in needed_set:
        split = assign_split(frame_idx)
        img_name = f"frame_{frame_idx:05d}.jpg"
        lbl_name = f"frame_{frame_idx:05d}.txt"
        
        img_path = SPLIT_DIRS[split]["images"] / img_name
        lbl_path = SPLIT_DIRS[split]["labels"] / lbl_name
        
        cv2.imwrite(str(img_path), frame)
        
        yolo_lines = []
        if frame_idx in tracks_by_frame:
            for item in tracks_by_frame[frame_idx]:
                cx, cy, bw, bh = make_yolo_box(item['x1'], item['y1'], item['x2'], item['y2'], W, H)
                yolo_lines.append(f"{CLASS_OTHER} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
                class_counts[CLASS_OTHER] += 1
        
        with open(lbl_path, "w") as lf:
            lf.writelines(yolo_lines)
            
        counts[split] += 1
        labels_written[split] += len(yolo_lines)
        
    frame_idx += 1

cap.release()

print("\nDataset generation complete!")
print(f"Total images: {sum(counts.values())}")
print(f"Split counts: Train={counts['train']}, Val={counts['val']}, Test={counts['test']}")
print(f"Total 'other' labels: {class_counts[CLASS_OTHER]}")
print(f"Total 'satellite' labels: {class_counts[CLASS_SAT]} (0 confirmed satellite samples available)")
