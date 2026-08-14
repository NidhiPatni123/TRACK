"""
build_dataset.py
----------------
Build a YOLO training dataset for 'moving_object' detection.

Class map:  0 = moving_object

Positive samples: frames containing T003, sampled across its trajectory
Negative samples: background-only frames (no T003, no mis-labelled content)

Temporal split (NO leakage):
  Train : T003 frames 0..340  (70%)
  Val   : T003 frames 341..408 (15%)
  Test  : T003 frames 409..488 (15%)
  Negatives split the same way by source-frame index.

Image format: full original frame (914×658) saved as JPEG
YOLO label  : 0  cx_norm  cy_norm  w_norm  h_norm
Bbox policy : actual tracker bbox + 4px padding each side (minimum 15×15 px)
"""

import cv2, csv, math, random, shutil, numpy as np
from pathlib import Path
from collections import defaultdict

random.seed(42)

# ── paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH   = PROJECT_ROOT / "video" / "point - Trim.mp4"
MOT_CSV      = PROJECT_ROOT / "output" / "tracks" / "motion_candidates.csv"

DS_ROOT   = PROJECT_ROOT / "data" / "dataset"
IMG_DIR   = DS_ROOT / "images"
LBL_DIR   = DS_ROOT / "labels"

SPLITS    = ["train", "val", "test"]
SPLIT_DIRS = {sp: {
    "images": DS_ROOT / sp / "images",
    "labels": DS_ROOT / sp / "labels",
} for sp in SPLITS}

YAML_PATH    = PROJECT_ROOT / "data" / "dataset.yaml"
REPORT_PATH  = PROJECT_ROOT / "docs" / "dataset_report.md"
PREVIEW_PATH = PROJECT_ROOT / "output" / "dataset_preview.jpg"

PROJECT_ROOT  # ensure all dirs exist
for sp in SPLITS:
    SPLIT_DIRS[sp]["images"].mkdir(parents=True, exist_ok=True)
    SPLIT_DIRS[sp]["labels"].mkdir(parents=True, exist_ok=True)

TARGET_TID = 3
CLASS_ID   = 0
BBOX_PAD   = 4     # extra px each side around tracked bbox
MIN_BBOX   = 15    # minimum bbox side after padding

# Temporal split boundaries (T003 frames 0–488)
T003_TRAIN_END = 340   # frames 0–340 → train
T003_VAL_END   = 408   # frames 341–408 → val
                       # frames 409–488 → test

# Negative frame pool
# Negatives from T003-absent segment (frames 489–952) split by thirds
NEG_NOOBJ_START = 489
NEG_NOOBJ_END   = 952

# Sampling interval for positives
POS_SAMPLE_EVERY = 8   # sample 1 out of every 8 T003 frames ≈ 61 positives total

# Negatives: from T003-absent frames + off-target crops from T003 frames
NEG_NOOBJ_SAMPLE_EVERY = 9   # from T003-absent window
NEG_OFFTARGET_EVERY    = 20  # crops away from T003 during its window

# ══════════════════════════════════════════════════════════════════════════════
# Load T003 track
# ══════════════════════════════════════════════════════════════════════════════
t003_rows = []
all_tracks_other = defaultdict(list)  # other track IDs for negative region avoidance

with open(MOT_CSV) as f:
    for row in csv.DictReader(f):
        tid = int(row['track_id'])
        entry = {
            'frame': int(row['frame']),
            'x1': int(row['x1']), 'y1': int(row['y1']),
            'x2': int(row['x2']), 'y2': int(row['y2']),
            'cx': float(row['center_x']),
            'cy': float(row['center_y']),
            'w':  int(row['width']),
            'h':  int(row['height']),
        }
        if tid == TARGET_TID:
            t003_rows.append(entry)
        else:
            all_tracks_other[tid].append(entry)

t003_rows.sort(key=lambda r: r['frame'])
t003_frame_map = {r['frame']: r for r in t003_rows}

# Frame->other detections (for negative avoidance near T003 region)
frame_other_dets = defaultdict(list)
for tid, rows in all_tracks_other.items():
    for r in rows:
        frame_other_dets[r['frame']].append(r)

print(f"T003: {len(t003_rows)} frames  ({t003_rows[0]['frame']}–{t003_rows[-1]['frame']})")

# ══════════════════════════════════════════════════════════════════════════════
# Video meta
# ══════════════════════════════════════════════════════════════════════════════
cap_info = cv2.VideoCapture(str(VIDEO_PATH))
W     = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH))
H     = int(cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS   = cap_info.get(cv2.CAP_PROP_FPS)
TOTAL = int(cap_info.get(cv2.CAP_PROP_FRAME_COUNT))
cap_info.release()

# ══════════════════════════════════════════════════════════════════════════════
# Helper: write YOLO label file
# ══════════════════════════════════════════════════════════════════════════════
def make_yolo_box(x1, y1, x2, y2, img_w, img_h, pad=BBOX_PAD, min_side=MIN_BBOX):
    """Return normalised YOLO (cx, cy, w, h) with padding and minimum size."""
    x1p = max(0, x1 - pad)
    y1p = max(0, y1 - pad)
    x2p = min(img_w - 1, x2 + pad)
    y2p = min(img_h - 1, y2 + pad)
    bw  = max(min_side, x2p - x1p)
    bh  = max(min_side, y2p - y1p)
    # Re-centre if we expanded
    cx  = (x1p + x2p) / 2
    cy  = (y1p + y2p) / 2
    return (cx / img_w, cy / img_h, bw / img_w, bh / img_h)


def write_label(path, boxes):
    """boxes: list of (class_id, cx_n, cy_n, w_n, h_n)"""
    with open(path, "w") as f:
        for (cls, cx, cy, bw, bh) in boxes:
            f.write(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def assign_split_pos(frame_num):
    """Temporal split for T003 (positive) frames."""
    if frame_num <= T003_TRAIN_END:
        return "train"
    elif frame_num <= T003_VAL_END:
        return "val"
    else:
        return "test"


def assign_split_neg(frame_num):
    """Temporal split for negative frames (T003-absent window 489–952)."""
    window = NEG_NOOBJ_END - NEG_NOOBJ_START
    rel    = frame_num - NEG_NOOBJ_START
    frac   = rel / window if window > 0 else 0.0
    if frac < 0.70:
        return "train"
    elif frac < 0.85:
        return "val"
    else:
        return "test"

# ══════════════════════════════════════════════════════════════════════════════
# Build sample lists
# ══════════════════════════════════════════════════════════════════════════════

# Positive samples: every POS_SAMPLE_EVERY T003 frames
pos_frames = [r['frame'] for i, r in enumerate(t003_rows)
              if i % POS_SAMPLE_EVERY == 0]

# Negative A: T003-absent frames
neg_A_frames = list(range(NEG_NOOBJ_START, NEG_NOOBJ_END + 1, NEG_NOOBJ_SAMPLE_EVERY))

# Negative B: off-target crops during T003's window
# We take a full frame but ensure T003 is NOT inside.
# Since we use the full frame and leave label file EMPTY, we must
# pick frames where we can crop a region WITHOUT T003.
# Strategy: take every NEG_OFFTARGET_EVERY T003-window frame, use the
# full frame but explicitly mask T003's bbox region off (just save as negative).
neg_B_frames = list(range(0, T003_TRAIN_END + 1, NEG_OFFTARGET_EVERY))

print(f"Positive frames    : {len(pos_frames)}")
print(f"Neg-A frames (no T003): {len(neg_A_frames)}")
print(f"Neg-B frames (off-target crops): {len(neg_B_frames)}")

# ══════════════════════════════════════════════════════════════════════════════
# Read video sequentially (single pass for efficiency)
# ══════════════════════════════════════════════════════════════════════════════
needed_frames = sorted(set(pos_frames) | set(neg_A_frames) | set(neg_B_frames))
needed_set    = set(needed_frames)
frame_store   = {}   # fi -> frame

print(f"\nReading {len(needed_frames)} frames from video ...")
cap = cv2.VideoCapture(str(VIDEO_PATH))
fi  = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if fi in needed_set:
        frame_store[fi] = frame.copy()
    fi += 1
cap.release()
print(f"Loaded {len(frame_store)} frames.")

# ══════════════════════════════════════════════════════════════════════════════
# Write positive images + labels
# ══════════════════════════════════════════════════════════════════════════════
counters = {"train": {"pos":0,"neg":0}, "val": {"pos":0,"neg":0}, "test": {"pos":0,"neg":0}}
all_meta = []   # (split, img_path, lbl_path, is_pos, frame_num)

def save_sample(frame, split, name_stem, boxes, is_pos):
    img_out = SPLIT_DIRS[split]["images"] / f"{name_stem}.jpg"
    lbl_out = SPLIT_DIRS[split]["labels"] / f"{name_stem}.txt"
    cv2.imwrite(str(img_out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    write_label(lbl_out, boxes)
    kind = "pos" if is_pos else "neg"
    counters[split][kind] += 1
    return img_out, lbl_out


print("\nWriting positive samples ...")
for fi in pos_frames:
    if fi not in frame_store:
        continue
    row   = t003_frame_map.get(fi)
    if row is None:
        continue
    frame = frame_store[fi]
    split = assign_split_pos(fi)
    stem  = f"pos_f{fi:05d}"
    box   = make_yolo_box(row['x1'], row['y1'], row['x2'], row['y2'], W, H)
    img_p, lbl_p = save_sample(frame, split, stem, [(CLASS_ID,)+box], True)
    all_meta.append((split, img_p, lbl_p, True, fi))

print("Writing Neg-A (T003-absent) samples ...")
for fi in neg_A_frames:
    if fi not in frame_store:
        continue
    frame = frame_store[fi]
    split = assign_split_neg(fi)
    stem  = f"neg_a_{fi:05d}"
    img_p, lbl_p = save_sample(frame, split, stem, [], False)
    all_meta.append((split, img_p, lbl_p, False, fi))

print("Writing Neg-B (off-target) samples ...")
for fi in neg_B_frames:
    if fi not in frame_store or fi not in t003_frame_map:
        continue
    frame = frame_store[fi].copy()
    row   = t003_frame_map[fi]
    # Black out T003 region so it can't accidentally leak
    bx1 = max(0, row['x1'] - 10); by1 = max(0, row['y1'] - 10)
    bx2 = min(W, row['x2'] + 10); by2 = min(H, row['y2'] + 10)
    frame[by1:by2, bx1:bx2] = 0    # zero out T003
    split = "train"   # off-target negatives all go to train to maximise variety
    stem  = f"neg_b_{fi:05d}"
    img_p, lbl_p = save_sample(frame, split, stem, [], False)
    all_meta.append((split, img_p, lbl_p, False, fi))

# ══════════════════════════════════════════════════════════════════════════════
# Verify labels
# ══════════════════════════════════════════════════════════════════════════════
print("\nVerifying labels ...")
errors = []
valid_labels = 0
for (split, img_p, lbl_p, is_pos, fi) in all_meta:
    if is_pos:
        with open(lbl_p) as f:
            lines = [l.strip() for l in f if l.strip()]
        if not lines:
            errors.append(f"EMPTY LABEL for positive: {lbl_p}")
            continue
        parts = lines[0].split()
        if len(parts) != 5:
            errors.append(f"MALFORMED LABEL: {lbl_p}: {lines[0]}")
            continue
        cls, cx, cy, bw, bh = int(parts[0]), *[float(x) for x in parts[1:]]
        if not (0 < cx < 1 and 0 < cy < 1 and 0 < bw < 1 and 0 < bh < 1):
            errors.append(f"OUT-OF-RANGE LABEL: {lbl_p}: {lines[0]}")
            continue
        valid_labels += 1
    else:
        with open(lbl_p) as f:
            content = f.read().strip()
        if content:
            errors.append(f"NEGATIVE HAS LABEL CONTENT: {lbl_p}")
            continue
        valid_labels += 1   # empty = valid neg

if errors:
    print(f"  [!] {len(errors)} errors:")
    for e in errors[:10]:
        print(f"      {e}")
else:
    print(f"  All {valid_labels} labels valid.")

# ══════════════════════════════════════════════════════════════════════════════
# dataset.yaml
# ══════════════════════════════════════════════════════════════════════════════
yaml_content = f"""# SAT-TRACK-AI — YOLO Dataset Configuration
# Class 0: moving_object (T003 candidate — NOT confirmed satellite)

path: {DS_ROOT.as_posix()}
train: train/images
val:   val/images
test:  test/images

nc: 1
names:
  0: moving_object
"""
YAML_PATH.write_text(yaml_content, encoding='utf-8')
print(f"\nDataset YAML: {YAML_PATH}")

# ══════════════════════════════════════════════════════════════════════════════
# Compute totals
# ══════════════════════════════════════════════════════════════════════════════
total_pos  = sum(c["pos"] for c in counters.values())
total_neg  = sum(c["neg"] for c in counters.values())
total_imgs = total_pos + total_neg

tr_pos  = counters["train"]["pos"];  tr_neg  = counters["train"]["neg"]
v_pos   = counters["val"]["pos"];    v_neg   = counters["val"]["neg"]
te_pos  = counters["test"]["pos"];   te_neg  = counters["test"]["neg"]

# ══════════════════════════════════════════════════════════════════════════════
# Dataset report
# ══════════════════════════════════════════════════════════════════════════════
report = f"""# Dataset Report — SAT-TRACK-AI moving_object

Generated automatically. Class `0 = moving_object` corresponds to T003 candidate.

> ⚠️ T003 is classified as **LIKELY_SATELLITE** based on motion evidence, but is
> NOT independently confirmed as a satellite. Label used: `moving_object`.

## Summary

| Metric | Value |
|---|---|
| Total images | {total_imgs} |
| Positive images (with label) | {total_pos} |
| Negative images (background) | {total_neg} |
| Valid labels verified | {valid_labels} |
| Label errors | {len(errors)} |

## Split Distribution

| Split | Positive | Negative | Total |
|---|---|---|---|
| Train | {tr_pos} | {tr_neg} | {tr_pos+tr_neg} |
| Val   | {v_pos}  | {v_neg}  | {v_pos+v_neg} |
| Test  | {te_pos} | {te_neg} | {te_pos+te_neg} |
| **Total** | **{total_pos}** | **{total_neg}** | **{total_imgs}** |

## Split Strategy

Temporal split — no data leakage:
- **Train**: T003 frames 0–340 (first 70% of trajectory) + neg frames 489–826 (first 70%)
- **Val**: T003 frames 341–408 (next 15%) + neg frames 827–893 (next 15%)
- **Test**: T003 frames 409–488 (last 15%) + neg frames 894–952 (last 15%)
- Off-target negatives (Neg-B): all assigned to train

## Class Distribution

| Class | Count |
|---|---|
| 0: moving_object | {total_pos} |
| (background/empty) | {total_neg} |

## Positive Sample Details

- Source: T003 track (frames 0–488, detected in {len(t003_rows)} frames)
- Sampling: every {POS_SAMPLE_EVERY} frames ≈ varied positions
- Bbox: actual tracker bbox + {BBOX_PAD}px padding each side (min {MIN_BBOX}px)
- Mean T003 bbox: ~5×5px → padded to ~{MIN_BBOX}×{MIN_BBOX}px

## Negative Sample Details

- **Neg-A**: Frames 489–952 (T003 absent from scene), sampled every {NEG_NOOBJ_SAMPLE_EVERY} frames
- **Neg-B**: T003-present frames with T003 region zeroed out, every {NEG_OFFTARGET_EVERY} frames

## Image Resolution

{W} × {H} px (original video resolution)
"""

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.write_text(report, encoding='utf-8')
print(f"Report: {REPORT_PATH}")

# ══════════════════════════════════════════════════════════════════════════════
# Dataset preview
# ══════════════════════════════════════════════════════════════════════════════
print("Building dataset preview ...")

# Sample 16 random positives + show their labels
train_pos_meta = [(img_p, lbl_p, fi)
                  for (split, img_p, lbl_p, is_pos, fi) in all_meta
                  if is_pos and split == "train"]
random.shuffle(train_pos_meta)
preview_samples = train_pos_meta[:16]

PCOLS = 4
PROWS = math.ceil(len(preview_samples) / PCOLS)
PCELL_W = 300; PCELL_H = 240
PMARGIN  = 6
PW = PCOLS*(PCELL_W+PMARGIN)+PMARGIN
PH = PROWS*(PCELL_H+PMARGIN)+PMARGIN+50

preview_sheet = np.zeros((PH, PW, 3), dtype=np.uint8)
preview_sheet[:] = (12,12,12)
cv2.putText(preview_sheet,
    f"DATASET PREVIEW — {total_pos} positive / {total_neg} negative / {total_imgs} total",
    (PMARGIN, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1, cv2.LINE_AA)

for ci, (img_p, lbl_p, fi) in enumerate(preview_samples):
    ri = ci // PCOLS; col_i = ci % PCOLS
    cx0 = PMARGIN + col_i*(PCELL_W+PMARGIN)
    cy0 = 50 + PMARGIN + ri*(PCELL_H+PMARGIN)

    img  = cv2.imread(str(img_p))
    if img is None:
        continue
    ih, iw = img.shape[:2]

    with open(lbl_p) as f:
        lbl_lines = [l.strip() for l in f if l.strip()]

    # Draw each label box (scaled to full image then to thumbnail)
    for lline in lbl_lines:
        parts = lline.split()
        cls_id = int(parts[0])
        ncx,ncy,nw,nh = float(parts[1]),float(parts[2]),float(parts[3]),float(parts[4])
        bx1 = int((ncx-nw/2)*iw); by1 = int((ncy-nh/2)*ih)
        bx2 = int((ncx+nw/2)*iw); by2 = int((ncy+nh/2)*ih)
        cv2.rectangle(img, (bx1,by1),(bx2,by2),(0,255,80), 2)

    # Zoom to T003 region for the thumbnail
    if lbl_lines:
        parts = lbl_lines[0].split()
        ncx,ncy = float(parts[1]),float(parts[2])
        cx_  = int(ncx*iw); cy_  = int(ncy*ih)
        half = 80
        tx1 = max(0,cx_-half); ty1 = max(0,cy_-half)
        tx2 = min(iw,cx_+half); ty2 = min(ih,cy_+half)
        crop = img[ty1:ty2, tx1:tx2]
    else:
        crop = img[:160, :220]

    thumb_h = PCELL_H - 40
    thumb   = cv2.resize(crop, (PCELL_W, thumb_h)) if crop.size > 0 else \
              np.zeros((thumb_h, PCELL_W, 3), dtype=np.uint8)
    preview_sheet[cy0:cy0+thumb_h, cx0:cx0+PCELL_W] = thumb

    # Info
    info_y = cy0 + thumb_h
    cv2.rectangle(preview_sheet,(cx0,info_y),(cx0+PCELL_W,cy0+PCELL_H),(24,24,24),-1)
    cv2.putText(preview_sheet, f"f={fi}  pos",
                (cx0+4,info_y+15), cv2.FONT_HERSHEY_SIMPLEX,0.38,(80,255,80),1,cv2.LINE_AA)
    cv2.putText(preview_sheet, f"bbox in image (green)",
                (cx0+4,info_y+30), cv2.FONT_HERSHEY_SIMPLEX,0.33,(150,150,150),1,cv2.LINE_AA)
    cv2.rectangle(preview_sheet,(cx0,cy0),(cx0+PCELL_W,cy0+PCELL_H),(0,180,60),1)

cv2.imwrite(str(PREVIEW_PATH), preview_sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(f"Preview: {PREVIEW_PATH}")

# ══════════════════════════════════════════════════════════════════════════════
# Final summary
# ══════════════════════════════════════════════════════════════════════════════
print()
print("=" * 65)
print("DATASET BUILD COMPLETE")
print("=" * 65)
print(f"  Total images     : {total_imgs}")
print(f"  Positive images  : {total_pos}")
print(f"  Negative images  : {total_neg}")
print(f"  Train            : {tr_pos+tr_neg}  (pos={tr_pos} neg={tr_neg})")
print(f"  Val              : {v_pos+v_neg}   (pos={v_pos}  neg={v_neg})")
print(f"  Test             : {te_pos+te_neg}  (pos={te_pos} neg={te_neg})")
print(f"  Valid labels     : {valid_labels}")
print(f"  Label errors     : {len(errors)}")
print(f"  YAML             : {YAML_PATH}")
print(f"  Report           : {REPORT_PATH}")
print(f"  Preview          : {PREVIEW_PATH}")
print(f"  Dataset root     : {DS_ROOT}")
print("=" * 65)
