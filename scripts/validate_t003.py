"""
validate_t003.py
----------------
Deep validation of candidate T003 against the original video.

Produces:
  output/validation/T003_validation.mp4
  output/validation/T003_contact_sheet.jpg
  Terminal: full statistical report + classification
"""

import cv2, csv, math, numpy as np
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH   = PROJECT_ROOT / "video" / "point - Trim.mp4"
MOT_CSV      = PROJECT_ROOT / "output" / "tracks" / "motion_candidates.csv"
SAT_CSV      = PROJECT_ROOT / "output" / "tracks" / "satellite_candidates.csv"
VAL_DIR      = PROJECT_ROOT / "output" / "validation"
VAL_DIR.mkdir(parents=True, exist_ok=True)

TARGET_TID   = 3
STAR_DRIFT_VX = -4.0   # measured camera drift px/frame
STAR_DRIFT_VY =  0.0

COLOR_T003   = (80, 255, 80)   # bright green

# ══════════════════════════════════════════════════════════════════════════════
# 1. Load T003 track data
# ══════════════════════════════════════════════════════════════════════════════

def load_track(tid, csv_path):
    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if int(row['track_id']) == tid:
                rows.append({
                    'frame': int(row['frame']),
                    'x1': int(row['x1']), 'y1': int(row['y1']),
                    'x2': int(row['x2']), 'y2': int(row['y2']),
                    'cx': float(row['center_x']),
                    'cy': float(row['center_y']),
                    'w':  int(row['width']),
                    'h':  int(row['height']),
                })
    return sorted(rows, key=lambda r: r['frame'])

rows = load_track(TARGET_TID, MOT_CSV)
assert rows, f"T{TARGET_TID} not found in {MOT_CSV}"

# Frame index: frame -> row
frame_idx = {r['frame']: r for r in rows}

# ══════════════════════════════════════════════════════════════════════════════
# 2. Basic statistics
# ══════════════════════════════════════════════════════════════════════════════

cap_info = cv2.VideoCapture(str(VIDEO_PATH))
TOTAL_FRAMES = int(cap_info.get(cv2.CAP_PROP_FRAME_COUNT))
FPS          = cap_info.get(cv2.CAP_PROP_FPS)
W            = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH))
H            = int(cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap_info.release()

f_start = rows[0]['frame'];   f_end = rows[-1]['frame']
n       = len(rows)
pct_cov = 100 * n / TOTAL_FRAMES
f_span  = f_end - f_start

cx_start, cy_start = rows[0]['cx'], rows[0]['cy']
cx_end,   cy_end   = rows[-1]['cx'], rows[-1]['cy']
dx_total = cx_end - cx_start
dy_total = cy_end - cy_start
disp     = math.hypot(dx_total, dy_total)

mean_cx = float(np.mean([r['cx'] for r in rows]))
mean_cy = float(np.mean([r['cy'] for r in rows]))

# Per-step velocities
vx_steps = [rows[i+1]['cx'] - rows[i]['cx'] for i in range(n-1)]
vy_steps = [rows[i+1]['cy'] - rows[i]['cy'] for i in range(n-1)]
# Use median (robust to gaps in tracker)
med_vx = float(np.median(vx_steps)) if vx_steps else 0.0
med_vy = float(np.median(vy_steps)) if vy_steps else 0.0
mean_vx = float(np.mean(vx_steps))  if vx_steps else 0.0
mean_vy = float(np.mean(vy_steps))  if vx_steps else 0.0
speed   = math.hypot(med_vx, med_vy)

# Residual relative to star drift
resid_vx = med_vx - STAR_DRIFT_VX
resid_vy = med_vy - STAR_DRIFT_VY
residual = math.hypot(resid_vx, resid_vy)

# Bbox size
widths  = [r['w'] for r in rows]
heights = [r['h'] for r in rows]
# Size trend: first-third vs last-third
n3 = max(n//3, 1)
w_early = float(np.mean(widths[:n3]));  w_late = float(np.mean(widths[-n3:]))
h_early = float(np.mean(heights[:n3])); h_late = float(np.mean(heights[-n3:]))

# Linearity
path = sum(math.hypot(rows[i+1]['cx']-rows[i]['cx'],
                       rows[i+1]['cy']-rows[i]['cy']) for i in range(n-1))
linearity = disp / max(path, 1e-6)

# Velocity consistency (low std = consistent = good candidate)
speed_steps = [math.hypot(vx_steps[i], vy_steps[i]) for i in range(len(vx_steps))]
vel_std = float(np.std(speed_steps)) if speed_steps else 0.0

# ══════════════════════════════════════════════════════════════════════════════
# 3. Brightness analysis (sample frames)
# ══════════════════════════════════════════════════════════════════════════════

sample_idxs = list(range(0, n, max(1, n//20)))  # ~20 samples

cap_b = cv2.VideoCapture(str(VIDEO_PATH))
brightness_samples = []
prev_fi = -1

for si in sample_idxs:
    row = rows[si]
    fi  = row['frame']
    if fi != prev_fi + 1:
        cap_b.set(cv2.CAP_PROP_POS_FRAMES, fi)
    ret, frame = cap_b.read()
    if not ret:
        continue
    prev_fi = fi
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    x1, y1, x2, y2 = row['x1'], row['y1'], row['x2'], row['y2']
    x1 = max(0,x1-2); y1 = max(0,y1-2)
    x2 = min(W,x2+2); y2 = min(H,y2+2)
    roi = gray[y1:y2, x1:x2]
    if roi.size > 0:
        # local contrast: brightness vs surrounding area
        pad = 16
        sx1 = max(0,x1-pad); sy1 = max(0,y1-pad)
        sx2 = min(W,x2+pad); sy2 = min(H,y2+pad)
        surround = gray[sy1:sy2, sx1:sx2]
        brightness_samples.append({
            'frame': fi,
            'peak': int(roi.max()),
            'mean': float(roi.mean()),
            'surround_mean': float(surround.mean()),
            'local_contrast': float(roi.mean()) - float(surround.mean()),
        })

cap_b.release()

if brightness_samples:
    mean_brightness  = float(np.mean([s['mean'] for s in brightness_samples]))
    mean_contrast    = float(np.mean([s['local_contrast'] for s in brightness_samples]))
    early_br  = float(np.mean([s['mean'] for s in brightness_samples[:5]]))
    late_br   = float(np.mean([s['mean'] for s in brightness_samples[-5:]]))
    br_trend  = late_br - early_br
else:
    mean_brightness = mean_contrast = br_trend = 0.0

# ══════════════════════════════════════════════════════════════════════════════
# 4. Print full report
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print(f"T003 DEEP VALIDATION REPORT")
print("=" * 70)
print(f"\n--- Track Coverage ---")
print(f"  First frame      : {f_start}")
print(f"  Last frame       : {f_end}")
print(f"  Frame span       : {f_span} frames")
print(f"  Detected in      : {n} frames  ({pct_cov:.1f}% of video)")
print(f"  Total video      : {TOTAL_FRAMES} frames  ({TOTAL_FRAMES/FPS:.2f}s @ {FPS:.1f}fps)")

print(f"\n--- Spatial Stats ---")
print(f"  Start position   : ({cx_start:.1f}, {cy_start:.1f})")
print(f"  End position     : ({cx_end:.1f}, {cy_end:.1f})")
print(f"  Mean position    : ({mean_cx:.1f}, {mean_cy:.1f})")
print(f"  Total disp (px)  : {disp:.1f}  dx={dx_total:.1f}  dy={dy_total:.1f}")
print(f"  Linearity        : {linearity:.4f}  (1.0=perfectly straight)")

print(f"\n--- Velocity ---")
print(f"  Raw median vx    : {med_vx:.3f} px/frame")
print(f"  Raw median vy    : {med_vy:.3f} px/frame")
print(f"  Raw speed        : {speed:.3f} px/frame")
print(f"  Star drift       : vx={STAR_DRIFT_VX:.1f}  vy={STAR_DRIFT_VY:.1f} px/frame")
print(f"  Residual vx      : {resid_vx:.3f} px/frame  (T003 - stars)")
print(f"  Residual vy      : {resid_vy:.3f} px/frame")
print(f"  Residual speed   : {residual:.3f} px/frame")
print(f"  Velocity std     : {vel_std:.3f} px/frame  (consistency)")

drift_align = "T003 moves WITH star drift (same velocity)" \
    if residual < 0.5 else \
    f"T003 moves DIFFERENTLY from stars (residual={residual:.2f} px/f)"
print(f"\n  Star comparison  : {drift_align}")

print(f"\n--- Bounding Box ---")
print(f"  Mean size        : {np.mean(widths):.1f} x {np.mean(heights):.1f} px")
print(f"  Early third      : {w_early:.1f} x {h_early:.1f} px")
print(f"  Late third       : {w_late:.1f} x {h_late:.1f} px")
size_trend = "growing" if (w_late > w_early*1.2) else \
             "shrinking" if (w_late < w_early*0.8) else "stable"
print(f"  Size trend       : {size_trend}")

print(f"\n--- Brightness ---")
print(f"  Mean brightness  : {mean_brightness:.1f}")
print(f"  Local contrast   : {mean_contrast:.1f} (vs surround)")
print(f"  Brightness trend : {'+' if br_trend>0 else ''}{br_trend:.1f} (early→late)")

# ══════════════════════════════════════════════════════════════════════════════
# 5. Artifact analysis
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n--- Artifact Analysis ---")

notes = []

# a) Does it follow star drift exactly?
if residual < 0.5:
    notes.append("STAR: residual velocity near 0 — moves exactly with star field")
elif residual < 1.5:
    notes.append("UNCERTAIN: small residual — could be star with noise, or slow-moving object")
else:
    notes.append(f"ANOMALOUS: residual {residual:.2f} px/f — does NOT follow star drift")

# b) Persistence
if n > 300:
    notes.append(f"PERSISTENT: detected in {n} frames — unlikely to be transient artifact")
elif n < 15:
    notes.append("SHORT: too few frames for strong conclusion")

# c) Linearity
if linearity > 0.95:
    notes.append("PERFECTLY LINEAR: motion is extremely straight")
elif linearity > 0.80:
    notes.append("MODERATELY LINEAR: consistent direction with some scatter")
else:
    notes.append("NON-LINEAR: irregular path — may be cloud edge or noise")

# d) Bbox size
mean_w = np.mean(widths)
if mean_w <= 5:
    notes.append("POINT-LIKE: bounding box is tiny (<=5px) — consistent with star/satellite")
elif mean_w <= 15:
    notes.append("SMALL BLOB: 6-15px — small object or bright star")
else:
    notes.append(f"LARGE BLOB: {mean_w:.0f}px mean width — possibly cloud edge or extended object")

# e) Velocity consistency
if vel_std < 1.0:
    notes.append(f"SMOOTH MOTION: vel_std={vel_std:.2f} — constant velocity")
elif vel_std < 3.0:
    notes.append(f"MODERATE SCATTER: vel_std={vel_std:.2f}")
else:
    notes.append(f"ERRATIC MOTION: vel_std={vel_std:.2f} — inconsistent, likely noise/cloud")

# f) Location (dark sky vs cloud)
if mean_cy < 200:
    notes.append("IN DARK SKY: mean Y in upper sky region — away from clouds")
elif mean_cy < 400:
    notes.append("MID-SKY: could be near cloud boundary")
else:
    notes.append("NEAR CLOUDS: high Y position — cloud interference likely")

for note in notes:
    print(f"  [{note}]")

# ══════════════════════════════════════════════════════════════════════════════
# 6. Classification
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*70}")
print("CLASSIFICATION")
print(f"{'='*70}")

# Decision logic
if residual < 0.5 and linearity > 0.85:
    classification = "LIKELY_BACKGROUND_OBJECT"
    reason = (f"T003 moves at residual={residual:.3f} px/f relative to stars — "
              f"essentially identical to star drift. "
              f"It is most likely a STAR or fixed sky point moving with the camera drift.")
elif residual >= 3.0 and n >= 50 and linearity > 0.75:
    classification = "LIKELY_SATELLITE"
    reason = (f"T003 shows significant residual velocity ({residual:.2f} px/f) "
              f"relative to the star field over {n} frames. "
              f"Persistent, consistent, anomalous motion is consistent with a satellite.")
elif residual >= 1.5 and n >= 20:
    classification = "UNCERTAIN"
    reason = (f"T003 has moderate residual ({residual:.2f} px/f) over {n} frames. "
              f"Cannot definitively distinguish from a bright star + tracking noise.")
else:
    classification = "LIKELY_ARTIFACT"
    reason = (f"Short track ({n}f) or very small residual. "
              f"Insufficient evidence for satellite classification.")

print(f"  Classification : {classification}")
print(f"  Reason         : {reason}")

# ══════════════════════════════════════════════════════════════════════════════
# 7. Generate validation video
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n{'='*70}")
print("Generating T003_validation.mp4 ...")

VAL_VIDEO = VAL_DIR / "T003_validation.mp4"
fourcc    = cv2.VideoWriter_fourcc(*"mp4v")

# We will render EVERY frame of the original video (not just T003 frames)
# with T003 highlighted when visible.

cap = cv2.VideoCapture(str(VIDEO_PATH))
writer = cv2.VideoWriter(str(VAL_VIDEO), fourcc, FPS, (W, H))

TRAIL_LEN = 90
history   = []
fi = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    ann = frame.copy()

    if fi in frame_idx:
        row = frame_idx[fi]
        cx_, cy_ = int(row['cx']), int(row['cy'])
        x1,y1,x2,y2 = row['x1'],row['y1'],row['x2'],row['y2']
        history.append((cx_, cy_))
        if len(history) > TRAIL_LEN:
            history.pop(0)
    else:
        # Extrapolate position using velocity for visual continuity
        if history:
            px, py = history[-1]
            ex = int(px + med_vx); ey = int(py + med_vy)
            history.append((ex, ey))
            if len(history) > TRAIL_LEN:
                history.pop(0)

    # Draw fading trajectory
    for k in range(1, len(history)):
        alpha = k / len(history)
        fade  = tuple(int(c * alpha) for c in COLOR_T003)
        thick = 2 if alpha > 0.6 else 1
        cv2.line(ann, history[k-1], history[k], fade, thick, cv2.LINE_AA)

    # Draw marker if detected this frame
    if fi in frame_idx:
        row = frame_idx[fi]
        cx_, cy_ = int(row['cx']), int(row['cy'])
        x1,y1,x2,y2 = row['x1'],row['y1'],row['x2'],row['y2']
        # Bounding box
        cv2.rectangle(ann, (x1,y1), (x2,y2), COLOR_T003, 1)
        # Visible ring
        cv2.circle(ann, (cx_,cy_), 18, COLOR_T003, 1, cv2.LINE_AA)
        cv2.circle(ann, (cx_,cy_),  2, COLOR_T003, -1)
        # Label
        cv2.putText(ann, "T003", (cx_+20, cy_-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_T003, 1, cv2.LINE_AA)
        # Zoom inset: 5x magnification, top-right corner
        ipad = 12
        ix1 = max(0, x1-ipad); iy1 = max(0, y1-ipad)
        ix2 = min(W, x2+ipad); iy2 = min(H, y2+ipad)
        roi = frame[iy1:iy2, ix1:ix2]
        if roi.size > 0:
            zoom = cv2.resize(roi, (120, 120), interpolation=cv2.INTER_NEAREST)
            zoom = cv2.copyMakeBorder(zoom,2,2,2,2,cv2.BORDER_CONSTANT,value=COLOR_T003)
            zh, zw = zoom.shape[:2]
            ann[8:8+zh, W-zw-8:W-8] = zoom
            cv2.putText(ann, "5x zoom", (W-zw-8, 8+zh+14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_T003, 1, cv2.LINE_AA)
    else:
        # Not detected this frame
        if history:
            px, py = history[-1]
            cv2.circle(ann, (px,py), 14, (60,60,60), 1, cv2.LINE_AA)

    # HUD bar
    ts = fi / FPS
    active = fi in frame_idx
    cv2.rectangle(ann, (0,0), (W,36), (0,0,0), -1)
    cv2.putText(ann,
        f"T003 Validation  |  Frame {fi+1}/{TOTAL_FRAMES}  |  "
        f"t={ts:.2f}s  |  {'DETECTED' if active else 'not detected'}",
        (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, COLOR_T003 if active else (100,100,100),
        1, cv2.LINE_AA)

    # Bottom HUD
    cv2.rectangle(ann, (0, H-60), (W, H), (0,0,0), -1)
    cv2.putText(ann,
        f"raw_v=({med_vx:.2f},{med_vy:.2f})  star_drift=(-4.0,0.0)  "
        f"residual=({resid_vx:.2f},{resid_vy:.2f})  resid_speed={residual:.2f}px/f",
        (6, H-40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200,200,200), 1, cv2.LINE_AA)
    cv2.putText(ann,
        f"Classification: {classification}  |  "
        f"n={n}f  disp={disp:.0f}px  lin={linearity:.3f}",
        (6, H-18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
        (0,200,80) if 'SATELLITE' in classification else
        (200,200,0) if 'UNCERTAIN' in classification else (180,80,80),
        1, cv2.LINE_AA)

    writer.write(ann)
    fi += 1

cap.release()
writer.release()
print(f"  Saved: {VAL_VIDEO}  ({VAL_VIDEO.stat().st_size/1e6:.2f} MB)")

# ══════════════════════════════════════════════════════════════════════════════
# 8. Contact sheet: 16 chronologically ordered frames
# ══════════════════════════════════════════════════════════════════════════════

print("Generating T003_contact_sheet.jpg ...")

N_SAMPLES = 16
COLS_CS   = 4
ROWS_CS   = math.ceil(N_SAMPLES / COLS_CS)
CELL_W_CS = 280
CELL_H_CS = 220
MARGIN_CS = 6
SHEET_W_CS = COLS_CS*(CELL_W_CS+MARGIN_CS) + MARGIN_CS
SHEET_H_CS = ROWS_CS*(CELL_H_CS+MARGIN_CS) + MARGIN_CS + 55
sheet = np.zeros((SHEET_H_CS, SHEET_W_CS, 3), dtype=np.uint8)
sheet[:] = (14,14,14)

cv2.putText(sheet,
    f"T003 CONTACT SHEET | {n} frames detected | "
    f"Classification: {classification}",
    (MARGIN_CS, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1, cv2.LINE_AA)

sample_step = max(1, n // N_SAMPLES)
sample_rows = [rows[i] for i in range(0, n, sample_step)][:N_SAMPLES]

cap2 = cv2.VideoCapture(str(VIDEO_PATH))
ZOOM_PAD = 30   # padding around T003 bbox for context

for cell_i, row in enumerate(sample_rows):
    ri = cell_i // COLS_CS
    ci = cell_i  % COLS_CS
    cx0 = MARGIN_CS + ci*(CELL_W_CS+MARGIN_CS)
    cy0 = 55 + MARGIN_CS + ri*(CELL_H_CS+MARGIN_CS)

    fi2 = row['frame']
    cap2.set(cv2.CAP_PROP_POS_FRAMES, fi2)
    ret, frame = cap2.read()
    if not ret:
        continue

    # Crop around T003
    x1,y1,x2,y2 = row['x1'],row['y1'],row['x2'],row['y2']
    cx_,cy_ = int(row['cx']), int(row['cy'])
    half = 60
    crop_x1 = max(0, cx_-half); crop_y1 = max(0, cy_-half)
    crop_x2 = min(W, cx_+half); crop_y2 = min(H, cy_+half)
    crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
    if crop.size == 0:
        continue

    thumb_h = CELL_H_CS - 50
    thumb   = cv2.resize(crop, (CELL_W_CS, thumb_h))

    # Draw marker in thumbnail coords
    tx = int((cx_ - crop_x1) / max(crop_x2-crop_x1,1) * CELL_W_CS)
    ty = int((cy_ - crop_y1) / max(crop_y2-crop_y1,1) * thumb_h)
    tx = max(8, min(CELL_W_CS-8, tx))
    ty = max(8, min(thumb_h-8,   ty))
    cv2.circle(thumb, (tx,ty), 12, COLOR_T003, 1, cv2.LINE_AA)
    cv2.circle(thumb, (tx,ty),  2, COLOR_T003, -1)

    sheet[cy0:cy0+thumb_h, cx0:cx0+CELL_W_CS] = thumb

    # Info panel
    info_y = cy0 + thumb_h
    cv2.rectangle(sheet, (cx0,info_y), (cx0+CELL_W_CS, cy0+CELL_H_CS), (25,25,25), -1)
    ts2 = fi2 / FPS
    cv2.putText(sheet, f"f={fi2}  t={ts2:.1f}s",
                (cx0+4, info_y+15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200,200,200), 1, cv2.LINE_AA)
    cv2.putText(sheet, f"cx={row['cx']:.0f}  cy={row['cy']:.0f}",
                (cx0+4, info_y+30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (160,160,160), 1, cv2.LINE_AA)
    cv2.putText(sheet, f"bbox={row['w']}x{row['h']}px",
                (cx0+4, info_y+44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140,140,140), 1, cv2.LINE_AA)

    cv2.rectangle(sheet, (cx0,cy0), (cx0+CELL_W_CS, cy0+CELL_H_CS), COLOR_T003, 1)

cap2.release()

SHEET_OUT = VAL_DIR / "T003_contact_sheet.jpg"
cv2.imwrite(str(SHEET_OUT), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
print(f"  Saved: {SHEET_OUT}  ({SHEET_OUT.stat().st_size/1e6:.3f} MB)")

# ══════════════════════════════════════════════════════════════════════════════
# 9. Final summary
# ══════════════════════════════════════════════════════════════════════════════

print()
print("=" * 70)
print("FINAL SUMMARY")
print("=" * 70)
print(f"  Classification       : {classification}")
print(f"  First frame          : {f_start}")
print(f"  Last frame           : {f_end}")
print(f"  Frames detected      : {n} ({pct_cov:.1f}% of video)")
print(f"  Start pos            : ({cx_start:.1f}, {cy_start:.1f})")
print(f"  End pos              : ({cx_end:.1f}, {cy_end:.1f})")
print(f"  Total displacement   : {disp:.1f} px  ({dx_total:+.1f}x, {dy_total:+.1f}y)")
print(f"  Raw velocity         : ({med_vx:.3f}, {med_vy:.3f}) px/frame")
print(f"  Raw speed            : {speed:.3f} px/frame")
print(f"  Residual velocity    : ({resid_vx:.3f}, {resid_vy:.3f}) px/frame")
print(f"  Residual speed       : {residual:.3f} px/frame")
print(f"  Linearity            : {linearity:.4f}")
print(f"  Velocity std         : {vel_std:.3f} px/frame")
print(f"  Mean bbox size       : {np.mean(widths):.1f} x {np.mean(heights):.1f} px")
print(f"  Local contrast       : {mean_contrast:.1f}")
print(f"  Brightness trend     : {br_trend:+.1f}")
print()
print(f"  Validation video     : {VAL_VIDEO}")
print(f"  Contact sheet        : {SHEET_OUT}")
print()
safe_label = "YES — strong anomalous motion evidence" \
    if classification == "LIKELY_SATELLITE" else \
    "NO — T003 follows star drift" \
    if classification == "LIKELY_BACKGROUND_OBJECT" else \
    "UNCERTAIN — further visual inspection needed"
print(f"  Safe as positive example? : {safe_label}")
print()
print(f"  Evidence summary:")
for note in notes:
    print(f"    [{note}]")
print("=" * 70)
