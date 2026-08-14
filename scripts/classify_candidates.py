"""
classify_candidates.py
-----------------------
Post-process the confirmed tracks from detect_motion.py.

Key insight from analysis:
  - All stars move at ~3.4 px/frame in direction dx<0, dy~0 (camera drift)
  - A satellite would move at a DIFFERENT velocity or direction vs the star field
  - This script:
    1. Computes the median star-field velocity (camera drift)
    2. Computes each track's residual velocity (relative to drift)
    3. Marks tracks with |residual| > THRESHOLD as satellite candidates
    4. Outputs a refined CSV and annotated summary frames

Output:
  output/tracks/satellite_candidates.csv
  output/scene_samples/classified/
"""

import cv2, csv, math, numpy as np
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_IN  = PROJECT_ROOT / "output" / "tracks" / "motion_candidates.csv"
CSV_OUT = PROJECT_ROOT / "output" / "tracks" / "satellite_candidates.csv"
VIS_DIR = PROJECT_ROOT / "output" / "scene_samples" / "classified"
VIS_DIR.mkdir(parents=True, exist_ok=True)

# ── Load all confirmed tracks ─────────────────────────────────────────────────
tracks = defaultdict(list)
with open(CSV_IN) as f:
    for row in csv.DictReader(f):
        tid = int(row['track_id'])
        tracks[tid].append({
            'frame': int(row['frame']),
            'cx': float(row['center_x']),
            'cy': float(row['center_y']),
        })

def track_velocity(rows):
    """Mean per-frame displacement vector."""
    pts = [(r['cx'], r['cy']) for r in rows]
    if len(pts) < 2:
        return 0.0, 0.0
    dxs = [pts[i+1][0]-pts[i][0] for i in range(len(pts)-1)]
    dys = [pts[i+1][1]-pts[i][1] for i in range(len(pts)-1)]
    return float(np.median(dxs)), float(np.median(dys))

def track_speed(vx, vy):
    return math.hypot(vx, vy)

# ── Compute per-track velocity ────────────────────────────────────────────────
track_vels = {}
for tid, rows in tracks.items():
    vx, vy = track_velocity(rows)
    track_vels[tid] = (vx, vy)

# ── Estimate star-field (camera drift) velocity ───────────────────────────────
# Use long, linear tracks to estimate
long_vels = []
for tid, rows in tracks.items():
    if len(rows) >= 20:
        vx, vy = track_vels[tid]
        long_vels.append((vx, vy))

if not long_vels:
    print("[WARN] No long tracks to estimate drift. Using (0,0).")
    drift_vx, drift_vy = 0.0, 0.0
else:
    drift_vx = float(np.median([v[0] for v in long_vels]))
    drift_vy = float(np.median([v[1] for v in long_vels]))

print(f"Estimated camera drift: vx={drift_vx:.3f}  vy={drift_vy:.3f} px/frame")

# ── Compute residual velocity (object motion relative to star field) ──────────
RESIDUAL_THRESH = 0.8   # px/frame — tracks with larger residual are not stars

print()
print(f"{'TID':>5}  {'N':>5}  {'vx':>7}  {'vy':>7}  {'resid_vx':>9}  {'resid_vy':>9}  {'resid':>7}  {'class':>12}")
print('-'*75)

satellite_tids = set()
star_tids      = set()
all_results    = []

for tid, rows in sorted(tracks.items()):
    n = len(rows)
    if n < 8:
        continue
    vx, vy    = track_vels[tid]
    resid_vx  = vx - drift_vx
    resid_vy  = vy - drift_vy
    resid     = math.hypot(resid_vx, resid_vy)
    label     = "SATELLITE?" if resid > RESIDUAL_THRESH else "star/noise"
    if resid > RESIDUAL_THRESH:
        satellite_tids.add(tid)
    else:
        star_tids.add(tid)
    print(f"{tid:>5}  {n:>5}  {vx:>7.3f}  {vy:>7.3f}  {resid_vx:>9.3f}  {resid_vy:>9.3f}  {resid:>7.3f}  {label:>12}")
    all_results.append((tid, n, vx, vy, resid_vx, resid_vy, resid, label, rows))

print()
print(f"Stars/noise: {len(star_tids)}  |  Satellite candidates: {len(satellite_tids)}")

# ── Write satellite candidates CSV ────────────────────────────────────────────
with open(CSV_OUT, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['frame','track_id','cx','cy','residual_vx','residual_vy','residual_speed','classification'])
    for (tid, n, vx, vy, resid_vx, resid_vy, resid, label, rows) in all_results:
        if tid in satellite_tids:
            for row in rows:
                writer.writerow([
                    row['frame'], tid,
                    round(row['cx'],2), round(row['cy'],2),
                    round(resid_vx,4), round(resid_vy,4),
                    round(resid,4), label
                ])

print(f"\nSatellite candidates CSV: {CSV_OUT}")

# ── Visualize: annotate sample frames with classification ─────────────────────
cap = cv2.VideoCapture(str(PROJECT_ROOT / "video" / "point - Trim.mp4"))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Build frame->detections index
frame_dets = defaultdict(list)
with open(CSV_IN) as f:
    for row in csv.DictReader(f):
        tid = int(row['track_id'])
        frame_dets[int(row['frame'])].append({
            'tid': tid,
            'cx': float(row['center_x']), 'cy': float(row['center_y']),
        })

fi = 0; saved = 0
while True:
    ret, frame = cap.read()
    if not ret: break
    if fi % 80 == 0:
        H_, W_ = frame.shape[:2]
        ann = frame.copy()
        for det in frame_dets.get(fi, []):
            tid = det['tid']
            if tid not in tracks: continue
            cx_, cy_ = int(det['cx']), int(det['cy'])
            if tid in satellite_tids:
                # Red/yellow — satellite candidate
                cv2.circle(ann, (cx_,cy_), 18, (0,80,255), 2)
                cv2.circle(ann, (cx_,cy_),  3, (0,80,255), -1)
                cv2.putText(ann, f"SAT?T{tid}", (cx_+20,cy_+5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,80,255), 2, cv2.LINE_AA)
            elif tid in star_tids:
                cv2.circle(ann, (cx_,cy_),  6, (100,100,100), 1)
        cv2.putText(ann, f"Frame {fi} | drift=({drift_vx:.2f},{drift_vy:.2f}) px/f",
                    (8,26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 1, cv2.LINE_AA)
        cv2.imwrite(str(VIS_DIR / f"classified_f{fi:04d}.jpg"), ann)
        saved += 1
    fi += 1

cap.release()
print(f"Saved {saved} classified frames to {VIS_DIR}")
print("\nDone.")
