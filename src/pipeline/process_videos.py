"""
process_videos.py
-----------------
Multi-video observation processor for SAT-TRACK-AI.

Discovers all video files in video/input/, extracts candidate tracks,
computes trajectory & motion features, measures background/star drift,
calculates candidate_score & candidate_rank (STRONG/MEDIUM/WEAK),
and produces per-video review videos, contact sheets, and track CSVs.
"""

import cv2
import csv
import json
import math
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_DIR    = PROJECT_ROOT / "video" / "input"
OUTPUT_DIR   = PROJECT_ROOT / "output" / "videos"
MASTER_CSV   = PROJECT_ROOT / "output" / "candidate_tracks.csv"

SUPPORTED_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

# ── Centroid Tracker ──────────────────────────────────────────────────────────
class CentroidTracker:
    def __init__(self, max_distance=40, max_lost=15):
        self.next_id    = 0
        self.objects    = {}        # id -> (cx, cy, x1,y1,x2,y2)
        self.lost_count = {}
        self.history    = defaultdict(list)
        self.max_dist   = max_distance
        self.max_lost   = max_lost

    def update(self, detections):
        if not detections:
            for tid in list(self.lost_count):
                self.lost_count[tid] += 1
                if self.lost_count[tid] > self.max_lost:
                    self.objects.pop(tid, None)
                    self.lost_count.pop(tid, None)
            return []

        new_cents = [((x1+x2)/2.0, (y1+y2)/2.0) for x1,y1,x2,y2 in detections]
        assigned  = {}

        if self.objects:
            tids  = list(self.objects)
            tdata = [self.objects[t] for t in tids]

            cost = np.zeros((len(tids), len(new_cents)))
            for ti, v in enumerate(tdata):
                tcx, tcy = v[0], v[1]
                for di, (dcx, dcy) in enumerate(new_cents):
                    cost[ti, di] = math.hypot(tcx-dcx, tcy-dcy)

            INF = float('inf')
            while cost.min() < self.max_dist:
                ti, di = np.unravel_index(cost.argmin(), cost.shape)
                if cost[ti, di] >= self.max_dist:
                    break
                assigned[di] = tids[ti]
                cost[ti, :] = INF
                cost[:, di] = INF

        results = []
        updated = set()

        for di, (x1,y1,x2,y2) in enumerate(detections):
            cx, cy = new_cents[di]
            if di in assigned:
                tid = assigned[di]
            else:
                tid = self.next_id
                self.next_id += 1
                self.lost_count[tid] = 0

            self.objects[tid]    = (cx, cy, x1, y1, x2, y2)
            self.lost_count[tid] = 0
            self.history[tid].append((cx, cy))
            updated.add(tid)
            results.append((tid, x1, y1, x2, y2, cx, cy))

        for tid in list(self.lost_count):
            if tid not in updated:
                self.lost_count[tid] += 1
                if self.lost_count[tid] > self.max_lost:
                    self.objects.pop(tid, None)
                    self.lost_count.pop(tid, None)

        return results

# ── Feature Helpers ───────────────────────────────────────────────────────────
def detect_local_contrast(gray, min_contrast=20, max_size=25):
    """Detect local-contrast bright points against dark background."""
    blur  = cv2.GaussianBlur(gray, (21, 21), 0)
    diff  = cv2.subtract(gray, blur)
    _, mask = cv2.threshold(diff, min_contrast, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    dets = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if 2 <= w <= max_size and 2 <= h <= max_size:
            dets.append((x, y, x + w, y + h))
    return dets

def compute_track_metrics(rows, drift_vx=0.0, drift_vy=0.0):
    """Compute rich motion & candidate metrics for a track."""
    n = len(rows)
    if n < 2:
        return None

    frames = [r['frame'] for r in rows]
    first_f = frames[0]
    last_f  = frames[-1]
    pers    = n

    pts = [(r['cx'], r['cy']) for r in rows]
    start_x, start_y = pts[0]
    end_x, end_y     = pts[-1]
    disp = math.hypot(end_x - start_x, end_y - start_y)

    step_dxs = [pts[i+1][0] - pts[i][0] for i in range(n-1)]
    step_dys = [pts[i+1][1] - pts[i][1] for i in range(n-1)]
    step_speeds = [math.hypot(dx, dy) for dx, dy in zip(step_dxs, step_dys)]
    total_path  = sum(step_speeds)

    linearity = disp / max(total_path, 1e-6)

    vel_x = float(np.median(step_dxs)) if step_dxs else 0.0
    vel_y = float(np.median(step_dys)) if step_dys else 0.0
    speed = math.hypot(vel_x, vel_y)

    resid_vx = vel_x - drift_vx
    resid_vy = vel_y - drift_vy
    resid_speed = math.hypot(resid_vx, resid_vy)

    # Brightness metrics
    brights = [r['mean_brightness'] for r in rows]
    avg_bright = float(np.mean(brights))
    if n >= 6:
        n3 = max(n // 3, 1)
        bright_trend = float(np.mean(brights[-n3:])) - float(np.mean(brights[:n3]))
    else:
        bright_trend = 0.0

    # Bbox size metrics
    sizes = [math.sqrt(r['w'] * r['h']) for r in rows]
    avg_size = float(np.mean(sizes))
    if n >= 6:
        n3 = max(n // 3, 1)
        size_trend = float(np.mean(sizes[-n3:])) - float(np.mean(sizes[:n3]))
    else:
        size_trend = 0.0

    # Consistency & stability
    vel_std  = float(np.std(step_speeds)) if step_speeds else 0.0
    vel_cons = 1.0 / (1.0 + vel_std)

    size_std  = float(np.std(sizes)) if sizes else 0.0
    size_stab = 1.0 / (1.0 + size_std)

    # Candidate score (0.0 to 1.0)
    norm_pers   = min(pers / 100.0, 1.0)
    norm_resid  = min(resid_speed / 5.0, 1.0)
    norm_lin    = min(linearity, 1.0)
    
    candidate_score = (
        0.35 * norm_resid +
        0.25 * norm_lin +
        0.20 * norm_pers +
        0.10 * vel_cons +
        0.10 * size_stab
    )
    candidate_score = round(float(np.clip(candidate_score, 0.0, 1.0)), 4)

    if candidate_score >= 0.65:
        candidate_rank = "STRONG"
    elif candidate_score >= 0.35:
        candidate_rank = "MEDIUM"
    else:
        candidate_rank = "WEAK"

    return {
        "track_id": rows[0]['track_id'],
        "first_frame": first_f,
        "last_frame": last_f,
        "persistence": pers,
        "start_x": round(start_x, 2),
        "start_y": round(start_y, 2),
        "end_x": round(end_x, 2),
        "end_y": round(end_y, 2),
        "displacement": round(disp, 2),
        "velocity_x": round(vel_x, 4),
        "velocity_y": round(vel_y, 4),
        "speed": round(speed, 4),
        "linearity": round(linearity, 4),
        "average_brightness": round(avg_bright, 2),
        "brightness_trend": round(bright_trend, 2),
        "average_bbox_size": round(avg_size, 2),
        "bbox_size_trend": round(size_trend, 2),
        "candidate_score": candidate_score,
        "candidate_rank": candidate_rank,
    }

# ── Process Single Video ──────────────────────────────────────────────────────
def process_single_video(video_path: Path):
    video_id = video_path.stem.replace(" ", "_").replace("-", "_")
    video_out = OUTPUT_DIR / video_id
    
    cand_dir  = video_out / "candidates"
    track_dir = video_out / "tracks"
    meta_dir  = video_out / "metadata"
    anno_dir  = video_out / "annotated"

    for d in [cand_dir, track_dir, meta_dir, anno_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"\n==================================================")
    print(f"  Processing Video: {video_path.name}  (ID: {video_id})")
    print(f"==================================================")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Unable to open {video_path}")
        return None

    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    DUR   = TOTAL / FPS if FPS > 0 else 0.0

    print(f"  Resolution: {W}x{H} | FPS: {FPS:.2f} | Frames: {TOTAL} | Duration: {DUR:.1f}s")

    tracker = CentroidTracker(max_distance=40, max_lost=15)
    raw_tracks = defaultdict(list)
    frames_cache = {}

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dets = detect_local_contrast(gray)
        tracked = tracker.update(dets)

        for tid, x1, y1, x2, y2, cx, cy in tracked:
            # Crop region brightness
            crop_patch = gray[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
            mean_b = float(crop_patch.mean()) if crop_patch.size > 0 else 0.0
            
            raw_tracks[tid].append({
                'track_id': tid,
                'frame': frame_idx,
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'cx': cx, 'cy': cy,
                'w': x2 - x1, 'h': y2 - y1,
                'mean_brightness': mean_b
            })

        # Cache key frames for candidate review generation
        if frame_idx % 2 == 0:
            frames_cache[frame_idx] = frame.copy()

        frame_idx += 1

    cap.release()

    # Filter short noise tracks (keep tracks with persistence >= 8)
    valid_tracks = {tid: rows for tid, rows in raw_tracks.items() if len(rows) >= 8}
    print(f"  Detected {len(raw_tracks)} total raw tracks, {len(valid_tracks)} persistent tracks (>=8 frames).")

    # Estimate background/star drift from long tracks (>=20 frames)
    long_vels = []
    for tid, rows in valid_tracks.items():
        if len(rows) >= 20:
            pts = [(r['cx'], r['cy']) for r in rows]
            dxs = [pts[i+1][0] - pts[i][0] for i in range(len(pts)-1)]
            dys = [pts[i+1][1] - pts[i][1] for i in range(len(pts)-1)]
            long_vels.append((np.median(dxs), np.median(dys)))

    if long_vels:
        drift_vx = float(np.median([v[0] for v in long_vels]))
        drift_vy = float(np.median([v[1] for v in long_vels]))
    else:
        drift_vx, drift_vy = 0.0, 0.0

    print(f"  Estimated star drift: vx={drift_vx:.3f}, vy={drift_vy:.3f} px/frame")

    # Compute candidate track metrics & rankings
    candidate_list = []
    for tid, rows in sorted(valid_tracks.items()):
        metrics = compute_track_metrics(rows, drift_vx, drift_vy)
        if metrics:
            metrics["video_id"] = video_id
            candidate_list.append((metrics, rows))

    # Sort candidates by candidate_score descending
    candidate_list.sort(key=lambda x: x[0]["candidate_score"], reverse=True)

    # Save candidate crops & crop contact sheet
    crops_summary = []
    for metrics, rows in candidate_list:
        tid = metrics["track_id"]
        mid_row = rows[len(rows) // 2]
        mf = mid_row["frame"]
        
        # Read exact frame from video
        cap_c = cv2.VideoCapture(str(video_path))
        cap_c.set(cv2.CAP_PROP_POS_FRAMES, mf)
        ret_c, frame_c = cap_c.read()
        cap_c.release()

        if ret_c:
            mcx, mcy = int(mid_row["cx"]), int(mid_row["cy"])
            crop_sz  = 40
            x1c = max(0, mcx - crop_sz)
            y1c = max(0, mcy - crop_sz)
            x2c = min(W, mcx + crop_sz)
            y2c = min(H, mcy + crop_sz)
            
            crop_img = frame_c[y1c:y2c, x1c:x2c]
            if crop_img.size > 0:
                crop_img = cv2.resize(crop_img, (80, 80))
                crop_file = cand_dir / f"candidate_{tid:05d}.jpg"
                cv2.imwrite(str(crop_file), crop_img)
                crops_summary.append((metrics, crop_img))

    # Create candidate contact sheet image
    if crops_summary:
        n_crops = len(crops_summary)
        cols = 5
        rows_n = math.ceil(n_crops / cols)
        tile_w, tile_h = 140, 120
        sheet = np.zeros((rows_n * tile_h, cols * tile_w, 3), dtype=np.uint8)

        for idx, (m, c_img) in enumerate(crops_summary):
            r_i = idx // cols
            c_i = idx % cols
            y_off = r_i * tile_h
            x_off = c_i * tile_w

            sheet[y_off:y_off+80, x_off+30:x_off+110] = c_img
            
            # Text overlay
            color = (80, 255, 80) if m["candidate_rank"] == "STRONG" else (0, 200, 255) if m["candidate_rank"] == "MEDIUM" else (180, 180, 180)
            txt1 = f"T{m['track_id']:03d} ({m['candidate_rank']})"
            txt2 = f"Score:{m['candidate_score']:.2f}"

            cv2.putText(sheet, txt1, (x_off+5, y_off+95), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
            cv2.putText(sheet, txt2, (x_off+5, y_off+112), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        contact_path = anno_dir / "candidate_contact_sheet.jpg"
        cv2.imwrite(str(contact_path), sheet)

    # Export CSV & JSON
    csv_file = track_dir / "candidate_tracks.csv"
    headers = [
        "video_id", "track_id", "first_frame", "last_frame", "persistence",
        "start_x", "start_y", "end_x", "end_y", "displacement",
        "velocity_x", "velocity_y", "speed", "linearity",
        "average_brightness", "brightness_trend", "average_bbox_size", "bbox_size_trend",
        "candidate_score", "candidate_rank"
    ]

    with open(csv_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for m, _ in candidate_list:
            writer.writerow(m)

    meta_file = meta_dir / "video_metadata.json"
    with open(meta_file, "w") as f:
        json.dump({
            "video_id": video_id,
            "filename": video_path.name,
            "resolution": [W, H],
            "fps": FPS,
            "total_frames": TOTAL,
            "duration_seconds": round(DUR, 2),
            "estimated_drift": {"vx": drift_vx, "vy": drift_vy},
            "candidate_count": len(candidate_list),
            "rank_counts": {
                "STRONG": sum(1 for m, _ in candidate_list if m["candidate_rank"] == "STRONG"),
                "MEDIUM": sum(1 for m, _ in candidate_list if m["candidate_rank"] == "MEDIUM"),
                "WEAK": sum(1 for m, _ in candidate_list if m["candidate_rank"] == "WEAK"),
            }
        }, f, indent=2)

    # Render Annotated Candidate Review Video
    review_file = anno_dir / "candidate_review.mp4"
    cap_r = cv2.VideoCapture(str(video_path))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_r = cv2.VideoWriter(str(review_file), fourcc, FPS, (W, H))

    frame_to_dets = defaultdict(list)
    for m, r_rows in candidate_list:
        for r in r_rows:
            frame_to_dets[r['frame']].append((m, r))

    f_idx = 0
    while True:
        ret_r, frame_r = cap_r.read()
        if not ret_r:
            break
        
        annotated = frame_r.copy()
        if f_idx in frame_to_dets:
            for m, r in frame_to_dets[f_idx]:
                x1, y1, x2, y2 = r['x1'], r['y1'], r['x2'], r['y2']
                rank = m['candidate_rank']
                color = (80, 255, 80) if rank == "STRONG" else (0, 200, 255) if rank == "MEDIUM" else (150, 150, 150)
                
                cv2.rectangle(annotated, (x1-2, y1-2), (x2+2, y2+2), color, 2)
                lbl = f"T{m['track_id']:03d} [{rank}] S:{m['candidate_score']:.2f}"
                cv2.putText(annotated, lbl, (x1, max(15, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        cv2.putText(annotated, f"Video: {video_id} | Frame {f_idx}/{TOTAL}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        out_r.write(annotated)
        f_idx += 1

    cap_r.release()
    out_r.release()

    print(f"  [OK] Processed {video_id}: {len(candidate_list)} candidates found.")
    print(f"       Track CSV: {csv_file}")
    print(f"       Review Video: {review_file}")
    return [m for m, _ in candidate_list]

# ── Main Pipeline ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Multi-video observation processor")
    parser.add_argument("--input", type=str, default=str(INPUT_DIR), help="Input video directory")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"[ERROR] Input directory missing: {input_path}")
        return

    video_files = [f for f in input_path.glob("*") if f.suffix.lower() in SUPPORTED_EXTS]
    if not video_files:
        print(f"[WARN] No video files found in {input_path}")
        return

    print(f"Discovered {len(video_files)} video file(s) in {input_path}")

    all_master_candidates = []

    for v_file in video_files:
        res = process_single_video(v_file)
        if res:
            all_master_candidates.extend(res)

    # Write Master Candidate CSV
    headers = [
        "video_id", "track_id", "first_frame", "last_frame", "persistence",
        "start_x", "start_y", "end_x", "end_y", "displacement",
        "velocity_x", "velocity_y", "speed", "linearity",
        "average_brightness", "brightness_trend", "average_bbox_size", "bbox_size_trend",
        "candidate_score", "candidate_rank"
    ]

    with open(MASTER_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for m in all_master_candidates:
            writer.writerow(m)

    print(f"\n==================================================")
    print(f"  MASTER PIPELINE COMPLETE")
    print(f"  Total Candidates Processed: {len(all_master_candidates)}")
    print(f"  Master CSV: {MASTER_CSV}")
    print(f"==================================================\n")

if __name__ == "__main__":
    main()
