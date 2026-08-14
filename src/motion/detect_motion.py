"""
detect_motion.py  (v3 — local-contrast point tracker)
-------------------------------------------------------
Scene: Night sky with clouds. Moving object = small bright dot
       (star/satellite candidate) against a DARK background.

The object is NOT bright in absolute terms — the sky is dark (~10-50 lum).
The dot has HIGH LOCAL CONTRAST: it is significantly brighter than its
local neighborhood.

Strategy v3:
  1. Work only in the dark sky region (above the cloud/horizon line)
  2. Detect local contrast maxima: pixels brighter than their 20x20 neighborhood
     by >= MIN_LOCAL_CONTRAST
  3. Reject blobs that are too large (clouds leaking in)
  4. Track all local-maxima candidates with centroid tracker
  5. Post-filter: keep tracks with persistence >= PERSIST frames
     AND linearity >= MIN_LINEARITY (move in a consistent direction)
  6. Distinguish moving from static points (stars don't move much; satellites do)

Usage:
    python src/motion/detect_motion.py [--options]
"""

import cv2
import csv
import sys
import math
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

# ── paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).resolve().parent.parent.parent
VIDEO_DIR      = PROJECT_ROOT / "video"
OUTPUT_MOTION  = PROJECT_ROOT / "output" / "motion"
OUTPUT_TRACKS  = PROJECT_ROOT / "output" / "tracks"
CANDIDATES_DIR = PROJECT_ROOT / "data" / "candidates"

for d in [OUTPUT_MOTION, OUTPUT_TRACKS, CANDIDATES_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Centroid tracker
# ══════════════════════════════════════════════════════════════════════════════
class CentroidTracker:
    def __init__(self, max_distance=40, max_lost=15):
        self.next_id    = 0
        self.objects    = {}        # id -> (cx, cy, x1,y1,x2,y2)
        self.lost_count = {}
        self.history    = defaultdict(list)
        self.max_dist   = max_distance
        self.max_lost   = max_lost

    def update(self, detections):
        """detections: [(x1,y1,x2,y2), ...]"""
        if not detections:
            for tid in list(self.lost_count):
                self.lost_count[tid] += 1
                if self.lost_count[tid] > self.max_lost:
                    self.objects.pop(tid, None)
                    self.lost_count.pop(tid, None)
            return []

        new_cents = [((x1+x2)/2, (y1+y2)/2) for x1,y1,x2,y2 in detections]
        assigned  = {}      # det_idx -> tid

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


# ══════════════════════════════════════════════════════════════════════════════
# Detection helpers
# ══════════════════════════════════════════════════════════════════════════════

def compute_linearity(pts):
    if len(pts) < 3:
        return 0.0
    x0,y0 = pts[0]; xn,yn = pts[-1]
    disp = math.hypot(xn-x0, yn-y0)
    path = sum(math.hypot(pts[i+1][0]-pts[i][0], pts[i+1][1]-pts[i][1])
               for i in range(len(pts)-1))
    return disp / max(path, 1e-6)


def compute_displacement(pts):
    if len(pts) < 2:
        return 0.0
    return math.hypot(pts[-1][0]-pts[0][0], pts[-1][1]-pts[0][1])


def find_dark_sky_cutoff(gray, check_rows=50):
    """
    Find the y-coordinate below which the scene becomes dominated by bright
    clouds/horizon. Returns y_cutoff (only process rows 0..y_cutoff).
    Uses the row with the first large jump in mean brightness from the bottom.
    """
    H = gray.shape[0]
    row_means = [float(gray[r, :].mean()) for r in range(H)]
    # Find the lowest y where mean < 60 (still dark sky)
    y_cut = H
    for r in range(H-1, -1, -1):
        if row_means[r] < 60:
            y_cut = r
            break
    return min(y_cut + 30, H)   # small margin


def detect_local_contrast_points(
    gray: np.ndarray,
    nbhd_size: int,
    min_contrast: float,
    min_area: int,
    max_area: int,
    sky_cutoff: int
) -> list:
    """
    Detect pixels that are significantly brighter than their local neighborhood.
    Works only in rows 0..sky_cutoff.
    """
    sky = gray[:sky_cutoff, :]

    # Local neighborhood mean using box filter
    ksize = max(nbhd_size | 1, 3)    # must be odd
    local_mean = cv2.blur(sky.astype(np.float32), (ksize, ksize))

    # Contrast map
    contrast = sky.astype(np.float32) - local_mean

    # Threshold on local contrast
    contrast_8 = np.clip(contrast, 0, 255).astype(np.uint8)
    _, bright_mask = cv2.threshold(contrast_8, int(min_contrast), 255, cv2.THRESH_BINARY)

    # Also require the pixel itself to be somewhat brighter than pure black
    # (removes false detections in very noisy dark areas)
    _, dark_mask = cv2.threshold(sky, 15, 255, cv2.THRESH_BINARY)
    bright_mask  = cv2.bitwise_and(bright_mask, dark_mask)

    # Light morphology
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2,2))
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, k2)

    cnts, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        area = cv2.contourArea(c)
        if min_area <= area <= max_area:
            x, y, w, h = cv2.boundingRect(c)
            # Only point-like blobs (not elongated)
            if max(w,h) <= 15:
                boxes.append((x, y, x+w, y+h))
    return boxes


def find_video(directory: Path) -> Path:
    for f in directory.iterdir():
        if f.suffix.lower() in {".mp4",".avi",".mov",".mkv"}:
            return f
    raise FileNotFoundError


# ══════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(args):
    video_path = find_video(VIDEO_DIR)

    print("=" * 66)
    print("MOTION DETECTION v3 — LOCAL CONTRAST POINT TRACKER")
    print("=" * 66)
    print(f"  Input           : {video_path.name}")
    print(f"  nbhd-size       : {args.nbhd_size} px")
    print(f"  min-contrast    : {args.min_contrast}")
    print(f"  area range      : [{args.min_area}, {args.max_area}] px^2")
    print(f"  persist         : {args.persist} frames")
    print(f"  min-linearity   : {args.min_linearity}")
    print(f"  min-displacement: {args.min_displacement} px")
    print("=" * 66)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open {video_path}")

    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS   = cap.get(cv2.CAP_PROP_FPS)
    TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ── Determine sky cutoff from first frame ─────────────────────────────
    ret, frame0 = cap.read()
    gray0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
    gray0 = cv2.GaussianBlur(gray0, (5,5), 0)
    SKY_CUTOFF = find_dark_sky_cutoff(gray0)
    print(f"[INFO] Dark sky cutoff: y < {SKY_CUTOFF} (of {H} rows)")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Output video
    out_video = OUTPUT_MOTION / "motion_candidates.mp4"
    fourcc    = cv2.VideoWriter_fourcc(*"mp4v")
    writer    = cv2.VideoWriter(str(out_video), fourcc, FPS, (W, H))

    # CSV
    csv_path = OUTPUT_TRACKS / "motion_candidates.csv"
    csv_file = open(csv_path, "w", newline="")
    csv_w    = csv.writer(csv_file)
    csv_w.writerow([
        "frame","timestamp","track_id",
        "x1","y1","x2","y2",
        "center_x","center_y","width","height"
    ])

    tracker      = CentroidTracker(max_distance=45, max_lost=args.persist*2)
    track_frames = defaultdict(int)
    track_pts    = defaultdict(list)
    track_rows   = defaultdict(list)
    track_crops  = defaultdict(list)
    frame_annot  = {}

    frame_idx      = 0
    total_raw_dets = 0

    print(f"[INFO] Pass 1: detecting across {TOTAL} frames ...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3,3), 0)
        ts   = frame_idx / FPS

        boxes = detect_local_contrast_points(
            gray,
            nbhd_size    = args.nbhd_size,
            min_contrast = args.min_contrast,
            min_area     = args.min_area,
            max_area     = args.max_area,
            sky_cutoff   = SKY_CUTOFF,
        )
        total_raw_dets += len(boxes)

        tracks = tracker.update(boxes)

        for (tid, x1, y1, x2, y2, cx, cy) in tracks:
            track_frames[tid] += 1
            track_pts[tid].append((cx, cy))
            w = x2-x1; h = y2-y1
            track_rows[tid].append([
                frame_idx, round(ts,4), tid,
                x1, y1, x2, y2,
                round(cx,2), round(cy,2), w, h
            ])
            if track_frames[tid] % 3 == 0:
                track_crops[tid].append((frame_idx, x1, y1, x2, y2))

        frame_annot[frame_idx] = [(tid, x1,y1,x2,y2)
                                   for tid, x1,y1,x2,y2, cx,cy in tracks]

        frame_idx += 1
        if frame_idx % 100 == 0:
            confirmed_so_far = sum(
                1 for tid in track_pts
                if track_frames[tid] >= args.persist
            )
            print(f"  Pass1: {frame_idx}/{TOTAL}  raw_dets={total_raw_dets}  "
                  f"tracker_ids={tracker.next_id}  confirmed_so_far={confirmed_so_far}")

    cap.release()
    print(f"[INFO] Pass 1 done. Tracker IDs: {tracker.next_id}")

    # ── Post-filtering ─────────────────────────────────────────────────────
    confirmed = {}
    for tid, pts in track_pts.items():
        n    = track_frames[tid]
        lin  = compute_linearity(pts)
        disp = compute_displacement(pts)
        if (n >= args.persist and
            lin  >= args.min_linearity and
            disp >= args.min_displacement):
            confirmed[tid] = {'n':n,'lin':lin,'disp':disp,
                              'rows':track_rows[tid],
                              'crops':track_crops.get(tid,[])}

    print(f"[INFO] Confirmed after filtering: {len(confirmed)} tracks")

    # Write CSV
    for tid, info in sorted(confirmed.items()):
        for row in info['rows']:
            csv_w.writerow(row)
    csv_file.close()

    confirmed_tids = set(confirmed)
    crop_frames    = defaultdict(list)
    for tid, info in confirmed.items():
        for (fi, x1,y1,x2,y2) in info['crops']:
            crop_frames[fi].append((tid, x1,y1,x2,y2))

    # ── Pass 2: annotated video + crops ───────────────────────────────────
    cap2    = cv2.VideoCapture(str(video_path))
    fi2     = 0
    CROP_PAD = 30
    crops_saved = 0

    print("[INFO] Pass 2: writing annotated video ...")

    while True:
        ret, frame = cap2.read()
        if not ret:
            break

        annotated = frame.copy()

        # Draw confirmed tracks (green circle + ID)
        for (tid, x1,y1,x2,y2) in frame_annot.get(fi2, []):
            cx_ = (x1+x2)//2;  cy_ = (y1+y2)//2
            if tid in confirmed_tids:
                cv2.circle(annotated, (cx_, cy_), 14, (0,255,80), 1)
                cv2.circle(annotated, (cx_, cy_), 2,  (0,255,80), -1)
                cv2.putText(annotated, f"T{tid}", (cx_+16, cy_-4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,80), 1, cv2.LINE_AA)
            else:
                cv2.circle(annotated, (cx_, cy_), 8, (80,80,80), 1)

        cv2.putText(annotated,
                    f"Frame {fi2+1}/{frame_idx}  |  Confirmed candidates: {len(confirmed_tids)}",
                    (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(annotated,
                    "PHASE 2 — Motion candidates (not satellite labels)",
                    (8, H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,200,255), 1, cv2.LINE_AA)

        # Draw sky cutoff line
        cv2.line(annotated, (0, SKY_CUTOFF), (W, SKY_CUTOFF), (0,100,200), 1)

        writer.write(annotated)

        # Save crops
        if fi2 in crop_frames:
            fh, fw = frame.shape[:2]
            for (tid, x1,y1,x2,y2) in crop_frames[fi2]:
                px1 = max(0, x1-CROP_PAD); py1 = max(0, y1-CROP_PAD)
                px2 = min(fw, x2+CROP_PAD); py2 = min(fh, y2+CROP_PAD)
                crop = frame[py1:py2, px1:px2]
                if crop.size > 0:
                    crops_saved += 1
                    cv2.imwrite(
                        str(CANDIDATES_DIR / f"candidate_{crops_saved:05d}.jpg"),
                        crop
                    )

        fi2 += 1

    cap2.release()
    writer.release()

    # ── Summary ────────────────────────────────────────────────────────────
    print()
    print("=" * 66)
    print("COMPLETE")
    print("=" * 66)
    print(f"  Frames processed       : {frame_idx}")
    print(f"  Raw detection events   : {total_raw_dets}")
    print(f"  Tracker IDs assigned   : {tracker.next_id}")
    print(f"  Confirmed tracks       : {len(confirmed)}")
    print(f"  Candidate crops saved  : {crops_saved}")
    print(f"  Output video           : {out_video}")
    print(f"  CSV                    : {csv_path}")
    if confirmed:
        print()
        print("  Confirmed track details (sorted by length):")
        for tid, info in sorted(confirmed.items(), key=lambda x: -x[1]['n']):
            print(f"    T{tid:4d}: {info['n']:4d} frames  "
                  f"lin={info['lin']:.3f}  disp={info['disp']:.1f}px")
    print("=" * 66)

    sz       = out_video.stat().st_size/1e6 if out_video.exists() else 0
    csv_rows = sum(1 for _ in open(csv_path)) - 1
    print(f"[OK] Video: {sz:.2f} MB  |  CSV rows: {csv_rows}  |  Crops: {crops_saved}")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nbhd-size",       type=int,   default=21,
                        help="Neighborhood window size for local contrast (default 21)")
    parser.add_argument("--min-contrast",    type=float, default=10.0,
                        help="Min local contrast to detect a point (default 10)")
    parser.add_argument("--min-area",        type=int,   default=1,
                        help="Min contour area px^2 (default 1)")
    parser.add_argument("--max-area",        type=int,   default=30,
                        help="Max contour area px^2 (default 30)")
    parser.add_argument("--persist",         type=int,   default=8,
                        help="Min frames a track must persist (default 8)")
    parser.add_argument("--min-linearity",   type=float, default=0.70,
                        help="Min linearity ratio (default 0.70)")
    parser.add_argument("--min-displacement",type=float, default=5.0,
                        help="Min total displacement in px (default 5.0)")
    args = parser.parse_args()
    run_pipeline(args)
