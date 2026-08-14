"""
verify_candidates.py
--------------------
Candidate verification system for the 17 anomalous motion tracks.

Produces:
  1. output/motion/satellite_candidate_review.mp4  - full review video
  2. output/candidate_clips/T{tid}.mp4             - per-candidate clips
  3. output/motion/candidate_contact_sheet.jpg     - visual summary grid
  4. Terminal output: ranking and classification

Classification criteria:
  STRONG_CANDIDATE        : resid >= 3.5 px/f AND n >= 50 frames AND
                            direction clearly differs from star drift
  POSSIBLE_CANDIDATE      : resid >= 1.5 px/f OR n >= 20 frames
  LIKELY_BACKGROUND_ART.  : short track (n < 10) OR resid < 1.5
"""

import cv2
import csv
import math
import numpy as np
from pathlib import Path
from collections import defaultdict

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parent.parent
VIDEO_PATH    = PROJECT_ROOT / "video" / "point - Trim.mp4"
SAT_CSV       = PROJECT_ROOT / "output" / "tracks" / "satellite_candidates.csv"
MOT_CSV       = PROJECT_ROOT / "output" / "tracks" / "motion_candidates.csv"
REVIEW_OUT    = PROJECT_ROOT / "output" / "motion" / "satellite_candidate_review.mp4"
CLIPS_DIR     = PROJECT_ROOT / "output" / "candidate_clips"
SHEET_OUT     = PROJECT_ROOT / "output" / "motion" / "candidate_contact_sheet.jpg"

CLIPS_DIR.mkdir(parents=True, exist_ok=True)

# Padding around candidate clip (in frames)
CLIP_PAD_FRAMES = 60   # ~2 seconds at 30fps

# ── Colour palette for 17 candidates ─────────────────────────────────────────
PALETTE = [
    (255, 80,  80),   (80,  255, 80),   (80,  80,  255),
    (255, 255, 80),   (255, 80,  255),  (80,  255, 255),
    (255, 160, 0),    (0,   160, 255),  (160, 0,   255),
    (0,   255, 160),  (255, 0,   160),  (160, 255, 0),
    (200, 200, 200),  (255, 128, 0),    (0,   255, 64),
    (255, 64,  128),  (64,  128, 255),
]

# ══════════════════════════════════════════════════════════════════════════════
# Load data
# ══════════════════════════════════════════════════════════════════════════════

def load_sat_tracks():
    """Returns dict: tid -> list of row dicts (sorted by frame)."""
    tracks = defaultdict(list)
    with open(SAT_CSV) as f:
        for row in csv.DictReader(f):
            tid = int(row['track_id'])
            tracks[tid].append({
                'frame':  int(row['frame']),
                'cx':     float(row['cx']),
                'cy':     float(row['cy']),
                'resid':  float(row['residual_speed']),
                'rvx':    float(row['residual_vx']),
                'rvy':    float(row['residual_vy']),
            })
    return {tid: sorted(rows, key=lambda r: r['frame'])
            for tid, rows in tracks.items()}


def load_all_tracks():
    """Returns dict: tid -> list of rows with x1/y1/x2/y2 from motion CSV."""
    tracks = defaultdict(list)
    with open(MOT_CSV) as f:
        for row in csv.DictReader(f):
            tracks[int(row['track_id'])].append({
                'frame': int(row['frame']),
                'x1': int(row['x1']), 'y1': int(row['y1']),
                'x2': int(row['x2']), 'y2': int(row['y2']),
                'cx': float(row['center_x']),
                'cy': float(row['center_y']),
            })
    return tracks

# ══════════════════════════════════════════════════════════════════════════════
# Classify candidates
# ══════════════════════════════════════════════════════════════════════════════
STAR_DRIFT_VX = -4.0   # measured camera drift

def classify(tid, rows, resid, rvx, rvy, n, disp):
    """
    Classify based on measurable evidence only.
    Returns (label, score, reason)
    score = 0-100 quality score
    """
    score  = 0
    reason = []

    # Persistence bonus
    if n >= 100: score += 30; reason.append(f"long_track({n}f)")
    elif n >= 50: score += 20; reason.append(f"moderate_track({n}f)")
    elif n >= 20: score += 10; reason.append(f"short_track({n}f)")
    else:         score += 0;  reason.append(f"very_short({n}f)")

    # Residual velocity anomaly
    if resid >= 4.0:   score += 35; reason.append(f"high_resid({resid:.2f})")
    elif resid >= 2.5: score += 20; reason.append(f"med_resid({resid:.2f})")
    elif resid >= 1.5: score += 10; reason.append(f"low_resid({resid:.2f})")
    else:              score += 0;  reason.append(f"tiny_resid({resid:.2f})")

    # Displacement bonus
    if disp >= 300:   score += 20; reason.append(f"large_disp({disp:.0f}px)")
    elif disp >= 100: score += 10; reason.append(f"med_disp({disp:.0f}px)")
    else:             score += 0;  reason.append(f"small_disp({disp:.0f}px)")

    # Direction anomaly (different axis from star drift)
    if abs(rvy) > 0.3:  score += 10; reason.append("y_motion")
    if rvx > 0:         score += 5;  reason.append("opposite_x")  # stars go left

    if score >= 55:
        label = "STRONG_CANDIDATE"
    elif score >= 25:
        label = "POSSIBLE_CANDIDATE"
    else:
        label = "LIKELY_BACKGROUND"

    return label, score, " | ".join(reason)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    sat_tracks = load_sat_tracks()
    all_tracks = load_all_tracks()

    # Ordered list of candidates
    tids = sorted(sat_tracks.keys())
    print(f"Processing {len(tids)} satellite candidates: {tids}")

    # ── Compute stats per track ───────────────────────────────────────────
    stats = {}
    for i, tid in enumerate(tids):
        rows  = sat_tracks[tid]
        n     = len(rows)
        pts   = [(r['cx'], r['cy']) for r in rows]
        x0,y0 = pts[0]; xn,yn = pts[-1]
        disp  = math.hypot(xn-x0, yn-y0)
        path  = sum(math.hypot(pts[k+1][0]-pts[k][0], pts[k+1][1]-pts[k][1])
                    for k in range(n-1))
        lin   = disp / max(path, 1e-6)
        resid = rows[0]['resid']
        rvx   = rows[0]['rvx']
        rvy   = rows[0]['rvy']
        speed = disp / max(rows[-1]['frame'] - rows[0]['frame'], 1)
        label, score, reason = classify(tid, rows, resid, rvx, rvy, n, disp)
        stats[tid] = {
            'idx':   i,
            'color': PALETTE[i % len(PALETTE)],
            'n':     n,
            'disp':  disp,
            'lin':   lin,
            'resid': resid,
            'rvx':   rvx,
            'rvy':   rvy,
            'speed': speed,
            'f_start': rows[0]['frame'],
            'f_end':   rows[-1]['frame'],
            'label':   label,
            'score':   score,
            'reason':  reason,
        }

    # Rank by score
    ranked = sorted(stats.items(), key=lambda x: -x[1]['score'])

    print()
    print("=" * 80)
    print("CANDIDATE RANKING")
    print("=" * 80)
    print(f"{'Rank':>4}  {'TID':>5}  {'Score':>6}  {'N':>5}  {'Resid':>7}  "
          f"{'Disp':>8}  {'Lin':>6}  Classification")
    print("-" * 80)
    for rank, (tid, st) in enumerate(ranked, 1):
        print(f"{rank:>4}  {tid:>5}  {st['score']:>6}  {st['n']:>5}  "
              f"{st['resid']:>7.3f}  {st['disp']:>8.1f}  {st['lin']:>6.3f}  "
              f"{st['label']}")
    print()

    # ── Build frame index: frame -> list of (tid, det) ───────────────────
    frame_to_dets = defaultdict(list)   # from motion_candidates (has bbox)
    for tid in tids:
        if tid in all_tracks:
            for det in all_tracks[tid]:
                frame_to_dets[det['frame']].append((tid, det))

    # Also build trajectory history: at frame F, what is the position of tid?
    traj_by_frame = defaultdict(dict)   # frame -> tid -> (cx,cy)
    for tid, rows in sat_tracks.items():
        for r in rows:
            traj_by_frame[r['frame']][tid] = (r['cx'], r['cy'])

    # ── Video setup ───────────────────────────────────────────────────────
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS   = cap.get(cv2.CAP_PROP_FPS)
    TOTAL = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # Track history (rolling last-N positions for trajectory drawing)
    TRAIL_LEN = 60
    histories  = {tid: [] for tid in tids}

    # ── Pass: read all frames, build annotations ──────────────────────────
    # We need two passes: one to build the review video, one for clips.
    # Since memory is limited, we'll do it in a single sequential pass
    # and write clip frames to disk as we go.

    # Per-clip writers (opened lazily)
    clip_writers   = {}
    clip_frame_buf = defaultdict(list)  # tid -> [(fi, frame)]

    review_fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    review_writer = cv2.VideoWriter(str(REVIEW_OUT), review_fourcc, FPS, (W, H))

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fi  = 0

    print(f"Pass 1: building review video + collecting clip frames ({TOTAL} frames)...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        review_frame = frame.copy()

        # Draw trajectory history for each candidate visible so far
        for tid in tids:
            color = stats[tid]['color']
            hist  = histories[tid]

            # Add current position if detected this frame
            if tid in traj_by_frame.get(fi, {}):
                cx_, cy_ = traj_by_frame[fi][tid]
                hist.append((int(cx_), int(cy_)))
                if len(hist) > TRAIL_LEN:
                    hist.pop(0)

            # Draw fading trail
            for k in range(1, len(hist)):
                alpha = k / len(hist)
                thickness = max(1, int(alpha * 2))
                fade_c = tuple(int(c * alpha) for c in color)
                cv2.line(review_frame, hist[k-1], hist[k], fade_c, thickness, cv2.LINE_AA)

            # Draw current bounding box + label
            if tid in traj_by_frame.get(fi, {}):
                cx_, cy_ = int(traj_by_frame[fi][tid][0]), int(traj_by_frame[fi][tid][1])
                # Draw ring + dot
                cv2.circle(review_frame, (cx_, cy_), 16, color, 1, cv2.LINE_AA)
                cv2.circle(review_frame, (cx_, cy_),  2, color, -1)
                label_str = f"T{tid}({stats[tid]['label'][:5]})"
                cv2.putText(review_frame, label_str, (cx_+18, cy_-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

        # Frame counter + drift info
        active_this = sum(1 for tid in tids if tid in traj_by_frame.get(fi, {}))
        cv2.putText(review_frame,
                    f"Frame {fi+1}/{TOTAL}  |  Active candidates: {active_this}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(review_frame,
                    "SATELLITE CANDIDATE REVIEW  |  star-drift: -4.0px/f",
                    (8, H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,200,255), 1, cv2.LINE_AA)

        review_writer.write(review_frame)

        # Collect frame for each clip whose window overlaps fi
        for tid in tids:
            f_start = max(0, stats[tid]['f_start'] - CLIP_PAD_FRAMES)
            f_end   = min(TOTAL-1, stats[tid]['f_end'] + CLIP_PAD_FRAMES)
            if f_start <= fi <= f_end:
                clip_frame_buf[tid].append((fi, frame.copy()))

        fi += 1
        if fi % 200 == 0:
            print(f"  {fi}/{TOTAL} frames ...")

    cap.release()
    review_writer.release()
    print(f"Review video saved: {REVIEW_OUT}")

    # ── Write per-candidate clips ─────────────────────────────────────────
    print("Writing candidate clips...")
    for tid in tids:
        color    = stats[tid]['color']
        st       = stats[tid]
        buf      = clip_frame_buf[tid]
        if not buf:
            continue

        clip_path = CLIPS_DIR / f"T{tid:03d}.mp4"
        cw = cv2.VideoWriter(str(clip_path), review_fourcc, FPS, (W, H))

        # Rolling history within this clip
        clip_hist = []
        for (cfi, cframe) in buf:
            ann = cframe.copy()
            # Draw trajectory
            if tid in traj_by_frame.get(cfi, {}):
                cx_, cy_ = int(traj_by_frame[cfi][tid][0]), int(traj_by_frame[cfi][tid][1])
                clip_hist.append((cx_, cy_))
                if len(clip_hist) > TRAIL_LEN:
                    clip_hist.pop(0)
            # Draw trail
            for k in range(1, len(clip_hist)):
                alpha = k / len(clip_hist)
                fade_c = tuple(int(c*alpha) for c in color)
                cv2.line(ann, clip_hist[k-1], clip_hist[k], fade_c, 2, cv2.LINE_AA)
            # Draw current marker
            if tid in traj_by_frame.get(cfi, {}):
                cx_, cy_ = int(traj_by_frame[cfi][tid][0]), int(traj_by_frame[cfi][tid][1])
                # Large visible ring
                cv2.circle(ann, (cx_, cy_), 20, color, 2, cv2.LINE_AA)
                cv2.circle(ann, (cx_, cy_),  3, color, -1)
                # Zoomed inset (4x) in top-right corner
                iw = 120; ih = 120
                ix1 = max(0, cx_-15); iy1 = max(0, cy_-15)
                ix2 = min(W, cx_+15); iy2 = min(H, cy_+15)
                roi = cframe[iy1:iy2, ix1:ix2]
                if roi.size > 0:
                    zoomed = cv2.resize(roi, (iw, ih), interpolation=cv2.INTER_NEAREST)
                    # border
                    zoomed = cv2.copyMakeBorder(zoomed,2,2,2,2,cv2.BORDER_CONSTANT,value=color)
                    iw2,ih2 = zoomed.shape[1], zoomed.shape[0]
                    ann[10:10+ih2, W-iw2-10:W-10] = zoomed

            # HUD
            cv2.rectangle(ann, (0, H-72), (500, H), (0,0,0), -1)
            cv2.putText(ann, f"T{tid}  |  {st['label']}  |  Score={st['score']}",
                        (8, H-52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
            cv2.putText(ann, f"N={st['n']}f  disp={st['disp']:.0f}px  "
                             f"resid={st['resid']:.2f}px/f  lin={st['lin']:.3f}",
                        (8, H-30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200,200,200), 1, cv2.LINE_AA)
            cv2.putText(ann, f"Frame {cfi}  |  residual_v=({st['rvx']:.2f},{st['rvy']:.2f})",
                        (8, H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150,150,150), 1, cv2.LINE_AA)
            cw.write(ann)

        cw.release()
        print(f"  T{tid:03d}.mp4  ({len(buf)} frames, {st['label']}, score={st['score']})")

    # ── Contact sheet ─────────────────────────────────────────────────────
    print("Building contact sheet...")

    COLS   = 4
    ROWS   = math.ceil(len(tids) / COLS)
    CELL_W = 340
    CELL_H = 280
    MARGIN = 8
    SHEET_W = COLS * (CELL_W + MARGIN) + MARGIN
    SHEET_H = ROWS * (CELL_H + MARGIN) + MARGIN + 60   # header

    sheet = np.zeros((SHEET_H, SHEET_W, 3), dtype=np.uint8)
    sheet[:] = (18, 18, 18)   # dark background

    # Title
    cv2.putText(sheet, "SATELLITE CANDIDATE CONTACT SHEET  |  17 anomalous tracks  |  ranked by score",
                (MARGIN, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220,220,220), 1, cv2.LINE_AA)

    # Sorted by score (strongest first)
    ranked_tids = [tid for tid, _ in ranked]

    cap2 = cv2.VideoCapture(str(VIDEO_PATH))
    TOTAL2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))

    # For each candidate, grab the middle frame and draw trajectory
    for cell_idx, tid in enumerate(ranked_tids):
        row_i = cell_idx // COLS
        col_i = cell_idx  % COLS
        cx0   = MARGIN + col_i * (CELL_W + MARGIN)
        cy0   = 60 + MARGIN + row_i * (CELL_H + MARGIN)

        st    = stats[tid]
        color = st['color']
        rows  = sat_tracks[tid]

        # Grab middle frame of this track
        mid_frame_idx = rows[len(rows)//2]['frame']
        mid_frame_idx = min(mid_frame_idx, TOTAL2-1)
        cap2.set(cv2.CAP_PROP_POS_FRAMES, mid_frame_idx)
        ret, thumb = cap2.read()
        if not ret:
            thumb = np.zeros((CELL_H-80, CELL_W, 3), dtype=np.uint8)

        # Determine crop region around the trajectory centre
        all_cx = [r['cx'] for r in rows]
        all_cy = [r['cy'] for r in rows]
        mcx = int(np.mean(all_cx)); mcy = int(np.mean(all_cy))
        fH, fW = thumb.shape[:2]
        half = 120
        tx1 = max(0, mcx-half); ty1 = max(0, mcy-half)
        tx2 = min(fW, mcx+half); ty2 = min(fH, mcy+half)
        crop = thumb[ty1:ty2, tx1:tx2]
        if crop.size == 0:
            crop = thumb[:240, :240]

        crop_h = CELL_H - 90
        crop_resized = cv2.resize(crop, (CELL_W, crop_h))

        # Draw all trajectory points ON the crop
        for r in rows:
            px = int((r['cx'] - tx1) / max(tx2-tx1, 1) * CELL_W)
            py = int((r['cy'] - ty1) / max(ty2-ty1, 1) * crop_h)
            if 0 <= px < CELL_W and 0 <= py < crop_h:
                cv2.circle(crop_resized, (px, py), 1, color, -1)

        # Draw mid-point marker
        mid_det = rows[len(rows)//2]
        mpx = int((mid_det['cx'] - tx1) / max(tx2-tx1,1) * CELL_W)
        mpy = int((mid_det['cy'] - ty1) / max(ty2-ty1,1) * crop_h)
        mpx = max(10, min(CELL_W-10, mpx))
        mpy = max(10, min(crop_h-10, mpy))
        cv2.circle(crop_resized, (mpx, mpy), 10, color, 1, cv2.LINE_AA)
        cv2.circle(crop_resized, (mpx, mpy),  2, color, -1)

        # Place crop in sheet
        sheet[cy0:cy0+crop_h, cx0:cx0+CELL_W] = crop_resized

        # Info panel below crop
        info_y0 = cy0 + crop_h
        cv2.rectangle(sheet, (cx0, info_y0), (cx0+CELL_W, cy0+CELL_H), (30,30,30), -1)

        rank_label = f"#{cell_idx+1}  T{tid}  Score={st['score']}"
        cv2.putText(sheet, rank_label, (cx0+4, info_y0+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        cv2.putText(sheet, st['label'], (cx0+4, info_y0+32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0,200,80) if 'STRONG' in st['label'] else
                    (200,200,0) if 'POSSIBLE' in st['label'] else (120,120,120),
                    1, cv2.LINE_AA)
        cv2.putText(sheet, f"N={st['n']}f  disp={st['disp']:.0f}px  lin={st['lin']:.3f}",
                    (cx0+4, info_y0+48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180,180,180), 1, cv2.LINE_AA)
        cv2.putText(sheet, f"resid={st['resid']:.2f}px/f  rv=({st['rvx']:.1f},{st['rvy']:.1f})",
                    (cx0+4, info_y0+62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180,180,180), 1, cv2.LINE_AA)
        cv2.putText(sheet, f"f:{st['f_start']}-{st['f_end']}  "
                           f"spd={st['speed']:.2f}px/f",
                    (cx0+4, info_y0+76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150,150,150), 1, cv2.LINE_AA)

        # Border
        border_color = (0,200,80) if 'STRONG' in st['label'] else \
                       (200,200,0) if 'POSSIBLE' in st['label'] else (80,80,80)
        cv2.rectangle(sheet, (cx0, cy0), (cx0+CELL_W, cy0+CELL_H), border_color, 2)

    cap2.release()
    cv2.imwrite(str(SHEET_OUT), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Contact sheet saved: {SHEET_OUT}")

    # ── Final summary ─────────────────────────────────────────────────────
    print()
    print("=" * 80)
    print("FINAL CANDIDATE SUMMARY")
    print("=" * 80)
    for rank, (tid, st) in enumerate(ranked, 1):
        print(f"  #{rank:>2}  T{tid:<4}  {st['label']:<28}  "
              f"score={st['score']:>3}  n={st['n']:>4}f  "
              f"resid={st['resid']:.2f}  disp={st['disp']:.0f}px")
    print()
    print(f"Review video : {REVIEW_OUT}")
    print(f"Clips dir    : {CLIPS_DIR}")
    print(f"Contact sheet: {SHEET_OUT}")
    print()
    # Special notes on T371 and T439
    for special in [371, 439]:
        if special in stats:
            st = stats[special]
            print(f"T{special}: {st['label']}  score={st['score']}  "
                  f"n={st['n']}  resid={st['resid']:.2f}px/f  "
                  f"disp={st['disp']:.0f}px  lin={st['lin']:.3f}")
            print(f"       reason: {st['reason']}")


if __name__ == "__main__":
    main()
