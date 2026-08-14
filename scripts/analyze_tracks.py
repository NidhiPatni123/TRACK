import cv2, numpy as np, csv, math
from pathlib import Path
from collections import defaultdict

csv_path = 'output/tracks/motion_candidates.csv'
tracks   = defaultdict(list)
with open(csv_path) as f:
    reader = csv.DictReader(f)
    for row in reader:
        tid = int(row['track_id'])
        tracks[tid].append({
            'frame': int(row['frame']),
            'cx': float(row['center_x']),
            'cy': float(row['center_y']),
        })

print('HIGH-CONFIDENCE candidates (lin>=0.92, disp>=100, n>=15):')
print(f"{'TID':>5}  {'N':>5}  {'lin':>6}  {'disp':>7}  {'mean_cy':>8}  {'dx':>8}  {'dy':>8}  {'speed':>7}")
print('-'*70)

best = []
for tid, rows in tracks.items():
    n = len(rows)
    if n < 15: continue
    pts = [(r['cx'],r['cy']) for r in rows]
    x0,y0 = pts[0]; xn,yn = pts[-1]
    disp = math.hypot(xn-x0, yn-y0)
    path = sum(math.hypot(pts[i+1][0]-pts[i][0], pts[i+1][1]-pts[i][1]) for i in range(n-1))
    lin  = disp/max(path,1e-6)
    mean_cy = float(np.mean([r['cy'] for r in rows]))
    f_span  = rows[-1]['frame'] - rows[0]['frame']
    speed   = disp / max(f_span,1)
    dx = xn-x0; dy = yn-y0
    if lin >= 0.92 and disp >= 100:
        print(f'{tid:>5}  {n:>5}  {lin:>6.3f}  {disp:>7.1f}  {mean_cy:>8.1f}  {dx:>8.1f}  {dy:>8.1f}  {speed:>7.2f}')
        best.append((tid, n, lin, disp, mean_cy, dx, dy, speed))

print()
print(f'Total high-confidence tracks: {len(best)}')

best_tids = {b[0] for b in best}
frame_map = defaultdict(list)
with open(csv_path) as f:
    reader = csv.DictReader(f)
    for row in reader:
        tid = int(row['track_id'])
        if tid in best_tids:
            frame_map[int(row['frame'])].append({
                'tid': tid,
                'cx': float(row['center_x']),
                'cy': float(row['center_y']),
                'x1': int(row['x1']), 'y1': int(row['y1']),
                'x2': int(row['x2']), 'y2': int(row['y2']),
            })

cap = cv2.VideoCapture('video/point - Trim.mp4')
out_dir = Path('output/scene_samples/candidates')
out_dir.mkdir(parents=True, exist_ok=True)

fi = 0; saved = 0
while True:
    ret, frame = cap.read()
    if not ret: break
    if fi % 60 == 0 and fi in frame_map:
        ann = frame.copy()
        H_ = ann.shape[0]
        for det in frame_map[fi]:
            cx_, cy_ = int(det['cx']), int(det['cy'])
            cv2.circle(ann, (cx_, cy_), 20, (0,255,80), 2)
            cv2.circle(ann, (cx_, cy_),  3, (0,255,80), -1)
            cv2.putText(ann, f"T{det['tid']}", (cx_+22, cy_+5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,80), 2, cv2.LINE_AA)
        cv2.putText(ann, f'Frame {fi}', (8,28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f'annotated_f{fi:04d}.jpg'), ann)
        saved += 1
    fi += 1

cap.release()
print(f'Saved {saved} annotated frames to {out_dir}')
