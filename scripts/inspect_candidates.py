import csv, math, numpy as np
from collections import defaultdict

tracks = defaultdict(list)
with open('output/tracks/satellite_candidates.csv') as f:
    for row in csv.DictReader(f):
        tid = int(row['track_id'])
        tracks[tid].append({
            'frame': int(row['frame']),
            'cx': float(row['cx']),
            'cy': float(row['cy']),
            'resid': float(row['residual_speed']),
            'resid_vx': float(row['residual_vx']),
            'resid_vy': float(row['residual_vy']),
        })

print(f'Unique track IDs: {sorted(tracks.keys())}')
print(f'Total tracks: {len(tracks)}')
print()
print(f"{'TID':>5}  {'N':>5}  {'resid':>7}  {'rvx':>8}  {'rvy':>8}  {'f_start':>8}  {'f_end':>8}")
for tid in sorted(tracks.keys()):
    rows = tracks[tid]
    n = len(rows)
    resid = rows[0]['resid']
    rvx   = rows[0]['resid_vx']
    rvy   = rows[0]['resid_vy']
    fstart = rows[0]['frame']
    fend   = rows[-1]['frame']
    print(f'{tid:>5}  {n:>5}  {resid:>7.3f}  {rvx:>8.3f}  {rvy:>8.3f}  {fstart:>8}  {fend:>8}')
