"""
relative_motion.py
------------------
Relative motion classifier for night-sky optical candidate tracks.

Calculates relative trajectory behavior:
- APPROACHING
- RECEDING
- INDETERMINATE

Based on multi-factor temporal trends:
1. Apparent bounding-box area trend (w * h)
2. Angular speed trend (px/frame over time)
3. Apparent optical brightness trend (mean intensity)

⚠️ SCIENTIFIC NOTE:
This provides a RELATIVE APPROACH/RECESSION ESTIMATE.
It does NOT compute absolute altitude or distance from Earth.
"""

import numpy as np

def estimate_relative_motion(track_rows):
    """
    track_rows: list of dicts with keys ['frame', 'w', 'h', 'cx', 'cy', 'mean_brightness']
    Returns: dict containing motion_classification, score, and feature trends.
    """
    n = len(track_rows)
    if n < 6:
        return {
            "relative_motion": "INDETERMINATE",
            "confidence": 0.0,
            "area_trend": 0.0,
            "speed_trend": 0.0,
            "brightness_trend": 0.0,
            "note": "Track length too short for reliable trend estimation (<6 frames)."
        }

    # Sort by frame
    rows = sorted(track_rows, key=lambda r: r['frame'])

    # 1. Apparent Area Trend
    areas = [r['w'] * r['h'] for r in rows]
    n3 = max(n // 3, 1)
    area_early = float(np.mean(areas[:n3]))
    area_late  = float(np.mean(areas[-n3:]))
    area_trend = (area_late - area_early) / max(area_early, 1e-4)

    # 2. Angular Speed Trend
    pts = [(r['cx'], r['cy']) for r in rows]
    step_speeds = [float(np.hypot(pts[i+1][0]-pts[i][0], pts[i+1][1]-pts[i][1])) for i in range(n-1)]
    if len(step_speeds) >= 4:
        s3 = max(len(step_speeds) // 3, 1)
        speed_early = float(np.mean(step_speeds[:s3]))
        speed_late  = float(np.mean(step_speeds[-s3:]))
        speed_trend = (speed_late - speed_early) / max(speed_early, 1e-4)
    else:
        speed_trend = 0.0

    # 3. Brightness Trend
    brights = [r.get('mean_brightness', 0.0) for r in rows]
    if any(b > 0 for b in brights):
        b_early = float(np.mean(brights[:n3]))
        b_late  = float(np.mean(brights[-n3:]))
        brightness_trend = (b_late - b_early) / max(b_early, 1e-4)
    else:
        brightness_trend = 0.0

    # Composite Relative Motion Score
    # Positive score = Approaching signal, Negative score = Receding signal
    composite_score = (
        0.50 * np.clip(area_trend, -1.0, 1.0) +
        0.30 * np.clip(speed_trend, -1.0, 1.0) +
        0.20 * np.clip(brightness_trend, -1.0, 1.0)
    )

    if composite_score > 0.15:
        classification = "APPROACHING"
    elif composite_score < -0.15:
        classification = "RECEDING"
    else:
        classification = "INDETERMINATE"

    return {
        "relative_motion": classification,
        "composite_score": round(float(composite_score), 4),
        "area_trend": round(float(area_trend), 4),
        "speed_trend": round(float(speed_trend), 4),
        "brightness_trend": round(float(brightness_trend), 4),
        "note": "Relative motion estimate based on apparent optical trends. Uncalibrated distance."
    }

if __name__ == "__main__":
    # Test stub
    sample_rows = [{'frame': i, 'w': 10 + i*0.2, 'h': 10 + i*0.2, 'cx': 100+i*2, 'cy': 100, 'mean_brightness': 30+i*0.5} for i in range(20)]
    res = estimate_relative_motion(sample_rows)
    print(f"Sample Motion Classification: {res['relative_motion']} (Score: {res['composite_score']})")
