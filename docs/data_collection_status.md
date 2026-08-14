# Data Collection Status & Acquisition Roadmap

## Current Inventory Status

| Metric | Current Count | Required Target | Status |
|---|---|---|---|
| **Confirmed Satellite Sources** | **0** | **$\ge 10$ independent videos** | ❌ **CRITICAL GAP** |
| **Confirmed Other Sources** | **1** (`SRC_001`) | **$\ge 10$ independent videos** | ⚠️ Needs Diversity |
| **Confirmed Satellite Tracks** | **0** | **$\ge 50$ confirmed tracks** | ❌ **CRITICAL GAP** |
| **Confirmed Other Tracks** | **1,923** | **$\ge 200$ confirmed tracks** | ✅ Satisfied |
| **Unconfirmed Candidate Tracks** | **1** (`T003`) | N/A (Kept `UNCERTAIN`) | ⚠️ Unconfirmed |
| **Total Labeled Images** | **0** (final) | **$\ge 500$ diverse images** | ❌ Awaiting Sat Data |

---

## Detailed Data Gaps

### 1. Ground-Truth Satellite Videos (Class 0: Satellite)
- **Current Count**: 0 confirmed sources.
- **Deficit**: Needs **10 to 15 independent observation videos** of verified satellite passes.
- **Verification Requirement**: Each satellite pass must be timestamped and cross-checked against NORAD / Space-Track TLE (Two-Line Element) orbital telemetry to guarantee zero label fabrication.
- **Required Variations**:
  - Low Earth Orbit (LEO) fast passes ($\text{speed} > 5$ px/frame)
  - Medium Earth Orbit (MEO) & Geostationary (GEO) slow passes
  - Flaring / tumbling satellites (periodic magnitude variation)
  - Twilight passes vs deep night passes

### 2. Non-Satellite Moving Sky Objects (Class 1: Other)
- **Current Count**: 1 video source (`point - Trim.mp4`).
- **Deficit**: Needs **5 to 10 additional independent videos** featuring non-satellite sky phenomena:
  - Commercial & private aircraft passes (strobing beacons, double nav lights)
  - High-altitude birds / bats (curved paths, wing-beat intensity modulation)
  - Meteors & space debris re-entries (rapid streaks with deceleration/fragmentation)
  - Atmospheric cloud drift and lunar optical glare

---

## Model Training Readiness Evaluation

> 🛑 **FINAL MODEL TRAINING STATUS: NOT READY**
>
> **Rationale**:
> Training a deep learning model on zero confirmed satellite instances or on a single video clip would cause catastrophic overfitting and fail entirely on unseen night-sky videos. Model training will strictly commence only after acquiring the minimum 10 independent confirmed satellite source videos.
