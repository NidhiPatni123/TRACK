# Data Requirements & Gap Analysis — SAT-TRACK-AI

## Overview

To build a production-grade classifier and detector for night-sky objects, the dataset must distinguish between satellites, aircraft, birds, stars, cloud/camera artifacts, and other moving objects. This document defines the current data inventory, identified gaps, and requirements for acquiring ground-truth dataset additions.

---

## 1. Current Data Inventory

### Confirmed Data
- **Background Stars & Noise Points**: 1,923 labeled instances of class `1 (other)` across 181 video frames (`point - Trim.mp4`). Includes star field background drift, stationary point sources, and short-lived optical noise.
- **Generic Moving Objects**: 62 labeled instances of class `0 (moving_object)` in `data/dataset/` corresponding to candidate track T003.

### Candidate Data
- **Candidate Track T003**: 489 frames continuous optical tracking.
  - *Status*: **UNCONFIRMED CANDIDATE**. Classified as `LIKELY_SATELLITE` based on residual vector analysis relative to star drift ($\Delta v \approx 5.68$ px/frame), but **NOT** independently verified against TLE / NORAD orbital telemetry.
  - *Policy*: Must **NOT** be labeled as confirmed satellite ground truth until verified.

---

## 2. Missing Data Gaps

### A. Missing Satellite Ground Truth (Class 0: Satellite)
- **Current Count**: 0 confirmed samples.
- **Required Data**:
  - Confirmed LEO (Low Earth Orbit), MEO, and GEO satellite passes.
  - Satellite flaring / tumbling objects with periodic brightness variations.
  - Passes under varying solar phase angles and optical magnitudes (mag 3 to mag 9).
  - NORAD / Space-Track TLE timestamped and cross-verified optical video observations.

### B. Missing Aircraft Examples (Class 1: Aircraft)
- **Current Count**: 0 confirmed samples.
- **Required Data**:
  - High-altitude commercial jetliners (strobing lights, dual navigation lights, linear contrails).
  - Low-altitude aircraft with distinctive flashing red/green beacon patterns.

### C. Missing Biological Detections (Class 2: Bird / Bat)
- **Current Count**: 0 confirmed samples.
- **Required Data**:
  - Night-time avian or bat passes recorded with optical / infrared cameras showing non-ballistic curved trajectories and wing-beat modulation.

### D. Missing Cloud & Atmospheric Artifacts (Class 4: Cloud/Artifact)
- **Current Count**: 0 confirmed samples.
- **Required Data**:
  - Wispy cirrus clouds illuminated by moon/city light causing false motion.
  - Lens reflections, thermal noise bursts, sensor blooming, and atmospheric scintillation artifacts.

---

## 3. Recommended Data Acquisition Strategy

### Minimum Recommended Additional Video Datasets
- **Quantity**: Minimum **15–20 distinct video clips** (each 30–120 seconds duration).
- **Target Satellite Observations**: At least 50+ confirmed satellite passes with orbital catalog correlation.

### Required Diversity of Backgrounds & Camera Conditions
1. **Sensor & Optics Diversity**:
   - Varying ISO settings (ISO 800 to 12800), exposure times, frame rates (15, 30, 60 FPS), and optical focal lengths (wide-field vs narrow-field telescopes).
2. **Environmental Conditions**:
   - Deep dark sky (Bortle Class 1-3) vs light-polluted urban sky (Bortle Class 6-8).
   - Moonlit conditions (varying moon phases) vs moonless night.
   - Partial cloud cover / haze vs clear sky.
3. **Mounting Conditions**:
   - Fixed tripod (stationary star field with star trail/drift).
   - Sidereal tracking mount (stars stationary, satellites moving across field).
   - Handheld or pan-tilt motion (shaky / moving camera background).
