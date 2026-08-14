"""
orbit_data.py
-------------
Orbital mechanics module using Skyfield & SGP4.

Supports loading standard TLE/OMM satellite orbital data, calculating topocentric
azimuth, elevation, distance, and angular velocities for any observer location & UTC time.
"""

import os
import sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

try:
    from skyfield.api import load, EarthSatellite, wgs84
    from skyfield.timelib import Time
    SKYFIELD_AVAILABLE = True
except ImportError:
    SKYFIELD_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TLE_DIR      = PROJECT_ROOT / "data" / "orbital_catalogs"

TLE_DIR.mkdir(parents=True, exist_ok=True)

class OrbitalCatalog:
    def __init__(self, catalog_path=None):
        if not SKYFIELD_AVAILABLE:
            raise ImportError("Skyfield library is not installed. Please run `pip install skyfield sgp4`.")
        
        self.ts = load.timescale()
        self.satellites = {}
        
        if catalog_path and Path(catalog_path).exists():
            self.load_catalog(catalog_path)
        else:
            # Auto-search TLE directory
            tle_files = list(TLE_DIR.glob("*.tle")) + list(TLE_DIR.glob("*.txt"))
            for f in tle_files:
                self.load_catalog(f)

    def load_catalog(self, filepath):
        filepath = Path(filepath)
        print(f"[INFO] Loading orbital catalog: {filepath.name}")
        
        with open(filepath, "r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        # Parse 2-line or 3-line TLE format
        idx = 0
        loaded_count = 0
        while idx < len(lines):
            if lines[idx].startswith("1 ") and idx + 1 < len(lines) and lines[idx+1].startswith("2 "):
                # 2-line format
                name = f"SAT_{lines[idx][2:7].strip()}"
                l1, l2 = lines[idx], lines[idx+1]
                idx += 2
            elif idx + 2 < len(lines) and lines[idx+1].startswith("1 ") and lines[idx+2].startswith("2 "):
                # 3-line format
                name = lines[idx]
                l1, l2 = lines[idx+1], lines[idx+2]
                idx += 3
            else:
                idx += 1
                continue

            try:
                sat = EarthSatellite(l1, l2, name, self.ts)
                cat_num = lines[idx-2][2:7].strip() if l1.startswith("1 ") else name
                self.satellites[cat_num] = sat
                loaded_count += 1
            except Exception as e:
                continue

        print(f"[OK] Loaded {loaded_count} satellite orbit definition(s).")

    def get_satellite_count(self):
        return len(self.satellites)

    def compute_topocentric_pass(self, sat_id, lat_deg, lon_deg, alt_m, dt_start_utc, dt_end_utc, steps=10):
        """Compute expected (azimuth, elevation, distance, angular_speed) over time window."""
        if sat_id not in self.satellites:
            return None

        sat = self.satellites[sat_id]
        observer = wgs84.latlon(lat_deg, lon_deg, elevation_m=alt_m)

        # Time range
        t_start = self.ts.from_datetime(dt_start_utc)
        t_end   = self.ts.from_datetime(dt_end_utc)

        t_points = self.ts.linspace(t_start, t_end, num=steps)
        difference = sat - observer
        topocentric = difference.at(t_points)
        alt, az, distance = topocentric.altaz()

        # Compute angular speed (deg/s)
        az_deg = az.degrees
        alt_deg = alt.degrees
        
        times_sec = np.linspace(0, (dt_end_utc - dt_start_utc).total_seconds(), steps)
        if len(times_sec) > 1 and (times_sec[-1] - times_sec[0]) > 0:
            d_az  = np.gradient(az_deg, times_sec)
            d_alt = np.gradient(alt_deg, times_sec)
            angular_speed_degs = np.hypot(d_az * np.cos(np.radians(alt_deg)), d_alt)
        else:
            angular_speed_degs = np.zeros(steps)

        return {
            "sat_id": sat_id,
            "sat_name": sat.name,
            "azimuth_deg": az_deg.tolist(),
            "elevation_deg": alt_deg.tolist(),
            "distance_km": distance.km.tolist(),
            "angular_speed_degs": angular_speed_degs.tolist(),
            "mean_angular_speed_degs": float(np.mean(angular_speed_degs)),
            "max_elevation_deg": float(np.max(alt_deg)),
        }

    def search_sky_region(self, lat_deg, lon_deg, alt_m, dt_utc, target_az_deg, target_el_deg, max_sep_deg=5.0):
        """Search catalog for satellites within max_sep_deg of (target_az, target_el) at dt_utc."""
        observer = wgs84.latlon(lat_deg, lon_deg, elevation_m=alt_m)
        t = self.ts.from_datetime(dt_utc)

        matches = []
        for sat_id, sat in self.satellites.items():
            topocentric = (sat - observer).at(t)
            alt, az, dist = topocentric.altaz()
            
            if alt.degrees < 0:
                continue  # Below horizon

            # Angular separation between target (az, el) and sat (az, el)
            d_az  = (az.degrees - target_az_deg) * np.cos(np.radians(target_el_deg))
            d_el  = alt.degrees - target_el_deg
            sep   = np.hypot(d_az, d_el)

            if sep <= max_sep_deg:
                matches.append({
                    "sat_id": sat_id,
                    "sat_name": sat.name,
                    "predicted_az": round(az.degrees, 2),
                    "predicted_el": round(alt.degrees, 2),
                    "distance_km": round(dist.km, 1),
                    "angular_separation_deg": round(sep, 3)
                })

        matches.sort(key=lambda x: x["angular_separation_deg"])
        return matches

if __name__ == "__main__":
    cat = OrbitalCatalog()
    print(f"OrbitalCatalog module operational. Current TLE catalog entries: {cat.get_satellite_count()}")
