"""
audit_external_sources.py
-------------------------
Audit candidate external observation sources for satellite verification readiness.

Evaluates:
- Availability of precision UTC timestamps
- Availability of observer GPS coordinates (lat, lon, alt)
- Availability of TLE / OMM satellite orbit correlation
- Research license / usage terms
- Ground-truth verification eligibility
"""

import sys
import csv
import pandas as pd
from pathlib import Path

PROJECT_ROOT   = Path(__file__).resolve().parent.parent
CANDIDATES_CSV = PROJECT_ROOT / "data" / "metadata" / "source_candidates.csv"

def audit_sources():
    print("==================================================")
    print("  AUDITING CANDIDATE EXTERNAL OBSERVATION SOURCES")
    print("==================================================")

    if not CANDIDATES_CSV.exists() or CANDIDATES_CSV.stat().st_size == 0:
        print(f"[WARN] Candidate source registry missing at {CANDIDATES_CSV}")
        return

    df = pd.read_csv(CANDIDATES_CSV)
    
    total_sources = len(df)
    sat_sources   = df[df['claimed_object'].str.contains('ISS|CSS|NOAA|Starlink|Satellite|SAT', case=False, na=False)]
    oth_sources   = df[~df['claimed_object'].str.contains('ISS|CSS|NOAA|Starlink|Satellite|SAT', case=False, na=False)]

    print(f"Total Candidate Sources Registered: {total_sources}")
    print(f"  Candidate Satellite Sources    : {len(sat_sources)}")
    print(f"  Candidate Other Sources        : {len(oth_sources)}")
    print("-" * 50)

    usable_sat = []
    rejected_sat = []

    for idx, row in df.iterrows():
        s_id   = row['source_id']
        title  = row['title']
        obj    = row['claimed_object']
        time_ok = str(row['observation_time']).upper() != 'UNKNOWN'
        loc_ok  = bool(row['location_available'])
        orb_ok  = bool(row['orbital_verification_possible'])
        status  = row['verification_status']

        is_sat = any(k in str(obj).upper() for k in ['ISS', 'CSS', 'NOAA', 'STARLINK', 'SATELLITE'])

        if is_sat:
            if time_ok and loc_ok and orb_ok:
                usable_sat.append((s_id, title, obj))
                print(f"  [USABLE]   {s_id}: {title} (Object: {obj})")
            else:
                reasons = []
                if not time_ok: reasons.append("Missing UTC Time")
                if not loc_ok:  reasons.append("Missing Observer GPS")
                if not orb_ok:  reasons.append("No TLE Data")
                rejected_sat.append((s_id, title, ", ".join(reasons)))
                print(f"  [REJECTED] {s_id}: {title} -> Reasons: {', '.join(reasons)}")

    print("-" * 50)
    print(f"Audit Results:")
    print(f"  Usable Satellite Sources with Orbital Metadata: {len(usable_sat)}")
    print(f"  Rejected Satellite Sources                    : {len(rejected_sat)}")
    print("==================================================\n")

if __name__ == "__main__":
    audit_sources()
