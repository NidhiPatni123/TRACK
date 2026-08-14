"""
app.py (Verification UI)
-----------------------
Streamlit Orbital Ground-Truth Verification Interface.

Displays candidate crop images, trajectory metrics, observation metadata,
and orbital catalog correlation reports. Allows human reviewers to register
verified decisions ('CONFIRMED_SATELLITE', 'CONFIRMED_OTHER', 'UNCERTAIN').

Stores determinations in data/metadata/verified_candidates.csv.
"""

import sys
import csv
import pandas as pd
from pathlib import Path
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OBS_CSV      = PROJECT_ROOT / "data" / "metadata" / "observations.csv"
MASTER_CSV   = PROJECT_ROOT / "output" / "candidate_tracks.csv"
OUTPUT_DIR   = PROJECT_ROOT / "output" / "videos"
VERIFIED_CSV = PROJECT_ROOT / "data" / "metadata" / "verified_candidates.csv"

VERIFIED_CSV.parent.mkdir(parents=True, exist_ok=True)

HEADERS = [
    "observation_id", "video_id", "track_id", "catalog_object_id",
    "verification_status", "reviewer", "notes"
]

if not VERIFIED_CSV.exists():
    with open(VERIFIED_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADERS)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.verification.verify_candidate import verify_candidate_track

def load_verified():
    if VERIFIED_CSV.exists() and VERIFIED_CSV.stat().st_size > 0:
        try:
            return pd.read_csv(VERIFIED_CSV)
        except Exception:
            pass
    return pd.DataFrame(columns=HEADERS)

def save_verification(obs_id, video_id, track_id, cat_id, status, reviewer="analyst", notes=""):
    df = load_verified()
    mask = (df['video_id'].astype(str) == str(video_id)) & (df['track_id'].astype(int) == int(track_id))
    
    if mask.any():
        df.loc[mask, 'verification_status'] = status
        df.loc[mask, 'catalog_object_id']   = str(cat_id) if cat_id else ""
        df.loc[mask, 'reviewer']            = reviewer
        df.loc[mask, 'notes']               = notes
    else:
        new_row = pd.DataFrame([{
            'observation_id': str(obs_id),
            'video_id': str(video_id),
            'track_id': int(track_id),
            'catalog_object_id': str(cat_id) if cat_id else "",
            'verification_status': status,
            'reviewer': reviewer,
            'notes': notes
        }])
        df = pd.concat([df, new_row], ignore_index=True)
        
    df.to_csv(VERIFIED_CSV, index=False)

def main():
    st.set_page_config(page_title="Orbital Ground-Truth Verification", layout="wide")
    st.title("🛰️ Satellite Ground-Truth Orbital Verification Interface")
    st.caption("Scientific verification of night-sky candidates against TLE/NORAD orbital catalogs.")

    if not MASTER_CSV.exists():
        st.error(f"No candidate metadata found at `{MASTER_CSV}`. Run multi-video pipeline first.")
        return

    df_cand = pd.read_csv(MASTER_CSV)
    df_obs  = pd.read_csv(OBS_CSV) if OBS_CSV.exists() else pd.DataFrame()
    df_ver  = load_verified()

    if df_cand.empty:
        st.warning("No candidates found in master candidate CSV.")
        return

    # Merge verified status
    if not df_ver.empty:
        df_merged = pd.merge(
            df_cand,
            df_ver[['video_id', 'track_id', 'verification_status', 'catalog_object_id', 'notes']],
            on=['video_id', 'track_id'],
            how='left'
        )
    else:
        df_merged = df_cand.copy()
        df_merged['verification_status'] = None
        df_merged['catalog_object_id']   = None
        df_merged['notes']               = None

    df_merged['verification_status'] = df_merged['verification_status'].fillna("UNCERTAIN")

    # ── Sidebar ───────────────────────────────────────────────────────────────
    st.sidebar.header("Filter Candidates")
    v_ids = ["ALL"] + sorted(list(df_merged['video_id'].astype(str).unique()))
    sel_video = st.sidebar.selectbox("Filter Video ID", v_ids)
    
    stat_opts = ["ALL", "UNCERTAIN", "CONFIRMED_SATELLITE", "CONFIRMED_OTHER"]
    sel_status = st.sidebar.selectbox("Filter Verification Status", stat_opts)
    
    reviewer = st.sidebar.text_input("Reviewer / Analyst Name", value="analyst")

    filtered = df_merged.copy()
    if sel_video != "ALL":
        filtered = filtered[filtered['video_id'].astype(str) == sel_video]
    if sel_status != "ALL":
        filtered = filtered[filtered['verification_status'] == sel_status]

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Total Candidates", len(df_merged))
    col_m2.metric("Confirmed Satellite", len(df_merged[df_merged['verification_status'] == "CONFIRMED_SATELLITE"]))
    col_m3.metric("Confirmed Other", len(df_merged[df_merged['verification_status'] == "CONFIRMED_OTHER"]))
    col_m4.metric("Uncertain / Pending", len(df_merged[df_merged['verification_status'] == "UNCERTAIN"]))

    st.divider()

    st.subheader(f"Verification Queue ({len(filtered)} candidates)")

    for idx, row in filtered.iterrows():
        v_id = str(row['video_id'])
        t_id = int(row['track_id'])
        v_stat = str(row['verification_status'])

        crop_file = OUTPUT_DIR / v_id / "candidates" / f"candidate_{t_id:05d}.jpg"
        
        # Run orbital verification check
        verification_report = verify_candidate_track(t_id, video_id=v_id, observation_id="OBS_001")

        with st.container():
            c1, c2, c3 = st.columns([1, 2, 2])

            with c1:
                if crop_file.exists():
                    img = Image.open(crop_file)
                    st.image(img, caption=f"Video: {v_id} | Track T{t_id:03d}", width=150)
                else:
                    st.warning("Crop thumbnail unavailable")

            with c2:
                st.markdown(f"### Track `T{t_id:03d}` — Verification: `:blue[{v_stat}]`")
                st.write(f"**Score**: `{row['candidate_score']:.2f}` ({row['candidate_rank']})")
                st.write(f"**Persistence**: `{row['persistence']} frames` | **Speed**: `{row['speed']:.2f} px/f`")
                st.write(f"**Orbital Match Status**: `{verification_report['verification_status']}`")

            with c3:
                st.info(f"**Evidence**: {verification_report['evidence']}")

                b1, b2, b3 = st.columns(3)

                if b1.button("CONFIRM SATELLITE 🛰️", key=f"csat_{v_id}_{t_id}"):
                    save_verification("OBS_001", v_id, t_id, verification_report.get("matched_catalog_id"), "CONFIRMED_SATELLITE", reviewer=reviewer)
                    st.success("Saved as CONFIRMED_SATELLITE")
                    st.rerun()

                if b2.button("CONFIRM OTHER 🌌", key=f"coth_{v_id}_{t_id}"):
                    save_verification("OBS_001", v_id, t_id, None, "CONFIRMED_OTHER", reviewer=reviewer)
                    st.success("Saved as CONFIRMED_OTHER")
                    st.rerun()

                if b3.button("MARK UNCERTAIN ❓", key=f"cunc_{v_id}_{t_id}"):
                    save_verification("OBS_001", v_id, t_id, None, "UNCERTAIN", reviewer=reviewer)
                    st.info("Marked as UNCERTAIN")
                    st.rerun()

            st.divider()

if __name__ == "__main__":
    main()
