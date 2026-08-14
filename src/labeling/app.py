"""
app.py
------
Streamlit Labeling Interface for SAT-TRACK-AI candidate verification.

Allows human reviewers to inspect ranked candidate tracks, view crops/metrics,
and assign verified labels ('SATELLITE', 'OTHER', 'UNCERTAIN', 'SKIP').
Saves confirmed labels to data/labels/candidate_labels.csv.
"""

import sys
import csv
import pandas as pd
from pathlib import Path
import streamlit as st
from PIL import Image

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR   = PROJECT_ROOT / "output" / "videos"
MASTER_CSV   = PROJECT_ROOT / "output" / "candidate_tracks.csv"
LABELS_CSV   = PROJECT_ROOT / "data" / "labels" / "candidate_labels.csv"

LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)

# Ensure candidate_labels.csv exists
LABEL_HEADERS = ["video_id", "track_id", "label", "reviewer", "notes"]
if not LABELS_CSV.exists():
    with open(LABELS_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(LABEL_HEADERS)

def load_existing_labels():
    if LABELS_CSV.exists() and LABELS_CSV.stat().st_size > 0:
        try:
            return pd.read_csv(LABELS_CSV)
        except Exception:
            pass
    return pd.DataFrame(columns=LABEL_HEADERS)

def save_label(video_id, track_id, label, reviewer="operator", notes=""):
    df_labels = load_existing_labels()
    
    # Check if entry exists
    mask = (df_labels['video_id'].astype(str) == str(video_id)) & (df_labels['track_id'].astype(int) == int(track_id))
    if mask.any():
        df_labels.loc[mask, 'label'] = label
        df_labels.loc[mask, 'reviewer'] = reviewer
        df_labels.loc[mask, 'notes'] = notes
    else:
        new_row = pd.DataFrame([{
            'video_id': str(video_id),
            'track_id': int(track_id),
            'label': label,
            'reviewer': reviewer,
            'notes': notes
        }])
        df_labels = pd.concat([df_labels, new_row], ignore_index=True)
        
    df_labels.to_csv(LABELS_CSV, index=False)

def main():
    st.set_page_config(page_title="SAT-TRACK-AI Candidate Labeler", layout="wide")
    st.title("🛰️ SAT-TRACK-AI — Candidate Verification & Labeling")
    st.caption("Human confirmation interface for night-sky optical candidates.")

    if not MASTER_CSV.exists():
        st.error(f"No candidate metadata found at `{MASTER_CSV}`. Please run `process_videos.py` first.")
        return

    df_candidates = pd.read_csv(MASTER_CSV)
    df_existing   = load_existing_labels()

    if df_candidates.empty:
        st.warning("Candidate metadata CSV is empty.")
        return

    # Merge existing labels
    if not df_existing.empty:
        df_merged = pd.merge(
            df_candidates,
            df_existing[['video_id', 'track_id', 'label', 'reviewer', 'notes']],
            on=['video_id', 'track_id'],
            how='left'
        )
    else:
        df_merged = df_candidates.copy()
        df_merged['label'] = None
        df_merged['reviewer'] = None
        df_merged['notes'] = None

    # Fill default label for unlabelled as UNCERTAIN
    df_merged['label'] = df_merged['label'].fillna("UNCERTAIN")

    # ── Sidebar Filters ───────────────────────────────────────────────────────
    st.sidebar.header("Filter Candidates")
    
    video_list = ["ALL"] + sorted(list(df_merged['video_id'].astype(str).unique()))
    sel_video = st.sidebar.selectbox("Select Video ID", video_list)
    
    rank_list = ["ALL", "STRONG", "MEDIUM", "WEAK"]
    sel_rank = st.sidebar.selectbox("Filter Rank", rank_list)
    
    status_list = ["ALL", "UNCERTAIN", "SATELLITE", "OTHER", "SKIP"]
    sel_status = st.sidebar.selectbox("Filter Label Status", status_list)

    reviewer = st.sidebar.text_input("Reviewer Name", value="operator")

    filtered_df = df_merged.copy()
    if sel_video != "ALL":
        filtered_df = filtered_df[filtered_df['video_id'].astype(str) == sel_video]
    if sel_rank != "ALL":
        filtered_df = filtered_df[filtered_df['candidate_rank'] == sel_rank]
    if sel_status != "ALL":
        filtered_df = filtered_df[filtered_df['label'] == sel_status]

    # Metrics Summary
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Total Candidates", len(df_merged))
    col_m2.metric("Confirmed Satellite", len(df_merged[df_merged['label'] == "SATELLITE"]))
    col_m3.metric("Confirmed Other", len(df_merged[df_merged['label'] == "OTHER"]))
    col_m4.metric("Uncertain / Pending", len(df_merged[df_merged['label'] == "UNCERTAIN"]))

    st.divider()

    st.subheader(f"Candidates ({len(filtered_df)} shown)")
    
    if filtered_df.empty:
        st.info("No candidates match the selected filters.")
        return

    # Display candidates
    for idx, row in filtered_df.iterrows():
        v_id = str(row['video_id'])
        t_id = int(row['track_id'])
        score = float(row['candidate_score'])
        rank  = str(row['candidate_rank'])
        curr_label = str(row['label'])

        crop_path = OUTPUT_DIR / v_id / "candidates" / f"candidate_{t_id:05d}.jpg"

        with st.container():
            c1, c2, c3 = st.columns([1, 2, 2])
            
            with c1:
                if crop_path.exists():
                    img = Image.open(crop_path)
                    st.image(img, caption=f"Crop: Video {v_id} | Track {t_id:03d}", width=150)
                else:
                    st.warning("Crop unavailable")

            with c2:
                st.markdown(f"### Track `T{t_id:03d}` — Score: `{score:.2f}` ({rank})")
                st.write(f"**Frames**: {row['first_frame']} – {row['last_frame']} ({row['persistence']} frames)")
                st.write(f"**Speed**: `{row['speed']:.2f} px/f` | **Linearity**: `{row['linearity']:.2f}`")
                st.write(f"**Brightness**: `{row['average_brightness']:.1f}` | **Avg Bbox**: `{row['average_bbox_size']:.1f}px`")

            with c3:
                st.markdown(f"**Current Label**: `:blue[{curr_label}]`")
                
                b_col1, b_col2, b_col3, b_col4 = st.columns(4)
                
                if b_col1.button("SATELLITE 🛰️", key=f"sat_{v_id}_{t_id}"):
                    save_label(v_id, t_id, "SATELLITE", reviewer=reviewer)
                    st.success("Saved as SATELLITE")
                    st.rerun()

                if b_col2.button("OTHER 🌌", key=f"oth_{v_id}_{t_id}"):
                    save_label(v_id, t_id, "OTHER", reviewer=reviewer)
                    st.success("Saved as OTHER")
                    st.rerun()

                if b_col3.button("UNCERTAIN ❓", key=f"unc_{v_id}_{t_id}"):
                    save_label(v_id, t_id, "UNCERTAIN", reviewer=reviewer)
                    st.success("Saved as UNCERTAIN")
                    st.rerun()

                if b_col4.button("SKIP ⏭️", key=f"skp_{v_id}_{t_id}"):
                    save_label(v_id, t_id, "SKIP", reviewer=reviewer)
                    st.info("Skipped")
                    st.rerun()

            st.divider()

if __name__ == "__main__":
    main()
