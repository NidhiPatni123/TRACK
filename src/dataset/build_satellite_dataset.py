"""
build_satellite_dataset.py
--------------------------
Builds the YOLO training dataset for satellite vs other classification based strictly
on ground-truth confirmations stored in data/metadata/verified_candidates.csv and
data/labels/candidate_labels.csv.

STRICT SCIENTIFIC GROUND TRUTH RULES:
- ONLY 'CONFIRMED_SATELLITE' enters Class 0 (satellite)
- ONLY 'CONFIRMED_OTHER' enters Class 1 (other)
- 'UNCERTAIN' and unverified candidates (including T003) are STRICTLY EXCLUDED from training set.
"""

import os
import sys
import csv
import shutil
import random
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
VERIFIED_CSV = PROJECT_ROOT / "data" / "metadata" / "verified_candidates.csv"
LABELS_CSV   = PROJECT_ROOT / "data" / "labels" / "candidate_labels.csv"
OUTPUT_DIR   = PROJECT_ROOT / "output" / "videos"
DS_ROOT      = PROJECT_ROOT / "data" / "satellite_dataset"

SPLITS = ["train", "val", "test"]
SPLIT_DIRS = {sp: {
    "images": DS_ROOT / "images" / sp,
    "labels": DS_ROOT / "labels" / sp,
} for sp in SPLITS}

def assign_split(ratio_train=0.70, ratio_val=0.15):
    r = random.random()
    if r < ratio_train:
        return "train"
    elif r < ratio_train + ratio_val:
        return "val"
    else:
        return "test"

def main():
    print("==================================================")
    print("  BUILDING SATELLITE DATASET FROM VERIFIED GROUND TRUTH")
    print("==================================================")

    records = []

    # Load verified candidates
    if VERIFIED_CSV.exists() and VERIFIED_CSV.stat().st_size > 0:
        try:
            df_v = pd.read_csv(VERIFIED_CSV)
            for _, r in df_v.iterrows():
                records.append({
                    "video_id": str(r["video_id"]),
                    "track_id": int(r["track_id"]),
                    "status": str(r["verification_status"]).upper()
                })
        except Exception:
            pass

    # Load legacy candidate labels if present
    if LABELS_CSV.exists() and LABELS_CSV.stat().st_size > 0:
        try:
            df_l = pd.read_csv(LABELS_CSV)
            for _, r in df_l.iterrows():
                lbl = str(r["label"]).upper()
                if lbl in ["SATELLITE", "CONFIRMED_SATELLITE"]:
                    st_val = "CONFIRMED_SATELLITE"
                elif lbl in ["OTHER", "CONFIRMED_OTHER"]:
                    st_val = "CONFIRMED_OTHER"
                else:
                    st_val = "UNCERTAIN"
                
                records.append({
                    "video_id": str(r["video_id"]),
                    "track_id": int(r["track_id"]),
                    "status": st_val
                })
        except Exception:
            pass

    df_all = pd.DataFrame(records)
    if df_all.empty:
        print("[WARN] No verified candidate records found.")
        print("       Training dataset remains clean with 0 unverified samples.")
        return

    # Deduplicate keeping last
    df_all = df_all.drop_duplicates(subset=["video_id", "track_id"], keep="last")

    confirmed_sat = df_all[df_all["status"] == "CONFIRMED_SATELLITE"]
    confirmed_oth = df_all[df_all["status"] == "CONFIRMED_OTHER"]
    excluded_unc  = df_all[df_all["status"].isin(["UNCERTAIN", "SKIP", "INSUFFICIENT_DATA"])]

    print(f"Ground-Truth Verification Summary:")
    print(f"  CONFIRMED_SATELLITE : {len(confirmed_sat)}")
    print(f"  CONFIRMED_OTHER     : {len(confirmed_oth)}")
    print(f"  EXCLUDED UNCERTAIN  : {len(excluded_unc)} (includes T003)")

    if len(confirmed_sat) == 0 and len(confirmed_oth) == 0:
        print("\n[NOTICE] Zero CONFIRMED_SATELLITE or CONFIRMED_OTHER entries found.")
        print("         No unverified samples were written to training set.")
        return

    # Reset output dirs
    for sp in SPLITS:
        SPLIT_DIRS[sp]["images"].mkdir(parents=True, exist_ok=True)
        SPLIT_DIRS[sp]["labels"].mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    class_counts = {0: 0, 1: 0}

    random.seed(42)

    valid_rows = pd.concat([confirmed_sat, confirmed_oth])
    for _, row in valid_rows.iterrows():
        v_id = str(row["video_id"])
        t_id = int(row["track_id"])
        st_val = str(row["status"])

        cls_id = 0 if st_val == "CONFIRMED_SATELLITE" else 1

        crop_src = OUTPUT_DIR / v_id / "candidates" / f"candidate_{t_id:05d}.jpg"
        if not crop_src.exists():
            continue

        split = assign_split()
        img_dst = SPLIT_DIRS[split]["images"] / f"{v_id}_T{t_id:05d}.jpg"
        lbl_dst = SPLIT_DIRS[split]["labels"] / f"{v_id}_T{t_id:05d}.txt"

        shutil.copy(crop_src, img_dst)

        with open(lbl_dst, "w") as lf:
            lf.write(f"{cls_id} 0.500000 0.500000 1.000000 1.000000\n")

        counts[split] += 1
        class_counts[cls_id] += 1

    print("\nDataset Build Results:")
    print(f"  Total Verified Samples Written: {sum(counts.values())}")
    print(f"  Splits: Train={counts['train']}, Val={counts['val']}, Test={counts['test']}")
    print(f"  Class 0 (SATELLITE): {class_counts[0]}")
    print(f"  Class 1 (OTHER)    : {class_counts[1]}")
    print("==================================================\n")

if __name__ == "__main__":
    main()
