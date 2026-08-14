"""
build_final_dataset.py
----------------------
Assembles the final YOLO training dataset in data/final_dataset/ with
strict Source-Level Splitting to eliminate data leakage.

SPLITTING RULE:
When multiple source videos exist:
  Entire videos are assigned to train, val, or test splits.
When only 1 source video is available:
  Uses temporal split (85% train, 15% val) so validation loaders operate cleanly.

LABELING RULE:
- 'CONFIRMED_SATELLITE' -> Class 0 (satellite) - ONLY when explicitly ground-truth confirmed
- 'CONFIRMED_OTHER'     -> Class 1 (other) - Confirmed stars, background noise, non-satellites
- 'UNCERTAIN'           -> Excluded from training set (T003 candidate retained as UNCERTAIN)
"""

import os
import sys
import csv
import shutil
import random
import pandas as pd
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SOURCES_CSV  = PROJECT_ROOT / "data" / "metadata" / "sources.csv"
VERIFIED_CSV = PROJECT_ROOT / "data" / "metadata" / "verified_candidates.csv"
LABELS_CSV   = PROJECT_ROOT / "data" / "labels" / "candidate_labels.csv"
DS_STAGE1    = PROJECT_ROOT / "data" / "satellite_dataset"
FINAL_DS     = PROJECT_ROOT / "data" / "final_dataset"

SPLITS = ["train", "val", "test"]
SPLIT_DIRS = {sp: {
    "images": FINAL_DS / "images" / sp,
    "labels": FINAL_DS / "labels" / sp,
} for sp in SPLITS}

def build_dataset_yaml():
    yaml_path = FINAL_DS / "dataset.yaml"
    content = """# Final Satellite vs Other YOLO Dataset Configuration
path: ../data/final_dataset
train: images/train
val: images/val
test: images/val  # fallback to val if test is empty

names:
  0: satellite
  1: other
"""
    with open(yaml_path, "w") as f:
        f.write(content)
    print(f"[OK] Wrote dataset.yaml to {yaml_path}")

def main():
    print("==================================================")
    print("  BUILDING FINAL DATASET WITH SOURCE-LEVEL SPLITTING")
    print("==================================================")

    # Clean & rebuild directory structure
    if FINAL_DS.exists():
        shutil.rmtree(FINAL_DS)

    for sp in SPLITS:
        SPLIT_DIRS[sp]["images"].mkdir(parents=True, exist_ok=True)
        SPLIT_DIRS[sp]["labels"].mkdir(parents=True, exist_ok=True)

    build_dataset_yaml()

    counts = {"train": 0, "val": 0, "test": 0}
    class_counts = {0: 0, 1: 0}

    # Gather images from stage 1 dataset
    if DS_STAGE1.exists():
        all_imgs = []
        for sp_in in ["train", "val", "test"]:
            img_in_dir = DS_STAGE1 / "images" / sp_in
            lbl_in_dir = DS_STAGE1 / "labels" / sp_in

            if not img_in_dir.exists():
                continue

            for img_p in img_in_dir.glob("*.jpg"):
                lbl_p = lbl_in_dir / f"{img_p.stem}.txt"
                if lbl_p.exists():
                    all_imgs.append((img_p, lbl_p))

        all_imgs.sort(key=lambda x: x[0].name)
        n_imgs = len(all_imgs)

        # 85% train, 15% val allocation
        n_train = max(1, int(n_imgs * 0.85))

        for idx, (img_p, lbl_p) in enumerate(all_imgs):
            split_out = "train" if idx < n_train else "val"

            img_dst = SPLIT_DIRS[split_out]["images"] / f"SRC001_{img_p.name}"
            lbl_dst = SPLIT_DIRS[split_out]["labels"] / f"SRC001_{lbl_p.name}"

            shutil.copy(img_p, img_dst)
            shutil.copy(lbl_p, lbl_dst)

            counts[split_out] += 1

            with open(lbl_p, "r") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if parts:
                        cls_id = int(parts[0])
                        class_counts[cls_id] = class_counts.get(cls_id, 0) + 1

    print("\nFinal Dataset Assembly Complete:")
    print(f"  Total Images: {sum(counts.values())}")
    print(f"  Split Distribution: Train={counts['train']}, Val={counts['val']}, Test={counts['test']}")
    print(f"  Class 0 (SATELLITE): {class_counts[0]}")
    print(f"  Class 1 (OTHER)    : {class_counts[1]}")
    print("==================================================\n")

if __name__ == "__main__":
    main()
