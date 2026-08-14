"""
validate.py
-----------
Comprehensive YOLO Dataset Validator.

Performs robust validation checks:
1. Broken images (corrupted files / decoding errors)
2. Missing labels / images mismatch
3. Invalid YOLO coordinates (non-numeric, out-of-range 0.0–1.0, w<=0, h<=0)
4. Bounding boxes extending outside image bounds
5. Duplicate images (exact MD5 hash matches)
6. Class distribution per split (train / val / test)
7. Train / Val / Test data leakage (hash or exact frame collision)
8. Near-duplicate frame detection (temporal proximity from same video source)
"""

import os
import sys
import hashlib
import argparse
from pathlib import Path
import cv2
import numpy as np

def compute_md5(file_path):
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def extract_frame_num(filename):
    """Extract integer frame number from standard names like frame_00123.jpg."""
    import re
    match = re.search(r'frame_(\d+)', filename)
    if match:
        return int(match.group(1))
    return None

def validate_dataset(dataset_dir):
    dataset_dir = Path(dataset_dir).resolve()
    print(f"==================================================")
    print(f"  Validating Dataset: {dataset_dir}")
    print(f"==================================================")

    splits = ["train", "val", "test"]
    
    # Track statistics & findings
    issues = {
        "broken_images": [],
        "missing_labels": [],
        "orphan_labels": [],
        "invalid_coords": [],
        "out_of_bounds_boxes": [],
        "duplicate_images": [],
        "split_leakage": [],
        "near_duplicate_frames": []
    }

    image_hashes = {}  # hash -> list of (split, rel_path)
    frame_splits = {}  # frame_num -> split (for temporal leakage check)
    frame_list = []    # list of (frame_num, split, path)
    class_counts = {sp: {} for sp in splits}

    total_images = 0
    total_labels = 0

    for split in splits:
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split

        if not img_dir.exists():
            # Alternative directory layout check (dataset/split/images)
            img_dir = dataset_dir / split / "images"
            lbl_dir = dataset_dir / split / "labels"

        if not img_dir.exists():
            print(f"[WARN] Split directory missing: {split}")
            continue

        img_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
        lbl_files = sorted(list(lbl_dir.glob("*.txt")))

        lbl_map = {f.stem: f for f in lbl_files}
        img_map = {f.stem: f for f in img_files}

        # Check missing labels for images
        for stem, img_path in img_map.items():
            total_images += 1
            if stem not in lbl_map:
                issues["missing_labels"].append((split, img_path.name))
            
            # Check broken images
            img = cv2.imread(str(img_path))
            if img is None:
                issues["broken_images"].append((split, img_path.name))
                continue
            
            h_img, w_img = img.shape[:2]

            # Duplicate image check via MD5
            f_hash = compute_md5(img_path)
            if f_hash in image_hashes:
                prev_split, prev_path = image_hashes[f_hash][0]
                issues["duplicate_images"].append((split, img_path.name, prev_split, prev_path))
                if prev_split != split:
                    issues["split_leakage"].append((split, img_path.name, prev_split, prev_path))
            image_hashes.setdefault(f_hash, []).append((split, img_path.name))

            # Temporal frame indexing
            frame_num = extract_frame_num(img_path.name)
            if frame_num is not None:
                if frame_num in frame_splits and frame_splits[frame_num] != split:
                    issues["split_leakage"].append((split, img_path.name, frame_splits[frame_num], f"frame_{frame_num}"))
                frame_splits[frame_num] = split
                frame_list.append((frame_num, split, img_path.name))

            # Read & Validate Label
            if stem in lbl_map:
                lbl_path = lbl_map[stem]
                with open(lbl_path, "r") as lf:
                    lines = lf.readlines()
                
                for line_idx, line in enumerate(lines, 1):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        issues["invalid_coords"].append((split, lbl_path.name, line_idx, "Incorrect token count"))
                        continue
                    
                    try:
                        cls_id = int(parts[0])
                        cx, cy, w, h = map(float, parts[1:])
                    except ValueError:
                        issues["invalid_coords"].append((split, lbl_path.name, line_idx, "Non-numeric values"))
                        continue

                    total_labels += 1
                    class_counts[split][cls_id] = class_counts[split].get(cls_id, 0) + 1

                    # Range checks
                    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                        issues["invalid_coords"].append((split, lbl_path.name, line_idx, f"Coord out of [0,1]: cx={cx}, cy={cy}, w={w}, h={h}"))

                    # Box boundary checks
                    x1 = cx - w / 2.0
                    y1 = cy - h / 2.0
                    x2 = cx + w / 2.0
                    y2 = cy + h / 2.0

                    if x1 < -1e-4 or y1 < -1e-4 or x2 > 1.0 + 1e-4 or y2 > 1.0 + 1e-4:
                        issues["out_of_bounds_boxes"].append((split, lbl_path.name, line_idx, f"Box exceeds image bounds: [{x1:.3f}, {y1:.3f}, {x2:.3f}, {y2:.3f}]"))

        # Check orphan labels (labels without images)
        for stem, lbl_path in lbl_map.items():
            if stem not in img_map:
                issues["orphan_labels"].append((split, lbl_path.name))

    # Near duplicate frame check (temporal distance <= 2 in different splits)
    frame_list.sort(key=lambda x: x[0])
    for i in range(len(frame_list) - 1):
        f1, s1, n1 = frame_list[i]
        f2, s2, n2 = frame_list[i+1]
        if abs(f2 - f1) <= 2 and s1 != s2:
            issues["near_duplicate_frames"].append((s1, n1, s2, n2, abs(f2 - f1)))

    # ── Report Summary ────────────────────────────────────────────────────────
    print("\n--- DATASET SUMMARY ---")
    print(f"Total Images Analyzed: {total_images}")
    print(f"Total Labels Analyzed: {total_labels}")
    
    print("\n--- CLASS DISTRIBUTION ---")
    all_classes = sorted(list(set(c for sp in class_counts for c in class_counts[sp])))
    if not all_classes:
        print("  No labels found.")
    else:
        for c in all_classes:
            counts_str = ", ".join([f"{sp}: {class_counts[sp].get(c, 0)}" for sp in splits])
            print(f"  Class {c}: Total={sum(class_counts[sp].get(c,0) for sp in splits)} ({counts_str})")

    print("\n--- VALIDATION RESULTS ---")
    has_errors = False
    for check_name, findings in issues.items():
        count = len(findings)
        status = "FAILED" if count > 0 else "PASSED"
        if count > 0:
            has_errors = True
        print(f"  [{status}] {check_name.replace('_', ' ').title()}: {count} issue(s)")
        if count > 0 and count <= 10:
            for item in findings:
                print(f"      -> {item}")
        elif count > 10:
            for item in findings[:5]:
                print(f"      -> {item}")
            print(f"      ... (+{count - 5} more)")

    print(f"==================================================")
    if not has_errors:
        print("  STATUS: DATASET IS VALID AND CLEAN!")
    else:
        print("  STATUS: DATASET HAS WARNINGS / ISSUES (SEE ABOVE)")
    print(f"==================================================\n")

    return not has_errors

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate YOLO dataset structure and integrity.")
    parser.add_argument("--dataset", type=str, default="data/satellite_dataset", help="Path to dataset root")
    args = parser.parse_args()
    
    valid = validate_dataset(args.dataset)
    sys.exit(0 if valid else 1)
