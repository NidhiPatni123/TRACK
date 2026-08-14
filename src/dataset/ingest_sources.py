"""
ingest_sources.py
-----------------
Ingestion workflow for recording and registering observation sources in data/metadata/sources.csv.

Fields recorded per source:
- source_id
- filename
- source_type (video / image_set)
- original_source (local_file / observatory / public_dataset)
- label_status (CONFIRMED_SATELLITE / CONFIRMED_OTHER / UNCERTAIN_CANDIDATE)
- date_added
"""

import sys
import csv
import argparse
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SOURCES_CSV  = PROJECT_ROOT / "data" / "metadata" / "sources.csv"
INPUT_DIR    = PROJECT_ROOT / "video" / "input"

HEADERS = ["source_id", "filename", "source_type", "original_source", "label_status", "date_added"]

def load_sources():
    SOURCES_CSV.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCES_CSV.exists() or SOURCES_CSV.stat().st_size == 0:
        with open(SOURCES_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADERS)
        return []
    
    sources = []
    with open(SOURCES_CSV, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sources.append(row)
    return sources

def save_sources(sources):
    SOURCES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SOURCES_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(sources)

def register_source(filename, source_type="video", original_source="local_file", label_status="UNCERTAIN_CANDIDATE"):
    sources = load_sources()
    
    # Check if filename already registered
    for s in sources:
        if s["filename"] == filename:
            print(f"[INFO] Source already registered: {s['source_id']} ({filename})")
            return s["source_id"]

    next_num = len(sources) + 1
    source_id = f"SRC_{next_num:03d}"
    today_str = date.today().isoformat()

    new_entry = {
        "source_id": source_id,
        "filename": filename,
        "source_type": source_type,
        "original_source": original_source,
        "label_status": label_status,
        "date_added": today_str,
    }
    
    sources.append(new_entry)
    save_sources(sources)
    print(f"[OK] Registered new source: {source_id} -> {filename} (Status: {label_status})")
    return source_id

def scan_and_ingest_input_dir():
    print(f"Scanning input directory: {INPUT_DIR}")
    if not INPUT_DIR.exists():
        print(f"[WARN] Input directory does not exist: {INPUT_DIR}")
        return

    exts = {".mp4", ".avi", ".mov", ".mkv"}
    files = [f for f in INPUT_DIR.glob("*") if f.suffix.lower() in exts]
    
    for f in sorted(files):
        # Default label status: UNCERTAIN_CANDIDATE unless explicitly verified
        register_source(f.name, source_type="video", original_source="video/input", label_status="UNCERTAIN_CANDIDATE")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest observation sources into metadata registry.")
    parser.add_argument("--scan", action="store_true", help="Scan video/input/ directory and register sources")
    parser.add_argument("--add", type=str, help="Add specific filename")
    parser.add_argument("--status", type=str, default="UNCERTAIN_CANDIDATE", help="Label status for new source")
    args = parser.parse_args()

    if args.scan:
        scan_and_ingest_input_dir()
    elif args.add:
        register_source(args.add, label_status=args.status)
    else:
        scan_and_ingest_input_dir()
