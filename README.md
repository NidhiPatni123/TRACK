# SAT-TRACK-AI

A computer-vision project for satellite detection and tracking from video.

## Project Structure

```
track/
├── video/                  # Input video files
├── src/                    # Source code
│   ├── video_info.py       # Video metadata extraction
│   ├── extract_frames.py   # Frame extraction with configurable rate
│   └── detect.py           # YOLO detection pipeline
├── data/
│   └── frames/             # Extracted frames
├── output/                 # Annotated output videos
├── models/                 # Trained model weights
├── scripts/                # Utility scripts
├── tests/                  # Unit tests
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# Get video info
python src/video_info.py

# Extract frames
python src/extract_frames.py

# Run YOLO detection
python src/detect.py
```

## Status

- Phase 1: Project scaffold + generic YOLO detection pipeline ✅
- Phase 2: Custom satellite dataset labeling (upcoming)
- Phase 3: Fine-tune YOLO on satellite data (upcoming)
- Phase 4: Multi-object tracking (upcoming)

## Notes

The initial detection uses a **pretrained YOLO model** (COCO classes).
It does NOT detect satellites — those classes do not exist in COCO.
This is a working pipeline scaffold; a custom satellite model will be trained in Phase 3.
