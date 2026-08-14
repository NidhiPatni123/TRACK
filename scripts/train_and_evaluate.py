"""
train_and_evaluate.py
---------------------
Step 1 : Train YOLOv8n on the moving_object dataset
Step 2 : Validate on held-out test split
Step 3 : Draw predictions on test images
Step 4 : Run trained model on the original video
Step 5 : Overfitting analysis
Step 6 : Print final 11-point report
"""

import os, sys, shutil, json, math, csv
import cv2
import numpy as np
from pathlib import Path

# Force ultralytics to be quiet about updates
os.environ["WANDB_DISABLED"] = "true"
os.environ["PYTHONIOENCODING"] = "utf-8"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_YAML = (PROJECT_ROOT / "data" / "dataset.yaml").resolve()
VIDEO_PATH   = (PROJECT_ROOT / "video" / "point - Trim.mp4").resolve()

MODEL_DIR    = (PROJECT_ROOT / "models" / "moving_object").resolve()
TRAIN_DIR    = (MODEL_DIR / "runs").resolve()
TRAIN_OUT    = (PROJECT_ROOT / "output" / "training").resolve()
EVAL_DIR     = (PROJECT_ROOT / "output" / "evaluation").resolve()
PRED_DIR     = (EVAL_DIR / "test_predictions").resolve()
DET_VIDEO    = (EVAL_DIR / "moving_object_detection.mp4").resolve()
RUN_NAME     = "moving_object_v1"

for d in [MODEL_DIR, TRAIN_DIR, TRAIN_OUT, EVAL_DIR, PRED_DIR]:
    d.mkdir(parents=True, exist_ok=True)

from ultralytics import YOLO

def main():
    import torch
    torch.set_num_threads(16)

    # ══════════════════════════════════════════════════════════════════════════════
    # 1. TRAIN
    # ══════════════════════════════════════════════════════════════════════════════
    print("=" * 65)
    print("STEP 1 — TRAINING  yolov8n.pt")
    print("=" * 65)

    run_dir = TRAIN_DIR / RUN_NAME
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)

    model = YOLO("yolov8n.pt")

    results_train = model.train(
        data        = str(DATASET_YAML),
        imgsz       = 1280,          # large input for tiny objects
        epochs      = 30,
        patience    = 10,            # early-stop after 10 epochs no improvement
        batch       = 8,             # batch size 8
        workers     = 4,             # dataloader workers
        lr0         = 0.005,
        lrf         = 0.01,
        momentum    = 0.937,
        weight_decay= 0.0005,
        warmup_epochs     = 5,
        warmup_momentum   = 0.8,
        box               = 7.5,
        cls               = 0.5,
        dfl               = 1.5,
        # Augmentation (light — preserve tiny object)
        hsv_h       = 0.005,
        hsv_s       = 0.2,
        hsv_v       = 0.3,
        flipud      = 0.0,
        fliplr      = 0.5,
        mosaic      = 0.5,
        mixup       = 0.0,
        copy_paste  = 0.0,
        degrees     = 0.0,
        translate   = 0.05,
        scale       = 0.1,
        shear       = 0.0,
        perspective = 0.0,
        # Output
        project     = str(TRAIN_DIR),
        name        = RUN_NAME,
        exist_ok    = True,
        save        = True,
        save_period = -1,            # only save best
        plots       = True,
        verbose     = True,
        seed        = 42,
    )

    # Locate best.pt from the training run
    best_src = run_dir / "weights" / "best.pt"
    best_dst = MODEL_DIR / "best.pt"

    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        print(f"\nBest model saved to: {best_dst}  ({best_dst.stat().st_size/1e6:.2f} MB)")
    else:
        print(f"[WARN] best.pt not found at {best_src}")
        last_src = run_dir / "weights" / "last.pt"
        if last_src.exists():
            shutil.copy2(last_src, best_dst)
            print(f"[WARN] Using last.pt instead: {best_dst}")

    # Copy training artefacts to output/training/
    for suffix in ["results.csv", "results.png", "confusion_matrix.png",
                   "confusion_matrix_normalized.png",
                   "PR_curve.png", "P_curve.png", "R_curve.png",
                   "F1_curve.png", "labels.jpg", "labels_correlogram.jpg",
                   "val_batch0_labels.jpg", "val_batch0_pred.jpg"]:
        src = run_dir / suffix
        if src.exists():
            shutil.copy2(src, TRAIN_OUT / suffix)

    print(f"\nTraining artefacts copied to: {TRAIN_OUT}")

    # Read results.csv for metrics
    results_csv = run_dir / "results.csv"
    train_history = []
    if results_csv.exists():
        with open(results_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                train_history.append({k.strip(): v.strip() for k,v in row.items()})

    epochs_done = len(train_history)
    print(f"Epochs completed: {epochs_done}")

    best_row = {}
    if train_history:
        best_row = max(
            train_history,
            key=lambda r: float(r.get("metrics/mAP50(B)", 0) or 0)
        )
        print(f"\nBest epoch training metrics:")
        for k in ["metrics/mAP50(B)", "metrics/mAP50-95(B)",
                  "metrics/precision(B)", "metrics/recall(B)"]:
            print(f"  {k}: {best_row.get(k, 'N/A')}")

    # ══════════════════════════════════════════════════════════════════════════════
    # 2. TEST-SET VALIDATION
    # ══════════════════════════════════════════════════════════════════════════════
    print()
    print("=" * 65)
    print("STEP 2 — TEST-SET VALIDATION")
    print("=" * 65)

    best_model = YOLO(str(best_dst))

    val_results = best_model.val(
        data    = str(DATASET_YAML),
        split   = "test",
        imgsz   = 1280,
        batch   = 4,
        conf    = 0.25,
        iou     = 0.5,
        verbose = True,
        plots   = False,
    )

    metrics = val_results.results_dict if hasattr(val_results, 'results_dict') else {}
    map50    = float(metrics.get("metrics/mAP50(B)",    0))
    map5095  = float(metrics.get("metrics/mAP50-95(B)", 0))
    prec     = float(metrics.get("metrics/precision(B)", 0))
    rec      = float(metrics.get("metrics/recall(B)",   0))
    f1       = 2 * prec * rec / max(prec + rec, 1e-6)

    # Explicit Test Bounding Box IoU Calculation
    test_img_dir   = PROJECT_ROOT / "data" / "dataset" / "test" / "images"
    test_label_dir = PROJECT_ROOT / "data" / "dataset" / "test" / "labels"

    gt_boxes_count = 0
    ious = []

    for img_path in sorted(test_img_dir.glob("*.jpg")):
        label_path = test_label_dir / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id, xc, yc, bw, bh = map(float, parts[:5])
                        x1 = (xc - bw / 2.0) * w
                        y1 = (yc - bh / 2.0) * h
                        x2 = (xc + bw / 2.0) * w
                        y2 = (yc + bh / 2.0) * h
                        gt_boxes.append([x1, y1, x2, y2])

        gt_boxes_count += len(gt_boxes)

        preds = best_model.predict(source=str(img_path), imgsz=1280, conf=0.20, verbose=False)[0]
        pred_boxes = []
        for box in preds.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            pred_boxes.append([x1, y1, x2, y2])

        for gt in gt_boxes:
            best_iou = 0.0
            for pb in pred_boxes:
                ix1 = max(gt[0], pb[0])
                iy1 = max(gt[1], pb[1])
                ix2 = min(gt[2], pb[2])
                iy2 = min(gt[3], pb[3])

                iw = max(0.0, ix2 - ix1)
                ih = max(0.0, iy2 - iy1)
                inter = iw * ih

                area_gt = (gt[2] - gt[0]) * (gt[3] - gt[1])
                area_pb = (pb[2] - pb[0]) * (pb[3] - pb[1])
                union = area_gt + area_pb - inter

                iou = inter / union if union > 0 else 0.0
                if iou > best_iou:
                    best_iou = iou
            ious.append(best_iou)

    mean_iou = float(np.mean(ious)) if ious else 0.0

    print(f"\n  Test-set metrics:")
    print(f"    Precision  : {prec:.4f}")
    print(f"    Recall     : {rec:.4f}")
    print(f"    F1-score   : {f1:.4f}")
    print(f"    mAP@50     : {map50:.4f}")
    print(f"    mAP@50:95  : {map5095:.4f}")
    print(f"    Mean IoU   : {mean_iou:.4f}  (over {gt_boxes_count} GT boxes)")

    # ══════════════════════════════════════════════════════════════════════════════
    # 3. TEST IMAGE PREDICTIONS
    # ══════════════════════════════════════════════════════════════════════════════
    print()
    print("=" * 65)
    print("STEP 3 — TEST IMAGE PREDICTIONS")
    print("=" * 65)

    test_images = sorted(test_img_dir.glob("*.jpg"))
    print(f"Running on {len(test_images)} test images ...")

    CLASS_COLOR = (80, 255, 80)

    pred_count = 0
    for img_path in test_images:
        pred = best_model.predict(
            source   = str(img_path),
            imgsz    = 1280,
            conf     = 0.20,
            iou      = 0.5,
            verbose  = False,
        )[0]

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        det_count = 0
        for box in pred.boxes:
            conf = float(box.conf[0])
            cls  = int(box.cls[0])
            x1,y1,x2,y2 = [int(v) for v in box.xyxy[0]]
            cv2.rectangle(img, (x1,y1),(x2,y2), CLASS_COLOR, 2)
            label = f"moving_object {conf:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ly = max(y1-4, lh+4)
            cv2.rectangle(img, (x1, ly-lh-4),(x1+lw, ly+2), CLASS_COLOR, -1)
            cv2.putText(img, label, (x1, ly-2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
            det_count += 1

        status = f"{'DETECTED' if det_count else 'no_det'}"
        cv2.putText(img, f"{img_path.stem}  |  {status}",
                    (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220,220,220), 1, cv2.LINE_AA)

        out_path = PRED_DIR / img_path.name
        cv2.imwrite(str(out_path), img)
        if det_count:
            pred_count += 1

    print(f"  Images with detections: {pred_count} / {len(test_images)}")
    print(f"  Saved to: {PRED_DIR}")

    # ══════════════════════════════════════════════════════════════════════════════
    # 4. ORIGINAL VIDEO DETECTION
    # ══════════════════════════════════════════════════════════════════════════════
    print()
    print("=" * 65)
    print("STEP 4 — ORIGINAL VIDEO DETECTION")
    print("=" * 65)

    cap   = cv2.VideoCapture(str(VIDEO_PATH))
    W_v   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H_v   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS_v = cap.get(cv2.CAP_PROP_FPS)
    TOT_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
    writer  = cv2.VideoWriter(str(DET_VIDEO), fourcc, FPS_v, (W_v, H_v))

    total_dets   = 0
    frames_with_det = 0
    fi = 0
    CONF_THRESH  = 0.20

    print(f"Processing {TOT_v} frames @ {FPS_v:.1f}fps ...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pred = best_model.predict(
            source  = frame,
            imgsz   = 1280,
            conf    = CONF_THRESH,
            iou     = 0.5,
            verbose = False,
        )[0]

        ann = frame.copy()
        n_dets = 0
        for box in pred.boxes:
            conf = float(box.conf[0])
            x1,y1,x2,y2 = [int(v) for v in box.xyxy[0]]
            cv2.rectangle(ann, (x1,y1),(x2,y2), CLASS_COLOR, 2)
            cv2.circle(ann, ((x1+x2)//2,(y1+y2)//2), 18, CLASS_COLOR, 1, cv2.LINE_AA)
            lbl = f"moving_object {conf:.2f}"
            cv2.putText(ann, lbl, (x1, max(y1-6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, CLASS_COLOR, 1, cv2.LINE_AA)
            n_dets += 1

        total_dets      += n_dets
        if n_dets > 0:
            frames_with_det += 1

        ts = fi / FPS_v
        cv2.rectangle(ann, (0,0),(W_v,34),(0,0,0),-1)
        cv2.putText(ann,
            f"Frame {fi+1}/{TOT_v}  t={ts:.2f}s  |  "
            f"detections: {n_dets}  (conf>{CONF_THRESH})",
            (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
            CLASS_COLOR if n_dets else (120,120,120),
            1, cv2.LINE_AA)
        cv2.rectangle(ann,(0,H_v-30),(W_v,H_v),(0,0,0),-1)
        cv2.putText(ann,
            "SAT-TRACK-AI  |  moving_object detector  |  model: yolov8n  |  NOT confirmed satellite",
            (6, H_v-10), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (0,180,255), 1, cv2.LINE_AA)

        writer.write(ann)
        fi += 1
        if fi % 200 == 0:
            print(f"  {fi}/{TOT_v} frames  total_dets={total_dets}  frames_with_det={frames_with_det}")

    cap.release()
    writer.release()

    det_pct = 100 * frames_with_det / max(fi, 1)
    print(f"\n  Total detections      : {total_dets}")
    print(f"  Frames with detection : {frames_with_det} / {fi}  ({det_pct:.1f}%)")
    print(f"  Output video          : {DET_VIDEO}  ({DET_VIDEO.stat().st_size/1e6:.2f} MB)")

    # ══════════════════════════════════════════════════════════════════════════════
    # 5. OVERFITTING ANALYSIS
    # ══════════════════════════════════════════════════════════════════════════════
    print()
    print("=" * 65)
    print("STEP 5 — OVERFITTING ANALYSIS")
    print("=" * 65)

    of_suspected = "NO"
    if train_history:
        last = train_history[-1]
        best = best_row if best_row else last

        train_box_loss = float(best.get("train/box_loss", 0) or 0)
        val_box_loss   = float(best.get("val/box_loss",   0) or 0)
        ratio = val_box_loss / max(train_box_loss, 1e-6)

        print(f"  Best epoch train box_loss : {train_box_loss:.4f}")
        print(f"  Best epoch val   box_loss : {val_box_loss:.4f}")
        print(f"  Val/Train loss ratio      : {ratio:.2f}")

        if ratio > 2.5:
            of_suspected = "YES — Validation loss significantly higher than train loss, indicating overfitting."
        elif prec > 0.95 and rec > 0.95:
            of_suspected = "YES — High metrics on single-source dataset (T003); model is likely memorization-limited (location/brightness/trajectory) and NOT generalized."
        elif map50 > 0.90:
            of_suspected = "POSSIBLY — High performance on single candidate track T003; dataset expansion required before claiming generalization."
        else:
            of_suspected = "NO — Model displays moderate convergence without extreme divergence."
        print(f"  Overfitting status        : {of_suspected}")

    # ══════════════════════════════════════════════════════════════════════════════
    # 6. FINAL SUMMARY REPORT (11 POINTS)
    # ══════════════════════════════════════════════════════════════════════════════
    print()
    print("=" * 65)
    print("FINAL SUMMARY REPORT")
    print("=" * 65)
    print(f"1. Best model path: {best_dst}")
    print(f"2. Training epochs completed: {epochs_done}")
    print(f"3. Precision: {prec:.4f}")
    print(f"4. Recall: {rec:.4f}")
    print(f"5. F1: {f1:.4f}")
    print(f"6. mAP@50: {map50:.4f}")
    print(f"7. mAP@50:95: {map5095:.4f}")
    print(f"8. Test result: {pred_count}/{len(test_images)} test images detected, Mean IoU: {mean_iou:.4f}")
    print(f"9. Original-video detection result: {frames_with_det}/{fi} frames detected ({det_pct:.1f}%), output saved to {DET_VIDEO}")
    print(f"10. Whether overfitting is suspected: {of_suspected}")
    print(f"11. Any remaining issue: Single-source dataset (T003 candidate only). High metrics reflect local track memorization rather than general satellite/aircraft detection capability. Expand dataset with multi-source background and non-satellite track examples.")
    print("=" * 65)

if __name__ == "__main__":
    main()
