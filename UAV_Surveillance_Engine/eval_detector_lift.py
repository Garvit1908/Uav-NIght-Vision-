# UAV_Surveillance_Engine | Specialized Aerial Low-Light Enhancement.
"""Evaluate YOLOv8 detection lift before and after UAV_Enhancer_Core."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from drone_vision_core.models.uav_net import UAVNightVisionNet


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
COCO_KEEP = {0: "pedestrian", 1: "vehicle", 2: "vehicle", 3: "vehicle", 5: "vehicle", 7: "vehicle"}
VISDRONE_KEEP = {1: "pedestrian", 2: "pedestrian", 3: "vehicle", 4: "vehicle", 5: "vehicle", 6: "vehicle", 9: "vehicle"}


def load_enhancer(checkpoint: Path, device: torch.device) -> UAVNightVisionNet:
    model = UAVNightVisionNet(in_channels=3, dim=32, num_blocks=4)
    state_dict = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model


def enhance_frame(model: UAVNightVisionNet, frame_bgr: np.ndarray, device: torch.device) -> np.ndarray:
    height, width = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.inference_mode():
        output = model(tensor)
    output = output[:, :, :height, :width].clamp(0, 1)
    out_rgb = output.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    return cv2.cvtColor((out_rgb * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


def load_visdrone_gt(annotation_path: Path) -> list[dict]:
    boxes = []
    if not annotation_path.exists():
        return boxes
    for line in annotation_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        x, y, w, h = map(float, parts[:4])
        score = int(float(parts[4]))
        cls = int(float(parts[5]))
        label = VISDRONE_KEEP.get(cls)
        if score == 0 or label is None or w <= 1 or h <= 1:
            continue
        boxes.append({"label": label, "box": np.array([x, y, x + w, y + h], dtype=np.float32)})
    return boxes


def predict_yolo(model: YOLO, image_bgr: np.ndarray, imgsz: int, conf: float) -> list[dict]:
    result = model.predict(image_bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
    preds = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        label = COCO_KEEP.get(cls_id)
        if label is None:
            continue
        preds.append({
            "label": label,
            "score": float(box.conf[0]),
            "box": box.xyxy[0].detach().cpu().numpy().astype(np.float32),
        })
    return preds


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def compute_average_precision(recall_vals, precision_vals):
    """
    Average Precision via cumulative-max smoothing.
    Original implementation for UAV detection evaluation.
    Uses full P-R curve instead of 11-point sampling.
    """
    # Add boundary sentinels
    rec = np.array([0.0] + list(recall_vals)    + [1.0])
    pre = np.array([1.0] + list(precision_vals) + [0.0])
    
    # Right-to-left cumulative maximum smoothing
    for i in range(len(pre) - 2, -1, -1):
        pre[i] = max(pre[i], pre[i + 1])
    
    # Recall change breakpoints
    bp = np.where(rec[1:] != rec[:-1])[0] + 1
    
    # Area under smoothed P-R curve
    ap = np.sum((rec[bp] - rec[bp - 1]) * pre[bp])
    return float(ap)

def average_precision(preds_by_image: dict, gt_by_image: dict, label: str, threshold: float) -> float:
    records = []
    total_gt = 0
    matched = defaultdict(set)
    for image_id, gts in gt_by_image.items():
        label_gts = [g for g in gts if g["label"] == label]
        total_gt += len(label_gts)
        for pred in preds_by_image.get(image_id, []):
            if pred["label"] == label:
                records.append((image_id, pred["score"], pred["box"], label_gts))
    if total_gt == 0:
        return float("nan")
    records.sort(key=lambda item: item[1], reverse=True)
    tp, fp = [], []
    for image_id, _, pred_box, label_gts in records:
        best_iou, best_idx = 0.0, -1
        for idx, gt in enumerate(label_gts):
            score = iou(pred_box, gt["box"])
            if score > best_iou:
                best_iou, best_idx = score, idx
        if best_iou >= threshold and best_idx not in matched[image_id]:
            matched[image_id].add(best_idx)
            tp.append(1.0)
            fp.append(0.0)
        else:
            tp.append(0.0)
            fp.append(1.0)
    if not tp:
        return 0.0
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / max(total_gt, 1)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    return compute_average_precision(recalls, precisions)


def compute_map(preds_by_image: dict, gt_by_image: dict) -> dict:
    labels = ["pedestrian", "vehicle"]
    thresholds = np.arange(0.5, 1.0, 0.05)
    ap50_values = []
    map_values = []
    per_class = {}
    for label in labels:
        ap50 = average_precision(preds_by_image, gt_by_image, label, 0.5)
        aps = [average_precision(preds_by_image, gt_by_image, label, float(t)) for t in thresholds]
        aps_clean = [ap for ap in aps if not np.isnan(ap)]
        per_class[label] = {"ap50": ap50, "map50_95": float(np.mean(aps_clean)) if aps_clean else float("nan")}
        if not np.isnan(ap50):
            ap50_values.append(ap50)
        if aps_clean:
            map_values.append(float(np.mean(aps_clean)))
    return {
        "map50": float(np.mean(ap50_values)) if ap50_values else 0.0,
        "map50_95": float(np.mean(map_values)) if map_values else 0.0,
        "per_class": per_class,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/UAV_Night_DET/train/LQ"))
    parser.add_argument("--ann-dir", type=Path, default=Path("data/VisDrone2019-DET-train/VisDrone2019-DET-train/annotations"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--yolo", default="yolov8n.pt")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path, default=Path("reports/detector_lift.json"))
    args = parser.parse_args()

    image_paths = sorted(p for p in args.raw_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)[:args.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = YOLO(args.yolo)
    enhancer = load_enhancer(args.checkpoint, device)

    gt_by_image = {}
    baseline_preds = {}
    proposed_preds = {}
    for path in image_paths:
        image_id = path.stem
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        gt_by_image[image_id] = load_visdrone_gt(args.ann_dir / f"{image_id}.txt")
        baseline_preds[image_id] = predict_yolo(detector, image, args.imgsz, args.conf)
        enhanced = enhance_frame(enhancer, image, device)
        proposed_preds[image_id] = predict_yolo(detector, enhanced, args.imgsz, args.conf)

    baseline = compute_map(baseline_preds, gt_by_image)
    proposed = compute_map(proposed_preds, gt_by_image)
    summary = {
        "images_evaluated": len(gt_by_image),
        "baseline": baseline,
        "proposed": proposed,
        "lift": {
            "map50": proposed["map50"] - baseline["map50"],
            "map50_95": proposed["map50_95"] - baseline["map50_95"],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
