#!/usr/bin/env python3
"""Fair driving-video YOLO evaluator comparing pretrained COCO and fine-tuned checkpoints.

Key guarantees:
  1. Name-based class ID mapping (`model.names -> canonical 0..5`): compares
     80-class COCO yolo11n.pt (bus=5, truck=7) and 6-class fine-tuned models
     (bus=4, truck=5) on the exact same 6 target classes without index mismatch.
  2. Strict metric separation:
       - standard_map: mAP50 and mAP50-95 across full confidence curve (conf=0.001)
         using IoU thresholds 0.50:0.95:0.05 and ap_per_class.
       - operational_conf_0_4: Precision, Recall, F1, TP, FP, FN at service operating
         threshold conf=0.4, NMS iou=0.5, match IoU=0.5.
  3. Final test split guardrail: refuses `--split test` unless `--allow-final-test`
     is explicitly passed so final test data is never used for checkpoint selection.
  4. Optional rider diagnostic: counts `person` FPs overlapping unmapped BDD100K
     `rider` boxes (IoU >= 0.5) when a data-prep manifest is provided.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

CANONICAL_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
CLASS_ALIASES: dict[str, str] = {
    "person": "person",
    "pedestrian": "person",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "motor": "motorcycle",
    "motorbike": "motorcycle",
    "bus": "bus",
    "truck": "truck",
}
IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)


def build_model_to_canonical_map(
    model_names: dict[int, str] | list[str],
    canonical_classes: list[str] = CANONICAL_CLASSES,
) -> dict[int, int]:
    """Map model's internal class IDs to canonical 0..N-1 IDs by semantic class name."""
    if isinstance(model_names, list):
        items = list(enumerate(model_names))
    else:
        items = [(int(k), str(v)) for k, v in model_names.items()]

    canonical_idx = {name: i for i, name in enumerate(canonical_classes)}
    mapping: dict[int, int] = {}
    found_canonical: set[int] = set()

    for raw_id, raw_name in sorted(items, key=lambda kv: kv[0]):
        norm = CLASS_ALIASES.get(raw_name.strip().lower())
        if norm in canonical_idx:
            cid = canonical_idx[norm]
            if cid not in found_canonical:
                mapping[raw_id] = cid
                found_canonical.add(cid)

    missing = [c for c, idx in canonical_idx.items() if idx not in found_canonical]
    if missing:
        raise ValueError(
            f"Model names {dict(items)} are missing required canonical classes: {missing}"
        )
    return mapping


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between boxes_a (M,4) and boxes_b (N,4) in xyxy."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def match_predictions_to_gt_multi_iou(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_cls: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    iou_thresholds: np.ndarray = IOU_THRESHOLDS,
) -> np.ndarray:
    """Match predictions (sorted by score desc) to GT per class across IoU thresholds.

    Returns boolean array of shape (len(pred_boxes), len(iou_thresholds)).
    """
    n_pred = len(pred_boxes)
    n_thr = len(iou_thresholds)
    correct = np.zeros((n_pred, n_thr), dtype=bool)
    if n_pred == 0 or len(gt_boxes) == 0:
        return correct

    order = np.argsort(-pred_scores, kind="mergesort")
    iou_mat = compute_iou_matrix(pred_boxes[order], gt_boxes)

    for t_idx, thr in enumerate(iou_thresholds):
        matched_gt: set[int] = set()
        for rank, orig_p_idx in enumerate(order):
            p_cls = int(pred_cls[orig_p_idx])
            best_iou = thr - 1e-9
            best_gt = -1
            for g_idx in range(len(gt_boxes)):
                if g_idx in matched_gt or int(gt_cls[g_idx]) != p_cls:
                    continue
                val = float(iou_mat[rank, g_idx])
                if val >= thr and val > best_iou:
                    best_iou = val
                    best_gt = g_idx
            if best_gt >= 0:
                matched_gt.add(best_gt)
                correct[orig_p_idx, t_idx] = True
    return correct


def compute_ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """Compute COCO / Ultralytics 101-point step-envelope Average Precision."""
    if len(recall) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [recall[-1]], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    np.maximum.accumulate(mpre[::-1], out=mpre[::-1])
    x = np.linspace(0.0, 1.0, 101)
    ap = float(mpre[1 + np.searchsorted(recall, x)].mean())
    return ap


def compute_standard_map_metrics(
    per_image_preds: list[dict[str, np.ndarray]],
    per_image_gts: list[dict[str, np.ndarray]],
    canonical_classes: list[str] = CANONICAL_CLASSES,
) -> dict[str, Any]:
    """Compute COCO-style mAP50 and mAP50-95 across canonical classes."""
    all_tp: list[np.ndarray] = []
    all_conf: list[np.ndarray] = []
    all_pred_cls: list[np.ndarray] = []
    all_gt_cls: list[np.ndarray] = []

    for pred, gt in zip(per_image_preds, per_image_gts):
        p_boxes = pred["boxes"]
        p_scores = pred["scores"]
        p_cls = pred["cls"]
        g_boxes = gt["boxes"]
        g_cls = gt["cls"]

        if len(g_cls) > 0:
            all_gt_cls.append(g_cls)
        if len(p_boxes) > 0:
            tp = match_predictions_to_gt_multi_iou(p_boxes, p_scores, p_cls, g_boxes, g_cls)
            all_tp.append(tp)
            all_conf.append(p_scores)
            all_pred_cls.append(p_cls)

    tp_arr = np.concatenate(all_tp, axis=0) if all_tp else np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
    conf_arr = np.concatenate(all_conf, axis=0) if all_conf else np.zeros((0,), dtype=np.float32)
    pcls_arr = np.concatenate(all_pred_cls, axis=0) if all_pred_cls else np.zeros((0,), dtype=np.int64)
    gcls_arr = np.concatenate(all_gt_cls, axis=0) if all_gt_cls else np.zeros((0,), dtype=np.int64)

    order = np.argsort(-conf_arr, kind="mergesort")
    tp_arr = tp_arr[order]
    pcls_arr = pcls_arr[order]

    per_class: dict[str, Any] = {}
    ap50_list: list[float] = []
    ap50_95_list: list[float] = []

    for cid, cname in enumerate(canonical_classes):
        n_gt = int(np.sum(gcls_arr == cid))
        mask = pcls_arr == cid
        n_pred = int(np.sum(mask))
        if n_gt == 0:
            per_class[cname] = {"gt_boxes": 0, "predictions": n_pred, "ap50": None, "ap50_95": None}
            continue
        if n_pred == 0:
            per_class[cname] = {"gt_boxes": n_gt, "predictions": 0, "ap50": 0.0, "ap50_95": 0.0}
            ap50_list.append(0.0)
            ap50_95_list.append(0.0)
            continue

        tp_c = tp_arr[mask].astype(np.float64)
        fpc = np.cumsum(1.0 - tp_c, axis=0)
        tpc = np.cumsum(tp_c, axis=0)
        recalls = tpc / (n_gt + 1e-16)
        precisions = tpc / np.maximum(tpc + fpc, 1e-16)

        aps = [compute_ap_101(recalls[:, t], precisions[:, t]) for t in range(len(IOU_THRESHOLDS))]
        ap50 = float(aps[0])
        ap50_95 = float(np.mean(aps))
        per_class[cname] = {
            "gt_boxes": n_gt,
            "predictions": n_pred,
            "ap50": round(ap50, 4),
            "ap50_95": round(ap50_95, 4),
        }
        ap50_list.append(ap50)
        ap50_95_list.append(ap50_95)

    return {
        "mAP50": round(float(np.mean(ap50_list)) if ap50_list else 0.0, 4),
        "mAP50_95": round(float(np.mean(ap50_95_list)) if ap50_95_list else 0.0, 4),
        "classes_evaluated": len(ap50_list),
        "per_class": per_class,
    }


def compute_operational_metrics(
    per_image_preds: list[dict[str, np.ndarray]],
    per_image_gts: list[dict[str, np.ndarray]],
    per_image_rider_boxes: list[np.ndarray] | None = None,
    match_iou: float = 0.5,
    canonical_classes: list[str] = CANONICAL_CLASSES,
) -> dict[str, Any]:
    """Compute TP, FP, FN, Precision, Recall, F1 at operational conf threshold."""
    tp_by_cls = {i: 0 for i in range(len(canonical_classes))}
    fp_by_cls = {i: 0 for i in range(len(canonical_classes))}
    fn_by_cls = {i: 0 for i in range(len(canonical_classes))}
    person_fp_matching_rider = 0

    thr_arr = np.array([match_iou], dtype=np.float32)

    for img_idx, (pred, gt) in enumerate(zip(per_image_preds, per_image_gts)):
        p_boxes = pred["boxes"]
        p_scores = pred["scores"]
        p_cls = pred["cls"]
        g_boxes = gt["boxes"]
        g_cls = gt["cls"]

        correct = match_predictions_to_gt_multi_iou(
            p_boxes, p_scores, p_cls, g_boxes, g_cls, iou_thresholds=thr_arr
        )
        matched_vec = correct[:, 0] if len(p_boxes) > 0 else np.zeros((0,), dtype=bool)

        rider_boxes = (
            per_image_rider_boxes[img_idx]
            if per_image_rider_boxes is not None and img_idx < len(per_image_rider_boxes)
            else np.zeros((0, 4), dtype=np.float32)
        )

        for cid in range(len(canonical_classes)):
            g_cnt = int(np.sum(g_cls == cid))
            p_mask = p_cls == cid
            p_cnt = int(np.sum(p_mask))
            tp_c = int(np.sum(matched_vec[p_mask])) if p_cnt > 0 else 0
            fp_c = p_cnt - tp_c
            fn_c = g_cnt - tp_c
            tp_by_cls[cid] += tp_c
            fp_by_cls[cid] += fp_c
            fn_by_cls[cid] += fn_c

            # Diagnostic: check if unmatched person predictions (cid==0) overlap BDD100K 'rider'
            if cid == 0 and fp_c > 0 and len(rider_boxes) > 0:
                unmatched_person = p_boxes[p_mask & (~matched_vec)]
                if len(unmatched_person) > 0:
                    ious = compute_iou_matrix(unmatched_person, rider_boxes)
                    person_fp_matching_rider += int(np.sum(np.max(ious, axis=1) >= match_iou))

    per_class: dict[str, Any] = {}
    p_vals: list[float] = []
    r_vals: list[float] = []
    f1_vals: list[float] = []
    tot_tp = tot_fp = tot_fn = 0

    for cid, cname in enumerate(canonical_classes):
        tp = tp_by_cls[cid]
        fp = fp_by_cls[cid]
        fn = fn_by_cls[cid]
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cname] = {
            "gt_boxes": tp + fn,
            "predictions": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if (tp + fn) > 0:
            p_vals.append(prec)
            r_vals.append(rec)
            f1_vals.append(f1)

    micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
    micro_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    return {
        "micro": {
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "precision": round(micro_p, 4),
            "recall": round(micro_r, 4),
            "f1": round(micro_f1, 4),
        },
        "macro": {
            "precision": round(float(np.mean(p_vals)) if p_vals else 0.0, 4),
            "recall": round(float(np.mean(r_vals)) if r_vals else 0.0, 4),
            "f1": round(float(np.mean(f1_vals)) if f1_vals else 0.0, 4),
        },
        "per_class": per_class,
        "diagnostics": {
            "person_fp_matching_unmapped_rider": person_fp_matching_rider,
        },
    }


def load_yolo_gt_boxes(label_path: Path, width: int, height: int) -> dict[str, np.ndarray]:
    """Load YOLO normalized .txt label file into pixel xyxy boxes and class IDs."""
    boxes: list[list[float]] = []
    clss: list[int] = []
    if label_path.is_file():
        for ln in label_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            cid = int(parts[0])
            cx, cy, nw, nh = [float(x) for x in parts[1:5]]
            x1 = (cx - nw / 2.0) * width
            y1 = (cy - nh / 2.0) * height
            x2 = (cx + nw / 2.0) * width
            y2 = (cy + nh / 2.0) * height
            boxes.append([x1, y1, x2, y2])
            clss.append(cid)
    return {
        "boxes": np.array(boxes, dtype=np.float32).reshape(-1, 4),
        "cls": np.array(clss, dtype=np.int64),
    }


def query_nvidia_smi_mib() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def run_yolo_predict_pass(
    model: Any,
    image_paths: list[Path],
    model_to_canonical: dict[int, int],
    imgsz: int,
    conf: float,
    nms_iou: float,
    max_det: int,
    device: str,
    batch_size: int = 16,
) -> list[dict[str, np.ndarray]]:
    """Run batched YOLO inference filtered to target classes and remap to canonical 0..5."""
    target_model_ids = sorted(model_to_canonical.keys())
    preds: list[dict[str, np.ndarray]] = []

    for start in range(0, len(image_paths), batch_size):
        batch_paths = [str(p) for p in image_paths[start : start + batch_size]]
        results = model.predict(
            source=batch_paths,
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            max_det=max_det,
            classes=target_model_ids,
            device=device,
            verbose=False,
        )
        for res in results:
            if res.boxes is None or len(res.boxes) == 0:
                preds.append(
                    {
                        "boxes": np.zeros((0, 4), dtype=np.float32),
                        "scores": np.zeros((0,), dtype=np.float32),
                        "cls": np.zeros((0,), dtype=np.int64),
                    }
                )
                continue
            xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            scores = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
            raw_cls = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
            mapped_cls = np.array([model_to_canonical[int(c)] for c in raw_cls], dtype=np.int64)
            preds.append({"boxes": xyxy, "scores": scores, "cls": mapped_cls})
    return preds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fair YOLO evaluator with class-ID mapping and split guardrails.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to YOLO .pt checkpoint.")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Prepared YOLO dataset root.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--allow-final-test",
        action="store_true",
        help="Required explicit confirmation to evaluate on the held-out final test split.",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Optional manifest_seed42.json for rider diagnostics.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON report path.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--map-conf", type=float, default=0.001)
    parser.add_argument("--map-nms-iou", type=float, default=0.6)
    parser.add_argument("--op-conf", type=float, default=0.4)
    parser.add_argument("--op-nms-iou", type=float, default=0.5)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=300)
    args = parser.parse_args(argv)

    if args.split == "test" and not args.allow_final_test:
        raise SystemExit(
            "[GUARDRAIL] Refusing to evaluate on held-out 'test' split without --allow-final-test. "
            "Use --split val during training/checkpoint selection."
        )

    weights_path = args.weights.resolve()
    ds_root = args.dataset_root.resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    img_dir = ds_root / "images" / args.split
    lbl_dir = ds_root / "labels" / args.split
    image_paths = sorted(img_dir.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No .jpg images found in {img_dir}")

    # Load GT boxes and optional unmapped rider boxes
    rider_by_stem: dict[str, np.ndarray] = {}
    manifest_sha256: str | None = None
    if args.manifest and args.manifest.is_file():
        m_bytes = args.manifest.read_bytes()
        manifest_sha256 = hashlib.sha256(m_bytes).hexdigest()
        m_doc = json.loads(m_bytes.decode("utf-8"))
        for rec in (m_doc.get("records") or {}).get(args.split) or []:
            rb = rec.get("unmapped_rider_boxes") or []
            rider_by_stem[rec["stem"]] = np.array(rb, dtype=np.float32).reshape(-1, 4)

    per_image_gts: list[dict[str, np.ndarray]] = []
    per_image_riders: list[np.ndarray] = []
    for p in image_paths:
        im = cv2.imread(str(p))
        if im is None:
            raise RuntimeError(f"Corrupted image in {args.split}: {p}")
        h, w = im.shape[:2]
        per_image_gts.append(load_yolo_gt_boxes(lbl_dir / f"{p.stem}.txt", width=w, height=h))
        per_image_riders.append(rider_by_stem.get(p.stem, np.zeros((0, 4), dtype=np.float32)))

    import torch
    import ultralytics
    from ultralytics import YOLO

    t0 = time.monotonic()
    baseline_mib = query_nvidia_smi_mib()
    peak_mib_holder = [baseline_mib or 0.0]
    stop_poll = threading.Event()

    def poll_gpu() -> None:
        while not stop_poll.is_set():
            v = query_nvidia_smi_mib()
            if v is not None and v > peak_mib_holder[0]:
                peak_mib_holder[0] = v
            time.sleep(0.25)

    poll_th = threading.Thread(target=poll_gpu, daemon=True)
    poll_th.start()

    try:
        if torch.cuda.is_available() and str(args.device) != "cpu":
            dev_idx = int(str(args.device).split(",")[0])
            torch.cuda.set_device(dev_idx)
            torch.cuda.init()
            _ = torch.empty(1, device=f"cuda:{dev_idx}")
            torch.cuda.reset_peak_memory_stats(dev_idx)

        model = YOLO(str(weights_path))
        model_names = {int(k): str(v) for k, v in model.names.items()}
        m2c = build_model_to_canonical_map(model_names)

        # Pass 1: Standard mAP evaluation (conf=0.001, NMS iou=0.6)
        t_map0 = time.monotonic()
        map_preds = run_yolo_predict_pass(
            model=model,
            image_paths=image_paths,
            model_to_canonical=m2c,
            imgsz=args.imgsz,
            conf=args.map_conf,
            nms_iou=args.map_nms_iou,
            max_det=args.max_det,
            device=str(args.device),
            batch_size=args.batch,
        )
        std_map = compute_standard_map_metrics(map_preds, per_image_gts)
        map_elapsed_s = round(time.monotonic() - t_map0, 3)

        # Pass 2: Operational threshold evaluation (conf=0.4, NMS iou=0.5, match IoU=0.5)
        t_op0 = time.monotonic()
        op_preds = run_yolo_predict_pass(
            model=model,
            image_paths=image_paths,
            model_to_canonical=m2c,
            imgsz=args.imgsz,
            conf=args.op_conf,
            nms_iou=args.op_nms_iou,
            max_det=args.max_det,
            device=str(args.device),
            batch_size=args.batch,
        )
        op_metrics = compute_operational_metrics(
            op_preds,
            per_image_gts,
            per_image_rider_boxes=per_image_riders,
            match_iou=args.match_iou,
        )
        op_elapsed_s = round(time.monotonic() - t_op0, 3)

        torch_alloc = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            if torch.cuda.is_available() and str(args.device) != "cpu"
            else 0.0
        )
        torch_res = (
            round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
            if torch.cuda.is_available() and str(args.device) != "cpu"
            else 0.0
        )
    finally:
        stop_poll.set()
        poll_th.join(timeout=2)

    stems_text = "\n".join(p.stem for p in image_paths) + "\n"
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_subset_note": (
            "BDD100K 2018 unified label release (bdd100k_labels.zip) 6-class stratified subset evaluation; "
            "not equivalent to the official BDD100K Detection 2020 benchmark."
        ),
        "ap_method": "coco_101_point_step_envelope_ultralytics_aligned",
        "split": args.split,
        "dataset_root": ds_root.as_posix(),
        "image_count": len(image_paths),
        "image_list_sha256": hashlib.sha256(stems_text.encode("utf-8")).hexdigest(),
        "manifest_path": args.manifest.as_posix() if args.manifest else None,
        "manifest_sha256": manifest_sha256,
        "weights": {
            "path": weights_path.as_posix(),
            "size_bytes": weights_path.stat().st_size,
            "sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
            "num_model_classes": len(model_names),
            "model_to_canonical_map": {
                str(mid): {"model_name": model_names[mid], "canonical_id": cid, "canonical_name": CANONICAL_CLASSES[cid]}
                for mid, cid in sorted(m2c.items())
            },
        },
        "eval_settings": {
            "canonical_classes": CANONICAL_CLASSES,
            "imgsz": args.imgsz,
            "device": str(args.device),
            "batch": args.batch,
            "standard_map": {"conf": args.map_conf, "nms_iou": args.map_nms_iou, "max_det": args.max_det},
            "operational": {"conf": args.op_conf, "nms_iou": args.op_nms_iou, "match_iou": args.match_iou},
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "ultralytics": ultralytics.__version__,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "timing": {
            "standard_map_pass_s": map_elapsed_s,
            "operational_pass_s": op_elapsed_s,
            "total_s": round(time.monotonic() - t0, 3),
        },
        "gpu": {
            "nvidia_smi_baseline_mib": baseline_mib,
            "nvidia_smi_peak_mib": peak_mib_holder[0],
            "torch_max_allocated_mib": torch_alloc,
            "torch_max_reserved_mib": torch_res,
        },
        "standard_map": std_map,
        "operational_conf_0_4": op_metrics,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "weights": weights_path.name,
                "split": args.split,
                "images": len(image_paths),
                "mAP50": std_map["mAP50"],
                "mAP50_95": std_map["mAP50_95"],
                "op_conf_0_4_micro": op_metrics["micro"],
                "op_conf_0_4_macro": op_metrics["macro"],
                "person_fp_matching_unmapped_rider": op_metrics["diagnostics"]["person_fp_matching_unmapped_rider"],
                "total_s": report["timing"]["total_s"],
                "peak_vram_mib": report["gpu"]["nvidia_smi_peak_mib"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
