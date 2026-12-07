#!/usr/bin/env python3
"""Compare pretrained yolo11n.pt vs fine-tuned best.pt on the val split (250 images).

Outputs:
  1. Comprehensive comparison JSON (overall & per-class mAP50, mAP50-95, conf=0.4
     Precision/Recall/F1/TP/FP/FN, deltas, improved/degraded class lists, rider
     diagnostic without FP subtraction, and fair inference speed benchmark).
  2. 3 improved + 3 degraded 3-column visual comparison images:
     [GT] | [yolo11n.pt conf=0.4] | [best.pt conf=0.4]

Guardrail:
  - Operates strictly on --split val. Held-out test split is never touched.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from eval_yolo_drive import (  # noqa: E402
    CANONICAL_CLASSES,
    build_model_to_canonical_map,
    load_yolo_gt_boxes,
    match_predictions_to_gt_multi_iou,
)

CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (0, 215, 255),    # person: gold/yellow
    1: (255, 144, 30),   # bicycle: dodger blue
    2: (80, 220, 80),    # car: green
    3: (255, 0, 255),    # motorcycle: magenta
    4: (0, 140, 255),    # bus: orange
    5: (60, 60, 255),    # truck: red
}


def compute_image_op_stats(
    pred: dict[str, np.ndarray],
    gt: dict[str, np.ndarray],
    match_iou: float = 0.5,
) -> dict[str, Any]:
    thr = np.array([match_iou], dtype=np.float32)
    correct = match_predictions_to_gt_multi_iou(
        pred["boxes"], pred["scores"], pred["cls"], gt["boxes"], gt["cls"], iou_thresholds=thr
    )
    matched = correct[:, 0] if len(pred["boxes"]) > 0 else np.zeros((0,), dtype=bool)
    tp = int(np.sum(matched))
    fp = int(len(pred["boxes"]) - tp)
    fn = int(len(gt["boxes"]) - tp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(gt["boxes"]) == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if len(pred["boxes"]) == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "gt": int(len(gt["boxes"])),
        "pred": int(len(pred["boxes"])),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def draw_panel(
    img_bgr: np.ndarray,
    boxes: np.ndarray,
    clss: np.ndarray,
    scores: np.ndarray | None,
    title: str,
    subtitle: str,
    panel_w: int = 640,
    panel_h: int = 360,
) -> np.ndarray:
    orig_h, orig_w = img_bgr.shape[:2]
    canvas = cv2.resize(img_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    sx = panel_w / float(orig_w)
    sy = panel_h / float(orig_h)

    for idx in range(len(boxes)):
        x1, y1, x2, y2 = boxes[idx]
        cid = int(clss[idx])
        color = CLASS_COLORS_BGR.get(cid, (200, 200, 200))
        p1 = (int(round(x1 * sx)), int(round(y1 * sy)))
        p2 = (int(round(x2 * sx)), int(round(y2 * sy)))
        cv2.rectangle(canvas, p1, p2, color, 2)
        cname = CANONICAL_CLASSES[cid] if 0 <= cid < len(CANONICAL_CLASSES) else str(cid)
        label = f"{cname} {scores[idx]:.2f}" if scores is not None else cname
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(th + 4, p1[1] - 2)
        cv2.rectangle(canvas, (p1[0], ty - th - 4), (p1[0] + tw + 4, ty + 2), color, -1)
        cv2.putText(canvas, label, (p1[0] + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

    header_h = 44
    header = np.full((header_h, panel_w, 3), (28, 32, 38), dtype=np.uint8)
    cv2.putText(header, title, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(header, subtitle, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 215, 235), 1, cv2.LINE_AA)
    return np.vstack([header, canvas])


def benchmark_and_predict_model(
    weights_path: Path,
    images_bgr: list[np.ndarray],
    imgsz: int,
    conf: float,
    nms_iou: float,
    device: str,
    warmup_iters: int = 5,
    batch_size: int = 16,
) -> tuple[dict[str, Any], list[dict[str, np.ndarray]]]:
    import torch
    from ultralytics import YOLO

    use_cuda = torch.cuda.is_available() and str(device) != "cpu"
    if use_cuda:
        torch.cuda.synchronize()
    t_load0 = time.perf_counter()
    model = YOLO(str(weights_path))
    model_names = {int(k): str(v) for k, v in model.names.items()}
    m2c = build_model_to_canonical_map(model_names)
    target_ids = sorted(m2c.keys())
    # Trigger model move to GPU with 1 dummy forward? Keep pure load separate from warmup.
    if use_cuda:
        model.to(f"cuda:{int(str(device).split(',')[0])}")
        torch.cuda.synchronize()
    model_load_s = round(time.perf_counter() - t_load0, 4)

    n_imgs = len(images_bgr)

    # Warmup batch=1
    for i in range(min(warmup_iters, n_imgs)):
        _ = model.predict(
            source=images_bgr[i],
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            classes=target_ids,
            device=device,
            verbose=False,
        )
    if use_cuda:
        torch.cuda.synchronize()

    # Timed batch=1 across all 250 val images
    t_b1_0 = time.perf_counter()
    for img in images_bgr:
        _ = model.predict(
            source=img,
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            classes=target_ids,
            device=device,
            verbose=False,
        )
    if use_cuda:
        torch.cuda.synchronize()
    b1_total_s = time.perf_counter() - t_b1_0

    # Warmup batch=16
    first_batch = images_bgr[: min(batch_size, n_imgs)]
    for _ in range(min(warmup_iters, 3)):
        _ = model.predict(
            source=first_batch,
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            classes=target_ids,
            device=device,
            verbose=False,
        )
    if use_cuda:
        torch.cuda.synchronize()

    # Timed batch=16 across all 250 val images (also collect predictions for visual comparison)
    preds: list[dict[str, np.ndarray]] = []
    t_b16_0 = time.perf_counter()
    for start in range(0, n_imgs, batch_size):
        batch = images_bgr[start : start + batch_size]
        results = model.predict(
            source=batch,
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            classes=target_ids,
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
            else:
                xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                scores = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
                raw_cls = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
                mapped_cls = np.array([m2c[int(c)] for c in raw_cls], dtype=np.int64)
                preds.append({"boxes": xyxy, "scores": scores, "cls": mapped_cls})
    if use_cuda:
        torch.cuda.synchronize()
    b16_total_s = time.perf_counter() - t_b16_0

    del model
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    speed = {
        "weights": weights_path.as_posix(),
        "num_model_classes": len(model_names),
        "images_evaluated": n_imgs,
        "image_resolution": f"{images_bgr[0].shape[1]}x{images_bgr[0].shape[0]}",
        "imgsz": imgsz,
        "conf": conf,
        "nms_iou": nms_iou,
        "warmup_iters_b1": warmup_iters,
        "model_load_s": model_load_s,
        "batch_1": {
            "total_s": round(b1_total_s, 4),
            "ms_per_image": round((b1_total_s / n_imgs) * 1000.0, 3),
            "fps": round(n_imgs / b1_total_s, 2),
        },
        "batch_16": {
            "total_s": round(b16_total_s, 4),
            "ms_per_image": round((b16_total_s / n_imgs) * 1000.0, 3),
            "fps": round(n_imgs / b16_total_s, 2),
        },
    }
    return speed, preds


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare pretrained vs fine-tuned YOLO on val split.")
    parser.add_argument("--pretrained-eval", type=Path, required=True)
    parser.add_argument("--finetuned-eval", type=Path, required=True)
    parser.add_argument("--pretrained-weights", type=Path, default=REPO_ROOT / "yolo11n.pt")
    parser.add_argument("--finetuned-weights", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--examples-dir", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    pre_eval = json.loads(args.pretrained_eval.read_text(encoding="utf-8"))
    ft_eval = json.loads(args.finetuned_eval.read_text(encoding="utf-8"))

    if pre_eval.get("split") != "val" or ft_eval.get("split") != "val":
        raise SystemExit("[GUARDRAIL] compare_yolo_val.py only accepts --split val evaluation reports.")

    ds_root = args.dataset_root.resolve()
    img_dir = ds_root / "images" / "val"
    lbl_dir = ds_root / "labels" / "val"
    image_paths = sorted(img_dir.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No .jpg files in {img_dir}")

    # Pre-load all 250 val images into RAM for unbiased speed comparison & visualization
    images_bgr: list[np.ndarray] = []
    per_image_gts: list[dict[str, np.ndarray]] = []
    for p in image_paths:
        im = cv2.imread(str(p))
        if im is None:
            raise RuntimeError(f"Failed to read {p}")
        h, w = im.shape[:2]
        images_bgr.append(im)
        per_image_gts.append(load_yolo_gt_boxes(lbl_dir / f"{p.stem}.txt", width=w, height=h))

    # 1. Metric comparison from eval_yolo_drive.py JSONs
    overall_cmp = {
        "mAP50": {
            "pretrained": pre_eval["standard_map"]["mAP50"],
            "finetuned": ft_eval["standard_map"]["mAP50"],
            "delta": round(ft_eval["standard_map"]["mAP50"] - pre_eval["standard_map"]["mAP50"], 4),
        },
        "mAP50_95": {
            "pretrained": pre_eval["standard_map"]["mAP50_95"],
            "finetuned": ft_eval["standard_map"]["mAP50_95"],
            "delta": round(ft_eval["standard_map"]["mAP50_95"] - pre_eval["standard_map"]["mAP50_95"], 4),
        },
        "op_conf_0_4_micro": {
            k: {
                "pretrained": pre_eval["operational_conf_0_4"]["micro"][k],
                "finetuned": ft_eval["operational_conf_0_4"]["micro"][k],
                "delta": round(
                    ft_eval["operational_conf_0_4"]["micro"][k] - pre_eval["operational_conf_0_4"]["micro"][k], 4
                ),
            }
            for k in ("tp", "fp", "fn", "precision", "recall", "f1")
        },
        "op_conf_0_4_macro": {
            k: {
                "pretrained": pre_eval["operational_conf_0_4"]["macro"][k],
                "finetuned": ft_eval["operational_conf_0_4"]["macro"][k],
                "delta": round(
                    ft_eval["operational_conf_0_4"]["macro"][k] - pre_eval["operational_conf_0_4"]["macro"][k], 4
                ),
            }
            for k in ("precision", "recall", "f1")
        },
        "rider_diagnostic_not_subtracted_from_fp": {
            "pretrained_person_fp_matching_rider": pre_eval["operational_conf_0_4"]["diagnostics"][
                "person_fp_matching_unmapped_rider"
            ],
            "finetuned_person_fp_matching_rider": ft_eval["operational_conf_0_4"]["diagnostics"][
                "person_fp_matching_unmapped_rider"
            ],
        },
    }

    per_class_cmp: dict[str, Any] = {}
    improved_map, degraded_map = [], []
    improved_f1, degraded_f1 = [], []
    for cname in CANONICAL_CLASSES:
        pm = pre_eval["standard_map"]["per_class"][cname]
        fm = ft_eval["standard_map"]["per_class"][cname]
        po = pre_eval["operational_conf_0_4"]["per_class"][cname]
        fo = ft_eval["operational_conf_0_4"]["per_class"][cname]

        d_ap50 = round(fm["ap50"] - pm["ap50"], 4)
        d_ap50_95 = round(fm["ap50_95"] - pm["ap50_95"], 4)
        d_f1 = round(fo["f1"] - po["f1"], 4)

        if d_ap50_95 >= 0:
            improved_map.append(cname)
        else:
            degraded_map.append(cname)
        if d_f1 >= 0:
            improved_f1.append(cname)
        else:
            degraded_f1.append(cname)

        per_class_cmp[cname] = {
            "gt_boxes": pm["gt_boxes"],
            "ap50": {"pretrained": pm["ap50"], "finetuned": fm["ap50"], "delta": d_ap50},
            "ap50_95": {"pretrained": pm["ap50_95"], "finetuned": fm["ap50_95"], "delta": d_ap50_95},
            "op_conf_0_4": {
                "pretrained": po,
                "finetuned": fo,
                "delta": {
                    "tp": fo["tp"] - po["tp"],
                    "fp": fo["fp"] - po["fp"],
                    "fn": fo["fn"] - po["fn"],
                    "precision": round(fo["precision"] - po["precision"], 4),
                    "recall": round(fo["recall"] - po["recall"], 4),
                    "f1": d_f1,
                },
            },
        }

    # 2. Fair speed benchmark & per-image predictions at conf=0.4
    pre_speed, pre_preds = benchmark_and_predict_model(
        weights_path=args.pretrained_weights.resolve(),
        images_bgr=images_bgr,
        imgsz=args.imgsz,
        conf=args.conf,
        nms_iou=args.nms_iou,
        device=str(args.device),
        warmup_iters=args.warmup,
    )
    ft_speed, ft_preds = benchmark_and_predict_model(
        weights_path=args.finetuned_weights.resolve(),
        images_bgr=images_bgr,
        imgsz=args.imgsz,
        conf=args.conf,
        nms_iou=args.nms_iou,
        device=str(args.device),
        warmup_iters=args.warmup,
    )

    # 3. Select 3 improved & 3 degraded visual examples on val
    scored_images: list[dict[str, Any]] = []
    for idx, (p, gt, pp, fp) in enumerate(zip(image_paths, per_image_gts, pre_preds, ft_preds)):
        ps = compute_image_op_stats(pp, gt, match_iou=args.match_iou)
        fs = compute_image_op_stats(fp, gt, match_iou=args.match_iou)
        tp_delta = fs["tp"] - ps["tp"]
        fp_delta = fs["fp"] - ps["fp"]
        f1_delta = round(fs["f1"] - ps["f1"], 4)
        # Net detection gain: +1 per extra TP, -1 per extra FP
        net_box_gain = tp_delta - fp_delta
        scored_images.append(
            {
                "idx": idx,
                "stem": p.stem,
                "image": p.name,
                "gt_boxes": ps["gt"],
                "pretrained": ps,
                "finetuned": fs,
                "tp_delta": tp_delta,
                "fp_delta": fp_delta,
                "f1_delta": f1_delta,
                "net_box_gain": net_box_gain,
            }
        )

    # Prefer images with >= 3 GT boxes for visually clear improved/degraded comparisons
    improved_candidates = sorted(
        [r for r in scored_images if r["gt_boxes"] >= 3 and (r["f1_delta"] > 0 or r["net_box_gain"] > 0)],
        key=lambda r: (r["net_box_gain"], r["f1_delta"], r["tp_delta"]),
        reverse=True,
    )
    degraded_candidates = sorted(
        [r for r in scored_images if r["gt_boxes"] >= 2 and (r["f1_delta"] < 0 or r["net_box_gain"] < 0)],
        key=lambda r: (r["net_box_gain"], r["f1_delta"], -r["fp_delta"]),
    )

    selected_improved = improved_candidates[:3]
    used_stems = {r["stem"] for r in selected_improved}
    selected_degraded = [r for r in degraded_candidates if r["stem"] not in used_stems][:3]

    args.examples_dir.mkdir(parents=True, exist_ok=True)
    saved_examples: dict[str, list[dict[str, Any]]] = {"improved": [], "degraded": []}

    for group_name, items in (("improved", selected_improved), ("degraded", selected_degraded)):
        for rank, item in enumerate(items, start=1):
            idx = item["idx"]
            img = images_bgr[idx]
            gt = per_image_gts[idx]
            pp = pre_preds[idx]
            fp = ft_preds[idx]
            ps = item["pretrained"]
            fs = item["finetuned"]

            p_gt = draw_panel(
                img,
                gt["boxes"],
                gt["cls"],
                None,
                title=f"GT | {item['stem']}",
                subtitle=f"GT boxes: {ps['gt']}",
            )
            p_pre = draw_panel(
                img,
                pp["boxes"],
                pp["cls"],
                pp["scores"],
                title="Pretrained yolo11n.pt (conf=0.4)",
                subtitle=f"TP={ps['tp']} FP={ps['fp']} FN={ps['fn']} F1={ps['f1']:.3f}",
            )
            p_ft = draw_panel(
                img,
                fp["boxes"],
                fp["cls"],
                fp["scores"],
                title="Fine-tuned best.pt (conf=0.4)",
                subtitle=f"TP={fs['tp']} FP={fs['fp']} FN={fs['fn']} F1={fs['f1']:.3f} (dF1={item['f1_delta']:+.3f})",
            )
            strip = np.hstack([p_gt, p_pre, p_ft])
            out_img = args.examples_dir / f"{group_name}_{rank:02d}_{item['stem']}.jpg"
            cv2.imwrite(str(out_img), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            entry = dict(item)
            entry.pop("idx", None)
            entry["output_image"] = out_img.as_posix()
            saved_examples[group_name].append(entry)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": "val",
        "image_count": len(image_paths),
        "dataset_subset_note": (
            "BDD100K 2018 unified label release 6-class stratified val subset (250 images). "
            "Held-out test split (250 images) was NOT evaluated."
        ),
        "overall": overall_cmp,
        "per_class": per_class_cmp,
        "class_change_summary": {
            "improved_by_ap50_95": improved_map,
            "degraded_by_ap50_95": degraded_map,
            "improved_by_op_f1": improved_f1,
            "degraded_by_op_f1": degraded_f1,
        },
        "inference_speed_benchmark": {
            "note": "All 250 val images pre-loaded in RAM to eliminate disk cache bias; model_load_s separated from warmed-up CUDA-synchronized inference.",
            "pretrained_yolo11n": pre_speed,
            "finetuned_50ep_best": ft_speed,
        },
        "visual_examples": saved_examples,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out_json": args.out_json.as_posix(),
                "overall_mAP50": overall_cmp["mAP50"],
                "overall_mAP50_95": overall_cmp["mAP50_95"],
                "class_change_summary": report["class_change_summary"],
                "speed_b1_ms": {
                    "pretrained": pre_speed["batch_1"]["ms_per_image"],
                    "finetuned": ft_speed["batch_1"]["ms_per_image"],
                },
                "speed_b16_ms": {
                    "pretrained": pre_speed["batch_16"]["ms_per_image"],
                    "finetuned": ft_speed["batch_16"]["ms_per_image"],
                },
                "examples_saved": {
                    "improved": [e["output_image"] for e in saved_examples["improved"]],
                    "degraded": [e["output_image"] for e in saved_examples["degraded"]],
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
