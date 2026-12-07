#!/usr/bin/env python3
"""Compare Pretrained yolo11n.pt vs v1 best.pt vs v2 best.pt on val 1,000 and original val 250.

Guardrail:
  - Strictly operates on --split val ONLY. Held-out test 250 and test_v2 1,000 are NEVER touched.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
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
    0: (0, 215, 255),    # person
    1: (255, 144, 30),   # bicycle
    2: (80, 220, 80),    # car
    3: (255, 0, 255),    # motorcycle
    4: (0, 140, 255),    # bus
    5: (60, 60, 255),    # truck
}
EXPECTED_AP_METHOD = "coco_101_point_step_envelope_ultralytics_aligned"


def summarize_3models(pre: dict[str, Any], v1: dict[str, Any], v2: dict[str, Any]) -> dict[str, Any]:
    for name, d in (("pretrained", pre), ("v1", v1), ("v2", v2)):
        if d.get("split") != "val":
            raise RuntimeError(f"[GUARDRAIL] {name} report is not val split: {d.get('split')}")
        if d.get("ap_method") != EXPECTED_AP_METHOD:
            raise RuntimeError(f"{name} ap_method mismatch: {d.get('ap_method')}")

    def triplet(a: float | int, b: float | int, c: float | int) -> dict[str, Any]:
        return {
            "pretrained": a,
            "v1": b,
            "v2": c,
            "v2_vs_pre": round(c - a, 4) if isinstance(c, float) else c - a,
            "v2_vs_v1": round(c - b, 4) if isinstance(c, float) else c - b,
        }

    overall = {
        "image_count": pre["image_count"],
        "gt_boxes_total": sum(pre["operational_conf_0_4"]["per_class"][c]["gt_boxes"] for c in CANONICAL_CLASSES),
        "mAP50": triplet(pre["standard_map"]["mAP50"], v1["standard_map"]["mAP50"], v2["standard_map"]["mAP50"]),
        "mAP50_95": triplet(pre["standard_map"]["mAP50_95"], v1["standard_map"]["mAP50_95"], v2["standard_map"]["mAP50_95"]),
        "op_conf_0_4_micro": {
            k: triplet(
                pre["operational_conf_0_4"]["micro"][k],
                v1["operational_conf_0_4"]["micro"][k],
                v2["operational_conf_0_4"]["micro"][k],
            )
            for k in ("tp", "fp", "fn", "precision", "recall", "f1")
        },
        "op_conf_0_4_macro": {
            k: triplet(
                pre["operational_conf_0_4"]["macro"][k],
                v1["operational_conf_0_4"]["macro"][k],
                v2["operational_conf_0_4"]["macro"][k],
            )
            for k in ("precision", "recall", "f1")
        },
        "rider_diagnostic_not_subtracted_from_fp": triplet(
            pre["operational_conf_0_4"]["diagnostics"]["person_fp_matching_unmapped_rider"],
            v1["operational_conf_0_4"]["diagnostics"]["person_fp_matching_unmapped_rider"],
            v2["operational_conf_0_4"]["diagnostics"]["person_fp_matching_unmapped_rider"],
        ),
    }

    per_class: dict[str, Any] = {}
    for cname in CANONICAL_CLASSES:
        pm, v1m, v2m = (
            pre["standard_map"]["per_class"][cname],
            v1["standard_map"]["per_class"][cname],
            v2["standard_map"]["per_class"][cname],
        )
        po, v1o, v2o = (
            pre["operational_conf_0_4"]["per_class"][cname],
            v1["operational_conf_0_4"]["per_class"][cname],
            v2["operational_conf_0_4"]["per_class"][cname],
        )
        per_class[cname] = {
            "gt_boxes": pm["gt_boxes"],
            "ap50": triplet(pm["ap50"], v1m["ap50"], v2m["ap50"]),
            "ap50_95": triplet(pm["ap50_95"], v1m["ap50_95"], v2m["ap50_95"]),
            "op_conf_0_4": {
                k: triplet(po[k], v1o[k], v2o[k])
                for k in ("tp", "fp", "fn", "precision", "recall", "f1")
            },
        }
    return {"overall": overall, "per_class": per_class}


def write_3model_csvs(out_dir: Path, prefix: str, cmp_obj: dict[str, Any]) -> tuple[Path, Path]:
    ov_csv = out_dir / f"{prefix}_overall_3models.csv"
    ov = cmp_obj["overall"]
    with ov_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "pretrained", "v1_best", "v2_best", "v2_vs_pre", "v2_vs_v1"])
        items = [
            ("mAP50", ov["mAP50"]),
            ("mAP50_95", ov["mAP50_95"]),
            ("op_micro_tp", ov["op_conf_0_4_micro"]["tp"]),
            ("op_micro_fp", ov["op_conf_0_4_micro"]["fp"]),
            ("op_micro_fn", ov["op_conf_0_4_micro"]["fn"]),
            ("op_micro_precision", ov["op_conf_0_4_micro"]["precision"]),
            ("op_micro_recall", ov["op_conf_0_4_micro"]["recall"]),
            ("op_micro_f1", ov["op_conf_0_4_micro"]["f1"]),
            ("op_macro_precision", ov["op_conf_0_4_macro"]["precision"]),
            ("op_macro_recall", ov["op_conf_0_4_macro"]["recall"]),
            ("op_macro_f1", ov["op_conf_0_4_macro"]["f1"]),
            ("diagnostic_person_fp_matching_rider", ov["rider_diagnostic_not_subtracted_from_fp"]),
        ]
        for mname, d in items:
            w.writerow([mname, d["pretrained"], d["v1"], d["v2"], d["v2_vs_pre"], d["v2_vs_v1"]])

    pc_csv = out_dir / f"{prefix}_per_class_3models.csv"
    with pc_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "class", "gt_boxes",
            "ap50_pre", "ap50_v1", "ap50_v2", "ap50_v2_vs_v1",
            "ap50_95_pre", "ap50_95_v1", "ap50_95_v2", "ap50_95_v2_vs_v1",
            "p_pre", "p_v1", "p_v2",
            "r_pre", "r_v1", "r_v2",
            "f1_pre", "f1_v1", "f1_v2", "f1_v2_vs_v1",
            "tp_v2", "fp_v2", "fn_v2",
        ])
        for cname in CANONICAL_CLASSES:
            c = cmp_obj["per_class"][cname]
            op = c["op_conf_0_4"]
            w.writerow([
                cname, c["gt_boxes"],
                c["ap50"]["pretrained"], c["ap50"]["v1"], c["ap50"]["v2"], c["ap50"]["v2_vs_v1"],
                c["ap50_95"]["pretrained"], c["ap50_95"]["v1"], c["ap50_95"]["v2"], c["ap50_95"]["v2_vs_v1"],
                op["precision"]["pretrained"], op["precision"]["v1"], op["precision"]["v2"],
                op["recall"]["pretrained"], op["recall"]["v1"], op["recall"]["v2"],
                op["f1"]["pretrained"], op["f1"]["v1"], op["f1"]["v2"], op["f1"]["v2_vs_v1"],
                op["tp"]["v2"], op["fp"]["v2"], op["fn"]["v2"],
            ])
    return ov_csv, pc_csv


def compute_image_op_stats(pred: dict[str, np.ndarray], gt: dict[str, np.ndarray], match_iou: float = 0.5) -> dict[str, Any]:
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
    return {"gt": int(len(gt["boxes"])), "tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def predict_op_paths(
    weights_path: Path,
    image_paths: list[Path],
    imgsz: int,
    conf: float,
    nms_iou: float,
    max_det: int,
    device: str,
    batch_size: int = 16,
) -> list[dict[str, np.ndarray]]:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    model_names = {int(k): str(v) for k, v in model.names.items()}
    m2c = build_model_to_canonical_map(model_names)
    target_ids = sorted(m2c.keys())

    preds: list[dict[str, np.ndarray]] = []
    for start in range(0, len(image_paths), batch_size):
        batch = [str(p) for p in image_paths[start : start + batch_size]]
        results = model.predict(
            source=batch,
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            max_det=max_det,
            classes=target_ids,
            device=device,
            verbose=False,
        )
        for res in results:
            if res.boxes is None or len(res.boxes) == 0:
                preds.append({"boxes": np.zeros((0, 4), dtype=np.float32), "scores": np.zeros((0,), dtype=np.float32), "cls": np.zeros((0,), dtype=np.int64)})
            else:
                xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
                scores = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
                raw_cls = res.boxes.cls.detach().cpu().numpy().astype(np.int64)
                mapped_cls = np.array([m2c[int(c)] for c in raw_cls], dtype=np.int64)
                preds.append({"boxes": xyxy, "scores": scores, "cls": mapped_cls})

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds


def draw_panel(
    img_bgr: np.ndarray,
    boxes: np.ndarray,
    clss: np.ndarray,
    scores: np.ndarray | None,
    title: str,
    subtitle: str,
    panel_w: int = 480,
    panel_h: int = 270,
) -> np.ndarray:
    orig_h, orig_w = img_bgr.shape[:2]
    canvas = cv2.resize(img_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    sx, sy = panel_w / float(orig_w), panel_h / float(orig_h)
    for idx in range(len(boxes)):
        x1, y1, x2, y2 = boxes[idx]
        cid = int(clss[idx])
        color = CLASS_COLORS_BGR.get(cid, (200, 200, 200))
        p1 = (int(round(x1 * sx)), int(round(y1 * sy)))
        p2 = (int(round(x2 * sx)), int(round(y2 * sy)))
        cv2.rectangle(canvas, p1, p2, color, 2)
        cname = CANONICAL_CLASSES[cid] if 0 <= cid < len(CANONICAL_CLASSES) else str(cid)
        label = f"{cname} {scores[idx]:.2f}" if scores is not None else cname
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        ty = max(th + 4, p1[1] - 2)
        cv2.rectangle(canvas, (p1[0], ty - th - 4), (p1[0] + tw + 4, ty + 2), color, -1)
        cv2.putText(canvas, label, (p1[0] + 2, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    header = np.full((42, panel_w, 3), (28, 32, 38), dtype=np.uint8)
    cv2.putText(header, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(header, subtitle, (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 215, 235), 1, cv2.LINE_AA)
    return np.vstack([header, canvas])


def main() -> int:
    parser = argparse.ArgumentParser(description="3-model val comparison (pretrained vs v1 vs v2).")
    parser.add_argument("--dataset-v2-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval_v2")
    parser.add_argument("--val1000-pre", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval_v2" / "val1000_pretrained_yolo11n.json")
    parser.add_argument("--val1000-v1", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval_v2" / "val1000_v1_best.json")
    parser.add_argument("--val1000-v2", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval_v2" / "val1000_v2_best.json")
    parser.add_argument("--val250-pre", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval" / "val_v2_pretrained_yolo11n.json")
    parser.add_argument("--val250-v1", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval" / "val_v2_finetuned_50ep_best.json")
    parser.add_argument("--val250-v2", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval_v2" / "val250_v2_best.json")
    parser.add_argument("--weights-pre", type=Path, default=REPO_ROOT / "yolo11n.pt")
    parser.add_argument("--weights-v1", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "train_50ep_seed42" / "weights" / "best.pt")
    parser.add_argument("--weights-v2", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "train_v2_50ep_seed42" / "weights" / "best.pt")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    v1000_cmp = summarize_3models(
        json.loads(args.val1000_pre.read_text(encoding="utf-8")),
        json.loads(args.val1000_v1.read_text(encoding="utf-8")),
        json.loads(args.val1000_v2.read_text(encoding="utf-8")),
    )
    v250_cmp = summarize_3models(
        json.loads(args.val250_pre.read_text(encoding="utf-8")),
        json.loads(args.val250_v1.read_text(encoding="utf-8")),
        json.loads(args.val250_v2.read_text(encoding="utf-8")),
    )
    c1_ov, c1_pc = write_3model_csvs(out_dir, "val1000", v1000_cmp)
    c2_ov, c2_pc = write_3model_csvs(out_dir, "val250", v250_cmp)

    # Generate balanced 4-column visual examples on val 1,000 (v2 improved vs v1, v2 degraded vs v1)
    ds_root = args.dataset_v2_root.resolve()
    img_dir = ds_root / "images" / "val"
    lbl_dir = ds_root / "labels" / "val"
    image_paths = sorted(img_dir.glob("*.jpg"))
    gts = [load_yolo_gt_boxes(lbl_dir / f"{p.stem}.txt", width=1280, height=720) for p in image_paths]

    pre_preds = predict_op_paths(args.weights_pre.resolve(), image_paths, 640, 0.4, 0.5, 300, str(args.device))
    v1_preds = predict_op_paths(args.weights_v1.resolve(), image_paths, 640, 0.4, 0.5, 300, str(args.device))
    v2_preds = predict_op_paths(args.weights_v2.resolve(), image_paths, 640, 0.4, 0.5, 300, str(args.device))

    scored: list[dict[str, Any]] = []
    for idx, (p, gt, pp, p1, p2) in enumerate(zip(image_paths, gts, pre_preds, v1_preds, v2_preds)):
        sp = compute_image_op_stats(pp, gt)
        s1 = compute_image_op_stats(p1, gt)
        s2 = compute_image_op_stats(p2, gt)
        tp_d = s2["tp"] - s1["tp"]
        fp_d = s2["fp"] - s1["fp"]
        f1_d = round(s2["f1"] - s1["f1"], 4)
        net_gain = tp_d - fp_d
        scored.append({
            "idx": idx,
            "stem": p.stem,
            "gt_boxes": sp["gt"],
            "pretrained": sp,
            "v1": s1,
            "v2": s2,
            "v2_vs_v1_tp_delta": tp_d,
            "v2_vs_v1_fp_delta": fp_d,
            "v2_vs_v1_f1_delta": f1_d,
            "v2_vs_v1_net_box_gain": net_gain,
            "v2_vs_pre_f1_delta": round(s2["f1"] - sp["f1"], 4),
        })

    improved_sel = sorted(
        [r for r in scored if r["gt_boxes"] >= 3 and r["v2_vs_v1_net_box_gain"] > 0 and r["v2_vs_v1_f1_delta"] > 0],
        key=lambda r: (r["v2_vs_v1_net_box_gain"], r["v2_vs_v1_f1_delta"], r["v2_vs_v1_tp_delta"], r["stem"]),
        reverse=True,
    )[:3]
    used = {r["stem"] for r in improved_sel}
    degraded_sel = sorted(
        [r for r in scored if r["stem"] not in used and r["gt_boxes"] >= 2 and (r["v2_vs_v1_net_box_gain"] < 0 or r["v2_vs_v1_f1_delta"] < 0)],
        key=lambda r: (r["v2_vs_v1_net_box_gain"], r["v2_vs_v1_f1_delta"], -r["v2_vs_v1_fp_delta"], r["stem"]),
    )[:3]

    ex_dir = out_dir / "val_examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    saved_ex: dict[str, list[dict[str, Any]]] = {"v2_improved_vs_v1": [], "v2_degraded_vs_v1": []}
    for group_key, fname_prefix, items in (
        ("v2_improved_vs_v1", "v2_improved", improved_sel),
        ("v2_degraded_vs_v1", "v2_degraded", degraded_sel),
    ):
        for rank, item in enumerate(items, start=1):
            idx = item["idx"]
            im = cv2.imread(str(image_paths[idx]))
            gt, pp, p1, p2 = gts[idx], pre_preds[idx], v1_preds[idx], v2_preds[idx]
            sp, s1, s2 = item["pretrained"], item["v1"], item["v2"]
            panels = [
                draw_panel(im, gt["boxes"], gt["cls"], None, f"GT (val) | {item['stem']}", f"GT: {sp['gt']}"),
                draw_panel(im, pp["boxes"], pp["cls"], pp["scores"], "Pretrained yolo11n.pt", f"TP={sp['tp']} FP={sp['fp']} FN={sp['fn']} F1={sp['f1']:.3f}"),
                draw_panel(im, p1["boxes"], p1["cls"], p1["scores"], "v1 best.pt (1k)", f"TP={s1['tp']} FP={s1['fp']} FN={s1['fn']} F1={s1['f1']:.3f}"),
                draw_panel(im, p2["boxes"], p2["cls"], p2["scores"], "v2 best.pt (5k)", f"TP={s2['tp']} FP={s2['fp']} FN={s2['fn']} F1={s2['f1']:.3f} (vs v1 {item['v2_vs_v1_f1_delta']:+.3f})"),
            ]
            strip = np.hstack(panels)
            out_img = ex_dir / f"{fname_prefix}_{rank:02d}_{item['stem']}.jpg"
            cv2.imwrite(str(out_img), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            rec = dict(item)
            rec.pop("idx", None)
            rec["output_image"] = out_img.as_posix()
            saved_ex[group_key].append(rec)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "val_1000": v1000_cmp,
        "val_250_original": v250_cmp,
        "val_1000_per_image_f1_summary": {
            "v2_vs_v1": {
                "improved": sum(1 for r in scored if r["v2_vs_v1_f1_delta"] > 0),
                "degraded": sum(1 for r in scored if r["v2_vs_v1_f1_delta"] < 0),
                "unchanged": sum(1 for r in scored if r["v2_vs_v1_f1_delta"] == 0),
            },
            "v2_vs_pretrained": {
                "improved": sum(1 for r in scored if r["v2_vs_pre_f1_delta"] > 0),
                "degraded": sum(1 for r in scored if r["v2_vs_pre_f1_delta"] < 0),
                "unchanged": sum(1 for r in scored if r["v2_vs_pre_f1_delta"] == 0),
            },
        },
        "visual_examples": saved_ex,
        "csvs": {
            "val1000_overall": c1_ov.as_posix(),
            "val1000_per_class": c1_pc.as_posix(),
            "val250_overall": c2_ov.as_posix(),
            "val250_per_class": c2_pc.as_posix(),
        },
    }
    out_json = out_dir / "val_3model_comparison.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out_json": out_json.as_posix(),
        "val1000_mAP50": v1000_cmp["overall"]["mAP50"],
        "val1000_mAP50_95": v1000_cmp["overall"]["mAP50_95"],
        "val1000_micro_f1": v1000_cmp["overall"]["op_conf_0_4_micro"]["f1"],
        "val1000_macro_f1": v1000_cmp["overall"]["op_conf_0_4_macro"]["f1"],
        "val250_mAP50": v250_cmp["overall"]["mAP50"],
        "val250_mAP50_95": v250_cmp["overall"]["mAP50_95"],
        "val250_micro_f1": v250_cmp["overall"]["op_conf_0_4_micro"]["f1"],
        "per_image_summary": report["val_1000_per_image_f1_summary"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
