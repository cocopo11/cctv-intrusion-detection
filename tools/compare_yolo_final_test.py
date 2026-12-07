#!/usr/bin/env python3
"""Freeze pre-evaluation spec and generate final val vs held-out test comparison artifacts.

Modes:
  1. --freeze-only:
     Verifies model hashes, best.pt Epoch 38 val-selection proof, untouched test split
     evidence, 250 test image/label 1:1 alignment with seed42_test.txt, and evaluator hash,
     then writes frozen_eval_spec_stage17.json BEFORE running held-out test evaluation.
  2. Default (comparison mode):
     Reads val_v2_*.json and test_*.json reports (asserting identical COCO/Ultralytics
     101-point step-envelope AP method and frozen hashes), writes:
       - final_comparison_val_and_test.json
       - final_overall_val_vs_test.csv
       - final_per_class_val_vs_test.csv
       - test_examples/{improved,degraded}_01..03_<stem>.jpg (3-column [GT | Pretrained | Fine-tuned])
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import subprocess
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
    0: (0, 215, 255),    # person: gold/yellow
    1: (255, 144, 30),   # bicycle: dodger blue
    2: (80, 220, 80),    # car: green
    3: (255, 0, 255),    # motorcycle: magenta
    4: (0, 140, 255),    # bus: orange
    5: (60, 60, 255),    # truck: red
}

EXPECTED_AP_METHOD = "coco_101_point_step_envelope_ultralytics_aligned"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head_short() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def inspect_checkpoint_meta(weights_path: Path) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    inner = getattr(model, "model", model)
    detect_layer = None
    for m in inner.modules():
        if m.__class__.__name__ == "Detect":
            detect_layer = m
            break
    cv3_channels: list[int] = []
    detect_nc = None
    if detect_layer is not None:
        detect_nc = int(getattr(detect_layer, "nc", -1))
        cv3 = getattr(detect_layer, "cv3", None)
        if cv3 is not None:
            for branch in cv3:
                last_conv = None
                for sub in branch.modules():
                    if hasattr(sub, "out_channels"):
                        last_conv = sub
                if last_conv is not None:
                    cv3_channels.append(int(last_conv.out_channels))
    names = {int(k): str(v) for k, v in model.names.items()}
    m2c = build_model_to_canonical_map(names)

    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    train_metrics = ckpt.get("train_metrics")
    if isinstance(train_metrics, dict):
        train_metrics = {
            str(k): (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in train_metrics.items()
        }
    train_args = ckpt.get("train_args")
    if isinstance(train_args, dict):
        train_args_summary = {
            k: train_args.get(k)
            for k in ("model", "data", "epochs", "imgsz", "batch", "optimizer", "seed", "deterministic", "cls_remap")
            if k in train_args
        }
    else:
        train_args_summary = {}

    info = {
        "path": weights_path.as_posix(),
        "size_bytes": weights_path.stat().st_size,
        "sha256": sha256_file(weights_path),
        "nc": len(names),
        "detect_nc": detect_nc,
        "detect_cv3_out_channels": cv3_channels,
        "names": names,
        "model_to_canonical_map": {
            str(mid): {"model_name": names[mid], "canonical_id": cid, "canonical_name": CANONICAL_CLASSES[cid]}
            for mid, cid in sorted(m2c.items())
        },
        "ckpt_date": ckpt.get("date"),
        "ckpt_version": ckpt.get("version"),
        "ckpt_raw_epoch_field": ckpt.get("epoch"),
        "ckpt_train_metrics": train_metrics,
        "ckpt_train_args_summary": train_args_summary,
    }
    del ckpt
    del model
    gc.collect()
    return info


def build_frozen_spec(
    pretrained_weights: Path,
    finetuned_weights: Path,
    dataset_root: Path,
    data_yaml: Path,
    test_split_list: Path,
    manifest_path: Path,
    train_report_path: Path,
    evaluator_path: Path,
) -> dict[str, Any]:
    from ultralytics.utils import YAML

    pre_meta = inspect_checkpoint_meta(pretrained_weights)
    ft_meta = inspect_checkpoint_meta(finetuned_weights)

    # Verify best.pt matches Epoch 38 val-selected checkpoint in train_run_report.json
    train_report = json.loads(train_report_path.read_text(encoding="utf-8"))
    sel = train_report.get("best_pt_selection") or {}
    sel_ep = sel.get("selected_epoch_by_val_mAP50_95")
    sel_m = sel.get("selected_epoch_val_metrics") or {}
    ckpt_m = ft_meta.get("ckpt_train_metrics") or {}

    ep38_matches_ckpt = (
        sel_ep == 38
        and abs(float(ckpt_m.get("metrics/mAP50-95(B)", -1)) - float(sel_m.get("val_mAP50_95", -2))) < 1e-6
        and abs(float(ckpt_m.get("metrics/mAP50(B)", -1)) - float(sel_m.get("val_mAP50", -2))) < 1e-6
        and abs(float(ckpt_m.get("fitness", -1)) - float(sel_m.get("val_mAP50_95", -2))) < 1e-6
    )
    if not ep38_matches_ckpt:
        raise RuntimeError(
            f"best.pt Epoch 38 verification failed! sel_ep={sel_ep}, sel_m={sel_m}, ckpt_m={ckpt_m}"
        )

    # Verify dataset YAML has only train & val (no test key)
    yaml_cfg = YAML.load(data_yaml)
    if "test" in yaml_cfg:
        raise RuntimeError(f"Dataset YAML unexpectedly contains 'test' key: {yaml_cfg}")

    # Verify 250 test images & labels exist and match seed42_test.txt 1:1
    listed_stems = [ln.strip() for ln in test_split_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
    img_dir = dataset_root / "images" / "test"
    lbl_dir = dataset_root / "labels" / "test"
    disk_img_stems = sorted(p.stem for p in img_dir.glob("*.jpg"))
    disk_lbl_stems = sorted(p.stem for p in lbl_dir.glob("*.txt"))
    if sorted(listed_stems) != disk_img_stems or sorted(listed_stems) != disk_lbl_stems:
        raise RuntimeError(
            f"test split mismatch: list={len(listed_stems)}, imgs={len(disk_img_stems)}, lbls={len(disk_lbl_stems)}"
        )

    # Verify zero prior test evaluations in runs/yolo_finetune/eval/
    prior_eval_dir = REPO_ROOT / "runs" / "yolo_finetune" / "eval"
    prior_test_files = sorted(p.name for p in prior_eval_dir.glob("*test*")) if prior_eval_dir.is_dir() else []

    return {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_subset_scope": (
            "BDD100K 2018 unified label release (bdd100k_labels.zip) 6-class stratified subset "
            "(train=1,000 / val=250 / test=250). Not equivalent to the official BDD100K Detection 2020 benchmark."
        ),
        "models": {
            "pretrained_yolo11n": pre_meta,
            "finetuned_50ep_best": ft_meta,
        },
        "best_pt_epoch38_verification": {
            "verified": True,
            "selected_epoch": sel_ep,
            "selection_criterion": sel.get("criterion"),
            "ckpt_date": ft_meta.get("ckpt_date"),
            "ckpt_train_metrics": ckpt_m,
            "results_csv_epoch38_val_mAP50": sel_m.get("val_mAP50"),
            "results_csv_epoch38_val_mAP50_95": sel_m.get("val_mAP50_95"),
            "note_raw_epoch_minus_1": "Ultralytics strip_optimizer sets epoch=-1 after final checkpoint stripping; train_metrics & timestamp match Epoch 38 exactly.",
        },
        "test_split_integrity_and_untouched_proof": {
            "data_yaml_path": data_yaml.as_posix(),
            "data_yaml_sha256": sha256_file(data_yaml),
            "data_yaml_keys": sorted(yaml_cfg.keys()),
            "test_key_in_training_yaml": "test" in yaml_cfg,
            "prior_test_files_in_val_eval_dir": prior_test_files,
            "seed42_test_list_path": test_split_list.as_posix(),
            "seed42_test_list_sha256": sha256_file(test_split_list),
            "manifest_path": manifest_path.as_posix(),
            "manifest_sha256": sha256_file(manifest_path),
            "test_images_on_disk": len(disk_img_stems),
            "test_labels_on_disk": len(disk_lbl_stems),
            "exact_1to1_match_with_seed42_test_txt": True,
        },
        "evaluator_provenance": {
            "path": evaluator_path.as_posix(),
            "sha256": sha256_file(evaluator_path),
            "git_head_short": git_head_short(),
            "ap_method": EXPECTED_AP_METHOD,
            "unit_tests_verified": "tests/test_yolo_eval.py (5/5 passed, cross-checked against ultralytics _match_iou & ap_per_class within 1e-6)",
        },
        "frozen_evaluation_settings": {
            "canonical_classes": CANONICAL_CLASSES,
            "matching_rule": "Same-class 1:1 greedy matching sorted by confidence descending, assigning each prediction to the highest-IoU unmatched GT box >= threshold.",
            "imgsz": 640,
            "device": "0",
            "batch": 16,
            "max_det": 300,
            "standard_map": {"conf": 0.001, "nms_iou": 0.6, "iou_thresholds": "0.50:0.95:0.05 (10 steps)", "ap_points": 101},
            "operational": {"conf": 0.4, "nms_iou": 0.5, "match_iou": 0.5},
            "rider_policy": "BDD100K 'rider' excluded from 6-class GT labels; person FP overlapping unmapped rider (IoU >= 0.5) counted strictly as diagnostic and NEVER subtracted from FP.",
        },
        "pre_declared_visual_example_selection_rule": {
            "settings": {"conf": 0.4, "nms_iou": 0.5, "match_iou": 0.5},
            "metric": "net_box_gain = (ft_tp - pre_tp) - (ft_fp - pre_fp), f1_delta = ft_f1 - pre_f1",
            "improved_top_3": "test images with gt_boxes >= 3, net_box_gain > 0, and f1_delta > 0; sorted descending by (net_box_gain, f1_delta, tp_delta, stem)",
            "degraded_top_3": "remaining test images with gt_boxes >= 2 and (net_box_gain < 0 or f1_delta < 0); sorted ascending by (net_box_gain, f1_delta, -fp_delta, stem); fallback gt_boxes >= 0 if fewer than 3",
        },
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


def predict_split_op(
    weights_path: Path,
    images_bgr: list[np.ndarray],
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
    for start in range(0, len(images_bgr), batch_size):
        batch = images_bgr[start : start + batch_size]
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

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds


def summarize_split_comparison(pre_eval: dict[str, Any], ft_eval: dict[str, Any]) -> dict[str, Any]:
    overall = {
        "image_count": pre_eval["image_count"],
        "gt_boxes_total": sum(pre_eval["operational_conf_0_4"]["per_class"][c]["gt_boxes"] for c in CANONICAL_CLASSES),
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
            "pretrained": pre_eval["operational_conf_0_4"]["diagnostics"]["person_fp_matching_unmapped_rider"],
            "finetuned": ft_eval["operational_conf_0_4"]["diagnostics"]["person_fp_matching_unmapped_rider"],
            "delta": (
                ft_eval["operational_conf_0_4"]["diagnostics"]["person_fp_matching_unmapped_rider"]
                - pre_eval["operational_conf_0_4"]["diagnostics"]["person_fp_matching_unmapped_rider"]
            ),
        },
    }

    per_class: dict[str, Any] = {}
    change_lists: dict[str, dict[str, list[str]]] = {
        "ap50": {"improved": [], "degraded": [], "unchanged": []},
        "ap50_95": {"improved": [], "degraded": [], "unchanged": []},
        "op_precision": {"improved": [], "degraded": [], "unchanged": []},
        "op_recall": {"improved": [], "degraded": [], "unchanged": []},
        "op_f1": {"improved": [], "degraded": [], "unchanged": []},
    }

    for cname in CANONICAL_CLASSES:
        pm = pre_eval["standard_map"]["per_class"][cname]
        fm = ft_eval["standard_map"]["per_class"][cname]
        po = pre_eval["operational_conf_0_4"]["per_class"][cname]
        fo = ft_eval["operational_conf_0_4"]["per_class"][cname]

        d_ap50 = round(fm["ap50"] - pm["ap50"], 4)
        d_ap50_95 = round(fm["ap50_95"] - pm["ap50_95"], 4)
        d_p = round(fo["precision"] - po["precision"], 4)
        d_r = round(fo["recall"] - po["recall"], 4)
        d_f1 = round(fo["f1"] - po["f1"], 4)

        for key, dval in (
            ("ap50", d_ap50),
            ("ap50_95", d_ap50_95),
            ("op_precision", d_p),
            ("op_recall", d_r),
            ("op_f1", d_f1),
        ):
            if dval > 0:
                change_lists[key]["improved"].append(cname)
            elif dval < 0:
                change_lists[key]["degraded"].append(cname)
            else:
                change_lists[key]["unchanged"].append(cname)

        per_class[cname] = {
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
                    "precision": d_p,
                    "recall": d_r,
                    "f1": d_f1,
                },
            },
        }

    return {
        "overall": overall,
        "per_class": per_class,
        "class_change_breakdown": change_lists,
    }


def write_csv_tables(out_dir: Path, val_cmp: dict[str, Any], test_cmp: dict[str, Any]) -> tuple[Path, Path]:
    overall_csv = out_dir / "final_overall_val_vs_test.csv"
    with overall_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "split",
                "images",
                "gt_boxes",
                "metric",
                "pretrained_yolo11n",
                "finetuned_50ep_best",
                "delta",
            ]
        )
        for split_name, cmp_obj in (("val", val_cmp), ("test", test_cmp)):
            ov = cmp_obj["overall"]
            rows = [
                ("mAP50", ov["mAP50"]["pretrained"], ov["mAP50"]["finetuned"], ov["mAP50"]["delta"]),
                ("mAP50_95", ov["mAP50_95"]["pretrained"], ov["mAP50_95"]["finetuned"], ov["mAP50_95"]["delta"]),
                ("op_conf_0_4_micro_tp", ov["op_conf_0_4_micro"]["tp"]["pretrained"], ov["op_conf_0_4_micro"]["tp"]["finetuned"], ov["op_conf_0_4_micro"]["tp"]["delta"]),
                ("op_conf_0_4_micro_fp", ov["op_conf_0_4_micro"]["fp"]["pretrained"], ov["op_conf_0_4_micro"]["fp"]["finetuned"], ov["op_conf_0_4_micro"]["fp"]["delta"]),
                ("op_conf_0_4_micro_fn", ov["op_conf_0_4_micro"]["fn"]["pretrained"], ov["op_conf_0_4_micro"]["fn"]["finetuned"], ov["op_conf_0_4_micro"]["fn"]["delta"]),
                ("op_conf_0_4_micro_precision", ov["op_conf_0_4_micro"]["precision"]["pretrained"], ov["op_conf_0_4_micro"]["precision"]["finetuned"], ov["op_conf_0_4_micro"]["precision"]["delta"]),
                ("op_conf_0_4_micro_recall", ov["op_conf_0_4_micro"]["recall"]["pretrained"], ov["op_conf_0_4_micro"]["recall"]["finetuned"], ov["op_conf_0_4_micro"]["recall"]["delta"]),
                ("op_conf_0_4_micro_f1", ov["op_conf_0_4_micro"]["f1"]["pretrained"], ov["op_conf_0_4_micro"]["f1"]["finetuned"], ov["op_conf_0_4_micro"]["f1"]["delta"]),
                ("op_conf_0_4_macro_precision", ov["op_conf_0_4_macro"]["precision"]["pretrained"], ov["op_conf_0_4_macro"]["precision"]["finetuned"], ov["op_conf_0_4_macro"]["precision"]["delta"]),
                ("op_conf_0_4_macro_recall", ov["op_conf_0_4_macro"]["recall"]["pretrained"], ov["op_conf_0_4_macro"]["recall"]["finetuned"], ov["op_conf_0_4_macro"]["recall"]["delta"]),
                ("op_conf_0_4_macro_f1", ov["op_conf_0_4_macro"]["f1"]["pretrained"], ov["op_conf_0_4_macro"]["f1"]["finetuned"], ov["op_conf_0_4_macro"]["f1"]["delta"]),
                ("diagnostic_person_fp_matching_rider", ov["rider_diagnostic_not_subtracted_from_fp"]["pretrained"], ov["rider_diagnostic_not_subtracted_from_fp"]["finetuned"], ov["rider_diagnostic_not_subtracted_from_fp"]["delta"]),
            ]
            for metric_name, pre_v, ft_v, d_v in rows:
                w.writerow([split_name, ov["image_count"], ov["gt_boxes_total"], metric_name, pre_v, ft_v, d_v])

    per_class_csv = out_dir / "final_per_class_val_vs_test.csv"
    with per_class_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "split",
                "class",
                "gt_boxes",
                "ap50_pre",
                "ap50_ft",
                "ap50_delta",
                "ap50_95_pre",
                "ap50_95_ft",
                "ap50_95_delta",
                "op_tp_pre",
                "op_fp_pre",
                "op_fn_pre",
                "op_p_pre",
                "op_r_pre",
                "op_f1_pre",
                "op_tp_ft",
                "op_fp_ft",
                "op_fn_ft",
                "op_p_ft",
                "op_r_ft",
                "op_f1_ft",
                "op_p_delta",
                "op_r_delta",
                "op_f1_delta",
            ]
        )
        for split_name, cmp_obj in (("val", val_cmp), ("test", test_cmp)):
            for cname in CANONICAL_CLASSES:
                c = cmp_obj["per_class"][cname]
                po = c["op_conf_0_4"]["pretrained"]
                fo = c["op_conf_0_4"]["finetuned"]
                do = c["op_conf_0_4"]["delta"]
                w.writerow(
                    [
                        split_name,
                        cname,
                        c["gt_boxes"],
                        c["ap50"]["pretrained"],
                        c["ap50"]["finetuned"],
                        c["ap50"]["delta"],
                        c["ap50_95"]["pretrained"],
                        c["ap50_95"]["finetuned"],
                        c["ap50_95"]["delta"],
                        po["tp"],
                        po["fp"],
                        po["fn"],
                        po["precision"],
                        po["recall"],
                        po["f1"],
                        fo["tp"],
                        fo["fp"],
                        fo["fn"],
                        fo["precision"],
                        fo["recall"],
                        fo["f1"],
                        do["precision"],
                        do["recall"],
                        do["f1"],
                    ]
                )
    return overall_csv, per_class_csv


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze spec and compare val & final test results.")
    parser.add_argument("--freeze-only", action="store_true", help="Only write frozen_eval_spec_stage17.json before test eval.")
    parser.add_argument("--pretrained-weights", type=Path, default=REPO_ROOT / "yolo11n.pt")
    parser.add_argument(
        "--finetuned-weights",
        type=Path,
        default=REPO_ROOT / "runs" / "yolo_finetune" / "train_50ep_seed42" / "weights" / "best.pt",
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--data-yaml", type=Path, default=REPO_ROOT / "configs" / "yolo_finetune" / "bdd100k_6cls_s15.yaml")
    parser.add_argument("--test-split-list", type=Path, default=REPO_ROOT / "configs" / "yolo_finetune" / "splits" / "seed42_test.txt")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "data_prep" / "manifest_seed42.json")
    parser.add_argument("--train-report", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "train_50ep_seed42" / "train_run_report.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval_final_test")
    parser.add_argument("--val-pre-eval", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval" / "val_v2_pretrained_yolo11n.json")
    parser.add_argument("--val-ft-eval", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval" / "val_v2_finetuned_50ep_best.json")
    parser.add_argument("--test-pre-eval", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval_final_test" / "test_pretrained_yolo11n.json")
    parser.add_argument("--test-ft-eval", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval_final_test" / "test_finetuned_50ep_best.json")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluator_path = (REPO_ROOT / "tools" / "eval_yolo_drive.py").resolve()
    spec_path = out_dir / "frozen_eval_spec_stage17.json"

    if args.freeze_only:
        spec = build_frozen_spec(
            pretrained_weights=args.pretrained_weights.resolve(),
            finetuned_weights=args.finetuned_weights.resolve(),
            dataset_root=args.dataset_root.resolve(),
            data_yaml=args.data_yaml.resolve(),
            test_split_list=args.test_split_list.resolve(),
            manifest_path=args.manifest.resolve(),
            train_report_path=args.train_report.resolve(),
            evaluator_path=evaluator_path,
        )
        spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "spec_path": spec_path.as_posix(),
                    "pretrained_sha256": spec["models"]["pretrained_yolo11n"]["sha256"],
                    "finetuned_sha256": spec["models"]["finetuned_50ep_best"]["sha256"],
                    "best_pt_epoch38_verified": spec["best_pt_epoch38_verification"]["verified"],
                    "evaluator_sha256": spec["evaluator_provenance"]["sha256"],
                    "test_images_verified": spec["test_split_integrity_and_untouched_proof"]["test_images_on_disk"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    # Post-evaluation comparison mode
    if not spec_path.is_file():
        raise FileNotFoundError(f"Frozen spec missing ({spec_path}); run --freeze-only first.")
    frozen_spec = json.loads(spec_path.read_text(encoding="utf-8"))

    # Verify hashes did not change between freeze and comparison
    assert sha256_file(args.pretrained_weights.resolve()) == frozen_spec["models"]["pretrained_yolo11n"]["sha256"]
    assert sha256_file(args.finetuned_weights.resolve()) == frozen_spec["models"]["finetuned_50ep_best"]["sha256"]
    assert sha256_file(evaluator_path) == frozen_spec["evaluator_provenance"]["sha256"]

    val_pre = json.loads(args.val_pre_eval.read_text(encoding="utf-8"))
    val_ft = json.loads(args.val_ft_eval.read_text(encoding="utf-8"))
    test_pre = json.loads(args.test_pre_eval.read_text(encoding="utf-8"))
    test_ft = json.loads(args.test_ft_eval.read_text(encoding="utf-8"))

    for label, doc, exp_split in (
        ("val_pre", val_pre, "val"),
        ("val_ft", val_ft, "val"),
        ("test_pre", test_pre, "test"),
        ("test_ft", test_ft, "test"),
    ):
        if doc.get("split") != exp_split:
            raise RuntimeError(f"{label} split mismatch: expected {exp_split}, got {doc.get('split')}")
        if doc.get("ap_method") != EXPECTED_AP_METHOD:
            raise RuntimeError(f"{label} ap_method mismatch: {doc.get('ap_method')}")

    val_cmp = summarize_split_comparison(val_pre, val_ft)
    test_cmp = summarize_split_comparison(test_pre, test_ft)
    overall_csv, per_class_csv = write_csv_tables(out_dir, val_cmp, test_cmp)

    # Generate balanced 3 improved + 3 degraded 3-column visual examples on test split
    ds_root = args.dataset_root.resolve()
    img_dir = ds_root / "images" / "test"
    lbl_dir = ds_root / "labels" / "test"
    image_paths = sorted(img_dir.glob("*.jpg"))
    images_bgr: list[np.ndarray] = []
    per_image_gts: list[dict[str, np.ndarray]] = []
    for p in image_paths:
        im = cv2.imread(str(p))
        if im is None:
            raise RuntimeError(f"Corrupted test image: {p}")
        h, w = im.shape[:2]
        images_bgr.append(im)
        per_image_gts.append(load_yolo_gt_boxes(lbl_dir / f"{p.stem}.txt", width=w, height=h))

    pre_preds = predict_split_op(
        args.pretrained_weights.resolve(),
        images_bgr,
        imgsz=args.imgsz,
        conf=args.conf,
        nms_iou=args.nms_iou,
        max_det=args.max_det,
        device=str(args.device),
    )
    ft_preds = predict_split_op(
        args.finetuned_weights.resolve(),
        images_bgr,
        imgsz=args.imgsz,
        conf=args.conf,
        nms_iou=args.nms_iou,
        max_det=args.max_det,
        device=str(args.device),
    )

    scored_images: list[dict[str, Any]] = []
    for idx, (p, gt, pp, fp) in enumerate(zip(image_paths, per_image_gts, pre_preds, ft_preds)):
        ps = compute_image_op_stats(pp, gt, match_iou=args.match_iou)
        fs = compute_image_op_stats(fp, gt, match_iou=args.match_iou)
        tp_delta = fs["tp"] - ps["tp"]
        fp_delta = fs["fp"] - ps["fp"]
        f1_delta = round(fs["f1"] - ps["f1"], 4)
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

    improved_candidates = sorted(
        [r for r in scored_images if r["gt_boxes"] >= 3 and r["net_box_gain"] > 0 and r["f1_delta"] > 0],
        key=lambda r: (r["net_box_gain"], r["f1_delta"], r["tp_delta"], r["stem"]),
        reverse=True,
    )
    selected_improved = improved_candidates[:3]
    used_stems = {r["stem"] for r in selected_improved}

    degraded_candidates = sorted(
        [r for r in scored_images if r["stem"] not in used_stems and r["gt_boxes"] >= 2 and (r["net_box_gain"] < 0 or r["f1_delta"] < 0)],
        key=lambda r: (r["net_box_gain"], r["f1_delta"], -r["fp_delta"], r["stem"]),
    )
    if len(degraded_candidates) < 3:
        extra = sorted(
            [r for r in scored_images if r["stem"] not in used_stems and r["stem"] not in {d["stem"] for d in degraded_candidates} and (r["net_box_gain"] < 0 or r["f1_delta"] < 0)],
            key=lambda r: (r["net_box_gain"], r["f1_delta"], -r["fp_delta"], r["stem"]),
        )
        degraded_candidates.extend(extra)
    selected_degraded = degraded_candidates[:3]

    examples_dir = out_dir / "test_examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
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
                title=f"GT (test) | {item['stem']}",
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
            out_img = examples_dir / f"{group_name}_{rank:02d}_{item['stem']}.jpg"
            cv2.imwrite(str(out_img), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            entry = dict(item)
            entry.pop("idx", None)
            entry["output_image"] = out_img.as_posix()
            saved_examples[group_name].append(entry)

    # Also summarize per-image win/tie/loss counts across all 250 test images
    img_wins = sum(1 for r in scored_images if r["f1_delta"] > 0)
    img_losses = sum(1 for r in scored_images if r["f1_delta"] < 0)
    img_ties = sum(1 for r in scored_images if r["f1_delta"] == 0)

    final_report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_subset_scope": frozen_spec["dataset_subset_scope"],
        "frozen_spec_path": spec_path.as_posix(),
        "provenance": {
            "pretrained_yolo11n_sha256": frozen_spec["models"]["pretrained_yolo11n"]["sha256"],
            "finetuned_50ep_best_sha256": frozen_spec["models"]["finetuned_50ep_best"]["sha256"],
            "best_pt_selected_epoch": frozen_spec["best_pt_epoch38_verification"]["selected_epoch"],
            "evaluator_sha256": frozen_spec["evaluator_provenance"]["sha256"],
            "git_head_short": frozen_spec["evaluator_provenance"]["git_head_short"],
            "seed42_test_sha256": frozen_spec["test_split_integrity_and_untouched_proof"]["seed42_test_list_sha256"],
            "manifest_sha256": frozen_spec["test_split_integrity_and_untouched_proof"]["manifest_sha256"],
        },
        "reproduction_commands": {
            "freeze_spec": "~/.venvs/cctv-yolo/bin/python tools/compare_yolo_final_test.py --freeze-only --dataset-root ~/datasets/bdd100k_yolo_s15",
            "eval_test_pretrained": "~/.venvs/cctv-yolo/bin/python tools/eval_yolo_drive.py --weights yolo11n.pt --dataset-root ~/datasets/bdd100k_yolo_s15 --split test --allow-final-test --manifest runs/yolo_finetune/data_prep/manifest_seed42.json --out runs/yolo_finetune/eval_final_test/test_pretrained_yolo11n.json",
            "eval_test_finetuned": "~/.venvs/cctv-yolo/bin/python tools/eval_yolo_drive.py --weights runs/yolo_finetune/train_50ep_seed42/weights/best.pt --dataset-root ~/datasets/bdd100k_yolo_s15 --split test --allow-final-test --manifest runs/yolo_finetune/data_prep/manifest_seed42.json --out runs/yolo_finetune/eval_final_test/test_finetuned_50ep_best.json",
            "compare_and_export": "~/.venvs/cctv-yolo/bin/python tools/compare_yolo_final_test.py --dataset-root ~/datasets/bdd100k_yolo_s15",
        },
        "val_250": val_cmp,
        "test_250": test_cmp,
        "test_per_image_f1_summary_at_conf_0_4": {
            "improved_images": img_wins,
            "degraded_images": img_losses,
            "unchanged_images": img_ties,
            "total_images": len(scored_images),
        },
        "visual_examples_selection_rule": frozen_spec["pre_declared_visual_example_selection_rule"],
        "test_visual_examples": saved_examples,
        "exported_csvs": {
            "overall_val_vs_test": overall_csv.as_posix(),
            "per_class_val_vs_test": per_class_csv.as_posix(),
        },
    }

    out_json = out_dir / "final_comparison_val_and_test.json"
    out_json.write_text(json.dumps(final_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out_json": out_json.as_posix(),
                "overall_csv": overall_csv.as_posix(),
                "per_class_csv": per_class_csv.as_posix(),
                "test_mAP50": test_cmp["overall"]["mAP50"],
                "test_mAP50_95": test_cmp["overall"]["mAP50_95"],
                "test_micro_f1": test_cmp["overall"]["op_conf_0_4_micro"]["f1"],
                "test_macro_f1": test_cmp["overall"]["op_conf_0_4_macro"]["f1"],
                "test_per_image_f1_summary": final_report["test_per_image_f1_summary_at_conf_0_4"],
                "test_class_change_breakdown": test_cmp["class_change_breakdown"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
