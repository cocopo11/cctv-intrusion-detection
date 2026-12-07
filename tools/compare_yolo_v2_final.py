#!/usr/bin/env python3
"""Pre-evaluation freeze and 3-model final comparison (test_v2 1,000 + v1 test 250 regression).

Strictly separates:
  - Primary unseen final evaluation: test_v2 (1,000 images)
  - v1 evaluation-set regression comparison: v1 test (250 images)
Never merges the two into a single combined score.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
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
    0: (0, 215, 255),    # person
    1: (255, 144, 30),   # bicycle
    2: (80, 220, 80),    # car
    3: (255, 0, 255),    # motorcycle
    4: (0, 140, 255),    # bus
    5: (60, 60, 255),    # truck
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


def inspect_model_meta(weights_path: Path) -> dict[str, Any]:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    inner = getattr(model, "model", model)
    detect_layer = next((m for m in inner.modules() if m.__class__.__name__ == "Detect"), None)
    cv3_ch: list[int] = []
    detect_nc = None
    if detect_layer is not None:
        detect_nc = int(getattr(detect_layer, "nc", -1))
        for branch in getattr(detect_layer, "cv3", []) or []:
            last_conv = None
            for sub in branch.modules():
                if hasattr(sub, "out_channels"):
                    last_conv = sub
            if last_conv is not None:
                cv3_ch.append(int(last_conv.out_channels))
    names = {int(k): str(v) for k, v in model.names.items()}
    m2c = build_model_to_canonical_map(names)
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    tm = ckpt.get("train_metrics")
    if isinstance(tm, dict):
        tm = {str(k): (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in tm.items()}
    info = {
        "path": weights_path.as_posix(),
        "size_bytes": weights_path.stat().st_size,
        "sha256": sha256_file(weights_path),
        "nc": len(names),
        "detect_nc": detect_nc,
        "detect_cv3_out_channels": cv3_ch,
        "names": names,
        "model_to_canonical_map": {
            str(mid): {"model_name": names[mid], "canonical_id": cid, "canonical_name": CANONICAL_CLASSES[cid]}
            for mid, cid in sorted(m2c.items())
        },
        "ckpt_date": ckpt.get("date"),
        "ckpt_train_metrics": tm,
    }
    del ckpt, model
    gc.collect()
    return info


def prepare_test_v2_readonly_view(ds_v2_root: Path, view_root: Path, manifest_v2: Path, alias_out: Path) -> None:
    """Create non-destructive symlink view & manifest alias so frozen eval_yolo_drive.py runs untouched."""
    (view_root / "images").mkdir(parents=True, exist_ok=True)
    (view_root / "labels").mkdir(parents=True, exist_ok=True)
    img_link = view_root / "images" / "test"
    lbl_link = view_root / "labels" / "test"
    for link_p, target_p in ((img_link, ds_v2_root / "images" / "test_v2"), (lbl_link, ds_v2_root / "labels" / "test_v2")):
        if link_p.is_symlink():
            if link_p.resolve() != target_p.resolve():
                link_p.unlink()
                os.symlink(target_p, link_p)
        elif not link_p.exists():
            os.symlink(target_p, link_p)

    m_doc = json.loads(manifest_v2.read_text(encoding="utf-8"))
    alias_doc = {
        "source_manifest": manifest_v2.as_posix(),
        "source_manifest_sha256": sha256_file(manifest_v2),
        "note": "Read-only alias mapping records.test_v2 -> records.test for unchanged tools/eval_yolo_drive.py",
        "records": {"test": m_doc["records"]["test_v2"]},
    }
    alias_out.parent.mkdir(parents=True, exist_ok=True)
    alias_out.write_text(json.dumps(alias_doc, ensure_ascii=False) + "\n", encoding="utf-8")


def summarize_3models(pre: dict[str, Any], v1: dict[str, Any], v2: dict[str, Any], expected_split: str) -> dict[str, Any]:
    for name, d in (("pretrained", pre), ("v1", v1), ("v2", v2)):
        if d.get("split") != expected_split:
            raise RuntimeError(f"{name} split mismatch: expected {expected_split}, got {d.get('split')}")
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
        pm, v1m, v2m = pre["standard_map"]["per_class"][cname], v1["standard_map"]["per_class"][cname], v2["standard_map"]["per_class"][cname]
        po, v1o, v2o = pre["operational_conf_0_4"]["per_class"][cname], v1["operational_conf_0_4"]["per_class"][cname], v2["operational_conf_0_4"]["per_class"][cname]
        per_class[cname] = {
            "gt_boxes": pm["gt_boxes"],
            "ap50": triplet(pm["ap50"], v1m["ap50"], v2m["ap50"]),
            "ap50_95": triplet(pm["ap50_95"], v1m["ap50_95"], v2m["ap50_95"]),
            "op_conf_0_4": {k: triplet(po[k], v1o[k], v2o[k]) for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
        }
    return {"overall": overall, "per_class": per_class}


def write_3model_csvs(out_dir: Path, prefix: str, cmp_obj: dict[str, Any]) -> tuple[Path, Path]:
    ov_csv = out_dir / f"{prefix}_overall_3models.csv"
    ov = cmp_obj["overall"]
    with ov_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "pretrained", "v1_best", "v2_best", "v2_vs_pre", "v2_vs_v1"])
        for mname, d in (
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
        ):
            w.writerow([mname, d["pretrained"], d["v1"], d["v2"], d["v2_vs_pre"], d["v2_vs_v1"]])

    pc_csv = out_dir / f"{prefix}_per_class_3models.csv"
    with pc_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "class", "gt_boxes",
            "ap50_pre", "ap50_v1", "ap50_v2", "ap50_v2_vs_pre", "ap50_v2_vs_v1",
            "ap50_95_pre", "ap50_95_v1", "ap50_95_v2", "ap50_95_v2_vs_pre", "ap50_95_v2_vs_v1",
            "p_pre", "p_v1", "p_v2", "r_pre", "r_v1", "r_v2", "f1_pre", "f1_v1", "f1_v2",
            "tp_pre", "fp_pre", "fn_pre", "tp_v1", "fp_v1", "fn_v1", "tp_v2", "fp_v2", "fn_v2",
        ])
        for cname in CANONICAL_CLASSES:
            c = cmp_obj["per_class"][cname]
            op = c["op_conf_0_4"]
            w.writerow([
                cname, c["gt_boxes"],
                c["ap50"]["pretrained"], c["ap50"]["v1"], c["ap50"]["v2"], c["ap50"]["v2_vs_pre"], c["ap50"]["v2_vs_v1"],
                c["ap50_95"]["pretrained"], c["ap50_95"]["v1"], c["ap50_95"]["v2"], c["ap50_95"]["v2_vs_pre"], c["ap50_95"]["v2_vs_v1"],
                op["precision"]["pretrained"], op["precision"]["v1"], op["precision"]["v2"],
                op["recall"]["pretrained"], op["recall"]["v1"], op["recall"]["v2"],
                op["f1"]["pretrained"], op["f1"]["v1"], op["f1"]["v2"],
                op["tp"]["pretrained"], op["fp"]["pretrained"], op["fn"]["pretrained"],
                op["tp"]["v1"], op["fp"]["v1"], op["fn"]["v1"],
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


def predict_op_paths(weights_path: Path, image_paths: list[Path], device: str, batch_size: int = 16) -> list[dict[str, np.ndarray]]:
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
            source=batch, imgsz=640, conf=0.4, iou=0.5, max_det=300,
            classes=target_ids, device=device, verbose=False,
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
    img_bgr: np.ndarray, boxes: np.ndarray, clss: np.ndarray, scores: np.ndarray | None,
    title: str, subtitle: str, panel_w: int = 480, panel_h: int = 270,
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
    parser = argparse.ArgumentParser(description="Pre-evaluation freeze & 3-model final test_v2 + test 250 regression comparison.")
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--dataset-v2-root", type=Path, default=Path.home() / "datasets" / "bdd100k_yolo_v2")
    parser.add_argument("--view-root", type=Path, default=Path.home() / "datasets" / "bdd100k_yolo_v2_test_view")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune" / "eval_final_test_v2")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_v2 = args.dataset_v2_root.expanduser().resolve()
    view_root = args.view_root.expanduser().resolve()

    w_pre = (REPO_ROOT / "yolo11n.pt").resolve()
    w_v1 = (REPO_ROOT / "runs" / "yolo_finetune" / "train_50ep_seed42" / "weights" / "best.pt").resolve()
    w_v2 = (REPO_ROOT / "runs" / "yolo_finetune" / "train_v2_50ep_seed42" / "weights" / "best.pt").resolve()
    eval_py = (REPO_ROOT / "tools" / "eval_yolo_drive.py").resolve()
    manifest_v2 = (REPO_ROOT / "runs" / "yolo_finetune" / "data_prep_v2" / "manifest_v2_seed42.json").resolve()
    alias_manifest = out_dir / "manifest_test_v2_alias.json"
    spec_path = out_dir / "frozen_eval_spec_stage19.json"

    if args.freeze_only:
        from ultralytics.utils import YAML

        pre_m = inspect_model_meta(w_pre)
        v1_m = inspect_model_meta(w_v1)
        v2_m = inspect_model_meta(w_v2)

        # Verify v2 best.pt is Epoch 49
        tr_v2 = json.loads((REPO_ROOT / "runs" / "yolo_finetune" / "train_v2_50ep_seed42" / "train_run_report.json").read_text(encoding="utf-8"))
        sel = tr_v2["best_pt_selection"]
        sel_m = sel["selected_epoch_val_metrics"]
        ck_m = v2_m["ckpt_train_metrics"]
        ep49_ok = (
            sel["selected_epoch_by_val_mAP50_95"] == 49
            and abs(float(ck_m["metrics/mAP50-95(B)"]) - float(sel_m["val_mAP50_95"])) < 1e-6
            and abs(float(ck_m["fitness"]) - float(sel_m["val_mAP50_95"])) < 1e-6
        )
        if not ep49_ok:
            raise RuntimeError(f"v2 best.pt Epoch 49 verification failed: {sel_m} vs {ck_m}")

        # Verify test_v2 untouched by both v1 & v2 YAMLs and 1:1 on disk
        y_v1 = YAML.load(REPO_ROOT / "configs" / "yolo_finetune" / "bdd100k_6cls_s15.yaml")
        y_v2 = YAML.load(REPO_ROOT / "configs" / "yolo_finetune" / "bdd100k_6cls_v2.yaml")
        if "test" in y_v1 or "test" in y_v2:
            raise RuntimeError("Training YAML unexpectedly references test split")

        list_p = REPO_ROOT / "configs" / "yolo_finetune" / "splits" / "v2_seed42_test_v2.txt"
        listed = sorted(ln.strip() for ln in list_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        disk_imgs = sorted(p.stem for p in (ds_v2 / "images" / "test_v2").glob("*.jpg"))
        disk_lbls = sorted(p.stem for p in (ds_v2 / "labels" / "test_v2").glob("*.txt"))
        if listed != disk_imgs or listed != disk_lbls or len(listed) != 1000:
            raise RuntimeError(f"test_v2 mismatch: listed={len(listed)}, imgs={len(disk_imgs)}, lbls={len(disk_lbls)}")

        prepare_test_v2_readonly_view(ds_v2, view_root, manifest_v2, alias_manifest)

        # Verify v1 test 250 reuse eligibility
        t250_pre = json.loads((REPO_ROOT / "runs" / "yolo_finetune" / "eval_final_test" / "test_pretrained_yolo11n.json").read_text(encoding="utf-8"))
        t250_v1 = json.loads((REPO_ROOT / "runs" / "yolo_finetune" / "eval_final_test" / "test_finetuned_50ep_best.json").read_text(encoding="utf-8"))
        t250_reusable = (
            t250_pre["weights"]["sha256"] == pre_m["sha256"]
            and t250_v1["weights"]["sha256"] == v1_m["sha256"]
            and t250_pre["ap_method"] == EXPECTED_AP_METHOD
            and t250_v1["ap_method"] == EXPECTED_AP_METHOD
            and t250_pre["image_list_sha256"] == t250_v1["image_list_sha256"]
        )
        if not t250_reusable:
            raise RuntimeError("v1 test 250 prior reports are not reusable")

        spec = {
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "models": {"pretrained": pre_m, "v1_best": v1_m, "v2_best": v2_m},
            "v2_epoch49_verification": {
                "verified": True,
                "selected_epoch": 49,
                "ckpt_date": v2_m["ckpt_date"],
                "ckpt_train_metrics": ck_m,
            },
            "training_val_vs_external_eval_gap_explanation": {
                "training_val_mAP50_95": 0.26191,
                "external_eval_val1000_mAP50_95": 0.2464,
                "code_verified_differences": [
                    "Ultralytics DetectionValidator.postprocess passes multi_label=True in nms.non_max_suppression (one box can emit multiple classes above conf=0.001), whereas model.predict (DetectionPredictor.postprocess used by tools/eval_yolo_drive.py) uses multi_label=False (single argmax class per box).",
                    "BaseValidator.__init__ defaults NMS iou=0.7 ('highest mAP'), whereas tools/eval_yolo_drive.py uses --map-nms-iou 0.6.",
                    "Validation dataloader (build_yolo_dataset mode='val') applies pad=0.5 rectangular batching and AMP half precision on EMA weights, whereas tools/eval_yolo_drive.py runs model.predict without pad=0.5.",
                ],
                "fairness_guarantee": "All 3 models (pretrained, v1, v2) are evaluated strictly through the identical tools/eval_yolo_drive.py path.",
            },
            "test_v2_untouched_proof": {
                "v1_yaml_keys": sorted(y_v1.keys()),
                "v2_yaml_keys": sorted(y_v2.keys()),
                "split_list_path": list_p.as_posix(),
                "split_list_sha256": sha256_file(list_p),
                "images_on_disk": len(disk_imgs),
                "labels_on_disk": len(disk_lbls),
                "readonly_view_root": view_root.as_posix(),
                "manifest_v2_sha256": sha256_file(manifest_v2),
                "manifest_alias_path": alias_manifest.as_posix(),
            },
            "v1_test_250_regression_reuse_verified": True,
            "evaluator_provenance": {
                "path": eval_py.as_posix(),
                "sha256": sha256_file(eval_py),
                "git_head_short": git_head_short(),
                "ap_method": EXPECTED_AP_METHOD,
            },
            "pre_declared_visual_selection_rule": {
                "split": "test_v2 (1,000 images)",
                "settings": {"conf": 0.4, "nms_iou": 0.5, "match_iou": 0.5},
                "metric": "net_box_gain = (v2_tp - v1_tp) - (v2_fp - v1_fp), f1_delta = v2_f1 - v1_f1",
                "improved_top_3": "gt_boxes >= 3, net_box_gain > 0, f1_delta > 0; sorted descending by (net_box_gain, f1_delta, tp_delta, stem)",
                "degraded_top_3": "remaining images with gt_boxes >= 2 and (net_box_gain < 0 or f1_delta < 0); sorted ascending by (net_box_gain, f1_delta, -fp_delta, stem)",
            },
        }
        spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "spec_path": spec_path.as_posix(),
            "v2_epoch49_verified": True,
            "test_v2_count": len(disk_imgs),
            "evaluator_sha256": spec["evaluator_provenance"]["sha256"],
            "v1_test_250_reusable": True,
        }, ensure_ascii=False, indent=2))
        return 0

    # Comparison mode
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert sha256_file(eval_py) == spec["evaluator_provenance"]["sha256"]

    # Primary unseen test_v2 1,000
    tv2_cmp = summarize_3models(
        json.loads((out_dir / "test_v2_1000_pretrained.json").read_text(encoding="utf-8")),
        json.loads((out_dir / "test_v2_1000_v1_best.json").read_text(encoding="utf-8")),
        json.loads((out_dir / "test_v2_1000_v2_best.json").read_text(encoding="utf-8")),
        expected_split="test",
    )
    # Separate v1 test 250 regression (reusing prior v1 eval results + new v2)
    t250_cmp = summarize_3models(
        json.loads((REPO_ROOT / "runs" / "yolo_finetune" / "eval_final_test" / "test_pretrained_yolo11n.json").read_text(encoding="utf-8")),
        json.loads((REPO_ROOT / "runs" / "yolo_finetune" / "eval_final_test" / "test_finetuned_50ep_best.json").read_text(encoding="utf-8")),
        json.loads((out_dir / "test_v1_250_v2_best.json").read_text(encoding="utf-8")),
        expected_split="test",
    )

    c1_ov, c1_pc = write_3model_csvs(out_dir, "test_v2_1000", tv2_cmp)
    c2_ov, c2_pc = write_3model_csvs(out_dir, "test_v1_250_regression", t250_cmp)

    # Balanced 4-column visual examples on test_v2 1,000
    img_dir = ds_v2 / "images" / "test_v2"
    lbl_dir = ds_v2 / "labels" / "test_v2"
    image_paths = sorted(img_dir.glob("*.jpg"))
    gts = [load_yolo_gt_boxes(lbl_dir / f"{p.stem}.txt", width=1280, height=720) for p in image_paths]

    pre_preds = predict_op_paths(w_pre, image_paths, str(args.device))
    v1_preds = predict_op_paths(w_v1, image_paths, str(args.device))
    v2_preds = predict_op_paths(w_v2, image_paths, str(args.device))

    scored: list[dict[str, Any]] = []
    for idx, (p, gt, pp, p1, p2) in enumerate(zip(image_paths, gts, pre_preds, v1_preds, v2_preds)):
        sp = compute_image_op_stats(pp, gt)
        s1 = compute_image_op_stats(p1, gt)
        s2 = compute_image_op_stats(p2, gt)
        tp_d = s2["tp"] - s1["tp"]
        fp_d = s2["fp"] - s1["fp"]
        f1_d = round(s2["f1"] - s1["f1"], 4)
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
            "v2_vs_v1_net_box_gain": tp_d - fp_d,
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

    ex_dir = out_dir / "test_v2_examples"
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
                draw_panel(im, gt["boxes"], gt["cls"], None, f"GT (test_v2) | {item['stem']}", f"GT: {sp['gt']}"),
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

    final_doc = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_spec_path": spec_path.as_posix(),
        "note_no_combined_score": "test_v2 (1,000) is the primary unseen final evaluation; v1 test (250) is reported separately as a regression benchmark and NEVER merged with test_v2.",
        "test_v2_1000_primary_unseen": tv2_cmp,
        "test_v1_250_regression_only": t250_cmp,
        "test_v2_1000_per_image_f1_summary": {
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
        "visual_examples_selection_rule": spec["pre_declared_visual_selection_rule"],
        "test_v2_visual_examples": saved_ex,
        "csvs": {
            "test_v2_1000_overall": c1_ov.as_posix(),
            "test_v2_1000_per_class": c1_pc.as_posix(),
            "test_v1_250_regression_overall": c2_ov.as_posix(),
            "test_v1_250_regression_per_class": c2_pc.as_posix(),
        },
    }
    out_json = out_dir / "final_v2_comparison.json"
    out_json.write_text(json.dumps(final_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "out_json": out_json.as_posix(),
        "test_v2_1000_mAP50": tv2_cmp["overall"]["mAP50"],
        "test_v2_1000_mAP50_95": tv2_cmp["overall"]["mAP50_95"],
        "test_v2_1000_micro_p": tv2_cmp["overall"]["op_conf_0_4_micro"]["precision"],
        "test_v2_1000_micro_r": tv2_cmp["overall"]["op_conf_0_4_micro"]["recall"],
        "test_v2_1000_micro_f1": tv2_cmp["overall"]["op_conf_0_4_micro"]["f1"],
        "test_v2_1000_macro_p": tv2_cmp["overall"]["op_conf_0_4_macro"]["precision"],
        "test_v2_1000_macro_r": tv2_cmp["overall"]["op_conf_0_4_macro"]["recall"],
        "test_v2_1000_macro_f1": tv2_cmp["overall"]["op_conf_0_4_macro"]["f1"],
        "test_v1_250_mAP50": t250_cmp["overall"]["mAP50"],
        "test_v1_250_mAP50_95": t250_cmp["overall"]["mAP50_95"],
        "test_v1_250_micro_f1": t250_cmp["overall"]["op_conf_0_4_micro"]["f1"],
        "test_v2_per_image": final_doc["test_v2_1000_per_image_f1_summary"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
