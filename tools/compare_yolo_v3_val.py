#!/usr/bin/env python3
"""Compare three detectors on the frozen BDD100K validation set."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import compare_yolo_v2_val as visual
    from .train_yolo_drive import REPO_ROOT, V3_RUN, sha256_file
else:
    import compare_yolo_v2_val as visual
    from train_yolo_drive import REPO_ROOT, V3_RUN, sha256_file

RUNS = Path("runs/yolo_finetune")
MODELS = ("pretrained", "v2", "v3")
WEIGHTS = (Path("yolo11n.pt"), RUNS / "train_v2_50ep_seed42/weights/best.pt", V3_RUN / "weights/best.pt")
VAL_SHA = "f5b8e448fda1ff3b035ff2475baf407621f781e442083c7ecde4cd3c59df4c9b"
LABELS_SHA = "b3185e2ec20804bb496f11c1d28710873b0ca0e0db28d3aba0b53c5293a96b7c"
MANIFEST = RUNS / "data_prep_v2/manifest_v2_seed42.json"
MANIFEST_SHA = "a5c75ade9dcfd22ad6c637049656be39316d3dd5b55dcd076661fbdb3f4a479d"
EVALUATOR = Path("tools/eval_yolo_drive.py")
BASELINES = (RUNS / "eval_v2/val1000_pretrained_yolo11n.json", RUNS / "eval_v2/val1000_v2_best.json")
PINS = {
    MANIFEST: MANIFEST_SHA,
    EVALUATOR: "c39195355bda49009d4f3c602c60ae46d86ee7dfc1b47e502dcadba75251d023",
    WEIGHTS[0]: "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    WEIGHTS[1]: "96e4b3b1d622394d6661c6415b7bafe1b3c06299a52a958567f3b54f8c595e2c",
    BASELINES[0]: "8b35afd9823dddac00f4648e215260beee6542269c8f5db7350b6e66d0b81924",
    BASELINES[1]: "04627341bd017be184ad09f797481b19f57fee235679193e895573110ab67f45",
    Path("configs/yolo_finetune/splits/v3_seed42_val.txt"): VAL_SHA,
}
CLASSES = visual.CANONICAL_CLASSES
GT = dict(zip(CLASSES, (1767, 233, 9798, 165, 236, 494), strict=True))
MAP = {"conf": 0.001, "nms_iou": 0.6, "max_det": 300}
OP = {"conf": 0.4, "nms_iou": 0.5, "match_iou": 0.5}


def require_equal(actual, expected, field):
    if actual != expected:
        raise ValueError(f"{field} mismatch")


def verify_report(report, model, digest, device="0"):
    for key, expected in {
        "split": "val", "ap_method": visual.EXPECTED_AP_METHOD, "image_count": 1000,
        "image_list_sha256": VAL_SHA, "manifest_sha256": MANIFEST_SHA,
        "eval_settings": {"canonical_classes": CLASSES, "imgsz": 640, "device": device,
                          "batch": 16, "standard_map": MAP, "operational": OP},
    }.items():
        require_equal(report[key], expected, key)
    weights = report["weights"]
    require_equal(weights["sha256"], digest, "weights")
    pretrained = model == "pretrained"
    require_equal(weights["num_model_classes"], 80 if pretrained else 6, "class count")
    ids = (0, 1, 2, 3, 5, 7) if pretrained else range(6)
    mapping = {str(mid): {"canonical_id": i, "canonical_name": CLASSES[i], "model_name": CLASSES[i]}
               for i, mid in enumerate(ids)}
    require_equal(weights["model_to_canonical_map"], mapping, "class mapping")
    require_equal(report["standard_map"]["classes_evaluated"], 6, "classes evaluated")
    for key in ("standard_map", "operational_conf_0_4"):
        counts = {c: row["gt_boxes"] for c, row in report[key]["per_class"].items()}
        require_equal(counts, GT, f"{key} ground truth")
    micro = report["operational_conf_0_4"]["micro"]
    require_equal(micro["tp"] + micro["fn"], sum(GT.values()), "micro ground truth")


def verify_baselines():
    for path, digest in PINS.items():
        require_equal(sha256_file(REPO_ROOT / path), digest, str(path))
    reports = [json.loads((REPO_ROOT / path).read_bytes()) for path in BASELINES]
    for model, path, report in zip(MODELS[:2], WEIGHTS[:2], reports, strict=True):
        verify_report(report, model, PINS[path])
    return reports


def verify_val_files(dataset):
    paths = sorted((dataset / "images/val").glob("*.jpg"))
    stems = "".join(p.stem + "\n" for p in paths).encode()
    require_equal(hashlib.sha256(stems).hexdigest(), VAL_SHA, "validation images")
    records = json.loads((REPO_ROOT / MANIFEST).read_bytes())["records"]["val"]
    images = {rec["stem"]: rec["sha256"] for rec in records}
    labels = hashlib.sha256()
    for path in paths:
        require_equal(sha256_file(path), images[path.stem], path.name)
        label = dataset / "labels/val" / (path.stem + ".txt")
        labels.update(hashlib.sha256(label.read_bytes()).digest())
    require_equal(labels.hexdigest(), LABELS_SHA, "validation label bytes")
    return paths


def verify_inputs(dataset):
    reports = verify_baselines()
    training = json.loads((REPO_ROOT / V3_RUN / "train_run_report.json").read_bytes())
    digest = sha256_file(REPO_ROOT / WEIGHTS[2])
    require_equal(digest, training["checkpoints"]["best_pt_sha256"], "v3 best")
    return reports, verify_val_files(dataset), digest


def tables(reports):
    def row(metric, values, **fields):
        pre, v2, v3 = values
        return dict(**fields, metric=metric, pretrained=pre, v2=v2, v3=v3,
                    v3_vs_pretrained=round(v3-pre, 4), v3_vs_v2=round(v3-v2, 4))

    maps = [r["standard_map"] for r in reports]
    ops = [r["operational_conf_0_4"] for r in reports]
    overall = [row(k, [m[k] for m in maps]) for k in ("mAP50", "mAP50_95")]
    for group in ("micro", "macro", "diagnostics"):
        for key in ops[0][group]:
            overall.append(row(f"{group}_{key}", [op[group][key] for op in ops]))
    per_class = []
    for c in CLASSES:
        for section, keys in ((maps, ("ap50", "ap50_95")),
                              (ops, ("tp", "fp", "fn", "precision", "recall", "f1"))):
            for key in keys:
                per_class.append(row(key, [s["per_class"][c][key] for s in section],
                                     **{"class": c, "gt_boxes": GT[c]}))
    return {"overall": overall, "per_class": per_class}


def exact_f1(stats):
    denom = 2 * stats["tp"] + stats["fp"] + stats["fn"]
    return Fraction(2 * stats["tp"], denom) if denom else Fraction(1)


def rank_examples(deltas):
    improved = sorted((s for s in deltas if deltas[s] > 0), key=lambda s: (-deltas[s], s))
    regressed = sorted((s for s in deltas if deltas[s] < 0), key=lambda s: (deltas[s], s))
    counts = {"improved": len(improved), "regressed": len(regressed),
              "tied": len(deltas) - len(improved) - len(regressed)}
    return counts, {"improved": improved[:3], "regressed": regressed[:3]}


def visual_examples(dataset, paths, out, device):
    predictions = [visual.predict_op_paths(REPO_ROOT / weights, paths, 640, OP["conf"],
                                           OP["nms_iou"], MAP["max_det"], device)
                   for weights in WEIGHTS]
    scored = {}
    deltas = {}
    for path, *preds in zip(paths, *predictions, strict=True):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable image {path.name}")
        h, w = image.shape[:2]
        gt = visual.load_yolo_gt_boxes(dataset / "labels/val" / (path.stem + ".txt"), w, h)
        stats = [visual.compute_image_op_stats(p, gt) for p in preds]
        deltas[path.stem] = exact_f1(stats[2]) - exact_f1(stats[1])
        scored[path.stem] = path, gt, preds, stats
    counts, selected = rank_examples(deltas)
    examples = []
    for group, stems in selected.items():
        for rank, stem in enumerate(stems, 1):
            path, gt, preds, stats = scored[stem]
            image = cv2.imread(str(path))
            panels = [visual.draw_panel(image, gt["boxes"], gt["cls"], None, stem, "Ground truth")]
            for model, pred, stat in zip(MODELS, preds, stats, strict=True):
                subtitle = "TP={tp} FP={fp} FN={fn} F1={f1:.4f}".format(**stat)
                panels.append(visual.draw_panel(image, pred["boxes"], pred["cls"], pred["scores"], model, subtitle))
            name = f"{group}_{rank}_{stem}.jpg"
            if not cv2.imwrite(str(out / name), np.hstack(panels)):
                raise OSError(f"Could not write {name}")
            examples.append({"group": group, "stem": stem, "grid": name, "v3_vs_v2_f1": float(deltas[stem]),
                             "models": dict(zip(MODELS, stats, strict=True))})
    return {"v3_vs_v2_counts": counts, "examples": examples}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--split", choices=("val",), default="val")
    parser.add_argument("--dataset-root", type=Path, default=Path("~/datasets/bdd100k_yolo_v3"))
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / RUNS / "eval_v3")
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)
    dataset = args.dataset_root.expanduser().resolve()
    reports, paths, digest = verify_inputs(dataset)
    out = args.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Comparison output directory is occupied: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        result = stage / "val1000_v3_best.json"
        subprocess.run([sys.executable, str(REPO_ROOT / EVALUATOR), "--weights", str(REPO_ROOT / WEIGHTS[2]),
                        "--dataset-root", str(dataset), "--manifest", str(REPO_ROOT / MANIFEST),
                        "--split", "val", "--device", args.device, "--out", str(result)], check=True)
        v3 = json.loads(result.read_bytes())
        verify_report(v3, "v3", digest, args.device)
        comparison = tables([*reports, v3])
        for name, rows in comparison.items():
            with (stage / f"val1000_{name}_3models.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        comparison["visual"] = visual_examples(dataset, paths, stage, args.device)
        comparison["inputs"] = {str(path): sha for path, sha in PINS.items()}
        comparison["inputs"][str(WEIGHTS[2])] = digest
        (stage / "val_3model_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
