#!/usr/bin/env python3
"""Freeze and evaluate the three fixed detectors on the held-out BDD100K test_v3 split."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import compare_yolo_v3_val as val
else:
    import compare_yolo_v3_val as val

ROOT = val.REPO_ROOT
RUNS = val.RUNS
MODELS = val.MODELS
WEIGHTS = val.WEIGHTS
CLASSES = val.CLASSES
EVALUATOR = val.EVALUATOR
MANIFEST = RUNS / "v3_data_prep/manifest_v3_seed42.json"
VALIDATION = MANIFEST.with_name("validation_report_v3.json")
REFERENCE = RUNS / "eval_v3/val_3model_comparison.json"
SPLITS = Path("configs/yolo_finetune/splits")
TEST = "v3_seed42_test_v3"
SIZES = {TEST: 2000, "v3_seed42_train": 20000, "v3_seed42_val": 1000,
         "v2_seed42_test_v2": 1000, "seed42_test": 250}
PINS = {
    EVALUATOR: val.PINS[EVALUATOR],
    WEIGHTS[0]: val.PINS[WEIGHTS[0]],
    WEIGHTS[1]: val.PINS[WEIGHTS[1]],
    WEIGHTS[2]: "6f46b4f41c33350fae079b6373ef181aeed57dde3551fa3e232961891b0d4229",
    MANIFEST: "6ad1df74064d4402febbfabf19d15078837dbc16166e1f821c46103861cc4e73",
    VALIDATION: "5fa6c69b919a62b7e3e1964ef3e5227f62aec3ad3d9759a7eb43ee0e90021793",
    REFERENCE: "ef141de563615bff52848bb77ae5d30e3d2c8398e44df78ca40e8c1a237e2a2b",
    SPLITS / f"{TEST}.txt": "d42e9ff29c6b6f26e1c3e3c3b3450dc54eeb4bceb880dd3b354f51abf5378279",
    SPLITS / "v2_seed42_test_v2.txt": "edbccdddf2d8a6b4fa6080e1f71f44fc79c52b7b550de61d01e336d8d35a4162",
    SPLITS / "seed42_test.txt": "86cb367f4494f7d250ab674d8d330cabc05d6ff329c6f62ccdb54501dae9f8c8",
}
OPTIONS = dict(imgsz=640, batch=16, device="0", map_conf=0.001, map_nms_iou=0.6,
               op_conf=0.4, op_nms_iou=0.5, match_iou=0.5, max_det=300)
GT_TOTAL = 24813
FILES = ("pretrained", "v2_best", "v3_best")
check = val.require_equal


def dump(path, obj, mode="w"):
    with path.open(mode, encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def history():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).splitlines()

    # These exact document revisions describe dataset preparation and validation only.
    reviewed = {
        "docs/yolo_finetune_v3_data_prep.md": "81b7326f1f7e396025cb653eaa485d0d7419394e2c910687b82836b7b494791f",
        "docs/yolo_finetune_v3_val_report.md": "e01e87f8c00206c97720e130e73f3a7338efc371a858c00f29812ba21f115343",
    }
    entries = list((ROOT / RUNS).rglob("*"))
    directories = sorted(str(p.relative_to(ROOT)) for p in entries if p.is_dir())
    artifacts = re.compile(r"(?:eval|infer|predict|comparison).*test_v3|test_v3.*(?:eval|infer|predict|comparison|2000_.*\.json)", re.I)
    hits = sorted(str(p.relative_to(ROOT)) for p in entries
                  if artifacts.search(p.name) and (not p.is_dir() or any(p.iterdir())))
    docs = {}
    unresolved = []
    for p in sorted((ROOT / "docs").rglob("*")):
        if p.is_file():
            lines = [i for i, line in enumerate(p.read_bytes().lower().splitlines(), 1)
                     if b"test_v3" in line]
            if lines:
                name = str(p.relative_to(ROOT))
                docs[name] = {"lines": lines, "sha256": val.sha256_file(p)}
                if reviewed.get(name) != docs[name]["sha256"]:
                    unresolved.append(name)
    git_paths = sorted(set(git("log", "--all", "--format=", "--name-only", "--", ":(icase,glob)**/*test_v3*")) - {""})
    hits.extend(p for p in git_paths if artifacts.search(Path(p).name))
    subjects = git("log", "--all", "-i", "--grep=test_v3", "--format=%H %s")
    # Include removed documentation in the audit, even when absent from the checkout.
    doc_commits = git("log", "--all", "-i", "-Gtest_v3", "--format=%H", "--", "docs")
    for commit in doc_commits:
        for line in git("ls-tree", "-r", "--name-only", commit, "--", "docs"):
            data = subprocess.check_output(["git", "show", f"{commit}:{line}"], cwd=ROOT)
            if b"test_v3" in data.lower() and hashlib.sha256(data).hexdigest() != reviewed.get(line):
                unresolved.append(f"{commit}:{line}")
    status = "no_evidence_in_checked_scope"
    if hits:
        status = "prior_result_artifact_candidates"
    elif unresolved or subjects:
        status = "references_for_review"
    return {"scope": "Recursive run directory and file names, working docs file contents, all local git refs "
                     "(test_v3 path names, commit messages, docs changes containing test_v3).",
            "run_directories": directories, "docs_references": docs, "git_paths": git_paths,
            "git_doc_commits": doc_commits, "git_matching_commits": subjects,
            "git_head": git("rev-parse", "HEAD")[0], "result_artifact_candidates": hits,
            "unreviewed_references": unresolved,
            "status": status}


def freeze(dataset, view):
    validation = json.loads((ROOT / VALIDATION).read_bytes())
    pins = {**PINS, **{SPLITS / f"{k}.txt": v for k, v in validation["split_list_sha256"].items()}}
    for path, expected in PINS.items():
        check(pins[path], expected, str(path))
    for path, expected in pins.items():
        check(val.sha256_file(ROOT / path), expected, str(path))
    lists = {}
    for name, size in SIZES.items():
        lines = (ROOT / SPLITS / f"{name}.txt").read_text().splitlines()
        lists[name] = set(lines)
        check((len(lines), len(lists[name])), (size, size), name)
    stems = lists[TEST]
    overlaps = {name: len(stems & other) for name, other in lists.items() if name != TEST}
    if any(overlaps.values()):
        raise ValueError(f"Split overlap: {overlaps}")
    records = json.loads((ROOT / MANIFEST).read_bytes())["records"]["test_v3"]
    check(sorted(r["stem"] for r in records), sorted(stems), "manifest stems")
    paths = sorted((dataset / "images/test_v3").glob("*.jpg"))
    labels = sorted((dataset / "labels/test_v3").glob("*.txt"))
    for files in (paths, labels):
        check([p.stem for p in files], sorted(stems), "disk stems")
    images = {r["stem"]: r["sha256"] for r in records}
    counts = Counter()
    for image, label in zip(paths, labels, strict=True):
        check(val.sha256_file(image), images[image.stem], image.name)
        gt = val.visual.load_yolo_gt_boxes(label, 1, 1)
        if not label.is_file() or not np.isin(gt["cls"], range(len(CLASSES))).all():
            raise ValueError(f"Invalid label {label.name}")
        counts.update(CLASSES[i] for i in gt["cls"])
    check(dict(counts), validation["splits"]["test_v3"]["class_boxes"], "class counts")
    check(sum(counts.values()), GT_TOTAL, "GT total")

    for kind in ("images", "labels"):
        directory = view / kind
        directory.mkdir()
        (directory / "test").symlink_to(dataset / kind / "test_v3", target_is_directory=True)
    alias = view / "manifest.json"
    dump(alias, {"records": {"test": [{"stem": r["stem"], "unmapped_rider_boxes": r["unmapped_rider_boxes"]}
                                      for r in records]}})
    return {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "split": "test_v3",
            "sha256": {str(k): v for k, v in pins.items()}, "split_counts": SIZES,
            "overlap_counts": overlaps, "images": len(paths), "labels": len(labels),
            "gt_boxes": sum(counts.values()), "per_class_gt": dict(counts),
            "image_list_sha256": hashlib.sha256("".join(s + "\n" for s in sorted(stems)).encode()).hexdigest(),
            "dataset_root": str(dataset), "alias_manifest_sha256": val.sha256_file(alias),
            "unmapped_rider_boxes": sum(len(r["unmapped_rider_boxes"]) for r in records),
            "models": dict(zip(MODELS, map(str, WEIGHTS))), "v3_epoch": 39,
            "settings": OPTIONS, "ap_method": val.visual.EXPECTED_AP_METHOD,
            "rider_diagnostic_subtracted_from_fp": False, "history": history()}


def verify_report(report, weights, spec):
    for key, expected in {"split": "test", "image_count": spec["images"],
                          "ap_method": spec["ap_method"], "image_list_sha256": spec["image_list_sha256"],
                          "manifest_sha256": spec["alias_manifest_sha256"]}.items():
        check(report[key], expected, key)
    check(report["weights"]["sha256"], spec["sha256"][str(weights)], "checkpoint")
    check(report["eval_settings"], dict(canonical_classes=CLASSES, imgsz=640, device="0",
          batch=16, standard_map=val.MAP, operational=val.OP), "evaluation settings")
    for section in ("standard_map", "operational_conf_0_4"):
        check({k: v["gt_boxes"] for k, v in report[section]["per_class"].items()},
              spec["per_class_gt"], section)


def tables(reports):
    def row(metric, values, **fields):
        pre, v2, v3 = values
        return dict(**fields, metric=metric, pretrained=pre, v2=v2, v3=v3,
                    v3_vs_pretrained=round(v3 - pre, 4), v3_vs_v2=round(v3 - v2, 4))

    maps = [r["standard_map"] for r in reports]
    ops = [r["operational_conf_0_4"] for r in reports]
    overall = [row(k, [m[k] for m in maps]) for k in ("mAP50", "mAP50_95")]
    for group in ("micro", "macro", "diagnostics"):
        for k in ops[0][group]:
            overall.append(row(f"{group}_{k}", [op[group][k] for op in ops]))
    classes = []
    for c in CLASSES:
        for section, keys in ((maps, ("ap50", "ap50_95")), (ops, ("tp", "fp", "fn", "precision", "recall", "f1"))):
            for k in keys:
                classes.append(row(k, [s["per_class"][c][k] for s in section],
                                   **{"class": c, "gt_boxes": maps[0]["per_class"][c]["gt_boxes"]}))
    return {"overall": overall, "per_class": classes}


def side_by_side(validation, test):
    reference = {r["metric"]: r for r in validation["overall"]}
    return [{"metric": r["metric"], "model": m, "val": reference[r["metric"]][m], "test_v3": r[m]}
            for r in test["overall"] for m in MODELS]


def visual_examples(dataset, out):
    paths = sorted((dataset / "images/test_v3").glob("*.jpg"))
    preds = [val.visual.predict_op_paths(ROOT / w, paths, OPTIONS["imgsz"], OPTIONS["op_conf"],
             OPTIONS["op_nms_iou"], OPTIONS["max_det"], OPTIONS["device"], OPTIONS["batch"]) for w in WEIGHTS[1:]]
    deltas = {}
    scored = {}
    for path, v2, v3 in zip(paths, *preds, strict=True):
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        gt = val.visual.load_yolo_gt_boxes(dataset / "labels/test_v3" / (path.stem + ".txt"), w, h)
        stats = [val.visual.compute_image_op_stats(p, gt) for p in (v2, v3)]
        deltas[path.stem] = val.exact_f1(stats[1]) - val.exact_f1(stats[0])
        scored[path.stem] = path, gt, (v2, v3), stats
    counts, selected = val.rank_examples(deltas)
    examples = []
    for group, stems in selected.items():
        for rank, stem in enumerate(stems, 1):
            path, gt, predictions, stats = scored[stem]
            image = cv2.imread(str(path))
            panels = [val.visual.draw_panel(image, gt["boxes"], gt["cls"], None, stem, "Ground truth")]
            for model, pred, stat in zip(MODELS[1:], predictions, stats, strict=True):
                panels.append(val.visual.draw_panel(image, pred["boxes"], pred["cls"], pred["scores"],
                              model, "TP={tp} FP={fp} FN={fn} F1={f1:.4f}".format(**stat)))
            name = f"{group}_{rank}_{stem}.jpg"
            if not cv2.imwrite(str(out / name), np.hstack(panels)):
                raise OSError(f"Could not write {name}")
            examples.append(dict(group=group, stem=stem, grid=name, v3_vs_v2_f1=float(deltas[stem]),
                                 models=dict(zip(MODELS[1:], stats))))
    return {"v3_vs_v2_counts": counts, "examples": examples}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--allow-final-test", action="store_true", required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("~/datasets/bdd100k_yolo_v3"))
    parser.add_argument("--out-dir", type=Path, default=ROOT / RUNS / "eval_final_test_v3")
    args = parser.parse_args(argv)
    dataset = args.dataset_root.expanduser().resolve()
    out = args.out_dir.expanduser().resolve()
    if out.is_relative_to(dataset) or (out.exists() and any(out.iterdir())):
        raise ValueError("Choose an empty output location outside the dataset")
    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp)
        spec = freeze(dataset, view)
        out.mkdir(parents=True, exist_ok=True)
        dump(out / "frozen_eval_spec_v3.json", spec, mode="x")
        if spec["history"]["status"] == "prior_result_artifact_candidates":
            raise ValueError("Possible prior evaluation; see the frozen history audit")
        reports = []
        for weights, suffix in zip(WEIGHTS, FILES, strict=True):
            result = out / f"test_v3_2000_{suffix}.json"
            cmd = [sys.executable, str(ROOT / EVALUATOR), "--weights", str(ROOT / weights),
                   "--dataset-root", str(view), "--manifest", str(view / "manifest.json"),
                   "--split", "test", "--allow-final-test", "--out", str(result)]
            for key, value in OPTIONS.items():
                cmd.extend(["--" + key.replace("_", "-"), str(value)])
            subprocess.run(cmd, check=True)
            report = json.loads(result.read_bytes())
            verify_report(report, weights, spec)
            reports.append(report)
    comparison = tables(reports)
    for key, rows in comparison.items():
        with (out / f"test_v3_{key}_3models.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    reference = (ROOT / REFERENCE).read_bytes()
    check(hashlib.sha256(reference).hexdigest(), PINS[REFERENCE], "validation comparison")
    comparison.update(split="test_v3", image_count=spec["images"], gt_boxes=spec["gt_boxes"],
                      val_vs_test_v3=side_by_side(json.loads(reference), comparison),
                      visual=visual_examples(dataset, out))
    dump(out / "test_v3_3model_comparison.json", comparison)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
