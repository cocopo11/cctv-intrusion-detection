"""Offline comparison tests with a miniature held-out dataset."""

import csv
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tools import compare_yolo_v3_final as final


def report(score, counts):
    maps = {c: dict(gt_boxes=n, ap50=score, ap50_95=score) for c, n in counts.items()}
    op = {c: dict(gt_boxes=n, tp=0, fp=1, fn=n, precision=0, recall=0, f1=0) for c, n in counts.items()}
    return dict(standard_map=dict(mAP50=score, mAP50_95=score, per_class=maps),
                operational_conf_0_4=dict(per_class=op, micro=dict(tp=0, fp=6, fn=sum(counts.values()),
                precision=0, recall=0, f1=0), macro=dict(precision=0, recall=0, f1=0),
                diagnostics=dict(person_fp_matching_unmapped_rider=1)))


HISTORY = final.history


class FinalComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dataset = self.root / "dataset"
        self.out = self.root / "output"
        self.args = ["--dataset-root", str(self.dataset), "--out-dir", str(self.out)]
        self.allowed = ["--allow-final-test", *self.args]
        self.counts = dict.fromkeys(final.CLASSES, 1)
        pins = {}
        self.pins = pins
        sizes = dict.fromkeys(final.SIZES, 1)
        sizes[final.TEST] = 3
        self.start(patch.multiple(final, ROOT=self.root, PINS=pins, SIZES=sizes, GT_TOTAL=6))
        self.audit = self.start(patch.object(final, "history", return_value={"status": "no_evidence_in_checked_scope"}))
        for p in (*final.WEIGHTS, final.EVALUATOR):
            self.put(p, str(p).encode())
        for k in sizes:
            self.put(final.SPLITS / f"{k}.txt", b"c\na\nb\n" if k == final.TEST else (k + "\n").encode())
        records = []
        for kind in ("images", "labels"):
            (self.dataset / kind / "test_v3").mkdir(parents=True)
        for stem in "abc":
            img = self.dataset / "images/test_v3" / f"{stem}.jpg"
            cv2.imwrite(str(img), np.zeros((20, 20, 3), np.uint8))
            (self.dataset / "labels/test_v3" / f"{stem}.txt").write_text(
                "".join(f"{i} .5 .5 .5 .5\n" for i in range(6)) if stem == "a" else "")
            records.append(dict(stem=stem, sha256=final.val.sha256_file(img),
                                unmapped_rider_boxes=[[1, 2, 3, 4]] if stem == "b" else []))
        self.put(final.MANIFEST, json.dumps({"records": {"test_v3": records, "val": []}}).encode())
        self.put(final.VALIDATION, json.dumps(dict(split_list_sha256={},
                 splits=dict(test_v3=dict(class_boxes=self.counts)))).encode())
        self.validation = final.tables([report(0.9, self.counts) for _ in final.MODELS])
        self.put(final.REFERENCE, json.dumps(self.validation).encode())

    def start(self, patcher):
        obj = patcher.start()
        self.addCleanup(patcher.stop)
        return obj

    def put(self, path, data):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self.pins[path] = hashlib.sha256(data).hexdigest()

    def test_explicit_guard_before_access(self):
        with patch.object(final, "freeze") as freeze, redirect_stderr(io.StringIO()):
            for flag in ([], ["--allow-final"]):
                with self.assertRaises(SystemExit):
                    final.main(flag + self.args)
            freeze.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_hash_rejections_before_evaluation(self):
        with patch.object(final.subprocess, "run") as gpu:
            for path in self.pins:
                with self.subTest(path=path):
                    file = self.root / path
                    original = file.read_bytes()
                    file.write_bytes(original + b" ")
                    with self.assertRaisesRegex(ValueError, "mismatch"):
                        final.main(self.allowed)
                    file.write_bytes(original)
            gpu.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_every_overlap_rejected_before_evaluation(self):
        with patch.object(final.subprocess, "run") as gpu:
            for name in final.SIZES.keys() - {final.TEST}:
                path = final.SPLITS / f"{name}.txt"
                orig = (self.root / path).read_bytes()
                self.put(path, b"b\n")
                with self.assertRaisesRegex(ValueError, "overlap"):
                    final.main(self.allowed)
                self.put(path, orig)
            gpu.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_gt_mismatch_before_evaluation(self):
        (self.dataset / "labels/test_v3/a.txt").write_text("")
        with patch.object(final.subprocess, "run") as gpu, self.assertRaisesRegex(ValueError, "class counts"):
            final.main(self.allowed)
        gpu.assert_not_called()

    def test_freeze_reports_grids_and_validation_reference(self):
        calls = []

        def evaluate(cmd, check):
            self.assertTrue(check)
            self.assertIn("--allow-final-test", cmd)
            args = dict(zip(cmd[2:cmd.index("--allow-final-test"):2], cmd[3:cmd.index("--allow-final-test"):2]))
            self.assertEqual(args["--split"], "test")
            spec = json.loads((self.out / "frozen_eval_spec_v3.json").read_bytes())
            weight = Path(args["--weights"]).relative_to(self.root)
            calls.append(weight)
            view = Path(args["--dataset-root"])
            for kind in ("images", "labels"):
                self.assertEqual((view / kind / "test").resolve(), self.dataset / kind / "test_v3")
            alias = Path(args["--manifest"])
            riders = {r["stem"]: r["unmapped_rider_boxes"] for r in json.loads(alias.read_bytes())["records"]["test"]}
            self.assertEqual(riders, {"a": [], "b": [[1, 2, 3, 4]], "c": []})
            self.assertEqual(spec["unmapped_rider_boxes"], 1)
            self.assertEqual(spec["overlap_counts"], dict.fromkeys(final.SIZES.keys() - {final.TEST}, 0))
            for key, value in final.OPTIONS.items():
                self.assertEqual(cmd[cmd.index("--" + key.replace("_", "-")) + 1], str(value))
            score = (0.3, 0.6, 0.5)[len(calls) - 1]
            result = report(score, self.counts)
            result.update(split="test", image_count=3, ap_method=final.val.visual.EXPECTED_AP_METHOD,
                          image_list_sha256=hashlib.sha256(b"a\nb\nc\n").hexdigest(),
                          manifest_sha256=final.val.sha256_file(alias), weights=dict(sha256=self.pins[weight]),
                          eval_settings=dict(imgsz=640, device="0", batch=16, canonical_classes=final.CLASSES,
                                             standard_map=final.val.MAP, operational=final.val.OP))
            final.dump(Path(cmd[cmd.index("--out") + 1]), result)

        empty = dict(boxes=np.empty((0, 4)), cls=np.array([], dtype=int), scores=np.array([]))
        one = dict(boxes=np.array([[5, 5, 15, 15]]), cls=np.array([0]), scores=np.array([0.9]))
        with patch.object(final.subprocess, "run", side_effect=evaluate), patch.object(
                final.val.visual, "predict_op_paths", side_effect=[[empty, empty, empty], [one, one, empty]]):
            self.assertEqual(final.main(self.allowed), 0)
        self.assertEqual(calls, list(final.WEIGHTS))
        result = json.loads((self.out / "test_v3_3model_comparison.json").read_bytes())
        self.assertEqual(result["visual"]["v3_vs_v2_counts"], dict(improved=1, regressed=1, tied=1))
        for example in result["visual"]["examples"]:
            self.assertEqual(cv2.imread(str(self.out / example["grid"])).shape[1], 3 * 480)
        self.assertEqual(result["val_vs_test_v3"][2], dict(metric="mAP50", model="v3", val=0.9, test_v3=0.5))
        for group in ("overall", "per_class"):
            with (self.out / f"test_v3_{group}_3models.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(result[group]))
            self.assertEqual([float(rows[0][k]) for k in (*final.MODELS, "v3_vs_pretrained", "v3_vs_v2")],
                             [0.3, 0.6, 0.5, 0.2, -0.1])
        by_metric = {r["metric"]: r["v3"] for r in result["overall"]}
        self.assertEqual(by_metric["micro_fp"], 6)
        self.assertEqual(by_metric["diagnostics_person_fp_matching_unmapped_rider"], 1)

    def test_history_records_scope_and_artifact_evidence(self):
        audit = self.audit
        # Exercise the real scanner in an isolated repository.
        audit.side_effect = HISTORY
        def git(*args):
            subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                            *args], cwd=self.root, check=True, capture_output=True)

        git("init")
        docs = self.root / "docs"
        docs.mkdir()
        (docs / "plan.md").write_text("Prepare the test_v3 comparison runner.\n")
        git("add", "docs")
        git("commit", "-m", "Prepare test_v3 runner")
        result = audit()
        self.assertEqual(result["docs_references"]["docs/plan.md"]["lines"], [1])
        self.assertEqual(len(result["git_matching_commits"]), 1)
        self.assertEqual(result["status"], "references_for_review")
        run = self.root / final.RUNS / "eval_final_test_v3"
        run.mkdir()
        (run / "test_v3_2000_v3_best.json").touch()
        result = audit()
        self.assertIn(str(run.relative_to(self.root)), result["result_artifact_candidates"])
        self.assertEqual(result["status"], "prior_result_artifact_candidates")

    def test_rank_examples_breaks_exact_ties_by_stem(self):
        delta = final.val.exact_f1(dict(tp=1, fp=1, fn=0)) - Fraction(1, 2)
        self.assertEqual(delta, Fraction(1, 6))
        counts, selected = final.val.rank_examples(dict(z=delta, b=delta, c=1, d=-delta, a=-delta, e=0))
        self.assertEqual(counts, dict(improved=3, regressed=2, tied=1))
        self.assertEqual(selected, dict(improved=["c", "b", "z"], regressed=["a", "d"]))


if __name__ == "__main__":
    unittest.main()
