"""Offline checks for pinned training and same-validation comparison."""

import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from tools import compare_yolo_v3_val as compare
from tools import train_yolo_drive as train

CONFIG = train.REPO_ROOT / "configs/yolo_finetune/train_v3_50ep_seed42.json"


def report(model, digest):
    ids = (0, 1, 2, 3, 5, 7) if model == "pretrained" else range(6)
    mapping = {str(mid): dict(model_name=c, canonical_id=i, canonical_name=c)
               for i, (mid, c) in enumerate(zip(ids, compare.CLASSES, strict=True))}
    aps = {c: dict(gt_boxes=n, ap50=0.5, ap50_95=0.25) for c, n in compare.GT.items()}
    metrics = dict(tp=1, fp=1, fn=1, precision=0.5, recall=0.5, f1=0.5)
    return dict(
        split="val", image_count=1000, image_list_sha256=compare.VAL_SHA, manifest_sha256=compare.MANIFEST_SHA,
        ap_method=compare.visual.EXPECTED_AP_METHOD,
        weights=dict(sha256=digest, num_model_classes=80 if model == "pretrained" else 6,
                     model_to_canonical_map=mapping),
        eval_settings=dict(imgsz=640, device="0", batch=16, canonical_classes=compare.CLASSES,
                           standard_map=compare.MAP.copy(), operational=compare.OP.copy()),
        standard_map=dict(mAP50=0.5, mAP50_95=0.25, classes_evaluated=6, per_class=aps),
        operational_conf_0_4=dict(micro=dict(metrics, fn=12692), macro=dict(precision=0.5, recall=0.5, f1=0.5),
                                  per_class={c: dict(metrics, gt_boxes=n) for c, n in compare.GT.items()},
                                  diagnostics=dict(person_fp_matching_unmapped_rider=3)),
    )


class Training(unittest.TestCase):
    def test_committed_pins(self):
        args = train.parse_args(["--config", str(CONFIG)])
        expected = dict(optimizer="AdamW", lr0=0.001, lrf=0.01, momentum=0.9, weight_decay=0.0005,
                        warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.0, cos_lr=False,
                        close_mosaic=10, amp=True, nbs=64, batch=16, imgsz=640, epochs=50,
                        workers=4, device="0", seed=42, deterministic=True, box=7.5, cls=0.5,
                        dfl=1.5, mosaic=1.0, expected_weights_sha256=compare.PINS[compare.WEIGHTS[0]],
                        expected_environment=dict(python="3.13.13", torch="2.14.1+cu130", ultralytics="8.4.224"))
        self.assertEqual({k: getattr(args, k) for k in expected}, expected)

    def test_cli_precedence_and_legacy(self):
        legacy = train.parse_args([])
        self.assertEqual((legacy.optimizer, legacy.lr0, legacy.name), ("auto", None, "train_50ep_seed42"))
        with tempfile.TemporaryDirectory() as d:
            config = json.loads(CONFIG.read_bytes())
            config.update(batch=8, cos_lr=True, epochs=30)
            path = Path(d) / "settings.json"
            path.write_text(json.dumps(config))
            args = train.parse_args(["--epochs", "12", "--config", str(path)])
            self.assertEqual((args.optimizer, args.batch, args.cos_lr, args.epochs), ("AdamW", 8, True, 12))
            self.assertEqual(args.data, train.REPO_ROOT / config["data"])
            config["optimiser"] = "auto"
            path.write_text(json.dumps(config))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train.parse_args(["--config", str(path)])

    def test_yaml_lifetime_and_exact_run(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "data.yaml"
            original = b"path: '~/dataset' # local\ntrain: images/train\nval: images/val\n"
            path.write_bytes(original)
            with patch.dict("os.environ", HOME=d), train.resolved_yaml(path) as resolved:
                self.assertTrue(resolved.is_file())
                self.assertEqual(resolved.read_text().splitlines()[0], f"path: {json.dumps(str(root / 'dataset'))}")
                self.assertEqual(path.read_bytes(), original)
            self.assertFalse(resolved.exists())
            with patch.object(train, "REPO_ROOT", root):
                args = train.parse_args(["--config", str(CONFIG)])
                self.assertEqual(train.select_run(args), root / train.V3_RUN)
                (root / train.V3_RUN).mkdir(parents=True)
                with self.assertRaises(FileExistsError):
                    train.main(["--config", str(CONFIG)])
                args.name = "another"
                with self.assertRaises(ValueError):
                    train.select_run(args)

    def test_weight_mismatch_before_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "yolo11n.pt").touch()
            cfg = json.loads(CONFIG.read_bytes())
            (root / cfg["data"]).parent.mkdir(parents=True)
            (root / cfg["data"]).touch()
            with patch.object(train, "REPO_ROOT", root), patch.object(train, "query_gpu_state", return_value=(None, [])):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    train.main(["--config", str(CONFIG)])
            self.assertFalse((root / train.V3_RUN).exists())

    def test_training_entry_point_reports_actual_updates(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            cfg = json.loads(CONFIG.read_bytes())
            yaml = root / cfg["data"]
            yaml.parent.mkdir(parents=True)
            yaml.write_text("path: ~/dataset\n")
            (root / cfg["weights"]).touch()
            cfg["expected_weights_sha256"] = hashlib.sha256(b"").hexdigest()
            cfg["expected_environment"]["python"] = sys.version.split()[0]
            config = root / "train.json"
            config.write_text(json.dumps(cfg))
            callbacks = {}
            torch = MagicMock(__version__=cfg["expected_environment"]["torch"])
            torch.cuda.is_available.return_value = False
            torch.backends.cudnn.version.return_value = 1
            torch.version.cuda = None
            torch.load.return_value = {}
            ultra = MagicMock(__version__=cfg["expected_environment"]["ultralytics"])
            ultra.YOLO.return_value.add_callback.side_effect = callbacks.__setitem__
            utils = MagicMock()
            applied = {"optimizer": "AdamW", "nbs": 64}
            utils.YAML.load.return_value = applied

            def simulate(**kwargs):
                out = Path(kwargs["save_dir"])
                self.assertEqual(out, root / train.V3_RUN)
                self.assertFalse(Path(kwargs["data"]).is_relative_to(out))
                self.assertIn(str(Path.home()), Path(kwargs["data"]).read_text())
                for k in ("optimizer", "lr0", "nbs", "mosaic", "device", "amp", "box"):
                    self.assertEqual(kwargs[k], cfg[k])
                opt = MagicMock(param_groups=[])
                loader = MagicMock(dataset=range(17))
                trainer = SimpleNamespace(optimizer=opt, train_loader=loader, test_loader=SimpleNamespace(dataset=range(7)),
                                          args=kwargs)
                callbacks["on_train_start"](trainer)
                after = opt.register_step_post_hook.call_args.args[0]
                for trainer.epoch, skips in enumerate(([0, 1, 0], [1])):
                    callbacks["on_train_epoch_start"](trainer)
                    for opt.found_inf in skips:
                        after(opt, (), {})
                (out / "weights").mkdir()
                for checkpoint in ("best.pt", "last.pt"):
                    (out / "weights" / checkpoint).touch()
                (out / "args.yaml").touch()

            ultra.YOLO.return_value.train.side_effect = simulate
            stack.enter_context(patch.dict(sys.modules, {"torch": torch, "ultralytics": ultra, "ultralytics.utils": utils}))
            stack.enter_context(patch.object(train, "REPO_ROOT", root))
            stack.enter_context(patch.object(train, "query_gpu_state", return_value=(0, [])))
            stack.enter_context(patch.object(train, "inspect_detect_head", return_value={}))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            self.assertEqual(train.main(["--config", str(config)]), 0)
            saved = json.loads((root / train.V3_RUN / "train_run_report.json").read_bytes())
            self.assertEqual(saved["optimizer_steps_per_epoch"], {"1": 2, "2": 0})
            self.assertEqual(saved["total_optimizer_updates"], 2)
            self.assertEqual(saved["dataset_counts"], {"train": 17, "val": 7})
            self.assertEqual(saved["applied_args_yaml"], applied)
            self.assertTrue(saved["base_weights"]["unchanged"])


class Comparison(unittest.TestCase):
    def test_holdout_rejected_before_io(self):
        with tempfile.TemporaryDirectory() as d, patch.object(compare, "verify_inputs") as verify:
            out = Path(d) / "new"
            for split in ("test", "test_v2", "test_v3", "train"):
                with self.subTest(split=split), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    compare.main(["--out-dir", str(out), "--split", split])
            verify.assert_not_called()
            self.assertFalse(out.exists())

    def test_invariant_mismatches(self):
        good = report("pretrained", "base")
        for keys in (("split",), ("image_count",), ("image_list_sha256",), ("manifest_sha256",), ("ap_method",),
                     ("weights", "sha256"), ("weights", "model_to_canonical_map"), ("weights", "num_model_classes"),
                     ("eval_settings", "operational", "conf"), ("eval_settings", "standard_map", "nms_iou"),
                     ("eval_settings", "canonical_classes"), ("standard_map", "per_class", "person", "gt_boxes"),
                     ("operational_conf_0_4", "per_class", "bus", "gt_boxes")):
            with self.subTest(keys=keys):
                bad = copy.deepcopy(good)
                obj = bad
                for key in keys[:-1]:
                    obj = obj[key]
                obj[keys[-1]] = None
                with self.assertRaises(ValueError):
                    compare.verify_report(bad, "pretrained", "base")

    def test_verified_inputs_and_single_evaluator_call(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            dataset = root / "dataset"
            pins = {}
            for path in compare.PINS:
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"fixture")
                pins[path] = compare.sha256_file(target)
            for folder in ("images", "labels"):
                (dataset / folder / "val").mkdir(parents=True)
            img = dataset / "images/val/a.jpg"
            cv2.imwrite(str(img), np.zeros((20, 30, 3), dtype=np.uint8))
            label = dataset / "labels/val/a.txt"
            label.touch()
            manifest = root / compare.MANIFEST
            manifest.write_text(json.dumps({"records": {"val": [{"stem": "a", "sha256": compare.sha256_file(img)}]}}))
            pins[compare.MANIFEST] = compare.sha256_file(manifest)
            stack.enter_context(patch.multiple(compare, REPO_ROOT=root, PINS=pins, MANIFEST_SHA=pins[compare.MANIFEST],
                                               VAL_SHA=hashlib.sha256(b"a\n").hexdigest(),
                                               LABELS_SHA=hashlib.sha256(hashlib.sha256(b"").digest()).hexdigest()))
            for model, weights, path in zip(compare.MODELS[:2], compare.WEIGHTS[:2], compare.BASELINES, strict=True):
                (root / path).write_text(json.dumps(report(model, pins[weights])))
                pins[path] = compare.sha256_file(root / path)
            best = root / compare.WEIGHTS[2]
            best.parent.mkdir(parents=True)
            best.touch()
            digest = compare.sha256_file(best)
            (root / compare.V3_RUN / "train_run_report.json").write_text(json.dumps({"checkpoints": {"best_pt_sha256": digest}}))
            out = root / "result"
            argv = ["--dataset-root", str(dataset), "--out-dir", str(out)]

            def evaluate(cmd, check):
                self.assertTrue(check)
                for flag, value in (("--split", "val"), ("--manifest", str(manifest)), ("--weights", str(best))):
                    self.assertEqual(cmd[cmd.index(flag) + 1], value)
                self.assertEqual(cmd[1], str(root / compare.EVALUATOR))
                Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(report("v3", digest)))

            run = stack.enter_context(patch.object(compare.subprocess, "run", side_effect=evaluate))
            for path in (*[root / p for p in pins], label, img, best):
                with self.subTest(path=path):
                    original = path.read_bytes()
                    path.write_bytes(original + b"!")
                    with self.assertRaises(ValueError):
                        compare.main(argv)
                    self.assertFalse(out.exists())
                    run.assert_not_called()
                    path.write_bytes(original)
            def invalid_evaluation(cmd, check):
                evaluate(cmd, check)
                result = Path(cmd[cmd.index("--out") + 1])
                bad = json.loads(result.read_bytes())
                bad["manifest_sha256"] = None
                result.write_text(json.dumps(bad))

            with patch.object(compare.subprocess, "run", side_effect=invalid_evaluation), patch.object(
                compare.visual, "predict_op_paths"
            ) as unused:
                with self.assertRaisesRegex(ValueError, "manifest_sha256"):
                    compare.main(argv)
                unused.assert_not_called()
                self.assertFalse(out.exists())

            pred = dict(boxes=np.empty((0, 4)), cls=np.array([], dtype=int), scores=np.array([]))
            one = dict(boxes=np.array([[0, 0, 10, 10]]), cls=np.array([0]), scores=np.array([0.9]))
            predict = stack.enter_context(patch.object(compare.visual, "predict_op_paths",
                                                       side_effect=[[pred], [one], [pred]]))
            self.assertEqual(compare.main(argv), 0)
            run.assert_called_once()
            self.assertEqual([c.args[0] for c in predict.call_args_list], [root / p for p in compare.WEIGHTS])
            for call in predict.call_args_list:
                self.assertEqual(call.args[1:6], ([img], 640, 0.4, 0.5, 300))
            result = json.loads((out / "val_3model_comparison.json").read_bytes())
            self.assertEqual(result["visual"]["v3_vs_v2_counts"], dict(improved=1, regressed=0, tied=0))
            grid = out / result["visual"]["examples"][0]["grid"]
            self.assertEqual(cv2.imread(str(grid)).shape[1], 4 * 480)
            for name in ("overall", "per_class"):
                self.assertTrue((out / f"val1000_{name}_3models.csv").is_file())

    def test_table_deltas_and_deterministic_selection(self):
        reports = [report(model, model) for model in compare.MODELS]
        for r, score in zip(reports, (0.25, 0.8, 0.7), strict=True):
            r["standard_map"]["mAP50"] = score
            r["operational_conf_0_4"]["per_class"]["truck"]["f1"] = score
        tables = compare.tables(reports)
        for row in (tables["overall"][0], tables["per_class"][-1]):
            self.assertEqual([row[k] for k in (*compare.MODELS, "v3_vs_pretrained", "v3_vs_v2")],
                             [0.25, 0.8, 0.7, 0.45, -0.1])
        deltas = dict(z=1, d=1, a=1, b=2, k=-1, j=-1, i=-2, h=-3, q=0)
        counts, selected = compare.rank_examples(deltas)
        self.assertEqual(counts, dict(improved=4, regressed=4, tied=1))
        self.assertEqual(selected, dict(improved=["b", "a", "d"], regressed=["h", "i", "j"]))
        self.assertEqual(compare.rank_examples({"x": 0})[1], dict(improved=[], regressed=[]))
        self.assertEqual(compare.exact_f1(dict(tp=0, fp=0, fn=0)), 1)
