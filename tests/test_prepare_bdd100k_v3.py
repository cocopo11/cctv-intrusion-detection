"""Offline regression tests for BDD100K six-class dataset preparation."""

from collections import Counter
from contextlib import contextmanager
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np

from tools import prepare_bdd100k_yolo_v3 as prep


def stem(i):
    return f"{i:08x}-00000000"


def box(category="car", coords=(0, 0, 32, 32)):
    return {"category": category, "box2d": dict(zip(("x1", "y1", "x2", "y2"), coords))}


def document(name, objects):
    return {"name": name, "frames": [{"objects": objects}],
            "attributes": {"weather": "rainy", "scene": "city street", "timeofday": "night"}}


@contextmanager
def archive(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for key, value in files.items():
            z.writestr(key, value)
    with zipfile.ZipFile(buf) as z:
        yield z


def record(i, source="test", tags=("car",)):
    return prep.Annotation(stem(i), source, {"scene": "highway"}, Counter(car=1),
                           Counter(small=1), set(tags))


def config(target=2):
    return {"seed": 42, "split_targets": {"test_v3": target}, "image_floors": {"test_v3": {}},
            "background_targets": {"test_v3": 0}, "max_image_fractions": {}}


def pick(pool, cfg, reject=()):
    registry = prep.Registry(0)

    def accept(rec):
        if rec.stem in reject:
            return False
        registry.prefixes.add(rec.prefix)
        return True

    return prep.select("test_v3", pool, [], cfg, registry, accept)


def jpeg(i):
    noise = np.random.default_rng(i).integers(0, 256, size=(8, 9, 3), dtype=np.uint8)
    img = cv2.resize(noise, (1280, 720))
    return cv2.imencode(".jpg", img)[1].tobytes()


class PreparationTests(unittest.TestCase):
    def test_official_test_only_and_exact_shortfall(self):
        pool = [record(1), record(2, "train"), record(3, "val")]
        with self.assertRaisesRegex(ValueError, r"100k/test image shortfall=1"):
            pick(pool, config())
        self.assertEqual(pick(pool, config(1)), pool[:1])

    def test_prefix_exclusion_including_cross_source(self):
        twin = stem(1)[:-1] + "a"
        with archive({f"100k/{s}/{n}.json": json.dumps(document(n, []))
                      for s, n in [("train", stem(1)), ("test", twin)]}) as z:
            _, blocked = prep.index_labels(z, [])
        self.assertEqual(blocked, {"00000001"})
        registry = prep.Registry(0)
        registry.add(stem(1), "a"*64, "1"*16)
        self.assertEqual(registry.conflict(twin, "b"*64, "2"*16), "stem_or_prefix")

    def test_identity_and_invalid_boxes_fail_closed(self):
        for doc in (document(stem(2), []), {"name": stem(1), "frames": []},
                    document(stem(1), [box(coords=(0, 0, float("nan"), 32))])):
            with self.subTest(doc=doc), archive({f"100k/test/{stem(1)}.json": json.dumps(doc)}) as z:
                with self.assertRaises(ValueError):
                    prep.annotation(z, "test", stem(1), [])

    def test_background_keeps_unmapped_rider(self):
        doc = document(stem(1), [box("rider"), box("traffic sign"), box(coords=(1, 1, 1.5, 3))])
        with archive({f"100k/test/{stem(1)}.json": json.dumps(doc)}) as z:
            rec, rows, riders = prep.annotation(z, "test", stem(1), ["rainy"])
        self.assertEqual(rec.tags, {"background", "night", "adverse_weather"})
        self.assertEqual(riders, [[0, 0, 32, 32]])
        self.assertEqual(prep.label_bytes(rows), b"")

    def test_area_boundaries_clipping_and_yolo_validation(self):
        doc = document(stem(1), [box(coords=(-4, 0, 31, 32)), box(), box(coords=(0, 0, 96, 96))])
        with archive({f"100k/test/{stem(1)}.json": json.dumps(doc)}) as z:
            rec, rows, _ = prep.annotation(z, "test", stem(1), [])
        self.assertEqual(rec.sizes, {"small": 1, "medium": 1, "large": 1})
        self.assertEqual(prep.area_bucket(9215.9), "medium")
        prep.validate_label(prep.label_bytes(rows), rows)
        for bad in (b"", b"2 nan 0 1 1", b"2 0 0 0 1", b"6 0 0 1 1", b"2 1 1 1"):
            with self.assertRaises(ValueError):
                prep.validate_label(bad, rows[:1])

    def test_seed_and_quotas_survive_rejections(self):
        pool = [record(i, tags=("background",) if i < 3 else ("motor", "night")) for i in range(10)]
        cfg = config(4)
        cfg["background_targets"]["test_v3"] = 1
        cfg["image_floors"]["test_v3"] = {"night": 3, "motor": 3}
        result = pick(pool, cfg, [stem(0), stem(1)])
        self.assertEqual(result, pick(reversed(pool), cfg, [stem(0), stem(1)]))
        self.assertEqual(sum("background" in r.tags for r in result), 1)
        with self.assertRaisesRegex(ValueError, "'background': 1"):
            pick(pool, cfg, [stem(0), stem(1), stem(2)])

    def test_anti_skew_cap_includes_locked_images(self):
        cfg = config()
        cfg["max_image_fractions"] = {"scene": {"highway": 0.5}}
        rec = record(3)
        rec.attrs["scene"] = "tunnel"
        result = prep.select("test_v3", [record(2), rec], [record(1)], cfg,
                             prep.Registry(0), lambda _: True)
        self.assertEqual([r.stem for r in result], [stem(1), stem(3)])

    def test_exact_and_perceptual_duplicates(self):
        for threshold in (0, 1):
            registry = prep.Registry(threshold)
            registry.add(stem(1), "a"*64, "0"*16)
            self.assertEqual(registry.conflict(stem(2), "a"*64, "f"*16), "exact_sha256")
            self.assertEqual(registry.conflict(stem(2), "b"*64, "0"*16), "near_dhash64")
            self.assertEqual(registry.conflict(stem(2), "b"*64, "0"*15+"1"),
                             "near_dhash64" if threshold else None)

    def test_range_checks_and_retry_position(self):
        reader = prep.RangeReader.__new__(prep.RangeReader)
        reader.url, reader.size, reader.pos, reader.bytes_fetched = "http://example.invalid", 9, 2, 0

        def response(status, interval, payload):
            body = io.BytesIO(payload)
            body.status, body.headers = status, {"Content-Range": interval}
            return body

        replies = [response(200, "", b"too long"), response(206, "bytes 0-2/9", b"bad"),
                   response(206, "bytes 2-4/9", b"abc")]
        with patch("urllib.request.urlopen", side_effect=replies) as fetch:
            self.assertEqual(reader.read(3), b"abc")
            self.assertTrue(all(c.args[0].get_header("Range") == "bytes=2-4" for c in fetch.call_args_list))
        with patch("urllib.request.urlopen", side_effect=lambda *a, **k: response(206, "bytes 5-7/9", b"x")):
            with self.assertRaises(OSError):
                reader.read(3)
        self.assertEqual(reader.pos, 5)

    def test_atomic_write_failure_preserves_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "image.jpg"
            dest.write_bytes(b"old")
            with patch.object(Path, "replace", side_effect=OSError), self.assertRaises(OSError):
                prep.atomic_write(dest, b"new")
            self.assertEqual(list(dest.parent.iterdir()), [dest])
            self.assertEqual(dest.read_bytes(), b"old")

    def test_image_correspondence_crc_cache_and_decode(self):
        data = jpeg(1)
        rec = record(1)
        with archive({f"bdd100k/images/100k/test/{rec.stem}.jpg": data}) as z, tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            prep.atomic_write(cache / "100k/test" / (rec.stem + ".jpg"), b"bad cache")
            members = prep.image_members(z)
            self.assertEqual(prep.read_jpeg(z, members, cache, rec), data)
            with self.assertRaisesRegex(ValueError, "Missing official JPEG"):
                prep.read_jpeg(z, members, cache, record(1, "val"))
        self.assertEqual(len(prep.fingerprints(data)[1]), 16)
        with self.assertRaises(ValueError):
            prep.fingerprints(data[:-2])
        with self.assertRaises(ValueError):
            prep.fingerprints(cv2.imencode(".jpg", np.zeros((8, 9), np.uint8))[1].tobytes())

    def test_portable_yaml_and_audited_policy(self):
        cfg = json.loads((prep.CONFIG_DIR / "bdd100k_v3_selection_config.json").read_bytes())
        self.assertEqual(cfg["source_splits"], prep.SOURCE_SPLIT_MAP)
        self.assertEqual(cfg["official_test_audit"]["eligible"]["background_prefixes"],
                         cfg["background_targets"]["test_v3"])
        self.assertEqual(prep.training_yaml().decode().splitlines(), [
            "path: ~/datasets/bdd100k_yolo_v3", "train: images/train", "val: images/val", "names:",
            "  0: person", "  1: bicycle", "  2: car", "  3: motorcycle", "  4: bus", "  5: truck"])

    def test_offline_build_locked_bytes_reports_and_gt_grids(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.exercise_build(Path(tmp))

    def exercise_build(self, repo):
        labels, images, counts = {}, {}, {}
        manifests = {"old": {}, "prev": {}}
        cfg = config()
        cfg.update(split_targets={"train": 3, "val": 2, "test_v3": 2},
                   background_targets=dict.fromkeys(prep.SOURCE_SPLIT_MAP, 1),
                   image_floors={k: {} for k in prep.SOURCE_SPLIT_MAP},
                   adverse_weather=["rainy"], duplicates={"maximum_hamming_distance": 0})
        v2, out = repo / "v2", repo / "out"
        lists = repo / "configs/yolo_finetune/splits"
        for source, ids in [("train", [1, 2, 3]), ("val", [4, 5]), ("test", [6, 7, 8, 9])]:
            for i in ids:
                s = stem(i)
                objects = [] if i in (2, 5, 8) else [box(k, (0, 0, 25, 25)) for k in prep.base.BDD_TO_CANONICAL_ID]
                labels[f"100k/{source}/{s}.json"] = json.dumps(document(s, objects))
                data = jpeg(i)
                images[f"100k/{source}/{s}.jpg"] = data
                if i in (1, 2, 4, 5):
                    prep.atomic_write(v2 / "images" / source / (s+".jpg"), data)
                    text = "".join(f"{cid} 0.009766 0.017361 0.019531 0.034722\r\n"
                                   for cid in range(len(objects)))
                    prep.atomic_write(v2 / "labels" / source / (s+".txt"), text.encode())
        for version, name, split, ids in [
                ("old", "seed42_train", "train", [1]), ("old", "seed42_val", "val", [4]),
                ("old", "seed42_test", "test", [6]), ("prev", "v2_seed42_train", "train", [2, 1]),
                ("prev", "v2_seed42_val", "val", [5, 4]), ("prev", "v2_seed42_test_v2", "test_v2", [7])]:
            entries = []
            for i in ids:
                source = "test" if split == "test_v2" else split
                sha, dh = prep.fingerprints(images[f"100k/{source}/{stem(i)}.jpg"])
                entries.append({"stem": stem(i), "sha256": sha, "dhash64": dh})
            manifests[version][split] = entries
            counts[name] = len(ids)
            prep.atomic_write(lists / (name+".txt"), "".join(stem(i)+"\r\n" for i in ids).encode())
        for version, path in [("old", "data_prep/manifest_seed42.json"),
                              ("prev", "data_prep_v2/manifest_v2_seed42.json")]:
            prep.atomic_write(repo / "runs/yolo_finetune" / path, json.dumps({"records": manifests[version]}).encode())
        with archive(labels) as lz, archive(images) as iz, patch.object(prep, "HISTORICAL_COUNTS", counts):
            prep.build(out, cfg, lz, iz, repo / "cache", v2, repo)
        for p in v2.rglob("*"):
            if p.is_file():
                self.assertEqual(p.read_bytes(), (out / p.relative_to(v2)).read_bytes())
        self.assertEqual((out / "splits/v3_seed42_val.txt").read_bytes(), (lists / "v2_seed42_val.txt").read_bytes())
        self.assertTrue((out / "splits/v3_seed42_train.txt").read_bytes().startswith((lists / "v2_seed42_train.txt").read_bytes()))
        self.assertEqual(set((out / "splits/v3_seed42_test_v3.txt").read_text().splitlines()), {stem(8), stem(9)})
        self.assertEqual({p.stem for p in (out / "gt_preview").glob("*.jpg")}, {"train", "val"})
        self.assertFalse((out / "gt_preview/test_v3").exists())
        report = json.loads((out / "validation_report_v3.json").read_bytes())
        for key in ("class_images", "class_boxes"):
            self.assertEqual(report["train_delta_vs_v2"][key]["motorcycle"], 1)
        self.assertEqual(report["train_delta_vs_v2"]["object_size_boxes"]["small"], 6)
        self.assertEqual(report["train_delta_vs_v2"]["object_size_images"]["small"], 1)
        self.assertEqual(report["train_delta_vs_v2"]["weather"]["rainy"], 1)
