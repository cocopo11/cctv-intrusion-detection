#!/usr/bin/env python3
"""Build the BDD100K six-class expansion from the 2018 unified release."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from http.client import IncompleteRead
import json
import math
from pathlib import Path
import random
import re
import tempfile
import time
import urllib.request
import zipfile
import zlib

import cv2
import numpy as np

if __package__:
    from . import prepare_bdd100k_yolo as base
    from .prepare_bdd100k_yolo_v2 import sha256_file
else:
    import prepare_bdd100k_yolo as base
    from prepare_bdd100k_yolo_v2 import sha256_file

CONFIG_DIR = base.REPO_ROOT / "configs/yolo_finetune"
SOURCE_SPLIT_MAP = {"train": "train", "val": "val", "test_v3": "test"}
HISTORICAL_COUNTS = {
    "seed42_train": 1000, "seed42_val": 250, "seed42_test": 250,
    "v2_seed42_train": 5000, "v2_seed42_val": 1000, "v2_seed42_test_v2": 1000,
}
STEM = re.compile(r"[0-9a-f]{8}-[0-9a-f]{8}")
SIZE_NAMES = ("small", "medium", "large")
ATTRIBUTES = ("timeofday", "weather", "scene")


def area_bucket(area):
    if area < 1024:
        return "small"
    return "medium" if area < 9216 else "large"


@dataclass
class Annotation:
    stem: str
    source: str
    attrs: dict
    classes: Counter
    sizes: Counter
    tags: set
    degenerate_targets: int = 0
    degenerate_riders: int = 0

    @property
    def prefix(self):
        """Estimated sequence identifier (추정)."""
        return self.stem.split("-")[0]


def annotation(archive, source, stem, adverse):
    doc = json.loads(archive.read(f"100k/{source}/{stem}.json"))
    if doc["name"] != stem or len(doc["frames"]) != 1:
        raise ValueError(f"Invalid annotation identity or frames for {source}/{stem}")
    objects = doc["frames"][0]["objects"]
    if not isinstance(objects, list):
        raise ValueError(f"Missing object list for {stem}")
    attrs = {k: doc["attributes"].get(k) or "undefined" for k in ATTRIBUTES}
    classes, sizes = Counter(), Counter()
    rows, riders = [], []
    degenerate_targets = degenerate_riders = 0
    for obj in objects:
        cat = obj["category"]
        if cat not in base.BDD_TO_CANONICAL_ID and cat != "rider":
            continue
        bbox = obj["box2d"]
        coords = [float(bbox[k]) for k in ("x1", "y1", "x2", "y2")]
        if not all(map(math.isfinite, coords)):
            raise ValueError(f"Nonfinite box in {stem}")
        x1, y1, x2, y2 = [min(max(v, 0), limit)
                          for v, limit in zip(coords, (1280, 720, 1280, 720))]
        w, h = x2 - x1, y2 - y1
        if min(w, h) < 1:
            if cat == "rider":
                degenerate_riders += 1
            else:
                degenerate_targets += 1
            continue
        if cat == "rider":
            riders.append([x1, y1, x2, y2])
            continue
        classes[cat] += 1
        sizes[area_bucket(w * h)] += 1
        rows.append((base.BDD_TO_CANONICAL_ID[cat], (x1+x2)/2560, (y1+y2)/1440,
                     w/1280, h/720))
    tags = set(classes) or {"background"}
    if sizes["small"]:
        tags.add("small_object")
    if attrs["timeofday"] == "night":
        tags.add("night")
    if attrs["weather"] in adverse:
        tags.add("adverse_weather")
    return Annotation(stem, source, attrs, classes, sizes, tags, degenerate_targets, degenerate_riders), rows, riders


def index_labels(archive, adverse):
    pools = {src: {} for src in SOURCE_SPLIT_MAP.values()}
    sources = defaultdict(set)
    for name in archive.namelist():
        parts = name.split("/")
        if len(parts) != 3 or parts[0] != "100k" or parts[1] not in pools or not name.endswith(".json"):
            continue
        src, stem = parts[1], parts[2][:-5]
        if not STEM.fullmatch(stem) or stem in pools[src]:
            raise ValueError(f"Invalid or duplicate label member {name}")
        rec, _, _ = annotation(archive, src, stem, adverse)
        pools[src][stem] = rec
        sources[rec.prefix].add(src)
    return pools, {p for p, owners in sources.items() if len(owners) > 1}


def label_bytes(rows):
    return "".join(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
                   for cid, cx, cy, w, h in rows).encode()


def validate_label(data, rows):
    lines = data.decode("ascii").splitlines()
    if len(lines) != len(rows):
        raise ValueError("YOLO box count differs from ground truth")
    for line, (cid, *expected) in zip(lines, rows):
        fields = line.split()
        if len(fields) != 5 or fields[0] != str(cid):
            raise ValueError("Invalid YOLO row or class")
        values = tuple(map(float, fields[1:]))
        if not all(0 <= v <= 1 and abs(v-e) <= 0.00000051 for v, e in zip(values, expected)):
            raise ValueError("YOLO coordinates differ from ground truth")
        if min(values[2:]) <= 0:
            raise ValueError("Invalid YOLO box extent")


class RangeReader(base.HttpRangeReader):
    """Allow ZIP reads only from the requested byte interval."""

    request_seconds = 0.0

    def __init__(self, url):
        started = time.monotonic()
        super().__init__(url)
        self.request_seconds = time.monotonic() - started

    def readinto(self, buffer):
        started = time.monotonic()
        try:
            return self._read_range(buffer)
        finally:
            self.request_seconds += time.monotonic() - started

    def _read_range(self, buffer):
        length = min(len(buffer), self.size - self.pos)
        if length <= 0:
            return 0
        end = self.pos + length - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=30) as response:
                    if (response.status != 206 or response.headers.get("Content-Range")
                            != f"bytes {self.pos}-{end}/{self.size}"):
                        raise OSError("Invalid HTTP byte-range response")
                    data = response.read(length + 1)
                if len(data) != length:
                    raise OSError("Incomplete HTTP byte range")
                break
            except (OSError, IncompleteRead):
                if attempt == 2:
                    raise
        buffer[:length] = data
        self.pos += length
        self.bytes_fetched += length
        return length


def image_members(archive):
    members = {}
    for info in archive.infolist():
        parts = info.filename.split("/")
        if len(parts) >= 3 and parts[-3] == "100k" and parts[-1].endswith(".jpg"):
            key = (parts[-2], parts[-1][:-4])
            if key in members:
                raise ValueError(f"Duplicate image member {key}")
            members[key] = info
    return members


def read_jpeg(archive, members, cache, rec):
    info = members.get((rec.source, rec.stem))
    if info is None:
        raise ValueError("Missing official JPEG member")
    cached = cache / "100k" / rec.source / (rec.stem + ".jpg")
    if cached.is_file():
        data = cached.read_bytes()
        if len(data) == info.file_size and zlib.crc32(data) == info.CRC:
            return data
    return archive.read(info)  # zipfile validates local filename, length and CRC.


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fingerprints(data):
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError("Incomplete JPEG")
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape != (720, 1280, 3):
        raise ValueError("Invalid JPEG decode or dimensions")
    return hashlib.sha256(data).hexdigest(), base.compute_dhash64(img)


class Registry:
    def __init__(self, threshold):
        if type(threshold) is not int or not 0 <= threshold <= 64:
            raise ValueError("Invalid dHash64 threshold")
        self.threshold = threshold
        self.stems, self.prefixes, self.shas, self.hashes = set(), set(), set(), set()

    def conflict(self, stem, sha, dh):
        if stem in self.stems or stem.split("-")[0] in self.prefixes:
            return "stem_or_prefix"
        if sha in self.shas:
            return "exact_sha256"
        bits = int(dh, 16)
        if bits in self.hashes or (self.threshold and any(
                (bits ^ previous).bit_count() <= self.threshold for previous in self.hashes)):
            return "near_dhash64"
        return None

    def add(self, stem, sha, dh):
        if not re.fullmatch(r"[a-f0-9]{64}", sha) or not re.fullmatch(r"[a-f0-9]{16}", dh):
            raise ValueError(f"Invalid archived fingerprints for {stem}")
        self.stems.add(stem)
        self.prefixes.add(stem.split("-")[0])
        self.shas.add(sha)
        self.hashes.add(int(dh, 16))


def select(split, candidates, locked, cfg, registry, accept):
    source = SOURCE_SPLIT_MAP[split]
    pool = sorted((r for r in candidates if r.source == source), key=lambda r: r.stem)
    random.Random(cfg["seed"]).shuffle(pool)
    chosen = list(locked)
    target = cfg["split_targets"][split]
    floors = cfg["image_floors"][split]
    bg = cfg["background_targets"][split]
    counts, attributes = Counter(), Counter()
    for r in chosen:
        counts.update(r.tags)
        attributes.update(r.attrs.items())
    caps = {(k, v): math.floor(target * fraction)
            for k, limits in cfg["max_image_fractions"].items() for v, fraction in limits.items()}
    rejected = set()
    for tag, goal in [("background", bg), *floors.items(), (None, target)]:
        # Keep unfilled background slots visible in the final image shortfall.
        limit = target if tag == "background" else target - max(0, bg - counts["background"])
        for rec in pool:
            if len(chosen) >= limit or (tag and counts[tag] >= goal):
                break
            if (rec.prefix in registry.prefixes or rec.stem in rejected
                    or (tag and tag not in rec.tags)
                    or ("background" in rec.tags and counts["background"] >= bg)):
                continue
            if any(attributes[item] >= caps[item] for item in rec.attrs.items() if item in caps):
                continue
            if not accept(rec):
                rejected.add(rec.stem)
                continue
            chosen.append(rec)
            counts.update(rec.tags)
            attributes.update(rec.attrs.items())
    deficits = {k: v-counts[k] for k, v in {"background": bg, **floors}.items() if counts[k] < v}
    if len(chosen) != target or deficits or counts["background"] != bg:
        raise ValueError(f"{split} 100k/{source} image shortfall={target-len(chosen)}, quota shortfalls={deficits}")
    if any(attributes[k] > limit for k, limit in caps.items()):
        raise ValueError(f"{split} exceeds an attribute cap")
    return chosen


def summary(records):
    groups = {k: Counter() for k in (*ATTRIBUTES, "class_images", "class_boxes",
                                      "object_size_images", "object_size_boxes", "images")}
    for name in base.CANONICAL_CLASSES:
        for k in ("class_images", "class_boxes"):
            groups[k][name] = 0
    for k in ("object_size_images", "object_size_boxes"):
        groups[k].update(dict.fromkeys(SIZE_NAMES, 0))
    for rec in records:
        groups["images"].update(total=1, background=int(not rec.classes))
        for attr in ATTRIBUTES:
            groups[attr][rec.attrs[attr]] += 1
        for cat, count in rec.classes.items():
            name = base.CANONICAL_CLASSES[base.BDD_TO_CANONICAL_ID[cat]]
            groups["class_images"][name] += 1
            groups["class_boxes"][name] += count
        groups["object_size_images"].update(rec.sizes.keys())
        groups["object_size_boxes"].update(rec.sizes)
    return groups


def delta(after, before):
    return {k: {v: after[k].get(v, 0) - before[k].get(v, 0) for v in sorted(after[k].keys() | before[k].keys())}
            for k in before}


def grids(root, selected):
    for split in ("train", "val"):
        tiles = []
        for tag in ("motor", "bike", "bus", "truck", "person", "night", "adverse_weather",
                    "small_object", "background"):
            rec = next((r for r in selected[split] if tag in r.tags), None)
            if rec is None:
                raise ValueError(f"No {split} example for {tag} grid")
            jpg = root / "images" / split / (rec.stem + ".jpg")
            txt = root / "labels" / split / (rec.stem + ".txt")
            preview = root / "gt_preview" / split / (tag + ".jpg")
            tiles.append(base.draw_yolo_label_preview(jpg, txt, preview, f"{split} {tag} {rec.stem}"))
        grid = root / "gt_preview" / (split + ".jpg")
        base.make_contact_grid(tiles, grid)
        if not grid.is_file():
            raise OSError(f"Failed to save {split} grid")


def training_yaml():
    return ("path: ~/datasets/bdd100k_yolo_v3\ntrain: images/train\nval: images/val\nnames:\n"
            + "".join(f"  {i}: {c}\n" for i, c in enumerate(base.CANONICAL_CLASSES))).encode()


def historical(manifest, lists, list_name, split):
    count = HISTORICAL_COUNTS[list_name]
    data = (lists / (list_name + ".txt")).read_bytes()
    stems = data.decode("ascii").splitlines()
    entries = manifest["records"][split]
    by_stem = {r["stem"]: r for r in entries}
    if (len(stems) != count or len(entries) != count or len(set(stems)) != count
            or set(stems) != by_stem.keys() or not all(STEM.fullmatch(s) for s in stems)):
        raise ValueError(f"Historical manifest/list mismatch for {list_name}")
    return stems, by_stem, data


def write_json(path, doc):
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def verify_outputs(root, manifest):
    unique = {k: set() for k in ("stem", "prefix8", "sha256", "dhash64")}
    for split, records in manifest.items():
        stems = [r["stem"] for r in records]
        saved = (root / "splits" / f"v3_seed42_{split}.txt").read_text().splitlines()
        if saved != stems:
            raise ValueError(f"{split} split order differs from manifest")
        for directory, extension in (("images", ".jpg"), ("labels", ".txt")):
            expected = {s + extension for s in stems}
            actual = {p.name for p in (root / directory / split).iterdir()}
            if expected != actual:
                raise ValueError(f"{split} {directory} inventory differs from manifest")
        for rec in records:
            for field, seen in unique.items():
                if rec[field] in seen:
                    raise ValueError(f"Duplicate {field} at {rec['stem']}")
                seen.add(rec[field])
    return {field: len(seen) for field, seen in unique.items()}


def build(root, cfg, labels, images, cache, v2, repo):
    lists = repo / "configs/yolo_finetune/splits"
    reports = repo / "runs/yolo_finetune"
    old = json.loads((reports / "data_prep/manifest_seed42.json").read_bytes())
    prev = json.loads((reports / "data_prep_v2/manifest_v2_seed42.json").read_bytes())
    registry = Registry(cfg["duplicates"]["maximum_hamming_distance"])
    pools, cross = index_labels(labels, cfg["adverse_weather"])
    registry.prefixes.update(cross)
    for manifest, name, key in [(old, "seed42_test", "test"),
                                       (prev, "v2_seed42_test_v2", "test_v2")]:
        stems, entries, _ = historical(manifest, lists, name, key)
        for s in stems:
            registry.add(s, entries[s]["sha256"], entries[s]["dhash64"])

    selected = {k: [] for k in SOURCE_SPLIT_MAP}
    manifest = {k: [] for k in selected}
    list_bytes = {}
    rejected = {k: Counter() for k in selected}
    members = image_members(images)

    def materialize(split, rec, expected=None):
        locked = expected is not None
        try:
            if locked:
                data = (v2 / "images" / split / (rec.stem + ".jpg")).read_bytes()
            else:
                data = read_jpeg(images, members, cache, rec)
            sha, dh = fingerprints(data)
        except (ValueError, zipfile.BadZipFile) as exc:
            if locked:
                raise
            rejected[split][str(exc)] += 1
            return False
        if locked and (sha != expected["sha256"] or dh != expected["dhash64"]):
            raise ValueError(f"Locked fingerprint mismatch for {rec.stem}")
        conflict = registry.conflict(rec.stem, sha, dh)
        if conflict:
            if locked:
                raise ValueError(f"Locked {conflict} for {rec.stem}")
            rejected[split][conflict] += 1
            return False
        _, rows, riders = annotation(labels, rec.source, rec.stem, cfg["adverse_weather"])
        txt = ((v2 / "labels" / split / (rec.stem + ".txt")).read_bytes() if locked
               else label_bytes(rows))
        validate_label(txt, rows)
        atomic_write(root / "images" / split / (rec.stem + ".jpg"), data)
        atomic_write(root / "labels" / split / (rec.stem + ".txt"), txt)
        registry.add(rec.stem, sha, dh)
        manifest[split].append({"stem": rec.stem, "source_split": "100k/" + rec.source,
                                "prefix8": rec.prefix, "sha256": sha, "dhash64": dh,
                                "unmapped_rider_boxes": riders, "locked": locked})
        return True

    for split in ("val", "train"):
        stems, entries, list_bytes[split] = historical(prev, lists, "v2_seed42_" + split, split)
        old_stems, old_entries, _ = historical(old, lists, "seed42_" + split, split)
        for s in old_stems:
            if s not in entries or any(old_entries[s][k] != entries[s][k] for k in ("sha256", "dhash64")):
                raise ValueError(f"Historical {split} preservation failed for {s}")
        for s in stems:
            rec = pools[split][s]
            materialize(split, rec, entries[s])
            selected[split].append(rec)
    baseline = summary(selected["train"])
    for split, src in SOURCE_SPLIT_MAP.items():
        selected[split] = select(split, pools[src].values(), selected[split], cfg, registry,
                                 lambda rec: materialize(split, rec))
        names = [r.stem for r in selected[split]]
        data = list_bytes.get(split, b"")
        if data and not data.endswith(b"\n") and len(names) > len(data.splitlines()):
            data += b"\n"
        data += "".join(s + "\n" for s in names[len(data.splitlines()):]).encode()
        atomic_write(root / "splits" / f"v3_seed42_{split}.txt", data)
    stats = {s: summary(records) for s, records in selected.items()}
    unique_counts = verify_outputs(root, manifest)
    grids(root, selected)
    write_json(root / "manifest_v3_seed42.json", {"seed": cfg["seed"], "records": manifest})
    write_json(root / "validation_report_v3.json", {
        "selection_config": cfg, "splits": stats, "v2_train": baseline,
        "train_delta_vs_v2": delta(stats["train"], baseline), "rejections": rejected,
        "unique_counts": unique_counts,
        "excluded_degenerate_boxes": {
            split: {"target": sum(r.degenerate_targets for r in records),
                    "rider": sum(r.degenerate_riders for r in records)}
            for split, records in selected.items()
        },
        "integrity": "Accepted stems, estimated prefixes (추정), exact and perceptual hashes checked globally against both historical holdouts and all accepted splits. Locked image hashes and labels verified against historical manifests and official GT.",
        "split_list_sha256": {p.stem: sha256_file(p) for p in sorted((root / "splits").glob("*.txt"))}
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = Path.home() / "datasets"
    parser.add_argument("--labels", type=Path, default=datasets / "bdd100k/bdd100k_labels.zip")
    parser.add_argument("--image-zip", type=Path, help="Local official image archive for offline preparation")
    parser.add_argument("--image-url", default=base.BDD_BASE_URL + base.IMAGES_100K_ZIP_NAME)
    parser.add_argument("--cache", type=Path, default=datasets / "bdd100k/images_cache")
    parser.add_argument("--v2", type=Path, default=datasets / "bdd100k_yolo_v2")
    args = parser.parse_args()
    cfg = json.loads((CONFIG_DIR / "bdd100k_v3_selection_config.json").read_bytes())
    if cfg["source_splits"] != SOURCE_SPLIT_MAP or sha256_file(args.labels) != cfg["labels_zip_sha256"]:
        raise ValueError("Unexpected source mapping or label archive digest")
    out = datasets / "bdd100k_yolo_v3"
    yaml = CONFIG_DIR / "bdd100k_6cls_v3.yaml"
    if out.exists() or (yaml.exists() and yaml.read_bytes() != training_yaml()):
        raise FileExistsError("Dataset already exists or training YAML conflicts")
    with tempfile.TemporaryDirectory(dir=datasets, prefix=".bdd100k_v3-") as temp, ExitStack() as stack:
        stage = Path(temp) / "dataset"
        source = args.image_zip or stack.enter_context(RangeReader(args.image_url))
        images = stack.enter_context(zipfile.ZipFile(source))
        labels = stack.enter_context(zipfile.ZipFile(args.labels))
        build(stage, cfg, labels, images, args.cache, args.v2, base.REPO_ROOT)
        report = stage / "validation_report_v3.json"
        doc = json.loads(report.read_bytes())
        doc["image_archive_download"] = {
            "range_body_bytes": source.bytes_fetched if isinstance(source, RangeReader) else 0,
            "http_request_seconds": round(source.request_seconds, 3) if isinstance(source, RangeReader) else 0,
        }
        write_json(report, doc)
        report_dir = base.REPO_ROOT / "runs/yolo_finetune/v3_data_prep"
        for split_list in (stage / "splits").glob("*.txt"):
            destination = CONFIG_DIR / "splits" / split_list.name
            if destination.exists() and destination.read_bytes() != split_list.read_bytes():
                raise FileExistsError(f"Conflicting split list: {destination.name}")
        for split_list in (stage / "splits").glob("*.txt"):
            atomic_write(CONFIG_DIR / "splits" / split_list.name, split_list.read_bytes())
        for artifact in [report, stage / "manifest_v3_seed42.json", *(stage / "gt_preview").rglob("*.jpg")]:
            atomic_write(report_dir / artifact.relative_to(stage), artifact.read_bytes())
        atomic_write(yaml, training_yaml())
        stage.rename(out)


if __name__ == "__main__":
    main()
