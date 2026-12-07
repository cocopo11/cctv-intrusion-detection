#!/usr/bin/env python3
"""Prepare, validate, and summarize BDD100K 2018 6-class YOLO v2 dataset (5,000 / 1,000 / 1,000).

Guarantees:
  1. Reuses cached ~/datasets/bdd100k/bdd100k_labels.zip (2018 unified release) and
     ~/datasets/bdd100k/images_cache/ (HTTP-Range fetching only newly selected JPEGs).
  2. train (5,000) strictly includes all 1,000 v1 seed42_train.txt stems + 4,000 new 100k/train stems.
  3. val (1,000) strictly includes all 250 v1 seed42_val.txt stems + 750 new 100k/val stems.
  4. test_v2 (1,000) is selected strictly from 100k/test and is 100% disjoint (by stem,
     prefix8, SHA-256, and dHash64) from v1 train/val/test (250) and v2 train/val.
  5. Deterministic seed=42 class + (timeofday, weather) stratified selection using GT labels
     and attributes ONLY (zero model-output-based selection).
  6. Non-destructive output directory (~/datasets/bdd100k_yolo_v2).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import os
import random
import shutil
import struct
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BDD_BASE_URL = "http://bdd1.ist.berkeley.edu/bdd100k/"
IMAGES_100K_ZIP_NAME = "bdd100k_images_100k.zip"

CANONICAL_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
BDD_TO_CANONICAL_ID: dict[str, int] = {
    "person": 0,
    "bike": 1,
    "car": 2,
    "motor": 3,
    "bus": 4,
    "truck": 5,
}

SPLIT_TARGETS = {"train": 5000, "val": 1000, "test_v2": 1000}
SOURCE_SPLIT_MAP = {"train": "train", "val": "val", "test_v2": "test"}
RARE_CLASS_FLOOR = {
    "train": {"motor": 450, "bike": 550, "bus": 600, "truck": 850, "person": 1100},
    "val": {"motor": 110, "bike": 130, "bus": 140, "truck": 180, "person": 220},
    "test_v2": {"motor": 110, "bike": 130, "bus": 140, "truck": 180, "person": 220},
}
BACKGROUND_TARGETS = {"train": 200, "val": 40, "test_v2": 40}


class HttpRangeReader(io.RawIOBase):
    """Seekable HTTP Range reader for remote ZIP central directory inspection."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "cctv-yolo-prep-v2/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.size = int(resp.headers["Content-Length"])
            if resp.headers.get("Accept-Ranges") != "bytes":
                raise RuntimeError(f"Server does not support byte ranges for {url}")
        self.pos = 0
        self.bytes_fetched = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.size - 1, self.pos + len(b) - 1)
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "cctv-yolo-prep-v2/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        n = len(data)
        b[:n] = data
        self.pos += n
        self.bytes_fetched += n
        return n


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash64(img_bgr: np.ndarray) -> str:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return f"{bits:016x}"


def parse_bdd_json(raw_bytes: bytes, source_split: str, stem: str) -> dict[str, Any]:
    doc = json.loads(raw_bytes.decode("utf-8"))
    attrs = doc.get("attributes") or {}
    frames = doc.get("frames") or []
    objects = frames[0].get("objects") or [] if frames else []

    boxes_6cls: list[dict[str, Any]] = []
    rider_boxes: list[list[float]] = []
    class_counts: dict[str, int] = collections.Counter()
    degenerate_dropped = 0

    for obj in objects:
        cat = str(obj.get("category") or "").strip().lower()
        b2d = obj.get("box2d")
        if not isinstance(b2d, dict):
            continue
        x1 = max(0.0, min(1280.0, float(b2d["x1"])))
        y1 = max(0.0, min(720.0, float(b2d["y1"])))
        x2 = max(0.0, min(1280.0, float(b2d["x2"])))
        y2 = max(0.0, min(720.0, float(b2d["y2"])))
        if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
            degenerate_dropped += 1
            continue
        if cat == "rider":
            rider_boxes.append([round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])
            continue
        cid = BDD_TO_CANONICAL_ID.get(cat)
        if cid is not None:
            boxes_6cls.append({"cid": cid, "cat": cat, "xyxy": [x1, y1, x2, y2]})
            class_counts[cat] += 1

    return {
        "stem": stem,
        "prefix8": stem.split("-")[0],
        "source_split": source_split,
        "weather": str(attrs.get("weather") or "undefined"),
        "scene": str(attrs.get("scene") or "undefined"),
        "timeofday": str(attrs.get("timeofday") or "undefined"),
        "is_bg": len(boxes_6cls) == 0,
        "class_counts": dict(class_counts),
        "classes_present": sorted(class_counts.keys()),
        "boxes_6cls": boxes_6cls,
        "unmapped_rider_boxes": rider_boxes,
        "degenerate_dropped": degenerate_dropped,
    }


def stratified_pick(
    candidates: list[dict[str, Any]],
    needed: int,
    used_prefixes: set[str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Deterministically pick up to `needed` candidates balanced across (timeofday, weather)."""
    if needed <= 0:
        return []
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in candidates:
        if rec["prefix8"] in used_prefixes:
            continue
        buckets[(rec["timeofday"], rec["weather"])].append(rec)

    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    rng.shuffle(keys)

    picked: list[dict[str, Any]] = []
    idx_map = {k: 0 for k in keys}
    while len(picked) < needed:
        progressed = False
        for k in keys:
            if len(picked) >= needed:
                break
            arr = buckets[k]
            i = idx_map[k]
            while i < len(arr) and arr[i]["prefix8"] in used_prefixes:
                i += 1
            idx_map[k] = i
            if i < len(arr):
                rec = arr[i]
                idx_map[k] = i + 1
                used_prefixes.add(rec["prefix8"])
                picked.append(rec)
                progressed = True
        if not progressed:
            break
    return picked


def fetch_missing_jpegs_range(
    url: str,
    wanted: list[tuple[str, str, Path]],
    max_workers: int = 16,
) -> dict[str, Any]:
    """Fetch only missing JPEGs from remote 100k ZIP using HTTP Range requests."""
    missing = [(src_split, stem, dst) for src_split, stem, dst in wanted if not dst.is_file() or dst.stat().st_size == 0]
    reused_count = len(wanted) - len(missing)
    if not missing:
        return {"reused_count": reused_count, "downloaded_count": 0, "downloaded_bytes": 0, "cd_bytes": 0, "elapsed_s": 0.0}

    t0 = time.monotonic()
    reader = HttpRangeReader(url)
    with zipfile.ZipFile(reader) as zf:
        info_by_rel: dict[str, zipfile.ZipInfo] = {}
        for zi in zf.infolist():
            fn = zi.filename
            if fn.endswith(".jpg"):
                # Match suffix 100k/<split>/<stem>.jpg
                parts = fn.split("/")
                if len(parts) >= 3 and parts[-3] == "100k":
                    key = f"{parts[-2]}/{parts[-1]}"
                    info_by_rel[key] = zi
    cd_bytes = reader.bytes_fetched

    tasks: list[tuple[zipfile.ZipInfo, Path]] = []
    for src_split, stem, dst in missing:
        key = f"{src_split}/{stem}.jpg"
        zi = info_by_rel.get(key)
        if zi is None:
            raise KeyError(f"Entry {key} not found in remote {IMAGES_100K_ZIP_NAME}")
        tasks.append((zi, dst))

    def download_one(item: tuple[zipfile.ZipInfo, Path]) -> int:
        zi, dst = item
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Local file header: 30 bytes + filename_len + extra_len (extra_len in LFH can differ from CD, so read 30+fn+64)
        start = zi.header_offset
        # Add generous 256-byte margin for local extra field
        end = min(reader.size - 1, start + 30 + len(zi.filename.encode("utf-8")) + 256 + zi.compress_size)
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"Range": f"bytes={start}-{end}", "User-Agent": "cctv-yolo-prep-v2/1.0"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw = resp.read()
                sig, _, _, _, _, _, _, _, _, fn_len, ex_len = struct.unpack("<IHHHHHIIIHH", raw[:30])
                if sig != 0x04034B50:
                    raise RuntimeError(f"Bad ZIP LFH signature for {zi.filename}")
                data_off = 30 + fn_len + ex_len
                comp_data = raw[data_off : data_off + zi.compress_size]
                if len(comp_data) < zi.compress_size:
                    # Fetch exact remaining tail if extra field exceeded margin
                    exact_end = start + data_off + zi.compress_size - 1
                    req2 = urllib.request.Request(
                        url,
                        headers={"Range": f"bytes={start + data_off}-{exact_end}", "User-Agent": "cctv-yolo-prep-v2/1.0"},
                    )
                    with urllib.request.urlopen(req2, timeout=30) as resp2:
                        comp_data = resp2.read()
                if zi.compress_type == zipfile.ZIP_STORED:
                    img_bytes = comp_data
                elif zi.compress_type == zipfile.ZIP_DEFLATED:
                    import zlib
                    img_bytes = zlib.decompress(comp_data, -zlib.MAX_WBITS)
                else:
                    raise RuntimeError(f"Unsupported ZIP compression {zi.compress_type}")
                tmp = dst.with_suffix(".jpg.part")
                tmp.write_bytes(img_bytes)
                os.replace(tmp, dst)
                return len(raw)
            except Exception as e:
                last_err = e
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Failed downloading {zi.filename}: {last_err}")

    total_bytes = 0
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for nbytes in ex.map(download_one, tasks):
            total_bytes += nbytes
            done += 1
            if done % 1000 == 0 or done == len(tasks):
                print(f"[download] {done}/{len(tasks)} new JPEGs fetched ({total_bytes / (1024*1024):.1f} MiB)", flush=True)

    return {
        "reused_count": reused_count,
        "downloaded_count": len(tasks),
        "downloaded_bytes": total_bytes,
        "downloaded_mib": round(total_bytes / (1024 * 1024), 2),
        "cd_bytes": cd_bytes,
        "cd_mib": round(cd_bytes / (1024 * 1024), 2),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def write_yolo_label_txt(path: Path, boxes_6cls: list[dict[str, Any]], width: int = 1280, height: int = 720) -> None:
    lines: list[str] = []
    for b in boxes_6cls:
        cid = int(b["cid"])
        x1, y1, x2, y2 = b["xyxy"]
        cx = ((x1 + x2) / 2.0) / width
        cy = ((y1 + y2) / 2.0) / height
        nw = (x2 - x1) / width
        nh = (y2 - y1) / height
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare BDD100K 2018 6-class YOLO v2 dataset (5k/1k/1k).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-root", type=Path, default=Path.home() / "datasets" / "bdd100k")
    parser.add_argument("--out-root", type=Path, default=Path.home() / "datasets" / "bdd100k_yolo_v2")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    t_all = time.monotonic()
    rng = random.Random(args.seed)

    labels_zip = (args.cache_root / "bdd100k_labels.zip").resolve()
    images_cache = (args.cache_root / "images_cache").resolve()
    if not labels_zip.is_file():
        raise FileNotFoundError(f"Cached bdd100k_labels.zip not found: {labels_zip}")

    # Non-destructive output directory
    out_root = args.out_root.expanduser().resolve()
    if out_root.exists():
        out_root = out_root.parent / f"{out_root.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_root.mkdir(parents=True, exist_ok=False)

    # Load v1 splits & v1 manifest (to preserve train/val and strictly exclude v1 test 250)
    splits_dir = REPO_ROOT / "configs" / "yolo_finetune" / "splits"
    v1_train_stems = [ln.strip() for ln in (splits_dir / "seed42_train.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    v1_val_stems = [ln.strip() for ln in (splits_dir / "seed42_val.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    v1_test_stems = [ln.strip() for ln in (splits_dir / "seed42_test.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]

    v1_manifest = json.loads((REPO_ROOT / "runs" / "yolo_finetune" / "data_prep" / "manifest_seed42.json").read_text(encoding="utf-8"))
    v1_test_sha256s = {r["sha256"] for r in v1_manifest["records"]["test"]}
    v1_test_dhashes = {r["dhash64"] for r in v1_manifest["records"]["test"]}
    v1_test_prefixes = {s.split("-")[0] for s in v1_test_stems}

    print("[1/5] Indexing bdd100k_labels.zip (100k/train, val, test)...", flush=True)
    by_src: dict[str, dict[str, dict[str, Any]]] = {"train": {}, "val": {}, "test": {}}
    prefix_splits: dict[str, set[str]] = collections.defaultdict(set)

    with zipfile.ZipFile(labels_zip, "r") as zf:
        for zi in zf.infolist():
            fn = zi.filename
            if not fn.endswith(".json"):
                continue
            parts = fn.split("/")
            if len(parts) == 3 and parts[0] == "100k" and parts[1] in by_src:
                src_split = parts[1]
                stem = parts[2][:-5]
                rec = parse_bdd_json(zf.read(zi), src_split, stem)
                by_src[src_split][stem] = rec
                prefix_splits[rec["prefix8"]].add(src_split)

    cross_split_prefixes = {p8 for p8, sset in prefix_splits.items() if len(sset) > 1}
    print(
        f"Indexed: train={len(by_src['train'])}, val={len(by_src['val'])}, test={len(by_src['test'])}, "
        f"cross_split_prefixes={len(cross_split_prefixes)}",
        flush=True,
    )

    # Reserve all cross-split prefixes + all v1 prefixes (train, val, test) globally
    used_prefixes: set[str] = set(cross_split_prefixes) | set(v1_test_prefixes)
    for s in v1_train_stems:
        used_prefixes.add(s.split("-")[0])
    for s in v1_val_stems:
        used_prefixes.add(s.split("-")[0])

    selected: dict[str, list[dict[str, Any]]] = {
        "train": [by_src["train"][s] for s in v1_train_stems],
        "val": [by_src["val"][s] for s in v1_val_stems],
        "test_v2": [],
    }
    locked_stems = set(v1_train_stems) | set(v1_val_stems) | set(v1_test_stems)

    print("[2/5] Selecting stratified v2 splits (seed=42, GT-only)...", flush=True)
    for v2_split in ("train", "val", "test_v2"):
        src_split = SOURCE_SPLIT_MAP[v2_split]
        pool = [r for st, r in sorted(by_src[src_split].items()) if st not in locked_stems and r["prefix8"] not in used_prefixes]
        cur = selected[v2_split]

        # 2a. Background quota
        cur_bg = sum(1 for r in cur if r["is_bg"])
        need_bg = max(0, BACKGROUND_TARGETS[v2_split] - cur_bg)
        bg_pool = [r for r in pool if r["is_bg"]]
        cur.extend(stratified_pick(bg_pool, need_bg, used_prefixes, rng))

        # 2b. Rare-class floors (strictly ascending rarity)
        non_bg_pool = [r for r in pool if not r["is_bg"]]
        for bdd_cat in ("motor", "bike", "bus", "truck", "person"):
            floor = RARE_CLASS_FLOOR[v2_split][bdd_cat]
            cur_cnt = sum(1 for r in cur if bdd_cat in r["class_counts"])
            need_c = max(0, floor - cur_cnt)
            if need_c > 0:
                cat_pool = [r for r in non_bg_pool if bdd_cat in r["class_counts"]]
                cur.extend(stratified_pick(cat_pool, need_c, used_prefixes, rng))

        # 2c. Fill remaining up to SPLIT_TARGETS with stratified non-background images
        need_rem = SPLIT_TARGETS[v2_split] - len(cur)
        if need_rem > 0:
            cur.extend(stratified_pick(non_bg_pool, need_rem, used_prefixes, rng))

        if len(cur) != SPLIT_TARGETS[v2_split]:
            raise RuntimeError(f"Split {v2_split} got {len(cur)} != {SPLIT_TARGETS[v2_split]}")

    # 3. Fetch missing JPEGs via HTTP Range into shared images_cache
    print("[3/5] Fetching missing JPEGs into images_cache via HTTP Range...", flush=True)
    wanted: list[tuple[str, str, Path]] = []
    for v2_split, recs in selected.items():
        for r in recs:
            src_s = r["source_split"]
            cache_jpg = images_cache / "100k" / src_s / f"{r['stem']}.jpg"
            wanted.append((src_s, r["stem"], cache_jpg))

    dl_stats = fetch_missing_jpegs_range(BDD_BASE_URL + IMAGES_100K_ZIP_NAME, wanted, max_workers=args.workers)
    print(f"Download stats: {json.dumps(dl_stats)}", flush=True)

    # 4. Materialize YOLO dataset, compute SHA-256 & dHash64, verify 0 corruption & 0 duplicates
    print("[4/5] Writing YOLO files & verifying image/label/duplicate integrity...", flush=True)
    seen_sha256: set[str] = set(v1_test_sha256s)
    seen_dhash: set[str] = set(v1_test_dhashes)
    dup_swaps = 0
    corrupted_count = 0
    label_errors = 0

    # Keep backup unused pools in case of rare dHash/SHA-256 collision
    backup_pools: dict[str, list[dict[str, Any]]] = {}
    for v2_split in ("train", "val", "test_v2"):
        src_split = SOURCE_SPLIT_MAP[v2_split]
        bp = [r for st, r in sorted(by_src[src_split].items()) if st not in locked_stems and r["prefix8"] not in used_prefixes and not r["is_bg"]]
        rng.shuffle(bp)
        backup_pools[v2_split] = bp

    manifest_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test_v2": []}
    split_stats: dict[str, Any] = {}

    for v2_split in ("train", "val", "test_v2"):
        img_out_dir = out_root / "images" / v2_split
        lbl_out_dir = out_root / "labels" / v2_split
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        class_box_counts = collections.Counter()
        class_img_counts = collections.Counter()
        weather_counts = collections.Counter()
        tod_counts = collections.Counter()
        scene_counts = collections.Counter()
        bg_count = 0
        rider_box_total = 0
        degenerate_total = 0

        final_recs: list[dict[str, Any]] = []
        v1_locked_set = set(v1_train_stems if v2_split == "train" else (v1_val_stems if v2_split == "val" else []))

        for rec in selected[v2_split]:
            active_rec = rec
            while True:
                src_jpg = images_cache / "100k" / active_rec["source_split"] / f"{active_rec['stem']}.jpg"
                if not src_jpg.is_file():
                    fetch_missing_jpegs_range(
                        BDD_BASE_URL + IMAGES_100K_ZIP_NAME,
                        [(active_rec["source_split"], active_rec["stem"], src_jpg)],
                        max_workers=1,
                    )
                raw_bytes = src_jpg.read_bytes()
                sha = sha256_bytes(raw_bytes)
                im = cv2.imread(str(src_jpg))
                if im is None or im.shape[0] != 720 or im.shape[1] != 1280:
                    corrupted_count += 1
                    raise RuntimeError(f"Corrupted/bad-shape image: {src_jpg}")
                dh = compute_dhash64(im)

                is_dup = (sha in seen_sha256) or (dh in seen_dhash)
                if is_dup and active_rec["stem"] not in v1_locked_set:
                    dup_swaps += 1
                    # Swap with next unused backup candidate
                    swapped = None
                    while backup_pools[v2_split]:
                        cand = backup_pools[v2_split].pop()
                        if cand["prefix8"] not in used_prefixes:
                            used_prefixes.add(cand["prefix8"])
                            swapped = cand
                            break
                    if swapped is None:
                        raise RuntimeError(f"Ran out of backup candidates for {v2_split}")
                    active_rec = swapped
                    continue
                if is_dup and active_rec["stem"] in v1_locked_set:
                    raise RuntimeError(f"Unexpected duplicate on v1 locked stem {active_rec['stem']}")
                seen_sha256.add(sha)
                seen_dhash.add(dh)
                break

            dst_jpg = img_out_dir / f"{active_rec['stem']}.jpg"
            try:
                os.link(src_jpg, dst_jpg)
            except OSError:
                shutil.copy2(src_jpg, dst_jpg)

            dst_txt = lbl_out_dir / f"{active_rec['stem']}.txt"
            write_yolo_label_txt(dst_txt, active_rec["boxes_6cls"])

            # Validate written YOLO label file
            for ln in dst_txt.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                parts = ln.split()
                if len(parts) != 5:
                    label_errors += 1
                    continue
                cid = int(parts[0])
                vals = [float(x) for x in parts[1:]]
                if cid < 0 or cid >= len(CANONICAL_CLASSES) or any(v < 0.0 or v > 1.0 for v in vals) or vals[2] <= 0 or vals[3] <= 0:
                    label_errors += 1

            # Accumulate stats
            if active_rec["is_bg"]:
                bg_count += 1
            for b in active_rec["boxes_6cls"]:
                class_box_counts[CANONICAL_CLASSES[b["cid"]]] += 1
            for cname in {CANONICAL_CLASSES[b["cid"]] for b in active_rec["boxes_6cls"]}:
                class_img_counts[cname] += 1
            weather_counts[active_rec["weather"]] += 1
            tod_counts[active_rec["timeofday"]] += 1
            scene_counts[active_rec["scene"]] += 1
            rider_box_total += len(active_rec["unmapped_rider_boxes"])
            degenerate_total += active_rec["degenerate_dropped"]

            final_recs.append(active_rec)
            manifest_records[v2_split].append(
                {
                    "stem": active_rec["stem"],
                    "prefix8": active_rec["prefix8"],
                    "source_split": f"100k/{active_rec['source_split']}",
                    "in_v1": active_rec["stem"] in v1_locked_set,
                    "weather": active_rec["weather"],
                    "timeofday": active_rec["timeofday"],
                    "scene": active_rec["scene"],
                    "is_background": active_rec["is_bg"],
                    "num_boxes_6cls": len(active_rec["boxes_6cls"]),
                    "unmapped_rider_boxes": active_rec["unmapped_rider_boxes"],
                    "sha256": sha,
                    "dhash64": dh,
                }
            )

        selected[v2_split] = final_recs
        split_stats[v2_split] = {
            "images": len(final_recs),
            "background_images": bg_count,
            "background_ratio": round(bg_count / len(final_recs), 4),
            "total_boxes_6cls": sum(class_box_counts.values()),
            "class_boxes": {c: int(class_box_counts.get(c, 0)) for c in CANONICAL_CLASSES},
            "class_images": {c: int(class_img_counts.get(c, 0)) for c in CANONICAL_CLASSES},
            "unmapped_rider_boxes": rider_box_total,
            "degenerate_boxes_dropped": degenerate_total,
            "weather_distribution": dict(sorted(weather_counts.items())),
            "timeofday_distribution": dict(sorted(tod_counts.items())),
            "scene_distribution": dict(sorted(scene_counts.items())),
        }

    # 5. Write split lists, dataset YAML (NO test key!), manifest, and validation report
    print("[5/5] Writing split lists, YAML, manifest, and validation report...", flush=True)
    split_list_hashes: dict[str, dict[str, Any]] = {}
    for v2_split in ("train", "val", "test_v2"):
        stems_sorted = sorted(r["stem"] for r in selected[v2_split])
        list_path = splits_dir / f"v2_seed42_{v2_split}.txt"
        list_path.write_text("\n".join(stems_sorted) + "\n", encoding="utf-8")
        split_list_hashes[v2_split] = {
            "path": list_path.as_posix(),
            "count": len(stems_sorted),
            "sha256": sha256_file(list_path),
        }

    # Verify strict v1 inclusion & v1 test 250 disjointness
    v2_train_set = {r["stem"] for r in selected["train"]}
    v2_val_set = {r["stem"] for r in selected["val"]}
    v2_test_set = {r["stem"] for r in selected["test_v2"]}
    v1_train_included = set(v1_train_stems).issubset(v2_train_set)
    v1_val_included = set(v1_val_stems).issubset(v2_val_set)
    v1_test_overlap = len(set(v1_test_stems) & (v2_train_set | v2_val_set | v2_test_set))
    all_v2_prefixes = [r["prefix8"] for s in ("train", "val", "test_v2") for r in selected[s]]
    v1_test_prefix_overlap = len(v1_test_prefixes & set(all_v2_prefixes))

    if not v1_train_included or not v1_val_included or v1_test_overlap != 0 or v1_test_prefix_overlap != 0:
        raise RuntimeError(
            f"Split invariant failed: v1_train={v1_train_included}, v1_val={v1_val_included}, "
            f"v1_test_overlap={v1_test_overlap}, v1_test_prefix_overlap={v1_test_prefix_overlap}"
        )

    # Dataset YAML strictly contains ONLY train and val (no test key)
    yaml_path = REPO_ROOT / "configs" / "yolo_finetune" / "bdd100k_6cls_v2.yaml"
    try:
        yaml_root_str = f"~/{out_root.relative_to(Path.home()).as_posix()}"
    except ValueError:
        yaml_root_str = out_root.as_posix()
    yaml_text = (
        f"# BDD100K 2018 unified release 6-class stratified subset v2 (seed={args.seed})\n"
        f"# train=5,000 (includes v1 1,000), val=1,000 (includes v1 250).\n"
        f"# test_v2=1,000 is held out separately and intentionally omitted from this training YAML.\n"
        f"path: {yaml_root_str}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(CANONICAL_CLASSES))
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    prep_dir = REPO_ROOT / "runs" / "yolo_finetune" / "data_prep_v2"
    prep_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = prep_dir / "manifest_v2_seed42.json"
    manifest_doc = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "dataset_root": out_root.as_posix(),
        "labels_zip_sha256": sha256_file(labels_zip),
        "records": manifest_records,
    }
    manifest_path.write_text(json.dumps(manifest_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    all_stems = [r["stem"] for s in ("train", "val", "test_v2") for r in selected[s]]
    all_shas = [r["sha256"] for s in ("train", "val", "test_v2") for r in manifest_records[s]]
    all_dhs = [r["dhash64"] for s in ("train", "val", "test_v2") for r in manifest_records[s]]

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": "bdd100k_yolo_v2",
        "dataset_root": out_root.as_posix(),
        "yaml_path": yaml_path.as_posix(),
        "yaml_sha256": sha256_file(yaml_path),
        "seed": args.seed,
        "source_labels": {
            "path": labels_zip.as_posix(),
            "sha256": sha256_file(labels_zip),
            "release": "BDD100K 2018 unified label release",
        },
        "selection_policy": {
            "basis": "GT labels & image attributes (weather, timeofday) ONLY; zero model-prediction filtering.",
            "rare_class_floors": RARE_CLASS_FLOOR,
            "background_targets": BACKGROUND_TARGETS,
            "v1_train_1000_included": v1_train_included,
            "v1_val_250_included": v1_val_included,
            "v1_test_250_role": "v1 final evaluation & future regression benchmark ONLY; 100% excluded from v2 train/val/test_v2.",
        },
        "download_stats": dl_stats,
        "split_lists": split_list_hashes,
        "manifest_path": manifest_path.as_posix(),
        "manifest_sha256": sha256_file(manifest_path),
        "integrity_and_duplicate_checks": {
            "total_v2_images": len(all_stems),
            "unique_stems": len(set(all_stems)),
            "unique_prefix8": len(set(all_v2_prefixes)),
            "unique_sha256": len(set(all_shas)),
            "unique_dhash64": len(set(all_dhs)),
            "v1_test_250_stem_overlap": v1_test_overlap,
            "v1_test_250_prefix8_overlap": v1_test_prefix_overlap,
            "v1_test_250_sha256_overlap": len(v1_test_sha256s & set(all_shas)),
            "v1_test_250_dhash64_overlap": len(v1_test_dhashes & set(all_dhs)),
            "duplicate_swaps_performed": dup_swaps,
            "corrupted_images": corrupted_count,
            "label_format_errors": label_errors,
        },
        "splits": split_stats,
        "elapsed_s": round(time.monotonic() - t_all, 2),
    }

    report_path = prep_dir / "validation_report_v2.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "dataset_root": report["dataset_root"],
        "yaml_path": report["yaml_path"],
        "download_stats": dl_stats,
        "integrity": report["integrity_and_duplicate_checks"],
        "splits_summary": {
            k: {
                "images": v["images"],
                "bg": v["background_images"],
                "boxes": v["total_boxes_6cls"],
                "class_boxes": v["class_boxes"],
            }
            for k, v in split_stats.items()
        },
        "elapsed_s": report["elapsed_s"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
