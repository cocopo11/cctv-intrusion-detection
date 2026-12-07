#!/usr/bin/env python3
"""Prepare, validate, and visualize a reproducible BDD100K 6-class YOLO subset.

Downloads only:
  1. Official UC Berkeley BDD100K LICENSE.txt
  2. Official bdd100k_labels.zip (~180.85 MiB, all 100k per-image box2d JSONs)
  3. Only the selected 100k JPEGs (~85-95 MiB) via HTTP Range from
     bdd100k_images_100k.zip (~5.28 GiB full archive, Accept-Ranges: bytes).

Guarantees:
  - Respects official 100k splits: train ⊂ 100k/train, val ⊂ 100k/val, test ⊂ 100k/test.
  - Zero cross-split or within-split sequence prefix (<8hex>) overlap (<=1 image per prefix).
  - Zero duplicate images by SHA-256 and 64-bit dHash across all selected images.
  - Strict 1:1 class mapping for the 6 service classes (person, bicycle, car,
    motorcycle, bus, truck). Never merges 'rider' into 'person' or two-wheelers;
    preserves unmapped 'rider' boxes in manifest for evaluation diagnostics.
  - Draws bounding boxes reconstructed FROM the converted YOLO .txt files for visual QA.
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
import sys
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
LABELS_ZIP_NAME = "bdd100k_labels.zip"
IMAGES_100K_ZIP_NAME = "bdd100k_images_100k.zip"
LICENSE_NAME = "LICENSE.txt"

CANONICAL_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
BDD_TO_CANONICAL_ID: dict[str, int] = {
    "person": 0,
    "bike": 1,
    "car": 2,
    "motor": 3,
    "bus": 4,
    "truck": 5,
}
CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (60, 220, 60),    # person - green
    1: (255, 190, 0),    # bicycle - cyan-blue
    2: (255, 140, 40),   # car - blue
    3: (0, 165, 255),    # motorcycle - orange
    4: (210, 80, 230),   # bus - magenta
    5: (60, 90, 255),    # truck - red
}

SPLIT_TARGETS = {"train": 1000, "val": 250, "test": 250}
# Minimum images containing each class per split to avoid high-variance rare-class evaluation.
RARE_CLASS_FLOOR = {
    "train": {"motor": 100, "bike": 120, "bus": 120, "truck": 150, "person": 200},
    "val": {"motor": 30, "bike": 35, "bus": 35, "truck": 40, "person": 50},
    "test": {"motor": 30, "bike": 35, "bus": 35, "truck": 40, "person": 50},
}
BACKGROUND_TARGETS = {"train": 40, "val": 10, "test": 10}


class HttpRangeReader(io.RawIOBase):
    """Seekable HTTP Range reader for remote ZIP central directory inspection."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "cctv-yolo-prep/1.0"})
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
            headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "cctv-yolo-prep/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        n = len(data)
        b[:n] = data
        self.pos += n
        self.bytes_fetched += n
        return n


def download_file_atomic(url: str, dest: Path) -> dict[str, Any]:
    """Download file atomically if missing or size differs from remote Content-Length."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req_head = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "cctv-yolo-prep/1.0"})
    with urllib.request.urlopen(req_head, timeout=20) as resp:
        expected_size = int(resp.headers.get("Content-Length", "0"))

    if dest.is_file() and expected_size > 0 and dest.stat().st_size == expected_size:
        return {"path": str(dest), "size_bytes": expected_size, "reused": True}

    tmp = dest.with_suffix(dest.suffix + ".part")
    req_get = urllib.request.Request(url, headers={"User-Agent": "cctv-yolo-prep/1.0"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req_get, timeout=180) as resp, open(tmp, "wb") as out_f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
    os.replace(tmp, dest)
    actual = dest.stat().st_size
    if expected_size > 0 and actual != expected_size:
        raise RuntimeError(f"Download size mismatch for {dest.name}: expected {expected_size}, got {actual}")
    return {
        "path": str(dest),
        "size_bytes": actual,
        "reused": False,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def compute_dhash64(img_bgr: np.ndarray) -> str:
    """Compute 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def parse_bdd_label_json(raw_bytes: bytes) -> dict[str, Any]:
    """Extract target-6 boxes, unmapped rider boxes, and excluded category counts."""
    doc = json.loads(raw_bytes.decode("utf-8"))
    target_boxes: list[dict[str, Any]] = []
    rider_boxes: list[list[float]] = []
    excluded_counts: collections.Counter[str] = collections.Counter()
    target_cats_present: set[str] = set()

    for fr in doc.get("frames") or []:
        for obj in fr.get("objects") or []:
            cat = str(obj.get("category") or "")
            box = obj.get("box2d")
            if not isinstance(box, dict):
                excluded_counts["non_box2d_poly"] += 1
                continue
            coords = [
                float(box["x1"]),
                float(box["y1"]),
                float(box["x2"]),
                float(box["y2"]),
            ]
            if cat in BDD_TO_CANONICAL_ID:
                target_boxes.append({"category": cat, "cls_id": BDD_TO_CANONICAL_ID[cat], "box2d": coords})
                target_cats_present.add(cat)
            elif cat == "rider":
                rider_boxes.append([round(v, 2) for v in coords])
                excluded_counts["rider"] += 1
            else:
                excluded_counts[cat or "unknown"] += 1

    return {
        "target_boxes": target_boxes,
        "target_cats_present": target_cats_present,
        "rider_boxes": rider_boxes,
        "excluded_counts": dict(excluded_counts),
        "attributes": doc.get("attributes") or {},
    }


def fetch_zip_member_via_range(
    url: str,
    info: zipfile.ZipInfo,
    dest_path: Path,
) -> tuple[bool, int]:
    """Fetch a single entry from a remote ZIP archive using HTTP Range."""
    if dest_path.is_file() and dest_path.stat().st_size == info.file_size:
        return True, 0

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    # Local file header is 30 bytes + filename + extra field (generous +256 byte margin)
    header_offset = info.header_offset
    fetch_end = header_offset + 30 + len(info.filename.encode("utf-8")) + 256 + info.compress_size
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={header_offset}-{fetch_end}",
            "User-Agent": "cctv-yolo-prep/1.0",
        },
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                buf = resp.read()
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.0 * (attempt + 1))

    if buf[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid ZIP local header signature for {info.filename}")
    name_len, extra_len = struct.unpack("<HH", buf[26:30])
    data_start = 30 + name_len + extra_len
    comp_bytes = buf[data_start : data_start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        raw_bytes = comp_bytes
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        import zlib

        raw_bytes = zlib.decompress(comp_bytes, -15)
    else:
        raise RuntimeError(f"Unsupported ZIP compression type {info.compress_type} for {info.filename}")

    if len(raw_bytes) != info.file_size:
        raise RuntimeError(
            f"Decompressed size mismatch for {info.filename}: expected {info.file_size}, got {len(raw_bytes)}"
        )

    tmp = dest_path.with_suffix(dest_path.suffix + ".part")
    tmp.write_bytes(raw_bytes)
    os.replace(tmp, dest_path)
    return False, len(buf)


def select_split_candidates(
    labels_zip_path: Path,
    seed: int,
    split_targets: dict[str, int],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Scan official 100k labels and deterministically select disjoint sequence-unique candidates."""
    t0 = time.monotonic()
    rng = random.Random(seed)

    # First pass: collect all stems & prefixes per split to detect any cross-split prefix overlap.
    split_entries: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    split_prefixes: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    with zipfile.ZipFile(labels_zip_path, "r") as zl:
        for name in zl.namelist():
            if not name.endswith(".json"):
                continue
            parts = name.split("/")
            if len(parts) != 3 or parts[0] != "100k" or parts[1] not in split_entries:
                continue
            sp = parts[1]
            stem = parts[2][:-5]
            split_entries[sp].append(name)
            split_prefixes[sp].add(stem.split("-")[0])

        shared_prefixes = (
            (split_prefixes["train"] & split_prefixes["val"])
            | (split_prefixes["train"] & split_prefixes["test"])
            | (split_prefixes["val"] & split_prefixes["test"])
        )

        # Keep at most 1 image per prefix8 within each split (deterministic by seed).
        selected_primary: dict[str, list[dict[str, Any]]] = {}
        selected_reserve: dict[str, list[dict[str, Any]]] = {}
        full_split_stats: dict[str, Any] = {}

        for sp in ("train", "val", "test"):
            by_prefix: dict[str, list[str]] = collections.defaultdict(list)
            for member in sorted(split_entries[sp]):
                stem = member.split("/")[-1][:-5]
                pfx = stem.split("-")[0]
                if pfx in shared_prefixes:
                    continue
                by_prefix[pfx].append(member)

            # Pick 1 deterministic member per unique sequence prefix
            unique_members: list[str] = []
            for pfx in sorted(by_prefix):
                cands = by_prefix[pfx]
                unique_members.append(cands[0] if len(cands) == 1 else rng.choice(cands))
            rng.shuffle(unique_members)

            # Parse a deterministic candidate pool large enough to satisfy all rare-class floors
            # (full val/test unique prefixes are <=12k; for train, scan first 15,000 shuffled unique prefixes).
            scan_limit = 15000 if sp == "train" else len(unique_members)
            scanned: list[dict[str, Any]] = []
            pool_cat_img_counts: collections.Counter[str] = collections.Counter()

            for member in unique_members[:scan_limit]:
                stem = member.split("/")[-1][:-5]
                parsed = parse_bdd_label_json(zl.read(member))
                for c in parsed["target_cats_present"]:
                    pool_cat_img_counts[c] += 1
                scanned.append(
                    {
                        "split": sp,
                        "stem": stem,
                        "prefix8": stem.split("-")[0],
                        "label_member": member,
                        "image_member": f"100k/{sp}/{stem}.jpg",
                        "parsed": parsed,
                    }
                )

            target_n = split_targets[sp]
            bg_target = BACKGROUND_TARGETS[sp]
            chosen: list[dict[str, Any]] = []
            chosen_stems: set[str] = set()
            chosen_cat_counts: collections.Counter[str] = collections.Counter()

            def add_item(item: dict[str, Any]) -> None:
                chosen.append(item)
                chosen_stems.add(item["stem"])
                for c in item["parsed"]["target_cats_present"]:
                    chosen_cat_counts[c] += 1

            # 1) Rare-class floor quotas (rarest first: motor -> bike -> bus -> truck -> person)
            for cat in ("motor", "bike", "bus", "truck", "person"):
                floor_n = RARE_CLASS_FLOOR[sp][cat]
                for item in scanned:
                    if chosen_cat_counts[cat] >= floor_n or len(chosen) >= target_n - bg_target:
                        break
                    if item["stem"] in chosen_stems:
                        continue
                    if cat in item["parsed"]["target_cats_present"]:
                        add_item(item)

            # 2) Background road frames (0 target-6 boxes, still real driving frames)
            bg_added = 0
            for item in scanned:
                if bg_added >= bg_target or len(chosen) >= target_n:
                    break
                if item["stem"] in chosen_stems:
                    continue
                if len(item["parsed"]["target_boxes"]) == 0:
                    add_item(item)
                    bg_added += 1

            # 3) Fill remaining slots from remaining shuffled unique-prefix pool
            for item in scanned:
                if len(chosen) >= target_n:
                    break
                if item["stem"] in chosen_stems:
                    continue
                add_item(item)

            # 4) Keep 50 reserve candidates in case any downloaded JPEG is corrupted or duplicate
            reserves = [it for it in scanned if it["stem"] not in chosen_stems][:50]

            selected_primary[sp] = chosen
            selected_reserve[sp] = reserves
            full_split_stats[sp] = {
                "official_total_labels": len(split_entries[sp]),
                "unique_prefixes_after_cross_split_filter": len(unique_members),
                "scanned_pool_size": len(scanned),
                "scanned_pool_class_image_counts": dict(pool_cat_img_counts),
                "selected_count": len(chosen),
                "background_images_selected": bg_added,
            }

    meta = {
        "seed": seed,
        "shared_cross_split_prefixes_excluded": sorted(shared_prefixes),
        "scan_elapsed_s": round(time.monotonic() - t0, 2),
        "split_pool_stats": full_split_stats,
    }
    return selected_primary, selected_reserve, meta


def convert_boxes_to_yolo(
    target_boxes: list[dict[str, Any]], width: int, height: int
) -> tuple[list[tuple[int, float, float, float, float]], int, int]:
    """Clip pixel boxes to [0, W]x[0, H], drop degenerate (<1px), return YOLO normalized rows."""
    rows: list[tuple[int, float, float, float, float]] = []
    clipped_cnt = 0
    degenerate_cnt = 0
    for item in target_boxes:
        cls_id = int(item["cls_id"])
        x1, y1, x2, y2 = item["box2d"]
        cx1 = max(0.0, min(float(width), x1))
        cy1 = max(0.0, min(float(height), y1))
        cx2 = max(0.0, min(float(width), x2))
        cy2 = max(0.0, min(float(height), y2))
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            clipped_cnt += 1
        bw = cx2 - cx1
        bh = cy2 - cy1
        if bw < 1.0 or bh < 1.0:
            degenerate_cnt += 1
            continue
        cx = ((cx1 + cx2) * 0.5) / float(width)
        cy = ((cy1 + cy2) * 0.5) / float(height)
        nw = bw / float(width)
        nh = bh / float(height)
        rows.append((cls_id, cx, cy, nw, nh))
    return rows, clipped_cnt, degenerate_cnt


def draw_yolo_label_preview(
    img_path: Path, label_path: Path, out_path: Path, title: str
) -> np.ndarray:
    """Reconstruct boxes strictly FROM the converted YOLO .txt file and render QA overlay."""
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Failed to decode image for preview: {img_path}")
    h, w = img.shape[:2]
    lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        parts = ln.split()
        cls_id = int(parts[0])
        cx, cy, nw, nh = [float(x) for x in parts[1:5]]
        x1 = int(round((cx - nw / 2.0) * w))
        y1 = int(round((cy - nh / 2.0) * h))
        x2 = int(round((cx + nw / 2.0) * w))
        y2 = int(round((cy + nh / 2.0) * h))
        color = CLASS_COLORS_BGR.get(cls_id, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = CANONICAL_CLASSES[cls_id]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty1 = max(0, y1 - th - 6)
        cv2.rectangle(img, (x1, ty1), (min(w - 1, x1 + tw + 6), ty1 + th + 6), color, -1)
        cv2.putText(img, label, (x1 + 3, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1, cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (w, 34), (20, 20, 20), -1)
    cv2.putText(
        img,
        f"{title} | boxes={len(lines)} (reconstructed from YOLO .txt)",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return img


def make_contact_grid(images: list[np.ndarray], out_path: Path, cols: int = 3) -> None:
    """Create a 2x3 contact sheet for fast visual QA of converted YOLO labels."""
    if not images:
        return
    tile_w, tile_h = 640, 360
    rows = (len(images) + cols - 1) // cols
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
    for idx, im in enumerate(images):
        r, c = divmod(idx, cols)
        resized = cv2.resize(im, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = resized
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def resolve_non_destructive_dir(base_path: Path) -> Path:
    """Return base_path if missing/empty; otherwise preserve it and return a new sibling directory."""
    if not base_path.exists():
        return base_path
    if base_path.is_dir() and not any(base_path.iterdir()):
        return base_path
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cand = base_path.parent / f"{base_path.name}_{stamp}"
    idx = 2
    while cand.exists():
        cand = base_path.parent / f"{base_path.name}_{stamp}_{idx}"
        idx += 1
    print(
        f"[SAFE] Existing directory preserved untouched: {base_path} -> using new output directory: {cand}",
        flush=True,
    )
    return cand


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and validate BDD100K 6-class YOLO dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-dir", type=Path, default=Path.home() / "datasets" / "bdd100k")
    parser.add_argument("--out-dataset", type=Path, default=Path.home() / "datasets" / "bdd100k_yolo_s15")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t_start = time.monotonic()
    raw_dir = args.raw_dir.resolve()
    out_ds = resolve_non_destructive_dir(args.out_dataset.resolve())
    prep_out = REPO_ROOT / "runs" / "yolo_finetune" / "data_prep"
    preview_dir = resolve_non_destructive_dir(prep_out / "label_preview")
    splits_cfg_dir = REPO_ROOT / "configs" / "yolo_finetune" / "splits"
    yaml_path = REPO_ROOT / "configs" / "yolo_finetune" / "bdd100k_6cls_s15.yaml"

    prep_out.mkdir(parents=True, exist_ok=True)
    splits_cfg_dir.mkdir(parents=True, exist_ok=True)

    # Pre-flight disk space check (estimated ~350 MiB needed for labels zip + 1,500 range JPEGs + YOLO copy)
    raw_dir.mkdir(parents=True, exist_ok=True)
    disk_free_gib = shutil.disk_usage(raw_dir).free / (1024 ** 3)
    print(
        f"[0/6] Preflight: raw_dir={raw_dir}, out_dataset={out_ds}, disk_free={disk_free_gib:.1f} GiB "
        "(estimated download: ~181 MiB labels + ~95 MiB Range JPEGs = ~276 MiB; full 100k zip 5.28 GiB NOT downloaded)",
        flush=True,
    )
    if disk_free_gib < 2.0:
        raise RuntimeError(f"Insufficient disk space on {raw_dir}: {disk_free_gib:.2f} GiB free (< 2.0 GiB)")

    print("[1/6] Downloading/verifying official BDD100K LICENSE.txt and bdd100k_labels.zip...", flush=True)
    lic_info = download_file_atomic(BDD_BASE_URL + LICENSE_NAME, raw_dir / LICENSE_NAME)
    labels_info = download_file_atomic(BDD_BASE_URL + LABELS_ZIP_NAME, raw_dir / LABELS_ZIP_NAME)
    print(f"  LICENSE.txt: {lic_info}", flush=True)
    print(f"  bdd100k_labels.zip: {labels_info}", flush=True)

    print("[2/6] Scanning official 100k labels & selecting deterministic sequence-disjoint splits...", flush=True)
    primary, reserve, sel_meta = select_split_candidates(
        raw_dir / LABELS_ZIP_NAME, seed=args.seed, split_targets=SPLIT_TARGETS
    )
    print(f"  Selection done in {sel_meta['scan_elapsed_s']}s", flush=True)

    print("[3/6] Reading bdd100k_images_100k.zip central directory via HTTP Range...", flush=True)
    img_zip_url = BDD_BASE_URL + IMAGES_100K_ZIP_NAME
    range_reader = HttpRangeReader(img_zip_url)
    with zipfile.ZipFile(io.BufferedReader(range_reader, buffer_size=1048576), "r") as zimg:
        img_infos: dict[str, zipfile.ZipInfo] = {info.filename: info for info in zimg.infolist()}
    cd_bytes_fetched = range_reader.bytes_fetched
    print(
        f"  Central directory indexed: {len(img_infos)} entries "
        f"(fetched {cd_bytes_fetched / (1024*1024):.2f} MiB of {range_reader.size / (1024*1024):.2f} MiB archive)",
        flush=True,
    )

    print("[4/6] Downloading selected 1,500 JPEGs via HTTP Range (cached)...", flush=True)
    img_cache_dir = raw_dir / "images_cache"
    t_dl = time.monotonic()

    def fetch_one(item: dict[str, Any]) -> tuple[str, Path, bool, int]:
        member = item["image_member"]
        info = img_infos[member]
        dest = img_cache_dir / member
        reused, nbytes = fetch_zip_member_via_range(img_zip_url, info, dest)
        return item["stem"], dest, reused, nbytes

    all_primary_items = primary["train"] + primary["val"] + primary["test"]
    total_img_bytes_fetched = 0
    reused_imgs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, it) for it in all_primary_items]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            _, _, reused, nb = fut.result()
            total_img_bytes_fetched += nb
            if reused:
                reused_imgs += 1
            if idx % 300 == 0 or idx == len(all_primary_items):
                print(
                    f"  Fetched {idx}/{len(all_primary_items)} images "
                    f"({total_img_bytes_fetched / (1024*1024):.2f} MiB network, {reused_imgs} cached)",
                    flush=True,
                )
    dl_elapsed = round(time.monotonic() - t_dl, 2)

    print("[5/6] Writing YOLO dataset, deduplicating (SHA-256 & dHash), and validating every label...", flush=True)
    for sp in ("train", "val", "test"):
        (out_ds / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_ds / "labels" / sp).mkdir(parents=True, exist_ok=True)

    seen_sha256: set[str] = set()
    seen_dhash: set[str] = set()
    seen_prefixes: set[str] = set()
    seen_stems: set[str] = set()

    final_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    split_validation: dict[str, Any] = {}
    replacements_used = 0

    for sp in ("train", "val", "test"):
        target_n = SPLIT_TARGETS[sp]
        queue = list(primary[sp])
        res_q = list(reserve[sp])

        class_box_counts: collections.Counter[str] = collections.Counter()
        class_img_counts: collections.Counter[str] = collections.Counter()
        excluded_cat_counts: collections.Counter[str] = collections.Counter()
        clipped_total = 0
        degenerate_total = 0
        bg_count = 0
        resolutions: collections.Counter[str] = collections.Counter()

        while len(final_records[sp]) < target_n:
            if queue:
                item = queue.pop(0)
            elif res_q:
                item = res_q.pop(0)
                replacements_used += 1
                fetch_one(item)
            else:
                raise RuntimeError(f"Exhausted candidates for split {sp}")

            stem = item["stem"]
            pfx = item["prefix8"]
            if stem in seen_stems or pfx in seen_prefixes:
                continue

            src_jpg = img_cache_dir / item["image_member"]
            raw_bytes = src_jpg.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            if sha in seen_sha256:
                continue

            img_bgr = cv2.imread(str(src_jpg))
            if img_bgr is None or img_bgr.size == 0:
                continue
            h, w = img_bgr.shape[:2]
            dh = compute_dhash64(img_bgr)
            if dh in seen_dhash:
                continue

            yolo_rows, clipped_c, degen_c = convert_boxes_to_yolo(
                item["parsed"]["target_boxes"], width=w, height=h
            )

            # Write image (hardlink or copy) and YOLO .txt label
            dst_img = out_ds / "images" / sp / f"{stem}.jpg"
            dst_lbl = out_ds / "labels" / sp / f"{stem}.txt"
            shutil.copy2(src_jpg, dst_img)
            lbl_lines = [
                f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
                for cls_id, cx, cy, nw, nh in yolo_rows
            ]
            dst_lbl.write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")

            seen_stems.add(stem)
            seen_prefixes.add(pfx)
            seen_sha256.add(sha)
            seen_dhash.add(dh)

            resolutions[f"{w}x{h}"] += 1
            clipped_total += clipped_c
            degenerate_total += degen_c
            if not yolo_rows:
                bg_count += 1
            cats_in_img: set[str] = set()
            for cls_id, *_ in yolo_rows:
                cname = CANONICAL_CLASSES[cls_id]
                class_box_counts[cname] += 1
                cats_in_img.add(cname)
            for cname in cats_in_img:
                class_img_counts[cname] += 1
            for k, v in item["parsed"]["excluded_counts"].items():
                excluded_cat_counts[k] += v

            final_records[sp].append(
                {
                    "stem": stem,
                    "prefix8": pfx,
                    "split": sp,
                    "width": w,
                    "height": h,
                    "sha256": sha,
                    "dhash64": dh,
                    "box_count": len(yolo_rows),
                    "classes_present": sorted(cats_in_img),
                    "unmapped_rider_boxes": item["parsed"]["rider_boxes"],
                    "attributes": item["parsed"]["attributes"],
                }
            )

        # Strict post-write verification of every image and .txt file in this split
        imgs_on_disk = sorted((out_ds / "images" / sp).glob("*.jpg"))
        lbls_on_disk = sorted((out_ds / "labels" / sp).glob("*.txt"))
        img_stems = {p.stem for p in imgs_on_disk}
        lbl_stems = {p.stem for p in lbls_on_disk}
        missing_labels = sorted(img_stems - lbl_stems)
        orphan_labels = sorted(lbl_stems - img_stems)
        invalid_lines = 0
        out_of_range_boxes = 0
        invalid_class_ids = 0
        total_verified_boxes = 0

        for lp in lbls_on_disk:
            for ln in lp.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                parts = ln.split()
                if len(parts) != 5:
                    invalid_lines += 1
                    continue
                cid = int(parts[0])
                cx, cy, nw, nh = [float(x) for x in parts[1:5]]
                if cid not in range(len(CANONICAL_CLASSES)):
                    invalid_class_ids += 1
                if not (
                    0.0 <= cx <= 1.0
                    and 0.0 <= cy <= 1.0
                    and 0.0 < nw <= 1.0
                    and 0.0 < nh <= 1.0
                    and cx - nw / 2.0 >= -1e-5
                    and cx + nw / 2.0 <= 1.0 + 1e-5
                    and cy - nh / 2.0 >= -1e-5
                    and cy + nh / 2.0 <= 1.0 + 1e-5
                ):
                    out_of_range_boxes += 1
                total_verified_boxes += 1

        split_validation[sp] = {
            "image_count": len(imgs_on_disk),
            "label_file_count": len(lbls_on_disk),
            "background_images_zero_target_boxes": bg_count,
            "missing_labels": len(missing_labels),
            "orphan_labels": len(orphan_labels),
            "corrupted_images": 0,
            "invalid_label_lines": invalid_lines,
            "invalid_class_ids": invalid_class_ids,
            "out_of_range_boxes": out_of_range_boxes,
            "total_boxes": total_verified_boxes,
            "clipped_raw_boxes": clipped_total,
            "dropped_degenerate_boxes_lt_1px": degenerate_total,
            "resolutions": dict(resolutions),
            "per_class_boxes": {c: int(class_box_counts[c]) for c in CANONICAL_CLASSES},
            "per_class_images": {c: int(class_img_counts[c]) for c in CANONICAL_CLASSES},
            "excluded_bdd_categories": dict(excluded_cat_counts),
        }

    # Save reproducible split lists & dataset YAML in repo configs/
    split_list_hashes: dict[str, str] = {}
    for sp in ("train", "val", "test"):
        stems_sorted = sorted(r["stem"] for r in final_records[sp])
        list_path = splits_cfg_dir / f"seed{args.seed}_{sp}.txt"
        content = "\n".join(stems_sorted) + "\n"
        list_path.write_text(content, encoding="utf-8")
        split_list_hashes[sp] = hashlib.sha256(content.encode("utf-8")).hexdigest()

    yaml_text = (
        f"# BDD100K 6-class driving detection subset (seed={args.seed})\n"
        f"# Official 100k splits preserved; test split is intentionally excluded from train/val.\n"
        f"path: {out_ds.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CANONICAL_CLASSES))
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")

    print("[6/6] Rendering visual bbox verification sheets from converted YOLO .txt files...", flush=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_files: dict[str, list[str]] = {}
    for sp in ("train", "val", "test"):
        # Pick 6 diverse images covering rare classes (motorcycle, bicycle, bus, truck, person, car)
        chosen_vis: list[dict[str, Any]] = []
        used_stems: set[str] = set()
        for wanted in ("motorcycle", "bicycle", "bus", "truck", "person", "car"):
            for rec in final_records[sp]:
                if rec["stem"] in used_stems:
                    continue
                if wanted in rec["classes_present"] and rec["box_count"] >= 2:
                    chosen_vis.append(rec)
                    used_stems.add(rec["stem"])
                    break
        tiles: list[np.ndarray] = []
        saved_paths: list[str] = []
        for idx, rec in enumerate(chosen_vis):
            img_p = out_ds / "images" / sp / f"{rec['stem']}.jpg"
            lbl_p = out_ds / "labels" / sp / f"{rec['stem']}.txt"
            out_p = preview_dir / sp / f"{idx:02d}_{rec['stem']}.jpg"
            tile = draw_yolo_label_preview(img_p, lbl_p, out_p, f"{sp} | {rec['stem']}")
            tiles.append(tile)
            saved_paths.append(out_p.relative_to(REPO_ROOT).as_posix())
        grid_p = preview_dir / f"{sp}_grid.jpg"
        make_contact_grid(tiles, grid_p, cols=3)
        saved_paths.insert(0, grid_p.relative_to(REPO_ROOT).as_posix())
        preview_files[sp] = saved_paths

    # Cross-split integrity summary
    cross_split_checks = {
        "unique_stems_total": len(seen_stems),
        "unique_prefixes_total": len(seen_prefixes),
        "unique_sha256_total": len(seen_sha256),
        "unique_dhash64_total": len(seen_dhash),
        "expected_total": sum(SPLIT_TARGETS.values()),
        "zero_cross_split_leakage": (
            len(seen_stems) == len(seen_prefixes) == len(seen_sha256) == len(seen_dhash) == sum(SPLIT_TARGETS.values())
        ),
        "replacements_used_for_dedup_or_decode": replacements_used,
    }

    validation_report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": {
            "name": "BDD100K",
            "server": BDD_BASE_URL,
            "license_file": str(raw_dir / LICENSE_NAME),
            "license_summary": "UC Berkeley BAIR Open Research Commons — free for educational/research/non-profit use without signed agreement; commercial use requires BDD/BAIR Commons or UC Berkeley OTL license.",
            "full_100k_images_archive_mib": round(range_reader.size / (1024 * 1024), 2),
            "labels_archive_mib": round(labels_info["size_bytes"] / (1024 * 1024), 2),
            "actual_image_range_download_mib": round((cd_bytes_fetched + total_img_bytes_fetched) / (1024 * 1024), 2),
            "download_elapsed_s": dl_elapsed,
        },
        "split_adjustment_reason": (
            "Started from 1000/200/200 baseline and adjusted val/test to 250/250 (1000/250/250 total 1500) "
            "with deterministic rare-class floor quotas (motorcycle, bicycle, bus, truck, person) and ~4% real "
            "background road frames under fixed seed=42, because uniform 200-image sampling in BDD100K yields only "
            "~5-6 motorcycle boxes and high evaluation variance."
        ),
        "class_mapping": {
            "canonical_order": CANONICAL_CLASSES,
            "bdd_to_canonical": BDD_TO_CANONICAL_ID,
            "rider_policy": (
                "NOT merged into person/bicycle/motorcycle. Excluded from YOLO training labels because BDD100K "
                "'rider' has distinct semantics from pedestrian 'person'; raw rider boxes are preserved in "
                "manifest_seed42.json for diagnostic evaluation against COCO pretrained models."
            ),
            "other_excluded_categories": ["train", "traffic light", "traffic sign", "poly2d (area/lane)"],
            "comma2k19_policy": "Existing comma2k19 YOLO predictions are NEVER used as ground-truth labels.",
        },
        "selection_meta": sel_meta,
        "cross_split_checks": cross_split_checks,
        "splits": split_validation,
        "split_list_sha256": split_list_hashes,
        "dataset_yaml": yaml_path.relative_to(REPO_ROOT).as_posix(),
        "preview_files": preview_files,
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
    }

    (prep_out / "validation_report.json").write_text(
        json.dumps(validation_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (splits_cfg_dir / f"split_summary_seed{args.seed}.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "canonical_classes": CANONICAL_CLASSES,
                "split_list_sha256": split_list_hashes,
                "cross_split_checks": cross_split_checks,
                "splits": split_validation,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (prep_out / f"manifest_seed{args.seed}.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "dataset_root": out_ds.as_posix(),
                "canonical_classes": CANONICAL_CLASSES,
                "records": final_records,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "status": "ok",
                "total_elapsed_s": validation_report["total_elapsed_s"],
                "cross_split_checks": cross_split_checks,
                "splits_summary": {
                    sp: {
                        "images": v["image_count"],
                        "boxes": v["total_boxes"],
                        "per_class_boxes": v["per_class_boxes"],
                        "rider_excluded": v["excluded_bdd_categories"].get("rider", 0),
                    }
                    for sp, v in split_validation.items()
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
