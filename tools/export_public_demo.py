#!/usr/bin/env python3
"""Export sanitized, static public demo bundles from verified real GPU runs.

This script is strictly read-only with respect to runs/ and samples/.
- Single-run mode (export_public_demo, format v1.0): preserves legacy single-run export.
- Multi-model mode (export_multi_model_public_demo, format v2.0): exports two verified
  real GPU model results (default COCO YOLO11n vs driving-specialized v2 experimental)
  sharing driving_01.mp4 and verified-identical raw keyframe JPEGs while isolating
  per-model detections, tracks, review JPEGs, Inkling descriptions, and provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline_schema import (  # noqa: E402
    SCHEMA_VERSION,
    validate_descriptions,
    validate_detections,
    validate_keyframes,
    validate_summary,
    write_json,
)
from web.run_repository import RunRepository  # noqa: E402

DEMO_FORMAT_VERSION = "1.0"
MULTI_DEMO_FORMAT_VERSION = "2.0"
ALLOWED_SAMPLE_FILENAME = "driving_01.mp4"
SAMPLE_SOURCE_INFO = {
    "dataset": "commaai/comma2k19",
    "segment": "Example_1/b0c9d2329ad1606b|2018-08-02--08-34-47/40",
    "license": "MIT",
    "repository_url": "https://github.com/commaai/comma2k19",
}

FINETUNE_BENCHMARK_SUMMARY: dict[str, Any] = {
    "scope": "BDD100K 2018 라벨 기반 6클래스 연구용 층화 부분집합 (train 5,000 / val 1,000 / test_v2 1,000, GT 12,264박스)",
    "not_official_benchmark_note": (
        "공식 BDD100K Detection 2020 벤치마크와 동일하지 않으며, "
        "다중 객체 추적(Tracking) 정확도나 Inkling 장면 설명 정확도 개선으로 확대 해석하지 않습니다."
    ),
    "models": [
        {
            "name": "원본 YOLO11n (COCO 기본값)",
            "model_id": "yolo11n_coco_default",
            "map50": 0.2937,
            "map50_95": 0.1689,
            "precision_04": 0.8721,
            "recall_04": 0.2931,
            "f1_04": 0.4388,
            "tp": 3595,
            "fp": 527,
            "fn": 8669,
        },
        {
            "name": "파인튜닝 v1 (1,000장)",
            "model_id": "yolo11n_drive_v1",
            "map50": 0.3262,
            "map50_95": 0.1755,
            "precision_04": 0.8375,
            "recall_04": 0.4515,
            "f1_04": 0.5867,
            "tp": 5537,
            "fp": 1074,
            "fn": 6727,
        },
        {
            "name": "주행 특화 v2 — 실험 (5,000장)",
            "model_id": "yolo11n_drive_v2_exp",
            "map50": 0.4259,
            "map50_95": 0.2396,
            "precision_04": 0.8755,
            "recall_04": 0.4938,
            "f1_04": 0.6315,
            "tp": 6056,
            "fp": 861,
            "fn": 6208,
        },
    ],
    "known_limitations": [
        "v2는 전체 TP가 크게 늘었지만 conf=0.4 기준 오탐(FP) 절대량도 527건→861건(+334건)으로 증가했습니다.",
        "일부 클래스(car: 0.9205→0.8926, bicycle: 0.9091→0.7164)에서는 원본 대비 Precision 하락이 나타납니다.",
        "motorcycle은 Recall 0.2543(FN 129/173), bicycle은 Recall 0.1912(FN 203/251)로 소형 이륜차 미탐지 한계가 남아 있습니다.",
        "공개 샘플 영상(driving_01.mp4)에는 정답 추적 ID가 없어 추적 통계는 관측치이며, Inkling 시각-좌표 대조 오류(예: kf_00 좌측 빨간 차량)는 프롬프트 개선 후에도 남아 있습니다.",
    ],
}

ALLOWED_CONFIG_KEYS = (
    "schema_version",
    "run_id",
    "started_at",
    "video",
    "model",
    "model_id",
    "model_version",
    "model_label",
    "weights_sha256",
    "classes",
    "conf",
    "iou",
    "imgsz",
    "max_keyframes",
    "yolo_device",
    "inkling_model",
    "inkling_max_new_tokens",
    "inkling_max_retries",
    "inkling_retry_max_new_tokens",
    "max_model_len",
    "gpu_memory_utilization",
    "reasoning_effort",
    "temperature",
    "skip_inkling",
    "dry_run",
)

FORBIDDEN_EXPORT_RE = re.compile(
    r"(/mnt/|/home/|/Users/|(?<![A-Za-z])[A-Za-z]:\\|(?<![A-Za-z])[A-Za-z]:/|logs/|\.log\b|sqlite3|user_reviews|uploads|localhost|127\.0\.0\.1|injected_fault)",
    re.IGNORECASE,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_weights_label(weights_val: Any, project_root: Path) -> str | None:
    if not weights_val or not isinstance(weights_val, str):
        return None
    norm = weights_val.replace("\\", "/")
    repo_name = project_root.resolve().name
    marker = f"/{repo_name}/"
    if marker in norm:
        return norm.split(marker, 1)[1]
    p = Path(weights_val)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            return p.name
    if norm.startswith("/"):
        return Path(norm).name
    return norm


def _sanitize_config(cfg: dict[str, Any] | None, project_root: Path = REPO_ROOT) -> dict[str, Any]:
    if not isinstance(cfg, dict):
        return {}
    out: dict[str, Any] = {}
    for key in ALLOWED_CONFIG_KEYS:
        if key in cfg:
            out[key] = cfg[key]
    if "video" in out and isinstance(out["video"], str):
        out["video"] = f"samples/{ALLOWED_SAMPLE_FILENAME}"
    if "model" in out and isinstance(out["model"], str):
        out["model"] = _sanitize_weights_label(out["model"], project_root)
    return out


def _sanitize_model_meta(model_meta: dict[str, Any] | None, project_root: Path) -> dict[str, Any]:
    if not isinstance(model_meta, dict):
        return {}
    out = json.loads(json.dumps(model_meta, ensure_ascii=False))
    if isinstance(out.get("yolo"), dict) and out["yolo"].get("weights"):
        out["yolo"]["weights"] = _sanitize_weights_label(out["yolo"]["weights"], project_root)
    if isinstance(out.get("yolo_summary"), dict) and out["yolo_summary"].get("weights"):
        out["yolo_summary"]["weights"] = _sanitize_weights_label(out["yolo_summary"]["weights"], project_root)
    return out


def _sanitize_steps(steps: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(steps, dict):
        return {}
    out: dict[str, Any] = {}
    for step_name, step_val in steps.items():
        if not isinstance(step_val, dict):
            continue
        cleaned = {k: v for k, v in step_val.items() if k != "log"}
        out[step_name] = cleaned
    return out


def _sanitize_video_meta(raw_vid: dict[str, Any] | None, rel_url: str) -> dict[str, Any]:
    src = raw_vid if isinstance(raw_vid, dict) else {}
    return {
        "path": f"samples/{ALLOWED_SAMPLE_FILENAME}",
        "width": src.get("width"),
        "height": src.get("height"),
        "fps": src.get("fps"),
        "duration_s": src.get("duration_s"),
        "frame_count": src.get("frame_count"),
        "decode_first_ok": src.get("decode_first_ok", True),
        "decode_last_ok": src.get("decode_last_ok", True),
        "available": True,
        "url": rel_url,
    }


def _assert_no_forbidden_strings(payload: Any, label: str) -> None:
    serialized = json.dumps(payload, ensure_ascii=False)
    matches = FORBIDDEN_EXPORT_RE.findall(serialized)
    if matches:
        unique = sorted(set(matches))
        raise ValueError(
            f"Sanitization failed for {label}: forbidden tokens found: {unique}"
        )


def _assert_verified_video(video_path: Path) -> Path:
    video_path = video_path.resolve()
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise FileNotFoundError(f"Sample video not found or empty: {video_path}")
    lower_parts = [p.lower() for p in video_path.parts]
    if "uploads" in lower_parts or video_path.name != ALLOWED_SAMPLE_FILENAME:
        raise ValueError(
            f"Only the verified public sample '{ALLOWED_SAMPLE_FILENAME}' is allowed "
            f"(got {video_path.name!r})."
        )
    return video_path


def _assert_not_synthetic_run(run_dir: Path) -> dict[str, Any] | None:
    prov_path = run_dir / "stage21_source_provenance.json"
    if not prov_path.is_file():
        return None
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    if prov.get("synthetic_fault_injection") is True:
        raise ValueError(
            f"Refusing to export synthetic fault-injection run to public demo: {run_dir.name}"
        )
    return prov


def export_public_demo(
    run_dir: Path,
    video_path: Path,
    out_dir: Path,
    project_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Export sanitized JSON and media from a single verified run_dir (format v1.0)."""
    run_dir = run_dir.resolve()
    video_path = _assert_verified_video(video_path)
    out_dir = out_dir.resolve()
    project_root = project_root.resolve()

    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    _assert_not_synthetic_run(run_dir)

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    detections = json.loads((run_dir / "detections.json").read_text(encoding="utf-8"))
    keyframes_doc = json.loads((run_dir / "keyframes.json").read_text(encoding="utf-8"))
    descriptions_doc = json.loads(
        (run_dir / "inkling" / "descriptions.json").read_text(encoding="utf-8")
    )

    for label, errs in (
        ("summary.json", validate_summary(summary)),
        ("detections.json", validate_detections(detections)),
        ("keyframes.json", validate_keyframes(keyframes_doc)),
        ("inkling/descriptions.json", validate_descriptions(descriptions_doc)),
    ):
        if errs:
            raise ValueError(f"Source {label} failed schema validation: {errs}")

    run_id = run_dir.name
    repo = RunRepository(runs_root=run_dir.parent, project_root=project_root)
    detail, detail_warnings = repo.get_run_detail(run_id)
    joined_kfs, kf_warnings = repo.get_keyframes(run_id)
    tracks, _ = repo.get_tracks(run_id)

    if detail_warnings or kf_warnings:
        raise ValueError(
            f"Source run produced unexpected warnings: detail={detail_warnings}, keyframes={kf_warnings}"
        )
    if not joined_kfs:
        raise ValueError("Source run has no keyframes to export.")

    data_dir = out_dir / "data"
    media_dir = out_dir / "media"
    raw_dir = media_dir / "keyframes" / "raw"
    rev_dir = media_dir / "keyframes" / "review"
    for d in (data_dir, raw_dir, rev_dir):
        d.mkdir(parents=True, exist_ok=True)

    dest_video = media_dir / ALLOWED_SAMPLE_FILENAME
    shutil.copy2(video_path, dest_video)
    video_sha256 = _sha256_file(dest_video)

    sanitized_keyframes: list[dict[str, Any]] = []
    copied_images: list[str] = []
    for kf in joined_kfs:
        raw_rel = str(kf.get("raw_image") or "")
        rev_rel = str(kf.get("review_image") or "")
        raw_src = (run_dir / raw_rel).resolve()
        rev_src = (run_dir / rev_rel).resolve()
        if not raw_src.is_file() or not rev_src.is_file():
            raise FileNotFoundError(
                f"Missing keyframe image(s): raw={raw_rel!r}, review={rev_rel!r}"
            )

        raw_name = raw_src.name
        rev_name = rev_src.name
        shutil.copy2(raw_src, raw_dir / raw_name)
        shutil.copy2(rev_src, rev_dir / rev_name)
        copied_images.append(f"media/keyframes/raw/{raw_name}")
        copied_images.append(f"media/keyframes/review/{rev_name}")

        sanitized_keyframes.append(
            {
                "index": kf["index"],
                "frame_index": kf["frame_index"],
                "time_s": kf["time_s"],
                "raw_image": f"media/keyframes/raw/{raw_name}",
                "review_image": f"media/keyframes/review/{rev_name}",
                "raw_url": f"./media/keyframes/raw/{raw_name}",
                "review_url": f"./media/keyframes/review/{rev_name}",
                "detection_count": kf["detection_count"],
                "detections": kf["detections"],
                "inkling": kf["inkling"],
            }
        )

    clean_video = _sanitize_video_meta(
        detail.get("video"), rel_url=f"./media/{ALLOWED_SAMPLE_FILENAME}"
    )
    clean_config = _sanitize_config(detail.get("run_config") or summary.get("config"), project_root)
    clean_model_meta = _sanitize_model_meta(detail.get("model_meta"), project_root)
    clean_summary = {
        "schema_version": summary.get("schema_version", SCHEMA_VERSION),
        "run_id": run_id,
        "started_at": summary.get("started_at"),
        "finished_at": summary.get("finished_at"),
        "status": summary.get("status"),
        "input": {"video": clean_video},
        "config": clean_config,
        "steps": _sanitize_steps(summary.get("steps")),
        "timing": summary.get("timing"),
        "gpu": summary.get("gpu"),
    }

    exported_at = datetime.now(timezone.utc).isoformat()
    manifest_payload = {
        "demo_format_version": DEMO_FORMAT_VERSION,
        "pipeline_schema_version": summary.get("schema_version", SCHEMA_VERSION),
        "source_run_id": run_id,
        "exported_at": exported_at,
        "mode": "static_public_demo",
        "sample_source": {
            **SAMPLE_SOURCE_INFO,
            "filename": ALLOWED_SAMPLE_FILENAME,
            "sha256": video_sha256,
            "size_bytes": dest_video.stat().st_size,
        },
        "runs": [
            {
                "run_id": run_id,
                "status": detail["status"],
                "dry_run": bool(detail["dry_run"]),
                "started_at": summary.get("started_at"),
                "finished_at": summary.get("finished_at"),
                "video_name": ALLOWED_SAMPLE_FILENAME,
                "video_path": clean_video["path"],
                "total_s": (summary.get("timing") or {}).get("total_s"),
                "total_keyframes": len(sanitized_keyframes),
            }
        ],
    }

    run_detail_payload = {
        "demo_format_version": DEMO_FORMAT_VERSION,
        "source_run_id": run_id,
        "run_id": run_id,
        "status": detail["status"],
        "dry_run": bool(detail["dry_run"]),
        "summary": clean_summary,
        "run_config": clean_config,
        "model_meta": clean_model_meta,
        "validation": detail["validation"],
        "video": clean_video,
        "stats_view": detail["stats_view"],
    }

    for label, obj in (
        ("manifest.json", manifest_payload),
        ("run_detail.json", run_detail_payload),
        ("keyframes.json", sanitized_keyframes),
        ("tracks.json", tracks),
    ):
        _assert_no_forbidden_strings(obj, label)

    write_json(data_dir / "manifest.json", manifest_payload)
    write_json(data_dir / "run_detail.json", run_detail_payload)
    write_json(data_dir / "keyframes.json", sanitized_keyframes)
    write_json(data_dir / "tracks.json", tracks)

    nojekyll = out_dir / ".nojekyll"
    if not nojekyll.exists():
        nojekyll.write_text("", encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "source_run_id": run_id,
        "demo_format_version": DEMO_FORMAT_VERSION,
        "keyframes_exported": len(sanitized_keyframes),
        "images_copied": len(copied_images),
        "tracks_exported": len(tracks),
        "video_size_bytes": dest_video.stat().st_size,
        "video_sha256": video_sha256,
    }


def _verify_combined_correspondence(
    yolo_run_dir: Path,
    inkling_run_dir: Path,
) -> dict[str, Any]:
    """Verify exact artifact correspondence when combining YOLO and regenerated Inkling runs."""
    _assert_not_synthetic_run(yolo_run_dir)
    ink_prov = _assert_not_synthetic_run(inkling_run_dir)

    yolo_kf_path = yolo_run_dir / "keyframes.json"
    ink_kf_path = inkling_run_dir / "keyframes.json"
    yolo_det_path = yolo_run_dir / "detections.json"
    ink_det_path = inkling_run_dir / "detections.json"

    for p in (yolo_kf_path, ink_kf_path, yolo_det_path, ink_det_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required source artifact missing: {p}")

    yolo_kf_sha = _sha256_file(yolo_kf_path)
    ink_kf_sha = _sha256_file(ink_kf_path)
    if yolo_kf_sha != ink_kf_sha:
        raise ValueError(
            f"keyframes.json SHA-256 mismatch between YOLO run ({yolo_run_dir.name}) "
            f"and Inkling run ({inkling_run_dir.name}): {yolo_kf_sha} != {ink_kf_sha}"
        )

    yolo_det_sha = _sha256_file(yolo_det_path)
    ink_det_sha = _sha256_file(ink_det_path)
    if yolo_det_sha != ink_det_sha:
        raise ValueError(
            f"detections.json SHA-256 mismatch between YOLO run ({yolo_run_dir.name}) "
            f"and Inkling run ({inkling_run_dir.name})"
        )

    kf_doc = json.loads(yolo_kf_path.read_text(encoding="utf-8"))
    desc_doc = json.loads((inkling_run_dir / "inkling" / "descriptions.json").read_text(encoding="utf-8"))
    desc_frames = desc_doc.get("frames") or []
    kfs = kf_doc.get("keyframes") or []
    if len(kfs) != len(desc_frames) or not kfs:
        raise ValueError(
            f"Keyframe count mismatch: keyframes.json={len(kfs)} vs descriptions.json={len(desc_frames)}"
        )

    raw_hashes: dict[str, str] = {}
    for kf, dfr in zip(kfs, desc_frames):
        if int(kf["index"]) != int(dfr["index"]) or int(kf["frame_index"]) != int(dfr["frame_index"]):
            raise ValueError(
                f"Frame correspondence mismatch: kf=({kf['index']},{kf['frame_index']}) "
                f"vs desc=({dfr['index']},{dfr['frame_index']})"
            )
        det_in = dfr.get("detection_input")
        if isinstance(det_in, dict) and int(det_in.get("total_count", -1)) != int(kf["detection_count"]):
            raise ValueError(
                f"Detection count mismatch on kf_{kf['index']:02d}: "
                f"keyframes={kf['detection_count']} vs inkling.detection_input={det_in.get('total_count')}"
            )
        raw_rel = str(kf["raw_image"])
        y_raw = (yolo_run_dir / raw_rel).resolve()
        i_raw = (inkling_run_dir / raw_rel).resolve()
        if not y_raw.is_file() or not i_raw.is_file():
            raise FileNotFoundError(f"Missing raw keyframe image: {raw_rel}")
        y_sha = _sha256_file(y_raw)
        i_sha = _sha256_file(i_raw)
        if y_sha != i_sha:
            raise ValueError(f"Raw image SHA-256 mismatch for {raw_rel}: {y_sha} != {i_sha}")
        raw_hashes[y_raw.name] = y_sha

    return {
        "keyframes_sha256": yolo_kf_sha,
        "detections_sha256": yolo_det_sha,
        "raw_image_sha256": raw_hashes,
        "inkling_provenance": ink_prov,
    }


def default_multi_model_specs(project_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Return the two verified real GPU specs (default COCO vs driving-specialized v2)."""
    return [
        {
            "demo_run_id": "demo_default_coco",
            "display_label": "기본 모델 결과 (YOLO11n COCO)",
            "short_label": "기본 모델",
            "experimental": False,
            "yolo_run_dir": project_root / "runs" / "web" / "e2e_stage20_run" / "runs" / "20261205_104120_driving_01_8b8f17",
            "inkling_run_dir": project_root / "runs" / "web" / "stage21_eval" / "runs" / "stage21_default_5kf",
        },
        {
            "demo_run_id": "demo_drive_v2_exp",
            "display_label": "주행 특화 v2 결과 — 실험 (BDD100K 5k)",
            "short_label": "주행 특화 v2 — 실험",
            "experimental": True,
            "yolo_run_dir": project_root / "runs" / "web" / "e2e_stage20_run" / "runs" / "20261205_104237_driving_01_f41e80",
            "inkling_run_dir": project_root / "runs" / "web" / "stage21_eval" / "runs" / "stage21_v2_5kf",
        },
    ]


def export_multi_model_public_demo(
    specs: list[dict[str, Any]],
    video_path: Path,
    out_dir: Path,
    project_root: Path = REPO_ROOT,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    """Export a 2-model comparative static public demo (format v2.0) with strict isolation.

    Safety guarantees:
    - Builds and validates all new JSON/media inside a temporary staging directory first.
    - If backup_dir is provided (or existing target data/keyframes exist), backs up existing
      out_dir/data and out_dir/media/keyframes (including untracked/uncommitted files) and
      verifies the backup before swapping target directories.
    - On any swap failure, restores the previous target directories from backup while
      preserving backup_dir intact.
    """
    if len(specs) < 2:
        raise ValueError("Multi-model export requires at least 2 model specs.")
    video_path = _assert_verified_video(video_path)
    out_dir = out_dir.resolve()
    project_root = project_root.resolve()

    # Phase 1: Validate all specs, check correspondence & cross-model frame alignment BEFORE writing.
    validated_entries: list[dict[str, Any]] = []
    expected_frame_sig: list[tuple[int, int, float]] | None = None
    first_raw_hashes: dict[str, str] | None = None
    all_raw_identical = True

    for spec in specs:
        demo_run_id = str(spec["demo_run_id"])
        yolo_dir = Path(spec["yolo_run_dir"]).resolve()
        inkling_dir = Path(spec["inkling_run_dir"]).resolve()
        combined = yolo_dir != inkling_dir

        if not yolo_dir.is_dir() or not inkling_dir.is_dir():
            raise FileNotFoundError(f"Missing run dir(s) for {demo_run_id}: yolo={yolo_dir}, inkling={inkling_dir}")

        corr = _verify_combined_correspondence(yolo_dir, inkling_dir)

        yolo_summary = json.loads((yolo_dir / "summary.json").read_text(encoding="utf-8"))
        ink_summary = json.loads((inkling_dir / "summary.json").read_text(encoding="utf-8"))
        detections = json.loads((yolo_dir / "detections.json").read_text(encoding="utf-8"))
        keyframes_doc = json.loads((yolo_dir / "keyframes.json").read_text(encoding="utf-8"))
        descriptions_doc = json.loads((inkling_dir / "inkling" / "descriptions.json").read_text(encoding="utf-8"))

        for label, errs in (
            (f"{demo_run_id}/yolo/summary.json", validate_summary(yolo_summary)),
            (f"{demo_run_id}/inkling/summary.json", validate_summary(ink_summary)),
            (f"{demo_run_id}/detections.json", validate_detections(detections)),
            (f"{demo_run_id}/keyframes.json", validate_keyframes(keyframes_doc)),
            (f"{demo_run_id}/inkling/descriptions.json", validate_descriptions(descriptions_doc)),
        ):
            if errs:
                raise ValueError(f"Schema validation failed for {label}: {errs}")

        repo = RunRepository(runs_root=inkling_dir.parent, project_root=project_root)
        detail, detail_warnings = repo.get_run_detail(inkling_dir.name)
        joined_kfs, kf_warnings = repo.get_keyframes(inkling_dir.name)
        tracks, _ = repo.get_tracks(inkling_dir.name)
        # Filter cross-OS video-path warning since public demo always binds to verified samples/driving_01.mp4.
        detail_warnings = [
            w for w in detail_warnings if w != "Recorded video path resolves outside project_root."
        ]
        if detail_warnings or kf_warnings:
            raise ValueError(
                f"Unexpected warnings for {demo_run_id}: detail={detail_warnings}, keyframes={kf_warnings}"
            )

        frame_sig = [
            (int(k["index"]), int(k["frame_index"]), round(float(k["time_s"]), 3))
            for k in joined_kfs
        ]
        if expected_frame_sig is None:
            expected_frame_sig = frame_sig
        elif frame_sig != expected_frame_sig:
            raise ValueError(
                f"Keyframe alignment mismatch for {demo_run_id}: {frame_sig} != {expected_frame_sig}"
            )

        if first_raw_hashes is None:
            first_raw_hashes = corr["raw_image_sha256"]
        elif corr["raw_image_sha256"] != first_raw_hashes:
            all_raw_identical = False

        validated_entries.append(
            {
                "spec": spec,
                "demo_run_id": demo_run_id,
                "yolo_dir": yolo_dir,
                "inkling_dir": inkling_dir,
                "combined": combined,
                "corr": corr,
                "yolo_summary": yolo_summary,
                "ink_summary": ink_summary,
                "detail": detail,
                "joined_kfs": joined_kfs,
                "tracks": tracks,
                "descriptions_doc": descriptions_doc,
            }
        )

    # Phase 2: Build and fully validate the new bundle inside a temporary staging directory first.
    import tempfile

    staging_parent = project_root / "runs" / "web" / "demo_export_staging"
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix="demo_stage_", dir=str(staging_parent)))

    try:
        data_dir = staging_dir / "data"
        media_dir = staging_dir / "media"
        kf_media_root = media_dir / "keyframes"
        data_dir.mkdir(parents=True, exist_ok=True)
        media_dir.mkdir(parents=True, exist_ok=True)
        kf_media_root.mkdir(parents=True, exist_ok=True)

        # Copy shared verified sample MP4 once into staging.
        dest_video = media_dir / ALLOWED_SAMPLE_FILENAME
        shutil.copy2(video_path, dest_video)
        video_sha256 = _sha256_file(dest_video)

        shared_raw_dir = kf_media_root / "raw"
        if all_raw_identical:
            shared_raw_dir.mkdir(parents=True, exist_ok=True)

        exported_at = datetime.now(timezone.utc).isoformat()
        manifest_runs: list[dict[str, Any]] = []
        images_copied = 0
        raw_copied_shared = False

        for entry in validated_entries:
            spec = entry["spec"]
            demo_run_id = entry["demo_run_id"]
            yolo_dir = entry["yolo_dir"]
            inkling_dir = entry["inkling_dir"]
            combined = entry["combined"]
            corr = entry["corr"]
            yolo_summary = entry["yolo_summary"]
            ink_summary = entry["ink_summary"]
            detail = entry["detail"]
            joined_kfs = entry["joined_kfs"]
            tracks = entry["tracks"]
            descriptions_doc = entry["descriptions_doc"]

            run_data_dir = data_dir / "runs" / demo_run_id
            run_data_dir.mkdir(parents=True, exist_ok=True)
            run_rev_dir = kf_media_root / demo_run_id / "review"
            run_rev_dir.mkdir(parents=True, exist_ok=True)
            run_raw_dir = shared_raw_dir if all_raw_identical else (kf_media_root / demo_run_id / "raw")
            run_raw_dir.mkdir(parents=True, exist_ok=True)

            sanitized_keyframes: list[dict[str, Any]] = []
            for kf in joined_kfs:
                raw_rel = str(kf.get("raw_image") or "")
                rev_rel = str(kf.get("review_image") or "")
                raw_src = (yolo_dir / raw_rel).resolve()
                rev_src = (yolo_dir / rev_rel).resolve()
                raw_name = raw_src.name
                rev_name = rev_src.name

                if all_raw_identical:
                    if not raw_copied_shared:
                        shutil.copy2(raw_src, shared_raw_dir / raw_name)
                        images_copied += 1
                    raw_img_rel = f"media/keyframes/raw/{raw_name}"
                    raw_url = f"./media/keyframes/raw/{raw_name}"
                else:
                    shutil.copy2(raw_src, run_raw_dir / raw_name)
                    images_copied += 1
                    raw_img_rel = f"media/keyframes/{demo_run_id}/raw/{raw_name}"
                    raw_url = f"./media/keyframes/{demo_run_id}/raw/{raw_name}"

                shutil.copy2(rev_src, run_rev_dir / rev_name)
                images_copied += 1
                rev_img_rel = f"media/keyframes/{demo_run_id}/review/{rev_name}"
                rev_url = f"./media/keyframes/{demo_run_id}/review/{rev_name}"

                sanitized_keyframes.append(
                    {
                        "index": kf["index"],
                        "frame_index": kf["frame_index"],
                        "time_s": kf["time_s"],
                        "raw_image": raw_img_rel,
                        "review_image": rev_img_rel,
                        "raw_url": raw_url,
                        "review_url": rev_url,
                        "detection_count": kf["detection_count"],
                        "detections": kf["detections"],
                        "inkling": kf["inkling"],
                    }
                )
            if all_raw_identical:
                raw_copied_shared = True

            clean_video = _sanitize_video_meta(
                detail.get("video"), rel_url=f"./media/{ALLOWED_SAMPLE_FILENAME}"
            )
            clean_config = _sanitize_config(detail.get("run_config") or ink_summary.get("config"), project_root)
            clean_config["run_id"] = demo_run_id
            clean_model_meta = _sanitize_model_meta(detail.get("model_meta"), project_root)
            ink_meta = clean_model_meta.get("inkling") or {}
            yolo_sum_meta = clean_model_meta.get("yolo_summary") or {}

            ink_model_cfg = descriptions_doc.get("model") or {}
            ink_retry_cfg = descriptions_doc.get("retry_policy") or {}
            provenance = {
                "combined_artifacts": combined,
                "yolo_source_run_id": yolo_dir.name,
                "yolo_started_at": yolo_summary.get("started_at"),
                "inkling_source_run_id": inkling_dir.name,
                "inkling_regenerated_at": ink_summary.get("finished_at"),
                "keyframes_sha256": corr["keyframes_sha256"],
                "raw_images_shared": all_raw_identical,
                "inkling_config": {
                    "max_new_tokens": ink_model_cfg.get("max_new_tokens"),
                    "retry_max_new_tokens": ink_retry_cfg.get("retry_max_new_tokens"),
                    "max_retries": ink_retry_cfg.get("max_retries_per_frame"),
                    "temperature": ink_model_cfg.get("temperature"),
                    "retry_temperature": ink_retry_cfg.get("retry_temperature"),
                    "max_model_len": ink_model_cfg.get("max_model_len"),
                    "gpu_memory_utilization": ink_model_cfg.get("gpu_memory_utilization"),
                    "reasoning_effort": ink_model_cfg.get("reasoning_effort"),
                },
                "timing_note": (
                    "YOLO 탐지·추적 결과와 출력 안정화 설정으로 재생성한 Inkling 설명 결과를 정합성 검증 후 결합한 정적 비교 샘플입니다. "
                    "전체 파이프라인을 1회 연속 실행한 합산 소요 시간(total_s)은 임의로 산출하지 않고 각 단계의 개별 실측치만 표기합니다."
                    if combined
                    else "단일 연속 실행에서 생성된 산출물입니다."
                ),
            }

            raw_steps = _sanitize_steps(ink_summary.get("steps"))
            if combined:
                if isinstance(raw_steps.get("yolo"), dict):
                    raw_steps["yolo"] = {
                        **raw_steps["yolo"],
                        "source_run_id": yolo_dir.name,
                        "note": f"원본 YOLO 실행({yolo_dir.name}) 산출물",
                    }
                if isinstance(raw_steps.get("inkling"), dict):
                    raw_steps["inkling"] = {
                        **raw_steps["inkling"],
                        "source_run_id": inkling_dir.name,
                        "note": f"설명 재생성 실행({inkling_dir.name}) 산출물",
                    }

            raw_timing = dict(ink_summary.get("timing") or {})
            if combined:
                raw_timing["total_s"] = None
                raw_timing["yolo_step_s"] = (yolo_summary.get("timing") or {}).get("yolo_step_s")
                raw_timing["yolo_model_load_s"] = (yolo_summary.get("timing") or {}).get("yolo_model_load_s")
                raw_timing["yolo_inference_s"] = (yolo_summary.get("timing") or {}).get("yolo_inference_s")

            effective_status = "combined_verified" if combined else str(detail["status"])
            clean_summary = {
                "schema_version": ink_summary.get("schema_version", SCHEMA_VERSION),
                "run_id": demo_run_id,
                "started_at": yolo_summary.get("started_at"),
                "finished_at": ink_summary.get("finished_at"),
                "status": effective_status,
                "input": {"video": clean_video},
                "config": clean_config,
                "steps": raw_steps,
                "timing": raw_timing,
                "gpu": {
                    "baseline_mib": (yolo_summary.get("gpu") or {}).get("baseline_mib"),
                    "yolo_peak_mib": (yolo_summary.get("gpu") or {}).get("yolo_peak_mib"),
                    "after_yolo_mib": (yolo_summary.get("gpu") or {}).get("after_yolo_mib"),
                    "inkling_peak_mib": (ink_summary.get("gpu") or {}).get("inkling_peak_mib"),
                    "after_inkling_mib": (ink_summary.get("gpu") or {}).get("after_inkling_mib"),
                },
            }

            run_detail_payload = {
                "demo_format_version": MULTI_DEMO_FORMAT_VERSION,
                "source_run_id": yolo_dir.name,
                "run_id": demo_run_id,
                "display_label": spec["display_label"],
                "short_label": spec["short_label"],
                "experimental": bool(spec["experimental"]),
                "status": effective_status,
                "dry_run": False,
                "provenance": provenance,
                "summary": clean_summary,
                "run_config": clean_config,
                "model_meta": clean_model_meta,
                "validation": detail["validation"],
                "video": clean_video,
                "stats_view": detail["stats_view"],
            }

            for label, obj in (
                (f"{demo_run_id}/run_detail.json", run_detail_payload),
                (f"{demo_run_id}/keyframes.json", sanitized_keyframes),
                (f"{demo_run_id}/tracks.json", tracks),
            ):
                _assert_no_forbidden_strings(obj, label)

            write_json(run_data_dir / "run_detail.json", run_detail_payload)
            write_json(run_data_dir / "keyframes.json", sanitized_keyframes)
            write_json(run_data_dir / "tracks.json", tracks)

            sv = detail.get("stats_view") or {}
            manifest_runs.append(
                {
                    "run_id": demo_run_id,
                    "display_label": spec["display_label"],
                    "short_label": spec["short_label"],
                    "experimental": bool(spec["experimental"]),
                    "model_id": yolo_sum_meta.get("model_id"),
                    "weights_sha256": yolo_sum_meta.get("weights_sha256"),
                    "status": effective_status,
                    "dry_run": False,
                    "started_at": yolo_summary.get("started_at"),
                    "finished_at": ink_summary.get("finished_at"),
                    "video_name": ALLOWED_SAMPLE_FILENAME,
                    "video_path": clean_video["path"],
                    "total_s": raw_timing.get("total_s"),
                    "yolo_step_s": raw_timing.get("yolo_step_s"),
                    "inkling_step_s": raw_timing.get("inkling_step_s"),
                    "total_keyframes": len(sanitized_keyframes),
                    "total_detections": sv.get("total_detections"),
                    "tracker_unique_ids": sv.get("tracker_unique_ids"),
                    "inkling_first_ok": ink_meta.get("first_attempt_ok_count", 0),
                    "inkling_retry_recovered": ink_meta.get("retry_recovered_count", 0),
                    "inkling_final_failed": ink_meta.get("final_failed_count", 0),
                    "provenance": provenance,
                    "data_urls": {
                        "run_detail": f"./data/runs/{demo_run_id}/run_detail.json",
                        "keyframes": f"./data/runs/{demo_run_id}/keyframes.json",
                        "tracks": f"./data/runs/{demo_run_id}/tracks.json",
                    },
                }
            )

        manifest_payload = {
            "demo_format_version": MULTI_DEMO_FORMAT_VERSION,
            "pipeline_schema_version": SCHEMA_VERSION,
            "default_run_id": manifest_runs[0]["run_id"],
            "source_run_id": manifest_runs[0]["provenance"]["yolo_source_run_id"],
            "exported_at": exported_at,
            "mode": "static_public_demo",
            "sample_source": {
                **SAMPLE_SOURCE_INFO,
                "filename": ALLOWED_SAMPLE_FILENAME,
                "sha256": video_sha256,
                "size_bytes": dest_video.stat().st_size,
                "shared_raw_keyframes": all_raw_identical,
            },
            "finetune_benchmark_summary": FINETUNE_BENCHMARK_SUMMARY,
            "runs": manifest_runs,
        }
        _assert_no_forbidden_strings(manifest_payload, "manifest.json")
        write_json(data_dir / "manifest.json", manifest_payload)

        # Phase 3: Back up existing out_dir/data and out_dir/media/keyframes to Git-ignored backup_dir & verify.
        out_dir.mkdir(parents=True, exist_ok=True)
        target_data = out_dir / "data"
        target_media = out_dir / "media"
        target_kf_media = target_media / "keyframes"
        target_video = target_media / ALLOWED_SAMPLE_FILENAME

        backup_info: dict[str, Any] | None = None
        if target_data.exists() or target_kf_media.exists():
            if backup_dir is None:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup_dir = project_root / "runs" / "web" / "demo_export_backups" / f"backup_{ts}"
            backup_dir = backup_dir.resolve()
            backup_dir.mkdir(parents=True, exist_ok=True)
            backed_files = 0
            if target_data.exists():
                shutil.copytree(target_data, backup_dir / "data", dirs_exist_ok=True)
                backed_files += sum(1 for p in (backup_dir / "data").rglob("*") if p.is_file())
            if target_kf_media.exists():
                shutil.copytree(target_kf_media, backup_dir / "media_keyframes", dirs_exist_ok=True)
                backed_files += sum(1 for p in (backup_dir / "media_keyframes").rglob("*") if p.is_file())
            expected_existing = (
                sum(1 for p in target_data.rglob("*") if p.is_file()) if target_data.exists() else 0
            ) + (
                sum(1 for p in target_kf_media.rglob("*") if p.is_file()) if target_kf_media.exists() else 0
            )
            if backed_files != expected_existing:
                raise RuntimeError(
                    f"Backup verification failed: backed_files={backed_files} != existing={expected_existing}"
                )
            backup_info = {
                "backup_dir": str(backup_dir),
                "files_backed_up": backed_files,
            }

        # Phase 4: Swap only target data/ and media/keyframes/ (plus shared video), rolling back from backup on error.
        try:
            target_media.mkdir(parents=True, exist_ok=True)
            if not target_video.is_file() or _sha256_file(target_video) != video_sha256:
                shutil.copy2(dest_video, target_video)

            if target_data.exists():
                shutil.rmtree(target_data)
            shutil.copytree(data_dir, target_data)

            if target_kf_media.exists():
                shutil.rmtree(target_kf_media)
            shutil.copytree(kf_media_root, target_kf_media)
        except Exception:
            if backup_info is not None and backup_dir is not None:
                if target_data.exists():
                    shutil.rmtree(target_data)
                if (backup_dir / "data").exists():
                    shutil.copytree(backup_dir / "data", target_data)
                if target_kf_media.exists():
                    shutil.rmtree(target_kf_media)
                if (backup_dir / "media_keyframes").exists():
                    shutil.copytree(backup_dir / "media_keyframes", target_kf_media)
            raise

        nojekyll = out_dir / ".nojekyll"
        if not nojekyll.exists():
            nojekyll.write_text("", encoding="utf-8")

        return {
            "out_dir": str(out_dir),
            "demo_format_version": MULTI_DEMO_FORMAT_VERSION,
            "runs_exported": [r["run_id"] for r in manifest_runs],
            "shared_raw_keyframes": all_raw_identical,
            "images_copied": images_copied,
            "video_size_bytes": target_video.stat().st_size,
            "video_sha256": video_sha256,
            "backup": backup_info,
        }
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a sanitized public static demo bundle (default: 2-model comparison)."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional single drive_review run directory (triggers v1.0 single-run export).",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=REPO_ROOT / "samples" / ALLOWED_SAMPLE_FILENAME,
        help="Verified public comma2k19 sample MP4 path (read-only).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "demo",
        help="Output static demo directory.",
    )
    args = parser.parse_args(argv)
    if args.run_dir is not None:
        result = export_public_demo(
            run_dir=args.run_dir,
            video_path=args.video,
            out_dir=args.out,
            project_root=REPO_ROOT,
        )
    else:
        result = export_multi_model_public_demo(
            specs=default_multi_model_specs(REPO_ROOT),
            video_path=args.video,
            out_dir=args.out,
            project_root=REPO_ROOT,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
