#!/usr/bin/env python3
"""Export sanitized, static public demo bundles from verified real GPU runs.

Single-run mode preserves the legacy format. Multi-model mode verifies the three
published results against the recorded media and model identities before export.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timedelta, timezone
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
from yolo_model_registry import MODEL_REGISTRY  # noqa: E402

VIDEO_SHA256 = "2a765f83479f0cc12ee00d31135300eb36c147e015b47725d4295d6863761c73"
FRAME_INDICES = [60, 180, 300, 420, 540]
# Each digest pins the sorted JSON map of source artifact names to SHA-256 values.
PUBLIC_RESULTS = {
    "demo_default_coco": ("yolo11n_coco_default", "1a44714358d958a8da36b4ef0aeb6dc4423d3793bda8492899ffe00d871bb8e7"),
    "demo_drive_v2_exp": ("yolo11n_drive_v2_exp", "5561675603172a875c26e26bcdfdab92e223ee1aba72e5809822b035ace3d7cc"),
    "demo_drive_v3_exp": ("yolo11n_drive_v3_exp", "860575cf85e772fe2a90671ae1a4fc51088c7455107b2b55b97b0a028c4775d0"),
}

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
    "scope": "BDD100K 2018 통합 라벨의 6클래스 정지 이미지 부분집합 · test_v3 2,000장, GT 24,813개",
    "not_official_benchmark_note": "공식 BDD100K Detection 2020 점수와 평가 범위가 다릅니다. 추적 및 Inkling 설명 정확도는 측정하지 않았습니다.",
    "models": [
        {
            "name": "원본 YOLO11n (COCO 기본값)",
            "model_id": "yolo11n_coco_default",
            "map50": 0.2989,
            "map50_95": 0.1718,
            "precision_04": 0.8851,
            "recall_04": 0.2926,
            "f1_04": 0.4398,
            "tp": 7260,
            "fp": 942,
            "fn": 17553
        },
        {
            "name": "주행 특화 v2 — 실험",
            "model_id": "yolo11n_drive_v2_exp",
            "map50": 0.4413,
            "map50_95": 0.2453,
            "precision_04": 0.8758,
            "recall_04": 0.5011,
            "f1_04": 0.6375,
            "tp": 12435,
            "fp": 1763,
            "fn": 12378
        },
        {
            "name": "주행 특화 v3 — 실험",
            "model_id": "yolo11n_drive_v3_exp",
            "map50": 0.478,
            "map50_95": 0.2734,
            "precision_04": 0.8961,
            "recall_04": 0.5219,
            "f1_04": 0.6596,
            "tp": 12950,
            "fp": 1502,
            "fn": 11863
        }
    ],
    "known_limitations": [
        "v2에서 v3로 전체 FP는 1,763개에서 1,502개로 줄었지만 motorcycle Recall은 0.2450에서 0.2000으로 떨어지고 FN은 151개에서 160개로 늘었습니다.",
        "v3의 bicycle Recall도 0.2137에 머물렀습니다.",
        "단일 시드(seed=42)에서 학습량, 클래스·날씨 구성, 배경 비율(4% → 2%), 최적화 업데이트 수(약 4배)가 함께 바뀌어 각 요인의 효과를 분리할 수 없습니다."
    ]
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
    r"(/mnt/|/home/|/Users/|(?<![A-Za-z])[A-Za-z]:[\\/]|logs/|\.log\b|sqlite3|user_reviews?"
    r'|uploads|localhost|127\.0\.0\.1|injected_fault|test[ _-]?memo|테스트\s*메모|"memo"\s*:)',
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
        public_keys = ("status", "duration_s", "returncode", "memory_used_mib", "threshold_mib",
                       "error", "first_attempt_ok", "retry_recovered", "final_failed")
        cleaned = {k: step_val[k] for k in public_keys if k in step_val}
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
    if _sha256_file(video_path) != VIDEO_SHA256:
        raise ValueError("Public sample video SHA-256 mismatch")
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

    recorded_video = project_root / detections["video"]["path"]
    if not recorded_video.is_file() or _sha256_file(recorded_video) != VIDEO_SHA256:
        raise ValueError("Source run video does not match the public sample")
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


def _comparison_root(project_root: Path) -> Path:
    return project_root / "runs/stage27_multivideo/comparison/driving_01"


def _verify_public_result(
    run_id: str, yolo_dir: Path, inkling_dir: Path, model: dict[str, Any],
) -> dict[str, str]:
    model_id, digest = PUBLIC_RESULTS[run_id]
    expected = MODEL_REGISTRY[model_id]
    if (model.get("model_id") != model_id or model.get("model_version") != expected["version"]
            or model.get("weights_sha256") != expected["expected_sha256"]):
        raise ValueError("Public model identity mismatch")

    files = ["detections.json", "keyframes.json", "inkling/descriptions.json"]
    for index, frame in enumerate(FRAME_INDICES):
        for kind in ("raw", "review"):
            files.append(f"keyframes/{kind}/kf_{index:02d}_f{frame:06d}.jpg")
    artifacts = {}
    for name in files:
        source = inkling_dir if name.startswith("inkling/") else yolo_dir
        artifacts[name] = _sha256_file(source / name)
    if hashlib.sha256(json.dumps(artifacts, sort_keys=True).encode()).hexdigest() != digest:
        raise ValueError("Public artifact SHA-256 mismatch")

    if run_id == "demo_drive_v3_exp":
        completed = json.loads((yolo_dir / "completed.json").read_text())
        identity = completed["identity"]
        if (identity["video_sha256"] != VIDEO_SHA256 or identity["indices"] != FRAME_INDICES
                or identity["model_sha256"] != expected["expected_sha256"]
                or completed["artifacts"] != artifacts):
            raise ValueError("Public completion record mismatch")
    return artifacts


def _fresh_run_summary(
    run_dir: Path, detections: dict[str, Any], descriptions: dict[str, Any],
) -> dict[str, Any]:
    steps = {}
    starts = {}
    gpu = {}
    timing = {}
    for name, doc in (("yolo", detections), ("inkling", descriptions)):
        record = json.loads((run_dir / f"{name}_stage.json").read_text())
        release = record["release"]
        if record["returncode"] != 0 or release["status"] != "ok":
            raise ValueError(f"Incomplete {name} run")
        with (run_dir / f"{name}.log").open() as log:
            stamp = next((line for line in log if line.startswith("# Started: ")), "")
            starts[name] = datetime.fromisoformat(stamp.removeprefix("# Started: ").strip())
        seconds = record["wall_s"]
        steps[name] = {"status": "ok", "duration_s": seconds, "returncode": 0}
        steps[f"gpu_release_after_{name}"] = release
        timing[f"{name}_step_s"] = seconds
        gpu[f"{name}_peak_mib"] = doc["gpu"]["nvidia_smi_peak_mib"]
        gpu[f"after_{name}_mib"] = release["memory_used_mib"]
        if name == "yolo":
            gpu["baseline_mib"] = record["baseline_mib"]
    finish = starts["inkling"] + timedelta(seconds=timing["inkling_step_s"])
    timing.update(total_s=round((finish - starts["yolo"]).total_seconds(), 3),
                  yolo_model_load_s=detections["timing"]["model_load_s"],
                  yolo_inference_s=detections["timing"]["inference_s"],
                  inkling_model_load_s=descriptions["model_load_s"],
                  inkling_inference_s=descriptions["total_inference_s"])
    return {"status": "success", "started_at": starts["yolo"].isoformat(),
            "finished_at": finish.isoformat(), "steps": steps, "timing": timing, "gpu": gpu,
            "config": detections["model"]}


def default_multi_model_specs(project_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Return the three verified public sample runs."""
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
        {
            "demo_run_id": "demo_drive_v3_exp",
            "display_label": MODEL_REGISTRY["yolo11n_drive_v3_exp"]["label"],
            "short_label": MODEL_REGISTRY["yolo11n_drive_v3_exp"]["short_label"],
            "experimental": True,
            "yolo_run_dir": _comparison_root(project_root) / "yolo11n_drive_v3_exp",
            "inkling_run_dir": _comparison_root(project_root) / "yolo11n_drive_v3_exp",
        },
    ]


def export_multi_model_public_demo(
    specs: list[dict[str, Any]],
    video_path: Path,
    out_dir: Path,
    project_root: Path = REPO_ROOT,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    """Export a 3-model comparative static public demo (format v2.0) with strict isolation.

    Safety guarantees:
    - Builds and validates all new JSON/media inside a temporary staging directory first.
    - If backup_dir is provided (or existing target data/keyframes exist), backs up existing
      out_dir/data and out_dir/media/keyframes (including untracked/uncommitted files) and
      verifies the backup before swapping target directories.
    - On any swap failure, restores the previous target directories from backup while
      preserving backup_dir intact.
    """
    if [s["demo_run_id"] for s in specs] != list(PUBLIC_RESULTS):
        raise ValueError("Multi-model export requires the three registered public model specs in order.")
    video_path = _assert_verified_video(video_path)
    out_dir = out_dir.resolve()
    project_root = project_root.resolve()

    if video_path != (project_root / "samples" / ALLOWED_SAMPLE_FILENAME).resolve():
        raise ValueError("Expected samples/driving_01.mp4")

    # Phase 1: Validate all specs, check correspondence & cross-model frame alignment BEFORE writing.
    validated_entries: list[dict[str, Any]] = []
    expected_frame_sig: list[tuple[int, int, float]] | None = None
    first_raw_hashes: dict[str, str] | None = None

    for spec in specs:
        demo_run_id = str(spec["demo_run_id"])
        yolo_dir = Path(spec["yolo_run_dir"]).resolve()
        inkling_dir = Path(spec["inkling_run_dir"]).resolve()
        combined = yolo_dir != inkling_dir

        if not yolo_dir.is_dir() or not inkling_dir.is_dir():
            raise FileNotFoundError(f"Missing run dir(s) for {demo_run_id}: yolo={yolo_dir}, inkling={inkling_dir}")

        corr = _verify_combined_correspondence(yolo_dir, inkling_dir)

        detections = json.loads((yolo_dir / "detections.json").read_text(encoding="utf-8"))
        keyframes_doc = json.loads((yolo_dir / "keyframes.json").read_text(encoding="utf-8"))
        descriptions_doc = json.loads((inkling_dir / "inkling" / "descriptions.json").read_text(encoding="utf-8"))

        artifacts = _verify_public_result(demo_run_id, yolo_dir, inkling_dir, detections["model"])
        if combined != (demo_run_id != "demo_drive_v3_exp"):
            raise ValueError("Unexpected public result provenance")
        if combined:
            yolo_summary = json.loads((yolo_dir / "summary.json").read_text(encoding="utf-8"))
            ink_summary = json.loads((inkling_dir / "summary.json").read_text(encoding="utf-8"))
            for summary in (yolo_summary, ink_summary):
                if validate_summary(summary) or summary["status"] != "success" or summary["config"].get("dry_run"):
                    raise ValueError("Expected a successful real run summary")
            if (corr["inkling_provenance"] or {}).get("source_run_id") != yolo_dir.name:
                raise ValueError("Incorrect combined source run")
        else:
            yolo_summary = ink_summary = _fresh_run_summary(yolo_dir, detections, descriptions_doc)

        for label, errs in (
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
        if not combined:
            detail_warnings.remove("summary.json is missing; run is treated as incomplete.")
            detail["status"] = ink_summary["status"]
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
            raise ValueError("Raw keyframe SHA-256 mismatch across models")

        validated_entries.append(
            {
                "spec": spec,
                "artifacts": artifacts,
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
        if video_sha256 != VIDEO_SHA256:
            raise ValueError("Staged sample video SHA-256 mismatch")

        shared_raw_dir = kf_media_root / "raw"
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
            sanitized_keyframes: list[dict[str, Any]] = []
            for kf in joined_kfs:
                raw_rel = str(kf.get("raw_image") or "")
                rev_rel = str(kf.get("review_image") or "")
                raw_src = (yolo_dir / raw_rel).resolve()
                rev_src = (yolo_dir / rev_rel).resolve()
                raw_name = raw_src.name
                rev_name = rev_src.name

                if not raw_copied_shared:
                    shutil.copy2(raw_src, shared_raw_dir / raw_name)
                    images_copied += 1
                raw_img_rel = f"media/keyframes/raw/{raw_name}"
                raw_url = f"./{raw_img_rel}"

                shutil.copy2(rev_src, run_rev_dir / rev_name)
                images_copied += 1
                rev_img_rel = f"media/keyframes/{demo_run_id}/review/{rev_name}"
                rev_url = f"./media/keyframes/{demo_run_id}/review/{rev_name}"

                for source_rel, staged_rel in ((raw_rel, raw_img_rel), (rev_rel, rev_img_rel)):
                    if _sha256_file(staging_dir / staged_rel) != entry["artifacts"][source_rel]:
                        raise ValueError(f"Staged image SHA-256 mismatch: {staged_rel}")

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
                "inkling_regenerated_at": ink_summary.get("finished_at") if combined else None,
                "keyframes_sha256": corr["keyframes_sha256"],
                "raw_images_shared": True,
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
                    else "한 영상에서 연속 실행했습니다. 전체 소요 시간은 YOLO 시작부터 Inkling 종료까지이며 두 단계 사이의 시간도 포함합니다."
                ),
            }

            raw_steps = _sanitize_steps(ink_summary.get("steps"))
            if combined:
                if isinstance(raw_steps.get("yolo"), dict):
                    raw_steps["yolo"] = {
                        **raw_steps["yolo"],
                        "source_run_id": yolo_dir.name,
                    }
                if isinstance(raw_steps.get("inkling"), dict):
                    raw_steps["inkling"] = {
                        **raw_steps["inkling"],
                        "source_run_id": inkling_dir.name,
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
                    "model_version": yolo_sum_meta.get("model_version"),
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
                "shared_raw_keyframes": True,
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
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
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
        with tempfile.TemporaryDirectory(dir=out_dir) as swap_dir:
            replacement_video = Path(swap_dir) / ALLOWED_SAMPLE_FILENAME
            if not target_video.is_file() or _sha256_file(target_video) != video_sha256:
                shutil.copy2(dest_video, replacement_video)
            _install_staged_bundle(data_dir, kf_media_root, target_data, target_kf_media,
                                   replacement_video, target_video, backup_dir if backup_info else None)

        nojekyll = out_dir / ".nojekyll"
        if not nojekyll.exists():
            nojekyll.write_text("", encoding="utf-8")

        return {
            "out_dir": str(out_dir),
            "demo_format_version": MULTI_DEMO_FORMAT_VERSION,
            "runs_exported": [r["run_id"] for r in manifest_runs],
            "shared_raw_keyframes": True,
            "images_copied": images_copied,
            "video_size_bytes": target_video.stat().st_size,
            "video_sha256": video_sha256,
            "backup": backup_info,
        }
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _install_staged_bundle(data_dir: Path, kf_media_root: Path, target_data: Path,
                           target_kf_media: Path, replacement_video: Path, target_video: Path,
                           backup_dir: Path | None) -> None:
    try:
        for source, target in ((data_dir, target_data), (kf_media_root, target_kf_media)):
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)
        if replacement_video.exists():
            replacement_video.replace(target_video)
    except Exception:
        for target, name in ((target_data, "data"), (target_kf_media, "media_keyframes")):
            if target.exists():
                shutil.rmtree(target)
            if backup_dir is not None and (backup_dir / name).is_dir():
                shutil.copytree(backup_dir / name, target)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a sanitized public static demo bundle (default: 3-model comparison)."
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
