#!/usr/bin/env python3
"""Export a sanitized, static public demo bundle from a verified drive_review run.

This script is strictly read-only with respect to runs/ and samples/. It copies
only the verified comma2k19 sample MP4, 5 keyframe raw/review JPEGs, and
sanitized JSON files (without personal paths, internal logs, uploads, DBs, or
user review memos) into a self-contained static directory suitable for GitHub Pages.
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
ALLOWED_SAMPLE_FILENAME = "driving_01.mp4"
SAMPLE_SOURCE_INFO = {
    "dataset": "commaai/comma2k19",
    "segment": "Example_1/b0c9d2329ad1606b|2018-08-02--08-34-47/40",
    "license": "MIT",
    "repository_url": "https://github.com/commaai/comma2k19",
}

ALLOWED_CONFIG_KEYS = (
    "schema_version",
    "run_id",
    "started_at",
    "video",
    "model",
    "classes",
    "conf",
    "iou",
    "imgsz",
    "max_keyframes",
    "yolo_device",
    "inkling_model",
    "inkling_max_new_tokens",
    "max_model_len",
    "gpu_memory_utilization",
    "reasoning_effort",
    "temperature",
    "skip_inkling",
    "dry_run",
)

FORBIDDEN_EXPORT_RE = re.compile(
    r"(/mnt/|/home/|/Users/|(?<![A-Za-z])[A-Za-z]:\\|(?<![A-Za-z])[A-Za-z]:/|sunyang|wntjs|logs/|\.log\b|sqlite3|user_reviews|uploads)",
    re.IGNORECASE,
)


def _sanitize_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(cfg, dict):
        return {}
    out: dict[str, Any] = {}
    for key in ALLOWED_CONFIG_KEYS:
        if key in cfg:
            out[key] = cfg[key]
    if "video" in out and isinstance(out["video"], str):
        out["video"] = f"samples/{Path(out['video']).name}"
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


def export_public_demo(
    run_dir: Path,
    video_path: Path,
    out_dir: Path,
    project_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Export sanitized JSON and media from run_dir + verified sample video into out_dir."""
    run_dir = run_dir.resolve()
    video_path = video_path.resolve()
    out_dir = out_dir.resolve()
    project_root = project_root.resolve()

    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise FileNotFoundError(f"Sample video not found or empty: {video_path}")

    # Enforce verified comma2k19 sample video only (never user uploads).
    lower_parts = [p.lower() for p in video_path.parts]
    if "uploads" in lower_parts or video_path.name != ALLOWED_SAMPLE_FILENAME:
        raise ValueError(
            f"Only the verified public sample '{ALLOWED_SAMPLE_FILENAME}' is allowed "
            f"(got {video_path.name!r})."
        )

    # Validate source JSON artifacts without modifying them.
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

    # Prepare output directories.
    data_dir = out_dir / "data"
    media_dir = out_dir / "media"
    raw_dir = media_dir / "keyframes" / "raw"
    rev_dir = media_dir / "keyframes" / "review"
    for d in (data_dir, raw_dir, rev_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Copy verified sample MP4.
    dest_video = media_dir / ALLOWED_SAMPLE_FILENAME
    shutil.copy2(video_path, dest_video)
    video_sha256 = hashlib.sha256(dest_video.read_bytes()).hexdigest()

    # Copy keyframe images and build sanitized keyframes list with relative URLs.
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
    clean_config = _sanitize_config(detail.get("run_config") or summary.get("config"))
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
        "model_meta": detail["model_meta"],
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

    # Ensure GitHub Pages serves static files directly without Jekyll processing.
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a sanitized public static demo bundle from a drive_review run."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "drive_review" / "20261201_230426_driving_01",
        help="Source drive_review run directory (read-only).",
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
    result = export_public_demo(
        run_dir=args.run_dir,
        video_path=args.video,
        out_dir=args.out,
        project_root=REPO_ROOT,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
