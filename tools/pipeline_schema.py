#!/usr/bin/env python3
"""Shared schema constants, atomic JSON I/O, and validators for drive review pipeline.

Standard-library only so it can be imported from WSL python3, cctv-yolo, and cctv-inkling.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"

DEFAULT_CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
]

VALID_INKLING_RESOLUTIONS = (
    "first_attempt_ok",
    "retry_recovered",
    "failed_after_retry",
    "failed_no_retry",
    "skipped",
)


def write_json(path: str | Path, obj: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, target)
    return target


def read_json(path: str | Path) -> Any:
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def _check_keys(obj: Any, required: list[str], prefix: str, errors: list[str]) -> bool:
    if not isinstance(obj, dict):
        errors.append(f"{prefix}: expected dict, got {type(obj).__name__}")
        return False
    ok = True
    for k in required:
        if k not in obj:
            errors.append(f"{prefix}: missing key '{k}'")
            ok = False
    return ok


def _validate_video_block(video: Any, prefix: str, errors: list[str]) -> None:
    _check_keys(
        video,
        ["path", "abs_path", "duration_s", "width", "height", "fps", "frame_count"],
        prefix,
        errors,
    )


def _validate_detection(det: Any, prefix: str, errors: list[str]) -> None:
    if not _check_keys(
        det,
        ["class_id", "class_name", "confidence", "bbox_xyxy", "track_id"],
        prefix,
        errors,
    ):
        return
    bbox = det["bbox_xyxy"]
    if not isinstance(bbox, list) or len(bbox) != 4:
        errors.append(f"{prefix}.bbox_xyxy: expected list of 4 numbers")


def validate_detections(obj: Any) -> list[str]:
    errors: list[str] = []
    if not _check_keys(
        obj,
        ["schema_version", "video", "model", "timing", "gpu", "stats", "frames"],
        "detections",
        errors,
    ):
        return errors

    _validate_video_block(obj["video"], "detections.video", errors)
    _check_keys(
        obj["model"],
        ["weights", "device", "imgsz", "conf", "iou", "tracker", "classes"],
        "detections.model",
        errors,
    )
    _check_keys(
        obj["timing"],
        ["model_load_s", "inference_s", "total_s", "throughput_fps"],
        "detections.timing",
        errors,
    )
    _check_keys(
        obj["gpu"],
        [
            "torch_max_allocated_mib",
            "torch_max_reserved_mib",
            "nvidia_smi_baseline_mib",
            "nvidia_smi_peak_mib",
        ],
        "detections.gpu",
        errors,
    )
    _check_keys(
        obj["stats"],
        [
            "frames_processed",
            "frames_with_detections",
            "total_detections",
            "unique_track_ids_total",
            "per_class",
        ],
        "detections.stats",
        errors,
    )

    frames = obj["frames"]
    if not isinstance(frames, list):
        errors.append("detections.frames: expected list")
    else:
        for i, fr in enumerate(frames):
            pfx = f"detections.frames[{i}]"
            if _check_keys(
                fr,
                ["frame_index", "time_s", "detection_count", "detections"],
                pfx,
                errors,
            ):
                dets = fr["detections"]
                if not isinstance(dets, list):
                    errors.append(f"{pfx}.detections: expected list")
                else:
                    if fr["detection_count"] != len(dets):
                        errors.append(
                            f"{pfx}: detection_count ({fr['detection_count']}) != len(detections) ({len(dets)})"
                        )
                    for j, d in enumerate(dets):
                        _validate_detection(d, f"{pfx}.detections[{j}]", errors)
                        if len(errors) >= 50:
                            return errors
    return errors


def validate_keyframes(obj: Any) -> list[str]:
    errors: list[str] = []
    if not _check_keys(
        obj,
        ["schema_version", "video", "selection", "keyframes"],
        "keyframes",
        errors,
    ):
        return errors

    _validate_video_block(obj["video"], "keyframes.video", errors)
    _check_keys(
        obj["selection"],
        ["method", "max_keyframes", "target_times_s"],
        "keyframes.selection",
        errors,
    )

    kfs = obj["keyframes"]
    if not isinstance(kfs, list):
        errors.append("keyframes.keyframes: expected list")
    else:
        for i, kf in enumerate(kfs):
            pfx = f"keyframes.keyframes[{i}]"
            if _check_keys(
                kf,
                [
                    "index",
                    "frame_index",
                    "time_s",
                    "raw_image",
                    "review_image",
                    "detection_count",
                    "detections",
                ],
                pfx,
                errors,
            ):
                dets = kf["detections"]
                if not isinstance(dets, list):
                    errors.append(f"{pfx}.detections: expected list")
                else:
                    if kf["detection_count"] != len(dets):
                        errors.append(
                            f"{pfx}: detection_count ({kf['detection_count']}) != len(detections) ({len(dets)})"
                        )
                    for j, d in enumerate(dets):
                        _validate_detection(d, f"{pfx}.detections[{j}]", errors)
    return errors


def validate_descriptions(obj: Any) -> list[str]:
    errors: list[str] = []
    if not _check_keys(
        obj,
        [
            "schema_version",
            "model",
            "model_load_count",
            "model_load_s",
            "total_inference_s",
            "gpu",
            "frames",
        ],
        "descriptions",
        errors,
    ):
        return errors

    _check_keys(
        obj["model"],
        [
            "model_id",
            "engine",
            "engine_version",
            "max_model_len",
            "gpu_memory_utilization",
            "max_new_tokens",
            "reasoning_effort",
            "temperature",
        ],
        "descriptions.model",
        errors,
    )
    _check_keys(
        obj["gpu"],
        [
            "torch_max_allocated_mib",
            "nvidia_smi_baseline_mib",
            "nvidia_smi_peak_mib",
        ],
        "descriptions.gpu",
        errors,
    )

    if "summary" in obj and obj["summary"] is not None:
        _check_keys(
            obj["summary"],
            [
                "total_frames",
                "first_attempt_ok_count",
                "retry_triggered_count",
                "retry_recovered_count",
                "final_ok_count",
                "final_failed_count",
                "skipped_count",
                "total_attempts",
                "total_prompt_tokens",
                "total_generated_tokens",
            ],
            "descriptions.summary",
            errors,
        )

    if "retry_policy" in obj and obj["retry_policy"] is not None:
        _check_keys(
            obj["retry_policy"],
            [
                "max_retries_per_frame",
                "max_attempts_per_frame",
                "max_retries_per_run",
                "initial_max_new_tokens",
                "retry_max_new_tokens",
                "max_generated_tokens_per_run",
            ],
            "descriptions.retry_policy",
            errors,
        )

    frames = obj["frames"]
    if not isinstance(frames, list):
        errors.append("descriptions.frames: expected list")
    else:
        for i, fr in enumerate(frames):
            pfx = f"descriptions.frames[{i}]"
            if _check_keys(
                fr,
                [
                    "index",
                    "frame_index",
                    "time_s",
                    "raw_image",
                    "prompt",
                    "observation",
                    "review_notes",
                    "raw_output",
                    "parse_status",
                    "parse_error",
                    "finish_reason",
                    "truncated",
                    "prompt_tokens",
                    "generated_tokens",
                    "inference_s",
                    "status",
                    "error",
                ],
                pfx,
                errors,
            ):
                if fr["parse_status"] not in ("ok", "failed", "skipped"):
                    errors.append(f"{pfx}.parse_status: invalid value '{fr['parse_status']}'")
                if fr["status"] not in ("ok", "error", "skipped"):
                    errors.append(f"{pfx}.status: invalid value '{fr['status']}'")
                if not isinstance(fr["truncated"], bool):
                    errors.append(f"{pfx}.truncated: expected bool")
                if "resolution" in fr and fr["resolution"] is not None:
                    if fr["resolution"] not in VALID_INKLING_RESOLUTIONS:
                        errors.append(f"{pfx}.resolution: invalid value '{fr['resolution']}'")
                if "attempt_count" in fr and fr["attempt_count"] is not None:
                    if isinstance(fr["attempt_count"], bool) or not isinstance(fr["attempt_count"], int) or fr["attempt_count"] < 0:
                        errors.append(f"{pfx}.attempt_count: expected non-negative int")
                if "attempts" in fr and fr["attempts"] is not None:
                    if not isinstance(fr["attempts"], list):
                        errors.append(f"{pfx}.attempts: expected list")
                    else:
                        for j, att in enumerate(fr["attempts"]):
                            _check_keys(
                                att,
                                [
                                    "attempt",
                                    "sampling",
                                    "prompt_tokens",
                                    "generated_tokens",
                                    "finish_reason",
                                    "truncated",
                                    "parse_status",
                                    "parse_error",
                                    "failure_reason",
                                    "raw_output",
                                    "inference_s",
                                    "accepted",
                                ],
                                f"{pfx}.attempts[{j}]",
                                errors,
                            )
                if "detection_input" in fr and fr["detection_input"] is not None:
                    _check_keys(
                        fr["detection_input"],
                        [
                            "total_count",
                            "passed_count",
                            "omitted_count",
                            "truncated_for_budget",
                            "selection_rule",
                        ],
                        f"{pfx}.detection_input",
                        errors,
                    )
    return errors


def validate_summary(obj: Any) -> list[str]:
    errors: list[str] = []
    if not _check_keys(
        obj,
        [
            "schema_version",
            "run_id",
            "run_dir",
            "started_at",
            "finished_at",
            "status",
            "input",
            "config",
            "steps",
            "outputs",
            "timing",
            "gpu",
        ],
        "summary",
        errors,
    ):
        return errors

    if obj["status"] not in ("success", "partial", "failed"):
        errors.append(f"summary.status: invalid value '{obj['status']}'")

    _check_keys(
        obj["steps"],
        [
            "video_check",
            "yolo",
            "gpu_release_after_yolo",
            "inkling",
            "gpu_release_after_inkling",
        ],
        "summary.steps",
        errors,
    )
    _check_keys(
        obj["outputs"],
        ["run_config", "detections", "keyframes", "inkling_descriptions", "logs"],
        "summary.outputs",
        errors,
    )
    _check_keys(
        obj["timing"],
        [
            "total_s",
            "yolo_model_load_s",
            "yolo_inference_s",
            "yolo_step_s",
            "inkling_model_load_s",
            "inkling_inference_s",
            "inkling_step_s",
        ],
        "summary.timing",
        errors,
    )
    _check_keys(
        obj["gpu"],
        [
            "baseline_mib",
            "yolo_peak_mib",
            "inkling_peak_mib",
            "after_yolo_mib",
            "after_inkling_mib",
        ],
        "summary.gpu",
        errors,
    )
    return errors
