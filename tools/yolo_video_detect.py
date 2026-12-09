#!/usr/bin/env python3
"""Headless YOLO video detection, tracking, and keyframe extraction tool."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from pipeline_schema import (  # noqa: E402
    DEFAULT_CLASSES,
    SCHEMA_VERSION,
    validate_detections,
    validate_keyframes,
    write_json,
)
from yolo_model_registry import (  # noqa: E402
    CLASS_NAME_ALIASES,
    compute_file_sha256,
    verify_pinned_weights,
)

CLASS_PALETTE: list[tuple[int, int, int]] = [
    (56, 200, 56),   # green
    (255, 170, 0),   # cyan-blue
    (0, 140, 255),   # orange
    (220, 60, 220),  # magenta
    (0, 215, 255),   # yellow
    (60, 60, 255),   # red
]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Detect & track objects in a video with YOLO and extract review keyframes."
    )
    parser.add_argument("--video", required=True, help="Input video file path")
    parser.add_argument("--out", default=None, help="Output run directory")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO weights path")
    parser.add_argument("--model-id", default=None, help="Optional registered model ID")
    parser.add_argument("--model-version", default=None, help="Optional registered model version")
    parser.add_argument("--model-label", default=None, help="Optional human-readable model label")
    parser.add_argument(
        "--expected-sha256",
        default=None,
        help="Optional expected SHA-256 digest of --model weights (fails if mismatched)",
    )
    parser.add_argument(
        "--classes",
        default=",".join(DEFAULT_CLASSES),
        help="Comma-separated class names or integer IDs (default: DEFAULT_CLASSES)",
    )
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--device", default="0", help="Device: 0, cuda:0, or cpu")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Tracker config")
    parser.add_argument(
        "--max-keyframes",
        type=int,
        default=5,
        help="Maximum number of representative keyframes to extract",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process",
    )
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="Probe video metadata and frame decodability without loading model/GPU",
    )
    parser.add_argument("--frame-indices", type=int, nargs="+", help="Ordered zero-based keyframes fixed before inference")
    return parser.parse_args()


def probe_video(video_path: str) -> dict[str, Any]:
    """Inspect video metadata and verify first and near-last frame decoding."""
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        decode_first_ok, _ = cap.read()
        decode_last_ok = decode_first_ok
        if frame_count > 1:
            target_idx = max(0, frame_count - 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            decode_last_ok, _ = cap.read()
    finally:
        cap.release()

    if width <= 0 or height <= 0 or fps <= 0:
        raise RuntimeError(
            f"Invalid video metadata for {video_path}: {width}x{height} @ {fps} fps"
        )
    if not decode_first_ok:
        raise RuntimeError(f"Failed to decode first frame of {video_path}")

    duration_s = round(frame_count / fps, 3) if frame_count > 0 else 0.0
    return {
        "path": video_path,
        "abs_path": str(src.resolve()),
        "duration_s": duration_s,
        "width": width,
        "height": height,
        "fps": round(fps, 4),
        "frame_count": frame_count,
        "decode_first_ok": bool(decode_first_ok),
        "decode_last_ok": bool(decode_last_ok),
    }


def resolve_classes(
    classes_arg: str, model_names: dict[int, str] | list[str]
) -> tuple[list[int], dict[str, str]]:
    """Resolve comma-separated class names or IDs against model.names."""
    if isinstance(model_names, list):
        names_map = {idx: str(name) for idx, name in enumerate(model_names)}
    else:
        names_map = {int(k): str(v) for k, v in model_names.items()}

    name_to_id: dict[str, int] = {}
    for cid, name in names_map.items():
        low = name.strip().lower()
        name_to_id[low] = cid
        canon = CLASS_NAME_ALIASES.get(low)
        if canon and canon not in name_to_id:
            name_to_id[canon] = cid
    tokens = [tok.strip() for tok in classes_arg.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("--classes must contain at least one class name or ID")

    class_ids: list[int] = []
    seen: set[int] = set()
    for tok in tokens:
        try:
            cid = int(tok)
        except ValueError:
            low = tok.lower()
            lookup = CLASS_NAME_ALIASES.get(low, low)
            cid_opt = name_to_id.get(lookup)
            if cid_opt is None:
                cid_opt = name_to_id.get(low)
            if cid_opt is None:
                raise ValueError(
                    f"Unknown class name '{tok}'. Available sample: {list(names_map.values())[:10]}"
                )
            cid = cid_opt
        else:
            if cid not in names_map:
                raise ValueError(
                    f"Class ID {cid} out of range (valid IDs: 0..{max(names_map) if names_map else -1})"
                )

        if cid not in seen:
            seen.add(cid)
            class_ids.append(cid)

    classes_dict = {str(cid): names_map[cid] for cid in class_ids}
    return class_ids, classes_dict


def plan_keyframes(
    total_frames: int, fps: float, max_keyframes: int
) -> tuple[list[int], list[float]]:
    """Select up to max_keyframes frame indices uniformly in time without duplicates."""
    if total_frames <= 0 or max_keyframes <= 0 or fps <= 0:
        return [], []

    n = min(max_keyframes, total_frames)
    effective_duration_s = total_frames / fps
    target_times_s: list[float] = []
    chosen_indices: list[int] = []
    used: set[int] = set()

    for k in range(n):
        t_k = (k + 0.5) * effective_duration_s / n
        target_times_s.append(round(t_k, 3))
        desired = max(0, min(total_frames - 1, round(t_k * fps)))

        selected = desired
        if selected in used:
            selected = -1
            for offset in range(1, total_frames):
                for cand in (desired - offset, desired + offset):
                    if 0 <= cand < total_frames and cand not in used:
                        selected = cand
                        break
                if selected != -1:
                    break
        if selected != -1:
            used.add(selected)
            chosen_indices.append(selected)

    return chosen_indices, target_times_s


def render_review_frame(
    orig_img: np.ndarray,
    frame_idx: int,
    time_s: float,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    """Draw bounding boxes, class/conf/#id labels, and timestamp header onto a copy."""
    canvas = orig_img.copy()
    h, w = canvas.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))

        color = CLASS_PALETTE[int(det["class_id"]) % len(CLASS_PALETTE)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        tid = det["track_id"]
        tid_str = f"#{tid}" if tid is not None else "#-"
        label = f"{det['class_name']} {det['confidence']:.2f} {tid_str}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        text_y = max(th + baseline + 4, y1)
        cv2.rectangle(
            canvas,
            (x1, text_y - th - baseline - 4),
            (min(w - 1, x1 + tw + 6), text_y),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 3, text_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    header = f"t={time_s:06.3f}s | frame={frame_idx:03d}"
    (hw, hh), hbase = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(canvas, (8, 8), (min(w - 1, 20 + hw), 20 + hh + hbase), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        header,
        (14, 14 + hh),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def save_keyframe_pair(
    out_dir: Path,
    kf_idx: int,
    frame_idx: int,
    time_s: float,
    orig_img: np.ndarray,
    detections: list[dict[str, Any]],
) -> dict[str, Any]:
    """Save raw and annotated review JPEG images and return keyframe metadata."""
    raw_rel = f"keyframes/raw/kf_{kf_idx:02d}_f{frame_idx:06d}.jpg"
    review_rel = f"keyframes/review/kf_{kf_idx:02d}_f{frame_idx:06d}.jpg"

    raw_path = out_dir / raw_rel
    review_path = out_dir / review_rel
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.parent.mkdir(parents=True, exist_ok=True)

    jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    if not cv2.imwrite(str(raw_path), orig_img, jpeg_params):
        raise RuntimeError(f"Failed to write raw keyframe image: {raw_path}")

    review_img = render_review_frame(orig_img, frame_idx, time_s, detections)
    if not cv2.imwrite(str(review_path), review_img, jpeg_params):
        raise RuntimeError(f"Failed to write review keyframe image: {review_path}")

    return {
        "index": kf_idx,
        "frame_index": frame_idx,
        "time_s": time_s,
        "raw_image": raw_rel,
        "review_image": review_rel,
        "detection_count": len(detections),
        "detections": detections,
    }


def extract_frame_detections(
    result: Any, model_names: dict[int, str] | list[str]
) -> list[dict[str, Any]]:
    """Extract normalized detections list from an Ultralytics Result."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxys = boxes.xyxy.detach().cpu().tolist()
    confs = boxes.conf.detach().cpu().tolist()
    clss = boxes.cls.detach().cpu().tolist()
    ids = (
        boxes.id.detach().cpu().tolist()
        if getattr(boxes, "id", None) is not None
        else [None] * len(xyxys)
    )

    detections: list[dict[str, Any]] = []
    for xyxy, conf_val, cls_val, tid_val in zip(xyxys, confs, clss, ids):
        cid = int(cls_val)
        cname = (
            str(model_names[cid])
            if isinstance(model_names, (dict, list))
            else str(cid)
        )
        detections.append(
            {
                "class_id": cid,
                "class_name": cname,
                "confidence": round(float(conf_val), 4),
                "bbox_xyxy": [round(float(v), 1) for v in xyxy],
                "track_id": int(tid_val) if tid_val is not None else None,
            }
        )
    return detections


def main() -> int:
    """Run probe-only or full YOLO video detection, tracking, and keyframe extraction."""
    args = parse_args()

    try:
        video_probe = probe_video(args.video)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.probe_only:
        print(json.dumps(video_probe, ensure_ascii=False))
        return 0

    if not args.out:
        print("[ERROR] --out is required unless --probe-only is set.", file=sys.stderr)
        return 1

    if args.max_frames is not None and args.max_frames <= 0:
        print("[ERROR] --max-frames must be a positive integer.", file=sys.stderr)
        return 1

    import torch
    from ultralytics import YOLO

    from yolo_benchmark import (
        BYTES_PER_MIB,
        NvidiaSmiSampler,
        parse_cuda_index,
        query_nvidia_smi_memory_mib,
        resolve_runtime_device,
        sync_cuda,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cuda_index = parse_cuda_index(args.device)
    if cuda_index is not None and not torch.cuda.is_available():
        print(
            f"[ERROR] CUDA device '{args.device}' requested, but torch.cuda.is_available() is False.",
            file=sys.stderr,
        )
        return 1

    video_block = {
        "path": video_probe["path"],
        "abs_path": video_probe["abs_path"],
        "duration_s": video_probe["duration_s"],
        "width": video_probe["width"],
        "height": video_probe["height"],
        "fps": video_probe["fps"],
        "frame_count": video_probe["frame_count"],
    }

    t_total_start = time.perf_counter()
    baseline_mib = (
        query_nvidia_smi_memory_mib(cuda_index) if cuda_index is not None else None
    )

    weights_file = Path(args.model)
    weights_sha256: str | None = None
    if args.expected_sha256:
        ok_hash, actual_sha, hash_err = verify_pinned_weights(weights_file, args.expected_sha256)
        if not ok_hash:
            print(f"[ERROR] {hash_err}", file=sys.stderr)
            return 1
        weights_sha256 = actual_sha
    elif weights_file.is_file():
        try:
            weights_sha256 = compute_file_sha256(weights_file)
        except OSError:
            weights_sha256 = None

    print(
        f"[INFO] Loading model={args.model} (model_id={args.model_id}, sha256={weights_sha256[:12] if weights_sha256 else None}), "
        f"device={args.device}, imgsz={args.imgsz}, conf={args.conf}, iou={args.iou}, tracker={args.tracker}",
        flush=True,
    )
    t_load_start = time.perf_counter()
    model = YOLO(args.model)
    model_load_s = round(time.perf_counter() - t_load_start, 4)

    try:
        class_ids, classes_dict = resolve_classes(args.classes, model.names)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"[INFO] Resolved classes: {classes_dict}", flush=True)

    planned_total = video_probe["frame_count"]
    if args.max_frames is not None:
        planned_total = (
            min(planned_total, args.max_frames) if planned_total > 0 else args.max_frames
        )
    kf_frame_indices, target_times_s = plan_keyframes(
        planned_total, video_probe["fps"], args.max_keyframes
    )
    if args.frame_indices is not None:
        indices = args.frame_indices
        if indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= planned_total:
            raise ValueError("Explicit frame indices must be unique, ordered and within the clip")
        kf_frame_indices = indices
        target_times_s = [round(idx / video_probe["fps"], 6) for idx in indices]
    frame_to_kf_idx = {fidx: kidx for kidx, fidx in enumerate(kf_frame_indices)}
    print(
        f"[INFO] Planned {len(kf_frame_indices)} keyframes at frames={kf_frame_indices}, "
        f"target_times_s={target_times_s}",
        flush=True,
    )

    sampler = NvidiaSmiSampler(
        gpu_index=cuda_index if cuda_index is not None else 0,
        interval_s=0.2,
    )
    if cuda_index is not None:
        torch.cuda.set_device(cuda_index)
        if not torch.cuda.is_initialized():
            torch.cuda.init()
        # Initialize CUDA caching allocator for cuda_index before resetting peak stats.
        _cuda_probe = torch.empty(1, device=f"cuda:{cuda_index}")
        del _cuda_probe
        torch.cuda.reset_peak_memory_stats(cuda_index)
        sampler.start()

    frames_out: list[dict[str, Any]] = []
    keyframes_out: list[dict[str, Any]] = []
    per_class_dets: dict[str, int] = {name: 0 for name in classes_dict.values()}
    per_class_tids: dict[str, set[int]] = {name: set() for name in classes_dict.values()}
    unique_tids_total: set[int] = set()
    frames_with_detections = 0
    total_detections = 0
    runtime_device_str = args.device

    t_inf_start = time.perf_counter()
    results = model.track(
        source=args.video,
        stream=True,
        persist=True,
        classes=class_ids,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        tracker=args.tracker,
        verbose=False,
    )

    try:
        for frame_idx, result in enumerate(results):
            if args.max_frames is not None and frame_idx >= args.max_frames:
                break

            if frame_idx == 0:
                runtime_device_str, _ = resolve_runtime_device(model)

            time_s = round(frame_idx / video_probe["fps"], 3)
            frame_dets = extract_frame_detections(result, model.names)
            det_count = len(frame_dets)

            if det_count > 0:
                frames_with_detections += 1
                total_detections += det_count
                for d in frame_dets:
                    cname = d["class_name"]
                    per_class_dets[cname] = per_class_dets.get(cname, 0) + 1
                    tid = d["track_id"]
                    if tid is not None:
                        unique_tids_total.add(tid)
                        per_class_tids.setdefault(cname, set()).add(tid)

            frames_out.append(
                {
                    "frame_index": frame_idx,
                    "time_s": time_s,
                    "detection_count": det_count,
                    "detections": frame_dets,
                }
            )

            if frame_idx in frame_to_kf_idx:
                kf_idx = frame_to_kf_idx[frame_idx]
                orig_img = result.orig_img.copy()
                kf_entry = save_keyframe_pair(
                    out_dir=out_dir,
                    kf_idx=kf_idx,
                    frame_idx=frame_idx,
                    time_s=time_s,
                    orig_img=orig_img,
                    detections=frame_dets,
                )
                keyframes_out.append(kf_entry)
    finally:
        if hasattr(results, "close"):
            results.close()

    sync_cuda(cuda_index)
    inference_s = round(time.perf_counter() - t_inf_start, 4)
    smi_stats = sampler.stop() if cuda_index is not None else {}

    if cuda_index is not None:
        torch_max_alloc = round(
            torch.cuda.max_memory_allocated(cuda_index) / BYTES_PER_MIB, 2
        )
        torch_max_res = round(
            torch.cuda.max_memory_reserved(cuda_index) / BYTES_PER_MIB, 2
        )
        smi_peak = (
            smi_stats.get("peak_mib")
            if smi_stats.get("peak_mib") is not None
            else baseline_mib
        )
        gpu_block = {
            "torch_max_allocated_mib": torch_max_alloc,
            "torch_max_reserved_mib": torch_max_res,
            "nvidia_smi_baseline_mib": baseline_mib,
            "nvidia_smi_peak_mib": smi_peak,
        }
    else:
        gpu_block = {
            "torch_max_allocated_mib": None,
            "torch_max_reserved_mib": None,
            "nvidia_smi_baseline_mib": None,
            "nvidia_smi_peak_mib": None,
        }

    frames_processed = len(frames_out)
    total_s = round(time.perf_counter() - t_total_start, 4)
    throughput_fps = round(frames_processed / inference_s, 2) if inference_s > 0 else 0.0

    per_class_stats = {
        cname: {
            "detections": per_class_dets.get(cname, 0),
            "unique_track_ids": len(per_class_tids.get(cname, set())),
        }
        for cname in per_class_dets
    }

    detections_obj = {
        "schema_version": SCHEMA_VERSION,
        "video": video_block,
        "model": {
            "weights": args.model,
            "model_id": args.model_id,
            "model_version": args.model_version,
            "model_label": args.model_label,
            "weights_sha256": weights_sha256,
            "device": runtime_device_str,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "tracker": args.tracker,
            "classes": classes_dict,
        },
        "timing": {
            "model_load_s": model_load_s,
            "inference_s": inference_s,
            "total_s": total_s,
            "throughput_fps": throughput_fps,
        },
        "gpu": gpu_block,
        "stats": {
            "frames_processed": frames_processed,
            "frames_with_detections": frames_with_detections,
            "total_detections": total_detections,
            "unique_track_ids_total": len(unique_tids_total),
            "per_class": per_class_stats,
        },
        "frames": frames_out,
    }

    keyframes_obj = {
        "schema_version": SCHEMA_VERSION,
        "video": video_block,
        "selection": {
            "method": "explicit_indices" if args.frame_indices is not None else "uniform_time",
            "max_keyframes": args.max_keyframes,
            "target_times_s": target_times_s,
        },
        "keyframes": sorted(keyframes_out, key=lambda item: item["index"]),
    }

    det_errors = validate_detections(detections_obj)
    kf_errors = validate_keyframes(keyframes_obj)
    if det_errors or kf_errors:
        for err in det_errors + kf_errors:
            print(f"[VALIDATION ERROR] {err}", file=sys.stderr)
        return 1

    det_path = write_json(out_dir / "detections.json", detections_obj)
    kf_path = write_json(out_dir / "keyframes.json", keyframes_obj)

    print(
        f"[INFO] Completed: frames={frames_processed}, frames_with_detections={frames_with_detections}, "
        f"total_detections={total_detections}, unique_track_ids={len(unique_tids_total)}, "
        f"keyframes={len(keyframes_out)}, inference_s={inference_s:.4f}, throughput_fps={throughput_fps:.2f}",
        flush=True,
    )
    print(f"[INFO] Wrote {det_path} and {kf_path} (schema validation passed)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
