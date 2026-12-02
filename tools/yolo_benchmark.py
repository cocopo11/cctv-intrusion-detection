"""Headless YOLO GPU benchmark script for video detection and tracking."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

BYTES_PER_MIB = 1024 * 1024


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run headless YOLO predict & track GPU benchmark on a video."
    )
    parser.add_argument(
        "--source",
        default="test.mp4",
        help="Input video path (default: test.mp4)",
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="YOLO model weights path (default: yolo11n.pt)",
    )
    parser.add_argument(
        "--device",
        default="0",
        help="Inference device, e.g. 0, cuda:0, or cpu (default: 0)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size (default: 640)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Confidence threshold (default: 0.4)",
    )
    parser.add_argument(
        "--out",
        default="runs/yolo_bench",
        help="Output directory for result.json and run.log (default: runs/yolo_bench)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Number of warmup iterations before each pass (default: 3)",
    )
    return parser.parse_args()


def setup_logger(log_path: Path) -> logging.Logger:
    """Configure logger writing to both console and log_path."""
    logger = logging.getLogger("yolo_benchmark")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def parse_cuda_index(device: str) -> int | None:
    """Return CUDA device index if device targets CUDA, else None."""
    normalized = device.strip().lower()
    if normalized == "cpu":
        return None
    if normalized == "cuda":
        return 0
    if normalized.startswith("cuda:"):
        idx_str = normalized.split(":", 1)[1]
        if idx_str.isdigit():
            return int(idx_str)
    if normalized.isdigit():
        return int(normalized)
    return None


def query_nvidia_smi_memory_mib(gpu_index: int = 0) -> float | None:
    """Query used GPU memory in MiB via nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if not lines or gpu_index >= len(lines):
            return None
        return float(lines[gpu_index])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


class NvidiaSmiSampler:
    """Background thread polling nvidia-smi memory.used at a fixed interval."""

    def __init__(self, gpu_index: int = 0, interval_s: float = 0.2) -> None:
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples_mib: list[float] = []

    def _run(self) -> None:
        while not self._stop_event.is_set():
            val = query_nvidia_smi_memory_mib(self.gpu_index)
            if val is not None:
                self.samples_mib.append(val)
            self._stop_event.wait(self.interval_s)

    def start(self) -> None:
        """Start background sampling."""
        self._stop_event.clear()
        self.samples_mib.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        """Stop sampling and return summary stats."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self.samples_mib:
            return {
                "samples_count": 0,
                "min_mib": None,
                "peak_mib": None,
                "mean_mib": None,
            }
        return {
            "samples_count": len(self.samples_mib),
            "min_mib": min(self.samples_mib),
            "peak_mib": max(self.samples_mib),
            "mean_mib": round(sum(self.samples_mib) / len(self.samples_mib), 2),
        }


def inspect_video(source: str, imgsz: int) -> tuple[dict[str, Any], np.ndarray]:
    """Read video metadata and first frame (or fallback dummy frame for warmup)."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ret, first_frame = cap.read()
    cap.release()

    if not ret or first_frame is None:
        warmup_frame = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    else:
        warmup_frame = first_frame

    meta = {
        "source": source,
        "width": width,
        "height": height,
        "source_fps": round(source_fps, 4),
        "video_frame_count": frame_count,
    }
    return meta, warmup_frame


def sync_cuda(cuda_index: int | None) -> None:
    """Synchronize CUDA device if active."""
    if cuda_index is not None and torch.cuda.is_available():
        torch.cuda.synchronize(cuda_index)


def resolve_runtime_device(model: YOLO) -> tuple[str, bool]:
    """Return active runtime device string and CUDA flag from predictor/model."""
    predictor = getattr(model, "predictor", None)
    backend = getattr(predictor, "model", None)
    inner_model = getattr(backend, "model", None)
    if inner_model is not None and hasattr(inner_model, "parameters"):
        param = next(inner_model.parameters(), None)
        if param is not None:
            return str(param.device), bool(param.is_cuda)
    pred_device = getattr(predictor, "device", None)
    if pred_device is not None:
        dev_str = str(pred_device)
        return dev_str, dev_str.startswith("cuda")
    param = next(model.model.parameters())
    return str(param.device), bool(param.is_cuda)


def run_pass(
    *,
    pass_name: str,
    mode: str,
    model_path: str,
    source: str,
    video_meta: dict[str, Any],
    warmup_frame: np.ndarray,
    device: str,
    cuda_index: int | None,
    imgsz: int,
    conf: float,
    warmup_iters: int,
    global_baseline_mib: float | None,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Load model, warmup, run predict or track pass, and collect metrics."""
    logger.info("=== Starting %s (mode=%s) ===", pass_name, mode)

    t_load_start = time.perf_counter()
    model = YOLO(model_path)
    model_load_time_s = time.perf_counter() - t_load_start
    logger.info("%s model load time: %.4f s", pass_name, model_load_time_s)

    # Warmup moves weights to GPU and initializes predictor kernels before timing.
    for _ in range(max(1, warmup_iters)):
        _ = model.predict(
            source=warmup_frame,
            device=device,
            imgsz=imgsz,
            conf=conf,
            verbose=False,
        )
    sync_cuda(cuda_index)

    model_param_device, model_is_cuda = resolve_runtime_device(model)
    cuda_device_name = (
        torch.cuda.get_device_name(cuda_index)
        if cuda_index is not None and torch.cuda.is_available()
        else None
    )

    if cuda_index is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(cuda_index)

    pass_start_mib = (
        query_nvidia_smi_memory_mib(cuda_index) if cuda_index is not None else None
    )

    sampler = NvidiaSmiSampler(
        gpu_index=cuda_index if cuda_index is not None else 0,
        interval_s=0.2,
    )
    if cuda_index is not None:
        sampler.start()

    common_kwargs: dict[str, Any] = {
        "source": source,
        "stream": True,
        "device": device,
        "imgsz": imgsz,
        "conf": conf,
        "verbose": False,
    }
    if mode == "track":
        common_kwargs["persist"] = True
        common_kwargs["classes"] = [0]

    frames_processed = 0
    total_detections = 0
    unique_track_ids: set[int] = set()
    speed_sums = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}
    result_boxes_devices: set[str] = set()
    result_boxes_is_cuda_any = False

    t_start = time.perf_counter()
    results = (
        model.predict(**common_kwargs)
        if mode == "predict"
        else model.track(**common_kwargs)
    )

    for result in results:
        frames_processed += 1
        speed = getattr(result, "speed", None) or {}
        for key in speed_sums:
            speed_sums[key] += float(speed.get(key, 0.0))

        boxes = getattr(result, "boxes", None)
        if boxes is not None:
            data = getattr(boxes, "data", None)
            if data is not None:
                result_boxes_devices.add(str(data.device))
                if data.is_cuda:
                    result_boxes_is_cuda_any = True
            total_detections += len(boxes)

            if mode == "track" and getattr(boxes, "id", None) is not None:
                track_ids = boxes.id.detach().cpu().tolist()
                unique_track_ids.update(int(tid) for tid in track_ids)

    sync_cuda(cuda_index)
    wall_time_s = time.perf_counter() - t_start

    smi_stats = sampler.stop() if cuda_index is not None else {
        "samples_count": 0,
        "min_mib": None,
        "peak_mib": None,
        "mean_mib": None,
    }

    if cuda_index is not None and torch.cuda.is_available():
        max_alloc_mib = torch.cuda.max_memory_allocated(cuda_index) / BYTES_PER_MIB
        max_res_mib = torch.cuda.max_memory_reserved(cuda_index) / BYTES_PER_MIB
        curr_alloc_mib = torch.cuda.memory_allocated(cuda_index) / BYTES_PER_MIB
        curr_res_mib = torch.cuda.memory_reserved(cuda_index) / BYTES_PER_MIB
    else:
        max_alloc_mib = max_res_mib = curr_alloc_mib = curr_res_mib = 0.0

    throughput_fps = frames_processed / wall_time_s if wall_time_s > 0 else 0.0
    divisor = frames_processed if frames_processed > 0 else 1
    avg_pre_ms = speed_sums["preprocess"] / divisor
    avg_inf_ms = speed_sums["inference"] / divisor
    avg_post_ms = speed_sums["postprocess"] / divisor

    smi_peak = smi_stats["peak_mib"]
    delta_from_global = (
        round(smi_peak - global_baseline_mib, 2)
        if smi_peak is not None and global_baseline_mib is not None
        else None
    )

    metrics: dict[str, Any] = {
        "pass_name": pass_name,
        "mode": mode,
        "classes": "all" if mode == "predict" else [0],
        "persist": mode == "track",
        "frames_processed": frames_processed,
        "video_frame_count": video_meta["video_frame_count"],
        "width": video_meta["width"],
        "height": video_meta["height"],
        "source_fps": video_meta["source_fps"],
        "model_load_time_s": round(model_load_time_s, 4),
        "wall_time_s": round(wall_time_s, 4),
        "throughput_fps": round(throughput_fps, 2),
        "avg_speed_ms": {
            "preprocess": round(avg_pre_ms, 3),
            "inference": round(avg_inf_ms, 3),
            "postprocess": round(avg_post_ms, 3),
            "total": round(avg_pre_ms + avg_inf_ms + avg_post_ms, 3),
        },
        "total_detections": total_detections,
        "unique_track_ids": len(unique_track_ids) if mode == "track" else None,
        "cuda_device_name": cuda_device_name,
        "model_device": model_param_device,
        "model_is_cuda": model_is_cuda,
        "result_boxes_devices": sorted(result_boxes_devices),
        "result_boxes_is_cuda": result_boxes_is_cuda_any,
        "torch_cuda_memory_mib": {
            "max_memory_allocated": round(max_alloc_mib, 2),
            "max_memory_reserved": round(max_res_mib, 2),
            "end_memory_allocated": round(curr_alloc_mib, 2),
            "end_memory_reserved": round(curr_res_mib, 2),
        },
        "nvidia_smi_memory_mib": {
            "baseline_before_script": global_baseline_mib,
            "before_pass": pass_start_mib,
            "peak_during_pass": smi_peak,
            "min_during_pass": smi_stats["min_mib"],
            "mean_during_pass": smi_stats["mean_mib"],
            "delta_peak_vs_baseline": delta_from_global,
            "samples_count": smi_stats["samples_count"],
            "poll_interval_s": 0.2,
        },
    }

    logger.info(
        "%s completed: frames=%d, wall=%.4fs, fps=%.2f, speed(pre/inf/post)=%.2f/%.2f/%.2f ms, "
        "detections=%d%s, boxes_device=%s, model_device=%s, "
        "torch_max_alloc=%.2f MiB, torch_max_res=%.2f MiB, smi_peak=%s MiB",
        pass_name,
        frames_processed,
        wall_time_s,
        throughput_fps,
        avg_pre_ms,
        avg_inf_ms,
        avg_post_ms,
        total_detections,
        f", unique_ids={len(unique_track_ids)}" if mode == "track" else "",
        sorted(result_boxes_devices),
        model_param_device,
        max_alloc_mib,
        max_res_mib,
        smi_peak,
    )

    del model
    gc.collect()
    if cuda_index is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


def main() -> int:
    """Run Pass A (predict) and Pass B (track) and save benchmark report."""
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    result_path = out_dir / "result.json"

    logger = setup_logger(log_path)
    cuda_index = parse_cuda_index(args.device)

    if cuda_index is not None and not torch.cuda.is_available():
        logger.error("CUDA device '%s' requested, but torch.cuda.is_available() is False.", args.device)
        return 1

    baseline_mib = (
        query_nvidia_smi_memory_mib(cuda_index) if cuda_index is not None else None
    )
    logger.info(
        "Environment: python=%s, torch=%s, cudnn=%s, cuda_available=%s, device_arg=%s",
        sys.executable,
        torch.__version__,
        torch.backends.cudnn.version(),
        torch.cuda.is_available(),
        args.device,
    )
    if cuda_index is not None:
        logger.info("GPU: %s, nvidia-smi baseline=%s MiB", torch.cuda.get_device_name(cuda_index), baseline_mib)

    video_meta, warmup_frame = inspect_video(args.source, args.imgsz)
    logger.info(
        "Video: %s (%dx%d, %.2f fps, %d frames)",
        video_meta["source"],
        video_meta["width"],
        video_meta["height"],
        video_meta["source_fps"],
        video_meta["video_frame_count"],
    )

    pass_a = run_pass(
        pass_name="Pass A (predict all classes)",
        mode="predict",
        model_path=args.model,
        source=args.source,
        video_meta=video_meta,
        warmup_frame=warmup_frame,
        device=args.device,
        cuda_index=cuda_index,
        imgsz=args.imgsz,
        conf=args.conf,
        warmup_iters=args.warmup,
        global_baseline_mib=baseline_mib,
        logger=logger,
    )

    pass_b = run_pass(
        pass_name="Pass B (track persist classes=[0])",
        mode="track",
        model_path=args.model,
        source=args.source,
        video_meta=video_meta,
        warmup_frame=warmup_frame,
        device=args.device,
        cuda_index=cuda_index,
        imgsz=args.imgsz,
        conf=args.conf,
        warmup_iters=args.warmup,
        global_baseline_mib=baseline_mib,
        logger=logger,
    )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "source": args.source,
            "model": args.model,
            "device": args.device,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "warmup_iters": args.warmup,
            "out": str(out_dir),
        },
        "environment": {
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "cudnn_version": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_name": (
                torch.cuda.get_device_name(cuda_index)
                if cuda_index is not None and torch.cuda.is_available()
                else None
            ),
            "nvidia_smi_baseline_mib": baseline_mib,
        },
        "video": video_meta,
        "passes": {
            "pass_a_predict": pass_a,
            "pass_b_track": pass_b,
        },
    }

    with result_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info("Saved JSON report to %s", result_path)
    logger.info("Saved run log to %s", log_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
