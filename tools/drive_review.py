#!/usr/bin/env python3
"""End-to-end driving video analysis & review CLI orchestrator.

Standard-library only (runs with system python3 in WSL) and invokes:
  1. YOLO dedicated venv subprocess (detection, tracking, uniform keyframes)
  2. GPU memory release check
  3. Inkling dedicated venv subprocess (single model load, sequential frame review)
  4. Final GPU memory release check & summary.json generation
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from pipeline_schema import (  # noqa: E402
    DEFAULT_CLASSES,
    SCHEMA_VERSION,
    read_json,
    validate_descriptions,
    validate_detections,
    validate_keyframes,
    validate_summary,
    write_json,
)

ACTIVE_PROC: subprocess.Popen[Any] | None = None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def query_nvidia_smi_memory_mib(gpu_index: int = 0) -> float | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return None
        line = proc.stdout.strip().splitlines()[0].strip()
        return float(line)
    except Exception:
        return None


def terminate_process_group(proc: subprocess.Popen[Any], grace_s: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.25)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def wait_for_gpu_release(
    baseline_mib: float | None,
    timeout_s: int,
    margin_mib: float = 512.0,
) -> dict[str, Any]:
    t0 = time.monotonic()
    if baseline_mib is None:
        cur = query_nvidia_smi_memory_mib()
        return {
            "status": "skipped",
            "duration_s": round(time.monotonic() - t0, 3),
            "memory_used_mib": cur,
            "threshold_mib": None,
            "note": "nvidia-smi baseline unavailable",
        }
    threshold = baseline_mib + margin_mib
    cur = query_nvidia_smi_memory_mib()
    while cur is not None and cur > threshold and (time.monotonic() - t0) < timeout_s:
        time.sleep(1.0)
        cur = query_nvidia_smi_memory_mib()
    elapsed = round(time.monotonic() - t0, 3)
    released = cur is not None and cur <= threshold
    return {
        "status": "ok" if released else "failed",
        "duration_s": elapsed,
        "memory_used_mib": cur,
        "threshold_mib": round(threshold, 2),
        "error": None
        if released
        else f"GPU memory ({cur} MiB) did not drop <= {threshold:.1f} MiB within {timeout_s}s",
    }


def log_line(log_path: Path, msg: str) -> None:
    line = f"[{utc_now_iso()}] {msg}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_step_subprocess(
    cmd: list[str],
    log_file: Path,
    timeout_s: int,
    cwd: Path,
) -> tuple[int, float, str | None]:
    global ACTIVE_PROC
    log_file.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    error: str | None = None
    with open(log_file, "w", encoding="utf-8") as lf:
        lf.write(f"# Command: {' '.join(cmd)}\n")
        lf.write(f"# Started: {utc_now_iso()}\n\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        ACTIVE_PROC = proc
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            error = f"Timed out after {timeout_s}s"
            terminate_process_group(proc, grace_s=10.0)
            rc = -1
        finally:
            if proc.poll() is None:
                terminate_process_group(proc, grace_s=10.0)
            ACTIVE_PROC = None
    return rc, round(time.monotonic() - t0, 3), error


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end driving video YOLO + Inkling review pipeline."
    )
    parser.add_argument("--video", required=True, help="Input video file path.")
    parser.add_argument(
        "--out-root",
        default="runs/drive_review",
        help="Root directory for pipeline run outputs (default: runs/drive_review).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional run folder name (default: <YYYYmmdd_HHMMSS>_<video_stem>).",
    )
    parser.add_argument(
        "--yolo-python",
        default="~/.venvs/cctv-yolo/bin/python",
        help="Python executable for YOLO venv.",
    )
    parser.add_argument(
        "--inkling-python",
        default="~/.venvs/cctv-inkling/bin/python",
        help="Python executable for Inkling venv.",
    )
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO weights path.")
    parser.add_argument("--model-id", default=None, help="Optional registered YOLO model ID.")
    parser.add_argument("--model-version", default=None, help="Optional registered YOLO model version.")
    parser.add_argument("--model-label", default=None, help="Optional human-readable YOLO model label.")
    parser.add_argument(
        "--expected-weights-sha256",
        default=None,
        help="Optional expected SHA-256 of --model weights (fails if missing or mismatched).",
    )
    parser.add_argument(
        "--classes",
        default=",".join(DEFAULT_CLASSES),
        help="Comma-separated target classes (names or IDs).",
    )
    parser.add_argument("--conf", type=float, default=0.4, help="YOLO confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.5, help="YOLO NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    parser.add_argument(
        "--max-keyframes",
        type=int,
        default=5,
        help="Maximum uniform keyframes to extract (default: 5).",
    )
    parser.add_argument("--yolo-device", default="0", help="YOLO device (default: 0).")
    parser.add_argument(
        "--inkling-model",
        default="thinkingmachines/Inkling-2-Mini",
        help="Inkling model ID.",
    )
    parser.add_argument(
        "--inkling-max-new-tokens",
        type=int,
        default=768,
        help="Inkling max new tokens per frame on first attempt (default: 768).",
    )
    parser.add_argument(
        "--inkling-max-retries",
        type=int,
        default=1,
        help="Inkling max retries per failed/truncated frame (default: 1).",
    )
    parser.add_argument(
        "--inkling-retry-max-new-tokens",
        type=int,
        default=896,
        help="Inkling max new tokens per frame on retry attempt (default: 896).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=4096,
        help="vLLM max_model_len (default: 4096).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.86,
        help="vLLM gpu_memory_utilization (default: 0.86).",
    )
    parser.add_argument(
        "--reasoning-effort",
        default="none",
        help="Inkling reasoning effort (default: none).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Inkling sampling temperature (default: 0.2).",
    )
    parser.add_argument(
        "--skip-inkling",
        action="store_true",
        help="Skip Inkling stage after YOLO.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="No-GPU connectivity check (YOLO cpu 60 frames + Inkling --dry-run).",
    )
    parser.add_argument(
        "--gpu-release-timeout",
        type=int,
        default=90,
        help="Seconds to wait for GPU memory release between steps (default: 90).",
    )
    parser.add_argument(
        "--step-timeout",
        type=int,
        default=1800,
        help="Per-step subprocess timeout in seconds (default: 1800).",
    )
    return parser.parse_args(argv)


def _signal_handler(signum: int, _frame: Any) -> None:
    if ACTIVE_PROC is not None:
        terminate_process_group(ACTIVE_PROC, grace_s=10.0)
    raise KeyboardInterrupt(f"Received signal {signum}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    repo_root = TOOLS_DIR.parent
    video_path = Path(args.video)
    yolo_python = str(Path(os.path.expanduser(args.yolo_python)))
    inkling_python = str(Path(os.path.expanduser(args.inkling_python)))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = args.run_name if args.run_name else f"{ts}_{video_path.stem}"
    run_dir = (Path(args.out_root) / run_id).resolve()
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    pipeline_log = logs_dir / "pipeline.log"

    started_at = utc_now_iso()
    t_total_start = time.monotonic()

    steps: dict[str, Any] = {
        "video_check": {"status": "skipped", "duration_s": 0.0},
        "yolo": {"status": "skipped", "duration_s": 0.0},
        "gpu_release_after_yolo": {"status": "skipped", "duration_s": 0.0},
        "inkling": {"status": "skipped", "duration_s": 0.0},
        "gpu_release_after_inkling": {"status": "skipped", "duration_s": 0.0},
    }
    video_info: dict[str, Any] = {
        "path": str(video_path),
        "abs_path": str(video_path.resolve()),
    }
    baseline_mib = query_nvidia_smi_memory_mib()
    log_line(pipeline_log, f"Pipeline start run_id={run_id} video={video_path} dry_run={args.dry_run}")
    log_line(pipeline_log, f"GPU baseline memory.used={baseline_mib} MiB")

    run_config = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "started_at": started_at,
        "video": str(video_path),
        "video_abs_path": str(video_path.resolve()),
        "yolo_python": yolo_python,
        "inkling_python": inkling_python,
        "model": args.model,
        "model_id": args.model_id,
        "model_version": args.model_version,
        "model_label": args.model_label,
        "weights_sha256": args.expected_weights_sha256,
        "classes": args.classes,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "max_keyframes": args.max_keyframes,
        "yolo_device": "cpu" if args.dry_run else args.yolo_device,
        "inkling_model": args.inkling_model,
        "inkling_max_new_tokens": args.inkling_max_new_tokens,
        "inkling_max_retries": args.inkling_max_retries,
        "inkling_retry_max_new_tokens": args.inkling_retry_max_new_tokens,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "skip_inkling": args.skip_inkling,
        "dry_run": args.dry_run,
        "gpu_release_timeout": args.gpu_release_timeout,
        "step_timeout": args.step_timeout,
    }
    write_json(run_dir / "run_config.json", run_config)

    try:
        # Step 1: Video check
        t_step = time.monotonic()
        if not video_path.exists() or video_path.stat().st_size <= 0:
            err = f"Input video missing or empty: {video_path}"
            steps["video_check"] = {
                "status": "failed",
                "duration_s": round(time.monotonic() - t_step, 3),
                "error": err,
            }
            log_line(pipeline_log, f"[video_check] FAILED: {err}")
        else:
            probe_cmd = [
                yolo_python,
                str(TOOLS_DIR / "yolo_video_detect.py"),
                "--video",
                str(video_path),
                "--out",
                str(run_dir),
                "--probe-only",
            ]
            probe_proc = subprocess.run(
                probe_cmd,
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=120,
            )
            dur = round(time.monotonic() - t_step, 3)
            if probe_proc.returncode != 0:
                err = (probe_proc.stderr or probe_proc.stdout).strip()[-500:]
                steps["video_check"] = {
                    "status": "failed",
                    "duration_s": dur,
                    "returncode": probe_proc.returncode,
                    "error": err,
                }
                log_line(pipeline_log, f"[video_check] FAILED rc={probe_proc.returncode}: {err}")
            else:
                lines = [ln.strip() for ln in probe_proc.stdout.splitlines() if ln.strip()]
                parsed_video = json.loads(lines[-1])
                video_info = parsed_video
                steps["video_check"] = {
                    "status": "ok",
                    "duration_s": dur,
                    "returncode": 0,
                }
                log_line(
                    pipeline_log,
                    f"[video_check] OK {video_info.get('width')}x{video_info.get('height')} "
                    f"@ {video_info.get('fps')}fps, frames={video_info.get('frame_count')}",
                )

        # Step 2: YOLO subprocess
        if steps["video_check"]["status"] == "ok":
            yolo_cmd = [
                yolo_python,
                str(TOOLS_DIR / "yolo_video_detect.py"),
                "--video",
                str(video_path),
                "--out",
                str(run_dir),
                "--model",
                args.model,
                "--classes",
                args.classes,
                "--conf",
                str(args.conf),
                "--iou",
                str(args.iou),
                "--imgsz",
                str(args.imgsz),
                "--max-keyframes",
                str(args.max_keyframes),
                "--device",
                "cpu" if args.dry_run else str(args.yolo_device),
            ]
            if args.model_id:
                yolo_cmd.extend(["--model-id", str(args.model_id)])
            if args.model_version:
                yolo_cmd.extend(["--model-version", str(args.model_version)])
            if args.model_label:
                yolo_cmd.extend(["--model-label", str(args.model_label)])
            if args.expected_weights_sha256:
                yolo_cmd.extend(["--expected-sha256", str(args.expected_weights_sha256)])
            if args.dry_run:
                yolo_cmd.extend(["--max-frames", "60"])
            log_line(pipeline_log, f"[yolo] START cmd={' '.join(yolo_cmd)}")
            rc, dur, err = run_step_subprocess(
                yolo_cmd, logs_dir / "yolo.log", args.step_timeout, repo_root
            )
            val_errs: list[str] = []
            if rc == 0:
                det_path = run_dir / "detections.json"
                kf_path = run_dir / "keyframes.json"
                if not det_path.exists() or not kf_path.exists():
                    val_errs.append("Missing detections.json or keyframes.json")
                else:
                    val_errs.extend(validate_detections(read_json(det_path)))
                    val_errs.extend(validate_keyframes(read_json(kf_path)))
            if rc == 0 and not val_errs:
                steps["yolo"] = {
                    "status": "ok",
                    "duration_s": dur,
                    "returncode": rc,
                    "log": "logs/yolo.log",
                }
                log_line(pipeline_log, f"[yolo] OK in {dur}s")
            else:
                step_err = err or ("; ".join(val_errs[:5]) if val_errs else f"exit code {rc}")
                steps["yolo"] = {
                    "status": "failed",
                    "duration_s": dur,
                    "returncode": rc,
                    "log": "logs/yolo.log",
                    "error": step_err,
                }
                log_line(pipeline_log, f"[yolo] FAILED rc={rc} in {dur}s: {step_err}")

            # Step 3: GPU release after YOLO
            if args.dry_run or str(args.yolo_device).lower() == "cpu":
                steps["gpu_release_after_yolo"] = {
                    "status": "skipped",
                    "duration_s": 0.0,
                    "memory_used_mib": query_nvidia_smi_memory_mib(),
                    "note": "CPU / dry-run mode",
                }
            else:
                rel = wait_for_gpu_release(baseline_mib, args.gpu_release_timeout)
                steps["gpu_release_after_yolo"] = rel
                log_line(
                    pipeline_log,
                    f"[gpu_release_after_yolo] status={rel['status']} "
                    f"mem={rel.get('memory_used_mib')} MiB in {rel['duration_s']}s",
                )

        # Step 4: Inkling subprocess
        if steps["yolo"]["status"] == "ok" and not args.skip_inkling:
            inkling_out = run_dir / "inkling"
            inkling_cmd = [
                inkling_python,
                str(TOOLS_DIR / "inkling_frames_describe.py"),
                "--keyframes",
                str(run_dir / "keyframes.json"),
                "--out",
                str(inkling_out),
                "--model",
                args.inkling_model,
                "--max-new-tokens",
                str(args.inkling_max_new_tokens),
                "--max-retries",
                str(args.inkling_max_retries),
                "--retry-max-new-tokens",
                str(args.inkling_retry_max_new_tokens),
                "--max-model-len",
                str(args.max_model_len),
                "--gpu-memory-utilization",
                str(args.gpu_memory_utilization),
                "--reasoning-effort",
                args.reasoning_effort,
                "--temperature",
                str(args.temperature),
            ]
            if args.dry_run:
                inkling_cmd.append("--dry-run")
            log_line(pipeline_log, f"[inkling] START cmd={' '.join(inkling_cmd)}")
            rc, dur, err = run_step_subprocess(
                inkling_cmd, logs_dir / "inkling.log", args.step_timeout, repo_root
            )
            val_errs = []
            desc_path = inkling_out / "descriptions.json"
            desc_step_doc = None
            if desc_path.exists():
                desc_step_doc = read_json(desc_path)
                val_errs.extend(validate_descriptions(desc_step_doc))
            else:
                val_errs.append("Missing inkling/descriptions.json")

            desc_summary = desc_step_doc.get("summary") if isinstance(desc_step_doc, dict) else None
            if isinstance(desc_summary, dict):
                total_fr = int(desc_summary.get("total_frames", 0))
                first_ok = int(desc_summary.get("first_attempt_ok_count", 0))
                retry_ok = int(desc_summary.get("retry_recovered_count", 0))
                final_ok = int(desc_summary.get("final_ok_count", 0))
                final_failed = int(desc_summary.get("final_failed_count", 0))
                skipped_fr = int(desc_summary.get("skipped_count", 0))
            elif isinstance(desc_step_doc, dict):
                raw_frs = desc_step_doc.get("frames") or []
                total_fr = len(raw_frs)
                skipped_fr = sum(1 for fr in raw_frs if fr.get("status") == "skipped" or fr.get("parse_status") == "skipped")
                final_ok = sum(
                    1
                    for fr in raw_frs
                    if fr.get("status") == "ok" and fr.get("parse_status") == "ok" and not fr.get("truncated")
                )
                first_ok = final_ok
                retry_ok = 0
                final_failed = max(0, total_fr - final_ok - skipped_fr)
            else:
                total_fr = first_ok = retry_ok = final_ok = final_failed = skipped_fr = 0

            if rc == 0 and not val_errs and final_failed == 0:
                steps["inkling"] = {
                    "status": "ok",
                    "duration_s": dur,
                    "returncode": rc,
                    "log": "logs/inkling.log",
                    "first_attempt_ok": first_ok,
                    "retry_recovered": retry_ok,
                    "final_failed": 0,
                }
                log_line(
                    pipeline_log,
                    f"[inkling] OK in {dur}s (first_ok={first_ok}, retry_recovered={retry_ok}, skipped={skipped_fr})",
                )
            elif not val_errs and desc_step_doc is not None and final_ok > 0 and final_failed > 0:
                partial_err = (
                    f"Inkling 설명 일부 실패 (성공 {final_ok}/{total_fr}, "
                    f"재시도 복구 {retry_ok}, 최종 실패 {final_failed}/{total_fr})"
                )
                steps["inkling"] = {
                    "status": "partial",
                    "duration_s": dur,
                    "returncode": rc,
                    "log": "logs/inkling.log",
                    "first_attempt_ok": first_ok,
                    "retry_recovered": retry_ok,
                    "final_failed": final_failed,
                    "error": partial_err,
                }
                log_line(
                    pipeline_log,
                    f"[inkling] PARTIAL rc={rc} in {dur}s: ok={final_ok}/{total_fr} failed={final_failed}/{total_fr}",
                )
            else:
                step_err = err or ("; ".join(val_errs[:5]) if val_errs else (
                    f"Inkling 설명 최종 실패 ({final_failed}/{total_fr})" if final_failed > 0 else f"exit code {rc}"
                ))
                steps["inkling"] = {
                    "status": "failed",
                    "duration_s": dur,
                    "returncode": rc,
                    "log": "logs/inkling.log",
                    "first_attempt_ok": first_ok,
                    "retry_recovered": retry_ok,
                    "final_failed": final_failed,
                    "error": step_err,
                }
                log_line(pipeline_log, f"[inkling] FAILED rc={rc} in {dur}s: {step_err}")

            # Step 6: GPU release after Inkling
            if args.dry_run:
                steps["gpu_release_after_inkling"] = {
                    "status": "skipped",
                    "duration_s": 0.0,
                    "memory_used_mib": query_nvidia_smi_memory_mib(),
                    "note": "dry-run mode",
                }
            else:
                rel2 = wait_for_gpu_release(baseline_mib, args.gpu_release_timeout)
                steps["gpu_release_after_inkling"] = rel2
                log_line(
                    pipeline_log,
                    f"[gpu_release_after_inkling] status={rel2['status']} "
                    f"mem={rel2.get('memory_used_mib')} MiB in {rel2['duration_s']}s",
                )
        elif args.skip_inkling:
            steps["inkling"] = {"status": "skipped", "duration_s": 0.0, "note": "--skip-inkling"}
            steps["gpu_release_after_inkling"] = {"status": "skipped", "duration_s": 0.0}
    finally:
        if ACTIVE_PROC is not None:
            terminate_process_group(ACTIVE_PROC, grace_s=10.0)

    # Aggregate child JSON metrics
    det_data = read_json(run_dir / "detections.json") if (run_dir / "detections.json").exists() else None
    desc_data = (
        read_json(run_dir / "inkling" / "descriptions.json")
        if (run_dir / "inkling" / "descriptions.json").exists()
        else None
    )

    yolo_ok = steps["yolo"]["status"] == "ok"
    inkling_ok = steps["inkling"]["status"] == "ok"
    if yolo_ok and (inkling_ok or args.skip_inkling):
        overall_status = "success"
    elif yolo_ok:
        overall_status = "partial"
    else:
        overall_status = "failed"

    finished_at = utc_now_iso()
    total_s = round(time.monotonic() - t_total_start, 3)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "started_at": started_at,
        "finished_at": finished_at,
        "status": overall_status,
        "input": {
            "video": video_info,
        },
        "config": run_config,
        "steps": steps,
        "outputs": {
            "run_config": "run_config.json",
            "detections": "detections.json" if (run_dir / "detections.json").exists() else None,
            "keyframes": "keyframes.json" if (run_dir / "keyframes.json").exists() else None,
            "inkling_descriptions": "inkling/descriptions.json"
            if (run_dir / "inkling" / "descriptions.json").exists()
            else None,
            "logs": [
                p
                for p in ("logs/pipeline.log", "logs/yolo.log", "logs/inkling.log")
                if (run_dir / p).exists()
            ],
        },
        "timing": {
            "total_s": total_s,
            "yolo_model_load_s": det_data["timing"]["model_load_s"] if det_data else None,
            "yolo_inference_s": det_data["timing"]["inference_s"] if det_data else None,
            "yolo_step_s": steps["yolo"]["duration_s"],
            "inkling_model_load_s": desc_data["model_load_s"] if desc_data else None,
            "inkling_inference_s": desc_data["total_inference_s"] if desc_data else None,
            "inkling_step_s": steps["inkling"]["duration_s"],
        },
        "gpu": {
            "baseline_mib": baseline_mib,
            "yolo_peak_mib": det_data["gpu"]["nvidia_smi_peak_mib"] if det_data else None,
            "inkling_peak_mib": desc_data["gpu"]["nvidia_smi_peak_mib"] if desc_data else None,
            "after_yolo_mib": steps["gpu_release_after_yolo"].get("memory_used_mib"),
            "after_inkling_mib": steps["gpu_release_after_inkling"].get("memory_used_mib"),
        },
    }

    summary_errors = validate_summary(summary)
    if summary_errors:
        log_line(pipeline_log, f"[summary] validation warnings: {summary_errors}")
    write_json(run_dir / "summary.json", summary)
    log_line(pipeline_log, f"Pipeline finished status={overall_status} total_s={total_s}s")

    if overall_status == "success":
        return 0
    if overall_status == "partial":
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
