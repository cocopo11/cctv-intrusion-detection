#!/usr/bin/env python3
"""Single-worker CLI runner that sequentially executes queued drive_review jobs."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
for _p in (str(_REPO_ROOT), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from web.job_store import JobStore, utc_now_iso  # noqa: E402
from yolo_model_registry import (  # noqa: E402
    MODEL_REGISTRY,
    resolve_weights_path,
    verify_pinned_weights,
)


class WorkerLockError(RuntimeError):
    """Raised when another job_worker instance already holds worker.lock."""


def terminate_process_group(proc: subprocess.Popen[Any], grace_s: float = 5.0) -> None:
    """Terminate child process group cleanly with SIGTERM then SIGKILL fallback."""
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
        time.sleep(0.1)

    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=3)
    except Exception:
        pass


def build_drive_review_command(
    *,
    job: dict[str, Any],
    project_root: Path,
    runs_root: Path,
    yolo_python: str,
    inkling_python: str,
    drive_review_script: Path | None = None,
) -> list[str]:
    """Build subprocess command to invoke tools/drive_review.py for a queued job."""
    cfg = json.loads(job["config_json"])
    python3_exe = shutil.which("python3") or sys.executable
    script = drive_review_script or (project_root / "tools" / "drive_review.py")

    cmd = [
        python3_exe,
        str(script),
        "--video",
        str(job["abs_path"]),
        "--out-root",
        str(runs_root),
        "--run-name",
        str(job["run_id"]),
        "--yolo-python",
        yolo_python,
        "--inkling-python",
        inkling_python,
        "--classes",
        str(cfg["classes"]),
        "--conf",
        str(cfg["conf"]),
        "--max-keyframes",
        str(cfg["max_keyframes"]),
    ]
    if cfg.get("weights_relpath"):
        w_path = Path(str(cfg["weights_relpath"]))
        if not w_path.is_absolute():
            w_path = (project_root / w_path).resolve()
        cmd.extend(["--model", str(w_path)])
    if cfg.get("model_id"):
        cmd.extend(["--model-id", str(cfg["model_id"])])
    if cfg.get("model_version"):
        cmd.extend(["--model-version", str(cfg["model_version"])])
    if cfg.get("model_label"):
        cmd.extend(["--model-label", str(cfg["model_label"])])
    if cfg.get("weights_sha256"):
        cmd.extend(["--expected-weights-sha256", str(cfg["weights_sha256"])])
    if cfg.get("skip_inkling"):
        cmd.append("--skip-inkling")
    if cfg.get("dry_run"):
        cmd.append("--dry-run")
    return cmd


class JobWorker:
    """Single-instance sequential background worker for SQLite drive_review jobs."""

    def __init__(
        self,
        store: JobStore,
        yolo_python: str = "~/.venvs/cctv-yolo/bin/python",
        inkling_python: str = "~/.venvs/cctv-inkling/bin/python",
        poll_interval: float = 1.5,
        drive_review_script: Path | None = None,
        command_builder: Callable[[dict[str, Any]], list[str]] | None = None,
    ) -> None:
        self.store = store
        self.yolo_python = yolo_python
        self.inkling_python = inkling_python
        self.poll_interval = max(0.1, float(poll_interval))
        self.drive_review_script = drive_review_script
        self.command_builder = command_builder
        self.lock_path = self.store.jobs_dir / "worker.lock"

        self._stop_event = threading.Event()
        self._active_proc: subprocess.Popen[Any] | None = None
        self._active_job_id: str | None = None
        self._lock_fh: Any = None

    def acquire_lock(self) -> None:
        """Acquire exclusive non-blocking flock on worker.lock."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            raise WorkerLockError(
                f"Another job_worker holds lock: {self.lock_path}"
            ) from exc
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid={os.getpid()} started_at={utc_now_iso()}\n")
        fh.flush()
        self._lock_fh = fh

    def release_lock(self) -> None:
        """Release worker.lock if held."""
        if self._lock_fh is not None:
            try:
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                self._lock_fh.close()
            except OSError:
                pass
            self._lock_fh = None

    def request_stop(self, signum: int | None = None) -> None:
        """Signal loop stop and terminate any active child process group."""
        self._stop_event.set()
        proc = self._active_proc
        if proc is not None:
            terminate_process_group(proc, grace_s=5.0)
        if signum is not None:
            print(f"[worker] Received signal {signum}, shutting down.", flush=True)

    def _run_job(self, job: dict[str, Any]) -> None:
        job_id = str(job["job_id"])
        self._active_job_id = job_id

        log_path = Path(job["log_path"])
        if not log_path.is_absolute():
            log_path = (self.store.project_root / log_path).resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # Verify pinned model weights & SHA-256 before executing (never silently substitute)
        cfg = json.loads(job["config_json"])
        pinned_sha = cfg.get("weights_sha256")
        pinned_rel = cfg.get("weights_relpath")
        pinned_mid = cfg.get("model_id")
        if pinned_mid and pinned_sha:
            reg = self.store.model_registry if self.store.model_registry is not None else MODEL_REGISTRY
            if pinned_mid not in reg:
                err_msg = f"Pinned model_id {pinned_mid!r} is no longer registered."
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(f"# Failed pre-execution model check at {utc_now_iso()}: {err_msg}\n")
                self.store.finish_job(job_id, status="failed", return_code=1, error_message=err_msg)
                self._active_job_id = None
                return
            weights_path = (
                resolve_weights_path(reg[pinned_mid], self.store.project_root)
                if not pinned_rel
                else (
                    Path(pinned_rel).resolve()
                    if Path(pinned_rel).is_absolute()
                    else (self.store.project_root / pinned_rel).resolve()
                )
            )
            ok_hash, _, hash_err = verify_pinned_weights(weights_path, str(pinned_sha))
            if not ok_hash:
                err_msg = hash_err or f"Pinned weights verification failed for {pinned_mid}"
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(f"# Failed pre-execution model check at {utc_now_iso()}: {err_msg}\n")
                self.store.finish_job(job_id, status="failed", return_code=1, error_message=err_msg)
                self._active_job_id = None
                return

        if self.command_builder is not None:
            cmd = self.command_builder(job)
        else:
            cmd = build_drive_review_command(
                job=job,
                project_root=self.store.project_root,
                runs_root=self.store.runs_root,
                yolo_python=self.yolo_python,
                inkling_python=self.inkling_python,
                drive_review_script=self.drive_review_script,
            )

        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"# Worker PID: {os.getpid()}\n")
            lf.write(f"# Started: {utc_now_iso()}\n")
            lf.write(f"# Command: {' '.join(cmd)}\n\n")
            lf.flush()

            proc = subprocess.Popen(
                cmd,
                cwd=str(self.store.project_root),
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self._active_proc = proc
            self.store.set_job_child_pid(job_id, proc.pid)

            try:
                while True:
                    rc = proc.poll()
                    if rc is not None:
                        break
                    if self._stop_event.is_set():
                        terminate_process_group(proc, grace_s=5.0)
                        break
                    time.sleep(0.1)
            finally:
                if proc.poll() is None:
                    terminate_process_group(proc, grace_s=5.0)
                rc_final = proc.poll()
                self._active_proc = None
                self._active_job_id = None

                if self._stop_event.is_set():
                    lf.write(f"\n# Aborted at {utc_now_iso()} (signal)\n")
                    lf.flush()
                    self.store.finish_job(
                        job_id,
                        status="aborted",
                        return_code=rc_final,
                        error_message="Aborted by worker signal",
                    )
                else:
                    if rc_final == 0:
                        status = "succeeded"
                        err = None
                    elif rc_final == 2:
                        status = "partial"
                        err = "Pipeline completed partially (exit code 2)"
                        summary_path = self.store.runs_root / str(job["run_id"]) / "summary.json"
                        if summary_path.is_file():
                            try:
                                sum_doc = json.loads(summary_path.read_text(encoding="utf-8"))
                                ink_step = (sum_doc.get("steps") or {}).get("inkling") or {}
                                if ink_step.get("error"):
                                    err = f"부분 성공: {ink_step['error']}"
                            except Exception:
                                pass
                    else:
                        status = "failed"
                        err = f"Pipeline exited with code {rc_final}"
                    lf.write(f"\n# Finished at {utc_now_iso()} status={status} rc={rc_final}\n")
                    lf.flush()
                    self.store.finish_job(
                        job_id,
                        status=status,
                        return_code=rc_final,
                        error_message=err,
                    )

    def run(self, once: bool = False) -> int:
        """Acquire lock, reconcile interrupted jobs, and process queued jobs."""
        self.acquire_lock()
        try:
            recovered = self.store.reconcile_interrupted_jobs()
            if recovered:
                print(f"[worker] Reconciled interrupted jobs: {recovered}", flush=True)

            while not self._stop_event.is_set():
                job = self.store.claim_next_queued_job()
                if job is None:
                    if once:
                        break
                    self._stop_event.wait(self.poll_interval)
                    continue

                print(
                    f"[worker] Claimed job={job['job_id']} run_id={job['run_id']}",
                    flush=True,
                )
                self._run_job(job)
                if once:
                    # Keep draining or stop after one? With --once, drain or exit when empty:
                    continue
        finally:
            self.release_lock()
        return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the job worker."""
    parser = argparse.ArgumentParser(
        description="Single-worker runner for queued drive review jobs."
    )
    parser.add_argument(
        "--jobs-db",
        default="runs/jobs/jobs.sqlite3",
        help="SQLite jobs database path (default: runs/jobs/jobs.sqlite3)",
    )
    parser.add_argument(
        "--runs-root",
        default="runs/drive_review",
        help="Directory for drive review outputs (default: runs/drive_review)",
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root path (default: .)",
    )
    parser.add_argument(
        "--yolo-python",
        default="~/.venvs/cctv-yolo/bin/python",
        help="Python executable for YOLO venv",
    )
    parser.add_argument(
        "--inkling-python",
        default="~/.venvs/cctv-inkling/bin/python",
        help="Python executable for Inkling venv",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=1.5,
        help="Queue polling interval in seconds (default: 1.5)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process currently queued jobs and exit when queue is empty",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    store = JobStore(
        jobs_db=args.jobs_db,
        runs_root=args.runs_root,
        project_root=args.project_root,
        yolo_python=args.yolo_python,
    )
    worker = JobWorker(
        store=store,
        yolo_python=args.yolo_python,
        inkling_python=args.inkling_python,
        poll_interval=args.poll_interval,
    )

    def _on_signal(signum: int, _frame: Any) -> None:
        worker.request_stop(signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        return worker.run(once=args.once)
    except WorkerLockError as exc:
        print(f"[worker] ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
