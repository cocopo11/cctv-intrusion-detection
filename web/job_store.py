"""Persistent SQLite store for MP4 uploads, analysis job queue, and observed progress."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
for _p in (str(_REPO_ROOT), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline_schema import DEFAULT_CLASSES  # noqa: E402
from yolo_model_registry import (  # noqa: E402
    DEFAULT_MODEL_ID,
    MODEL_REGISTRY,
    inspect_model_entry,
    list_registered_models,
    normalize_canonical_class_names,
)
from web.run_repository import RepositoryError, _validate_single_segment  # noqa: E402

FORBIDDEN_ARBITRARY_MODEL_KEYS = frozenset(
    {"model", "weights", "weights_path", "model_path", "model_url", "weights_url"}
)

JOB_STATUS_LABELS: dict[str, str] = {
    "queued": "대기",
    "running": "실행 중",
    "succeeded": "성공",
    "partial": "부분 성공",
    "failed": "실패",
    "aborted": "중단",
}

ACTIVE_JOB_STATUSES = ("queued", "running")
CHUNK_SIZE_BYTES = 64 * 1024
PROBE_TIMEOUT_S = 30
MAX_LOG_TAIL_LINES = 80


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _sanitize_stem(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    if not cleaned:
        return "video"
    return cleaned[:32]


def _validate_upload_filename(filename: str | None) -> str:
    if not filename or not isinstance(filename, str):
        raise RepositoryError(400, "MISSING_FILE", "Uploaded file is missing")
    if (
        "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or ".." in filename
        or filename in (".", "..")
        or filename.startswith(".")
    ):
        raise RepositoryError(
            400, "INVALID_FILENAME", f"Invalid upload filename: {filename!r}"
        )
    if Path(filename).suffix.lower() != ".mp4":
        raise RepositoryError(
            400,
            "UNSUPPORTED_EXTENSION",
            f"Only .mp4 files are supported, got {Path(filename).suffix or '(none)'}",
        )
    return filename


def default_probe_video(
    video_path: Path, yolo_python: str, project_root: Path
) -> dict[str, Any]:
    """Probe MP4 decodability and metadata via yolo_video_detect.py --probe-only."""
    python_exe = os.path.expanduser(yolo_python)
    script = project_root / "tools" / "yolo_video_detect.py"
    cmd = [python_exe, str(script), "--video", str(video_path), "--probe-only"]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RepositoryError(
            400, "VIDEO_DECODE_FAILED", f"Video probe timed out after {PROBE_TIMEOUT_S}s"
        ) from exc
    except OSError as exc:
        raise RepositoryError(
            500, "PROBE_EXEC_FAILED", f"Failed to execute video probe: {exc}"
        ) from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-300:]
        raise RepositoryError(
            400,
            "VIDEO_DECODE_FAILED",
            f"Video decode probe failed: {detail or f'exit code {proc.returncode}'}",
        )

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RepositoryError(
            400, "VIDEO_DECODE_FAILED", "Video probe produced no metadata output"
        )

    try:
        info = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RepositoryError(
            400, "VIDEO_DECODE_FAILED", f"Invalid probe JSON output: {exc}"
        ) from exc

    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)
    fps = float(info.get("fps") or 0.0)
    frame_count = int(info.get("frame_count") or 0)
    duration_s = float(info.get("duration_s") or 0.0)
    decode_first_ok = bool(info.get("decode_first_ok"))

    if not decode_first_ok or width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
        raise RepositoryError(
            400,
            "VIDEO_DECODE_FAILED",
            "Uploaded MP4 failed frame decode or metadata validation",
        )

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": duration_s,
    }


def validate_job_config(
    raw_config: Any,
    project_root: Path | None = None,
    model_registry: dict[str, dict[str, Any]] | None = None,
    top_level_model_id: Any = None,
) -> tuple[dict[str, Any], str]:
    """Validate and normalize job config dictionary and return (config, config_hash)."""
    if raw_config is None:
        raw_config = {}
    if not isinstance(raw_config, dict):
        raise RepositoryError(
            400, "INVALID_JOB_CONFIG", "config must be a JSON object"
        )

    for bad_key in FORBIDDEN_ARBITRARY_MODEL_KEYS:
        if bad_key in raw_config and raw_config.get(bad_key) is not None:
            raise RepositoryError(
                400,
                "ARBITRARY_MODEL_NOT_ALLOWED",
                f"Arbitrary weights path/URL field {bad_key!r} is not allowed; select a registered model_id.",
            )

    cfg_model_id = raw_config.get("model_id")
    if cfg_model_id is not None and top_level_model_id is not None and cfg_model_id != top_level_model_id:
        raise RepositoryError(
            400,
            "INVALID_MODEL_ID",
            f"Conflicting model_id values: top-level={top_level_model_id!r} vs config.model_id={cfg_model_id!r}",
        )
    chosen_model_id = cfg_model_id if cfg_model_id is not None else top_level_model_id
    if chosen_model_id is None or (isinstance(chosen_model_id, str) and not chosen_model_id.strip()):
        chosen_model_id = DEFAULT_MODEL_ID
    if not isinstance(chosen_model_id, str):
        raise RepositoryError(400, "INVALID_MODEL_ID", "model_id must be a string")
    chosen_model_id = chosen_model_id.strip()

    reg = model_registry if model_registry is not None else MODEL_REGISTRY
    if chosen_model_id not in reg:
        raise RepositoryError(
            400,
            "INVALID_MODEL_ID",
            f"Unregistered model_id: {chosen_model_id!r}. Allowed: {', '.join(sorted(reg.keys()))}",
        )

    root = (project_root or _REPO_ROOT).resolve()
    model_info = inspect_model_entry(chosen_model_id, root, registry=reg)
    if not model_info["available"]:
        raise RepositoryError(
            409,
            model_info["unavailable_reason"] or "MODEL_UNAVAILABLE",
            model_info["unavailable_message"] or f"Selected model {chosen_model_id!r} is unavailable",
        )

    classes = raw_config.get("classes", ",".join(DEFAULT_CLASSES))
    if not isinstance(classes, str) or not classes.strip():
        raise RepositoryError(
            400, "INVALID_JOB_CONFIG", "config.classes must be a non-empty string"
        )
    try:
        canonical_classes = normalize_canonical_class_names(classes)
    except ValueError as exc:
        raise RepositoryError(400, "INVALID_JOB_CONFIG", str(exc)) from exc
    classes_norm = ",".join(canonical_classes)

    conf = raw_config.get("conf", 0.4)
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not (0.0 < float(conf) <= 1.0):
        raise RepositoryError(
            400, "INVALID_JOB_CONFIG", "config.conf must be a number in (0, 1]"
        )

    max_keyframes = raw_config.get("max_keyframes", 5)
    if isinstance(max_keyframes, bool) or not isinstance(max_keyframes, int) or not (1 <= max_keyframes <= 20):
        raise RepositoryError(
            400, "INVALID_JOB_CONFIG", "config.max_keyframes must be an integer in 1..20"
        )

    skip_inkling = raw_config.get("skip_inkling", False)
    if not isinstance(skip_inkling, bool):
        raise RepositoryError(
            400, "INVALID_JOB_CONFIG", "config.skip_inkling must be a boolean"
        )

    dry_run = raw_config.get("dry_run", False)
    if not isinstance(dry_run, bool):
        raise RepositoryError(
            400, "INVALID_JOB_CONFIG", "config.dry_run must be a boolean"
        )

    normalized = {
        "model_id": model_info["model_id"],
        "model_version": model_info["version"],
        "model_label": model_info["label"],
        "model_short_label": model_info["short_label"],
        "model_experimental": model_info["experimental"],
        "weights_relpath": model_info["weights_relpath"],
        "weights_sha256": model_info["actual_sha256"],
        "classes": classes_norm,
        "conf": round(float(conf), 4),
        "max_keyframes": int(max_keyframes),
        "skip_inkling": skip_inkling,
        "dry_run": dry_run,
    }
    config_hash = hashlib.sha256(
        json.dumps(normalized, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return normalized, config_hash


def is_drive_review_pid_alive(pid: int | None, run_id: str) -> bool:
    """Check /proc/<pid>/cmdline for an active drive_review.py process matching run_id."""
    if pid is None or pid <= 0:
        return False
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    if not cmdline_path.is_file():
        return False
    try:
        raw = cmdline_path.read_bytes()
    except OSError:
        return False
    parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
    joined = " ".join(parts)
    return "drive_review.py" in joined and run_id in joined


class JobStore:
    """SQLite-backed store for MP4 uploads and sequential background analysis jobs."""

    def __init__(
        self,
        jobs_db: str | Path = "runs/jobs/jobs.sqlite3",
        uploads_root: str | Path = "runs/uploads",
        runs_root: str | Path = "runs/drive_review",
        project_root: str | Path = ".",
        max_upload_mb: float = 200.0,
        max_video_duration_s: float = 180.0,
        yolo_python: str = "~/.venvs/cctv-yolo/bin/python",
        probe_runner: Callable[[Path, str, Path], dict[str, Any]] | None = None,
        model_registry: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.jobs_db = self._resolve_under_project(jobs_db)
        self.jobs_dir = self.jobs_db.parent
        self.uploads_root = self._resolve_under_project(uploads_root)
        self.runs_root = self._resolve_under_project(runs_root)
        self.max_upload_mb = float(max_upload_mb)
        self.max_video_duration_s = float(max_video_duration_s)
        self.yolo_python = yolo_python
        self._probe_runner = probe_runner or default_probe_video
        self.model_registry = model_registry
        self._init_schema()

    def list_models(self) -> list[dict[str, Any]]:
        """Return registered models with live availability and SHA-256 status."""
        return list_registered_models(self.project_root, registry=self.model_registry)

    def _resolve_under_project(self, target: str | Path) -> Path:
        p = Path(target)
        if not p.is_absolute():
            p = self.project_root / p
        return p.resolve()

    def _path_label(self, path: Path) -> str:
        resolved = path.resolve()
        if resolved.is_relative_to(self.project_root):
            return resolved.relative_to(self.project_root).as_posix()
        return str(resolved)

    def _connect(self) -> sqlite3.Connection:
        self.jobs_db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.jobs_db), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS uploads (
                    upload_id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    abs_path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    fps REAL NOT NULL,
                    frame_count INTEGER NOT NULL,
                    duration_s REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    upload_id TEXT NOT NULL,
                    idempotency_key TEXT UNIQUE,
                    config_json TEXT NOT NULL,
                    config_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    log_path TEXT NOT NULL,
                    child_pid INTEGER,
                    return_code INTEGER,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_upload_cfg ON jobs(upload_id, config_hash);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);"
            )
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def save_upload(self, file_storage: Any) -> dict[str, Any]:
        """Validate, stream, probe, atomically store MP4 upload, and record in SQLite."""
        if file_storage is None:
            raise RepositoryError(400, "MISSING_FILE", "No file part in multipart request")

        original_name = _validate_upload_filename(getattr(file_storage, "filename", None))
        self.uploads_root.mkdir(parents=True, exist_ok=True)

        now = datetime.now(timezone.utc)
        upload_id = f"up_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        part_path = (self.uploads_root / f"{upload_id}.mp4.part").resolve()
        final_path = (self.uploads_root / f"{upload_id}.mp4").resolve()

        max_bytes = int(self.max_upload_mb * 1024 * 1024)
        hasher = hashlib.sha256()
        size_bytes = 0
        stream = getattr(file_storage, "stream", file_storage)

        try:
            with part_path.open("wb") as out_f:
                while True:
                    chunk = stream.read(CHUNK_SIZE_BYTES)
                    if not chunk:
                        break
                    size_bytes += len(chunk)
                    if size_bytes > max_bytes:
                        raise RepositoryError(
                            413,
                            "FILE_TOO_LARGE",
                            f"Uploaded file exceeds max size of {self.max_upload_mb} MiB",
                        )
                    hasher.update(chunk)
                    out_f.write(chunk)

            if size_bytes == 0:
                raise RepositoryError(400, "EMPTY_FILE", "Uploaded MP4 file is empty (0 bytes)")

            video_info = self._probe_runner(part_path, self.yolo_python, self.project_root)
            if video_info["duration_s"] > self.max_video_duration_s:
                raise RepositoryError(
                    400,
                    "VIDEO_TOO_LONG",
                    f"Video duration {video_info['duration_s']}s exceeds limit of {self.max_video_duration_s}s",
                )

            os.replace(part_path, final_path)
        except Exception:
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
            raise

        sha256_hex = hasher.hexdigest()
        created_at = now.isoformat()
        stored_label = self._path_label(final_path)

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                INSERT INTO uploads (
                    upload_id, original_filename, stored_path, abs_path,
                    size_bytes, sha256, width, height, fps, frame_count,
                    duration_s, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    upload_id,
                    original_name,
                    stored_label,
                    str(final_path),
                    size_bytes,
                    sha256_hex,
                    video_info["width"],
                    video_info["height"],
                    video_info["fps"],
                    video_info["frame_count"],
                    video_info["duration_s"],
                    created_at,
                ),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            if final_path.exists():
                try:
                    final_path.unlink()
                except OSError:
                    pass
            raise
        finally:
            conn.close()

        return {
            "upload_id": upload_id,
            "original_filename": original_name,
            "stored_path": stored_label,
            "size_bytes": size_bytes,
            "sha256": sha256_hex,
            "created_at": created_at,
            "video": video_info,
        }

    def create_job(self, payload: Any) -> tuple[dict[str, Any], bool]:
        """Create or deduplicate an analysis job in SQLite."""
        if not isinstance(payload, dict):
            raise RepositoryError(
                400, "INVALID_JSON", "Request body must be a JSON object"
            )

        upload_id = payload.get("upload_id")
        if not isinstance(upload_id, str) or not upload_id.strip():
            raise RepositoryError(
                400, "INVALID_UPLOAD_ID", "upload_id must be a non-empty string"
            )
        _validate_single_segment(upload_id, "upload_id", "INVALID_UPLOAD_ID")

        idempotency_key = payload.get("idempotency_key")
        if idempotency_key is not None:
            if not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 128:
                raise RepositoryError(
                    400,
                    "INVALID_IDEMPOTENCY_KEY",
                    "idempotency_key must be a non-empty string up to 128 chars",
                )
            idempotency_key = idempotency_key.strip()

        for bad_key in FORBIDDEN_ARBITRARY_MODEL_KEYS:
            if bad_key in payload and payload.get(bad_key) is not None:
                raise RepositoryError(
                    400,
                    "ARBITRARY_MODEL_NOT_ALLOWED",
                    f"Arbitrary weights path/URL field {bad_key!r} is not allowed; select a registered model_id.",
                )

        normalized_config, config_hash = validate_job_config(
            payload.get("config"),
            project_root=self.project_root,
            model_registry=self.model_registry,
            top_level_model_id=payload.get("model_id"),
        )

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            upload_row = conn.execute(
                "SELECT * FROM uploads WHERE upload_id = ?", (upload_id,)
            ).fetchone()
            if upload_row is None:
                conn.execute("ROLLBACK;")
                raise RepositoryError(
                    404, "UPLOAD_NOT_FOUND", f"Upload not found: {upload_id}"
                )

            upload_abs = Path(upload_row["abs_path"])
            if not upload_abs.is_file():
                conn.execute("ROLLBACK;")
                raise RepositoryError(
                    404,
                    "UPLOAD_FILE_MISSING",
                    f"Uploaded video file missing on disk: {upload_row['stored_path']}",
                )

            if idempotency_key is not None:
                existing_idem = conn.execute(
                    """
                    SELECT j.*, u.original_filename, u.stored_path, u.abs_path,
                           u.width, u.height, u.fps, u.frame_count, u.duration_s
                    FROM jobs j
                    JOIN uploads u ON j.upload_id = u.upload_id
                    WHERE j.idempotency_key = ?
                    """,
                    (idempotency_key,),
                ).fetchone()
                if existing_idem is not None:
                    if (
                        str(existing_idem["upload_id"]) != upload_id
                        or str(existing_idem["config_hash"]) != config_hash
                    ):
                        conn.execute("ROLLBACK;")
                        raise RepositoryError(
                            409,
                            "IDEMPOTENCY_KEY_CONFLICT",
                            f"idempotency_key {idempotency_key!r} was already used with a different upload, model, or config",
                        )
                    conn.execute("COMMIT;")
                    return self._format_job_row(existing_idem, include_log_tail=False), True

            existing_active = conn.execute(
                """
                SELECT j.*, u.original_filename, u.stored_path, u.abs_path,
                       u.width, u.height, u.fps, u.frame_count, u.duration_s
                FROM jobs j
                JOIN uploads u ON j.upload_id = u.upload_id
                WHERE j.upload_id = ? AND j.config_hash = ? AND j.status IN ('queued', 'running')
                ORDER BY j.created_at DESC, j.rowid DESC
                LIMIT 1
                """,
                (upload_id, config_hash),
            ).fetchone()
            if existing_active is not None:
                conn.execute("COMMIT;")
                return self._format_job_row(existing_active, include_log_tail=False), True

            now = datetime.now(timezone.utc)
            ts_str = now.strftime("%Y%m%d_%H%M%S")
            job_id = f"job_{ts_str}_{uuid.uuid4().hex[:8]}"
            safe_stem = _sanitize_stem(upload_row["original_filename"])
            run_id = f"{ts_str}_{safe_stem}_{job_id[-6:]}"
            log_file = (self.jobs_dir / "logs" / f"{job_id}.log").resolve()
            log_label = self._path_label(log_file)
            created_at = now.isoformat()

            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, upload_id, idempotency_key, config_json, config_hash,
                    status, run_id, log_path, child_pid, return_code,
                    error_message, created_at, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, NULL, NULL, NULL, ?, NULL, NULL)
                """,
                (
                    job_id,
                    upload_id,
                    idempotency_key,
                    json.dumps(normalized_config, ensure_ascii=False),
                    config_hash,
                    run_id,
                    log_label,
                    created_at,
                ),
            )
            inserted = conn.execute(
                """
                SELECT j.*, u.original_filename, u.stored_path, u.abs_path,
                       u.width, u.height, u.fps, u.frame_count, u.duration_s
                FROM jobs j
                JOIN uploads u ON j.upload_id = u.upload_id
                WHERE j.job_id = ?
                """,
                (job_id,),
            ).fetchone()
            conn.execute("COMMIT;")
            assert inserted is not None
            return self._format_job_row(inserted, include_log_tail=False), False
        except RepositoryError:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return newest jobs up to clamped limit."""
        clamped = max(1, min(200, limit))
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT j.*, u.original_filename, u.stored_path, u.abs_path,
                       u.width, u.height, u.fps, u.frame_count, u.duration_s
                FROM jobs j
                JOIN uploads u ON j.upload_id = u.upload_id
                ORDER BY j.created_at DESC, j.rowid DESC
                LIMIT ?
                """,
                (clamped,),
            ).fetchall()
            return [self._format_job_row(r, include_log_tail=False) for r in rows]
        finally:
            conn.close()

    def get_job(self, job_id: str) -> dict[str, Any]:
        """Return single job dict with log_tail (last 80 lines)."""
        _validate_single_segment(job_id, "job_id", "INVALID_JOB_ID")
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT j.*, u.original_filename, u.stored_path, u.abs_path,
                       u.width, u.height, u.fps, u.frame_count, u.duration_s
                FROM jobs j
                JOIN uploads u ON j.upload_id = u.upload_id
                WHERE j.job_id = ?
                """,
                (job_id,),
            ).fetchone()
            if row is None:
                raise RepositoryError(404, "JOB_NOT_FOUND", f"Job not found: {job_id}")
            return self._format_job_row(row, include_log_tail=True)
        finally:
            conn.close()

    def claim_next_queued_job(self) -> dict[str, Any] | None:
        """Atomically claim oldest queued job only if no job is currently running."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            running_cnt = conn.execute(
                "SELECT COUNT(*) AS cnt FROM jobs WHERE status = 'running'"
            ).fetchone()["cnt"]
            if running_cnt > 0:
                conn.execute("COMMIT;")
                return None

            row = conn.execute(
                """
                SELECT j.*, u.original_filename, u.stored_path, u.abs_path,
                       u.width, u.height, u.fps, u.frame_count, u.duration_s
                FROM jobs j
                JOIN uploads u ON j.upload_id = u.upload_id
                WHERE j.status = 'queued'
                ORDER BY j.created_at ASC, j.rowid ASC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                conn.execute("COMMIT;")
                return None

            started_at = utc_now_iso()
            conn.execute(
                "UPDATE jobs SET status = 'running', started_at = ? WHERE job_id = ?",
                (started_at, row["job_id"]),
            )
            claimed = conn.execute(
                """
                SELECT j.*, u.original_filename, u.stored_path, u.abs_path,
                       u.width, u.height, u.fps, u.frame_count, u.duration_s
                FROM jobs j
                JOIN uploads u ON j.upload_id = u.upload_id
                WHERE j.job_id = ?
                """,
                (row["job_id"],),
            ).fetchone()
            conn.execute("COMMIT;")
            return dict(claimed) if claimed is not None else None
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def set_job_child_pid(self, job_id: str, child_pid: int | None) -> None:
        """Persist spawned child PID for running job."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                "UPDATE jobs SET child_pid = ? WHERE job_id = ?",
                (child_pid, job_id),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def finish_job(
        self,
        job_id: str,
        status: str,
        return_code: int | None,
        error_message: str | None = None,
    ) -> None:
        """Finalize job status, return_code, error_message, and finished_at."""
        if status not in JOB_STATUS_LABELS:
            raise ValueError(f"Invalid job status: {status}")
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, child_pid = NULL, return_code = ?,
                    error_message = ?, finished_at = ?
                WHERE job_id = ?
                """,
                (status, return_code, error_message, utc_now_iso(), job_id),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def reconcile_interrupted_jobs(
        self,
        pid_checker: Callable[[int | None, str], bool] | None = None,
    ) -> list[dict[str, Any]]:
        """Recover running jobs whose child process died (never auto-retries)."""
        checker = pid_checker or is_drive_review_pid_alive
        recovered: list[dict[str, Any]] = []

        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            running_rows = conn.execute(
                "SELECT * FROM jobs WHERE status = 'running'"
            ).fetchall()
            for row in running_rows:
                job_id = row["job_id"]
                run_id = row["run_id"]
                pid = row["child_pid"]
                if checker(pid, run_id):
                    continue

                summary_path = self.runs_root / run_id / "summary.json"
                new_status = "aborted"
                new_rc: int | None = None
                err_msg: str | None = "Process interrupted before summary.json completion"

                if summary_path.is_file():
                    try:
                        summary_doc = json.loads(
                            summary_path.read_text(encoding="utf-8")
                        )
                        sum_status = str(summary_doc.get("status") or "")
                        if sum_status == "success":
                            new_status = "succeeded"
                            new_rc = 0
                            err_msg = None
                        elif sum_status == "partial":
                            new_status = "partial"
                            new_rc = 2
                            err_msg = "Recovered partial completion from summary.json"
                        elif sum_status == "failed":
                            new_status = "failed"
                            new_rc = 1
                            err_msg = "Recovered failed status from summary.json"
                    except Exception:
                        pass

                finished_at = utc_now_iso()
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, child_pid = NULL, return_code = ?,
                        error_message = ?, finished_at = ?
                    WHERE job_id = ?
                    """,
                    (new_status, new_rc, err_msg, finished_at, job_id),
                )
                recovered.append(
                    {
                        "job_id": job_id,
                        "run_id": run_id,
                        "previous_pid": pid,
                        "recovered_status": new_status,
                    }
                )
            conn.execute("COMMIT;")
            return recovered
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def _read_log_tail(self, log_label: str, limit: int = MAX_LOG_TAIL_LINES) -> list[str]:
        log_path = self._resolve_under_project(log_label)
        if not log_path.is_file():
            return []
        try:
            with log_path.open("r", encoding="utf-8", errors="replace") as f:
                lines = [ln.rstrip("\r\n") for ln in f]
            return lines[-limit:]
        except OSError:
            return []

    def _build_observed_stage(self, run_id: str, status: str) -> dict[str, Any]:
        run_dir = self.runs_root / run_id
        steps: dict[str, str] = {
            "video_check": "pending",
            "yolo": "pending",
            "inkling": "pending",
            "summary": "pending",
        }

        pipeline_log = run_dir / "logs" / "pipeline.log"
        if pipeline_log.is_file():
            try:
                log_text = pipeline_log.read_text(encoding="utf-8", errors="replace")
            except OSError:
                log_text = ""
            if "[video_check] OK" in log_text:
                steps["video_check"] = "ok"
            elif "[video_check] FAILED" in log_text:
                steps["video_check"] = "failed"

            if "[yolo] OK" in log_text:
                steps["yolo"] = "ok"
            elif "[yolo] FAILED" in log_text:
                steps["yolo"] = "failed"
            elif "[yolo] START" in log_text:
                steps["yolo"] = "running"

            if "[inkling] OK" in log_text:
                steps["inkling"] = "ok"
            elif "[inkling] PARTIAL" in log_text:
                steps["inkling"] = "partial"
            elif "[inkling] FAILED" in log_text:
                steps["inkling"] = "failed"
            elif "[inkling] START" in log_text:
                steps["inkling"] = "running"

        summary_path = run_dir / "summary.json"
        if summary_path.is_file():
            try:
                summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
                steps["summary"] = "ok"
                sum_steps = summary_doc.get("steps") or {}
                for k in ("video_check", "yolo", "inkling"):
                    st = (sum_steps.get(k) or {}).get("status")
                    if st:
                        steps[k] = str(st)
            except Exception:
                pass

        kf_path = run_dir / "keyframes.json"
        inkling_target_frames: int | None = None
        if kf_path.is_file():
            try:
                kf_doc = json.loads(kf_path.read_text(encoding="utf-8"))
                inkling_target_frames = len(kf_doc.get("keyframes") or [])
            except Exception:
                pass

        inkling_dir = run_dir / "inkling"
        inkling_saved_frames = (
            len(list(inkling_dir.glob("kf_*.json"))) if inkling_dir.is_dir() else 0
        )
        inkling_ok_frames: int | None = None
        inkling_retry_recovered_frames: int | None = None
        inkling_failed_frames: int | None = None
        desc_path = inkling_dir / "descriptions.json"
        if desc_path.is_file():
            try:
                desc_doc = json.loads(desc_path.read_text(encoding="utf-8"))
                desc_sum = desc_doc.get("summary")
                if isinstance(desc_sum, dict):
                    inkling_ok_frames = int(desc_sum.get("final_ok_count", 0))
                    inkling_retry_recovered_frames = int(desc_sum.get("retry_recovered_count", 0))
                    inkling_failed_frames = int(desc_sum.get("final_failed_count", 0))
                else:
                    raw_frs = desc_doc.get("frames") or []
                    non_skip = [
                        fr for fr in raw_frs
                        if fr.get("status") != "skipped" and fr.get("parse_status") != "skipped"
                    ]
                    if non_skip:
                        inkling_ok_frames = sum(
                            1
                            for fr in non_skip
                            if fr.get("status") == "ok" and fr.get("parse_status") == "ok" and not fr.get("truncated")
                        )
                        inkling_retry_recovered_frames = 0
                        inkling_failed_frames = len(non_skip) - inkling_ok_frames
            except Exception:
                pass

        if status == "queued":
            summary_text = "대기열에서 실행 순서를 기다리는 중"
        elif status == "aborted":
            summary_text = "실행이 중단됨"
        elif steps["summary"] == "ok":
            if status == "partial" and inkling_failed_frames and inkling_target_frames:
                summary_text = (
                    f"분석 부분 완료 (Inkling 성공 {inkling_ok_frames}/{inkling_target_frames}"
                    f" · 실패 {inkling_failed_frames})"
                )
            elif inkling_retry_recovered_frames:
                summary_text = (
                    f"분석 완료 ({JOB_STATUS_LABELS.get(status, status)}"
                    f" · 재시도 복구 {inkling_retry_recovered_frames}건)"
                )
            else:
                summary_text = f"분석 완료 ({JOB_STATUS_LABELS.get(status, status)})"
        elif steps["inkling"] == "running":
            if inkling_target_frames is not None:
                summary_text = f"Inkling 프레임 설명 생성 중 ({inkling_saved_frames}/{inkling_target_frames}장 저장)"
            else:
                summary_text = f"Inkling 프레임 설명 생성 중 ({inkling_saved_frames}장 저장)"
        elif steps["yolo"] == "running":
            summary_text = "YOLO 탐지·추적 및 대표 프레임 추출 중"
        elif steps["yolo"] == "ok" and steps["inkling"] == "pending":
            summary_text = "YOLO 완료, 다음 단계 준비 중"
        elif steps["video_check"] == "ok":
            summary_text = "영상 확인 완료, YOLO 준비 중"
        elif status == "running":
            summary_text = "파이프라인 시작 중"
        else:
            summary_text = JOB_STATUS_LABELS.get(status, status)

        return {
            "summary_text": summary_text,
            "steps": steps,
            "inkling_saved_frames": inkling_saved_frames,
            "inkling_target_frames": inkling_target_frames,
            "inkling_ok_frames": inkling_ok_frames,
            "inkling_retry_recovered_frames": inkling_retry_recovered_frames,
            "inkling_failed_frames": inkling_failed_frames,
        }

    def _format_job_row(
        self, row: sqlite3.Row, include_log_tail: bool
    ) -> dict[str, Any]:
        run_id = str(row["run_id"])
        status = str(row["status"])
        run_dir = self.runs_root / run_id
        pipeline_log = run_dir / "logs" / "pipeline.log"
        run_available = run_dir.is_dir() and (
            status in ("succeeded", "partial") or (run_dir / "keyframes.json").is_file()
        )
        observed_stage = self._build_observed_stage(run_id, status)

        cfg = json.loads(row["config_json"])
        if cfg.get("model_id"):
            model_block = {
                "model_id": cfg.get("model_id"),
                "version": cfg.get("model_version"),
                "label": cfg.get("model_label") or cfg.get("model_id"),
                "short_label": cfg.get("model_short_label") or cfg.get("model_label") or cfg.get("model_id"),
                "experimental": bool(cfg.get("model_experimental", False)),
                "weights_relpath": cfg.get("weights_relpath"),
                "weights_sha256": cfg.get("weights_sha256"),
                "legacy": False,
            }
        else:
            model_block = {
                "model_id": None,
                "version": None,
                "label": "기본 모델 (이전 작업 기록)",
                "short_label": "기본 모델 (이전 기록)",
                "experimental": False,
                "weights_relpath": None,
                "weights_sha256": None,
                "legacy": True,
            }

        return {
            "job_id": row["job_id"],
            "upload_id": row["upload_id"],
            "original_filename": row["original_filename"],
            "video_path": row["stored_path"],
            "video_info": {
                "width": row["width"],
                "height": row["height"],
                "fps": row["fps"],
                "frame_count": row["frame_count"],
                "duration_s": row["duration_s"],
            },
            "config": cfg,
            "model": model_block,
            "status": status,
            "status_label": JOB_STATUS_LABELS.get(status, status),
            "run_id": run_id,
            "run_available": run_available,
            "log_path": row["log_path"],
            "pipeline_log_path": (
                self._path_label(pipeline_log) if pipeline_log.is_file() else None
            ),
            "error_message": row["error_message"],
            "return_code": row["return_code"],
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "observed_stage": observed_stage,
            "log_tail": (
                self._read_log_tail(row["log_path"]) if include_log_tail else []
            ),
        }
