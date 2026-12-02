"""Thread-safe atomic JSON store for per-frame user review statuses and memos."""

from __future__ import annotations

import re
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
for _p in (str(_REPO_ROOT), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline_schema import SCHEMA_VERSION, read_json, write_json  # noqa: E402
from web.run_repository import RepositoryError, _validate_single_segment  # noqa: E402

ALLOWED_REVIEW_STATUSES = ("unreviewed", "reviewed", "needs_fix", "on_hold")
MAX_MEMO_LENGTH = 4000


def parse_frame_index(raw_value: str) -> int:
    """Parse non-negative integer frame_index or raise 400 INVALID_FRAME_INDEX."""
    if not re.fullmatch(r"\d+", raw_value):
        raise RepositoryError(
            400,
            "INVALID_FRAME_INDEX",
            f"frame_index must be a non-negative integer, got {raw_value!r}",
        )
    return int(raw_value)


def validate_review_payload(payload: Any) -> tuple[str, str]:
    """Validate PUT review JSON body and return normalized (status, memo)."""
    if not isinstance(payload, dict):
        raise RepositoryError(
            400, "INVALID_JSON", "Request body must be a JSON object"
        )

    status = payload.get("status")
    if not isinstance(status, str) or status not in ALLOWED_REVIEW_STATUSES:
        raise RepositoryError(
            400,
            "INVALID_REVIEW_STATUS",
            f"status must be one of {list(ALLOWED_REVIEW_STATUSES)}",
        )

    if "memo" not in payload:
        memo = ""
    else:
        raw_memo = payload["memo"]
        if not isinstance(raw_memo, str):
            raise RepositoryError(
                400, "INVALID_REVIEW_MEMO", "memo must be a string"
            )
        memo = raw_memo.replace("\r\n", "\n")
        if len(memo) > MAX_MEMO_LENGTH:
            raise RepositoryError(
                400,
                "MEMO_TOO_LONG",
                f"memo exceeds maximum length of {MAX_MEMO_LENGTH} characters",
            )

    return status, memo


class ReviewStore:
    """Persistent store under <reviews_root>/<run_id>.json separate from runs/drive_review."""

    def __init__(
        self,
        reviews_root: str | Path = "runs/user_reviews",
        project_root: str | Path = ".",
    ) -> None:
        self.project_root = Path(project_root).resolve()
        reviews_path = Path(reviews_root)
        if not reviews_path.is_absolute():
            reviews_path = self.project_root / reviews_path
        self.reviews_root = reviews_path.resolve()
        self._lock = threading.Lock()

    def _storage_path(self, run_id: str) -> Path:
        _validate_single_segment(run_id, "run_id", "INVALID_RUN_ID")
        target = (self.reviews_root / f"{run_id}.json").resolve()
        if target.parent != self.reviews_root:
            raise RepositoryError(400, "INVALID_RUN_ID", f"Invalid run_id: {run_id!r}")
        return target

    def storage_file_label(self, run_id: str) -> str:
        """Return project-relative path if inside project_root, else full path."""
        target = self._storage_path(run_id)
        if target.is_relative_to(self.project_root):
            return target.relative_to(self.project_root).as_posix()
        return str(target)

    def _read_doc_unlocked(self, run_id: str) -> dict[str, Any]:
        target = self._storage_path(run_id)
        if not target.is_file():
            return {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "updated_at": None,
                "frames": {},
            }
        try:
            doc = read_json(target)
        except Exception as exc:
            raise RepositoryError(
                500,
                "REVIEW_STORE_CORRUPT",
                f"Failed to read review file for {run_id}: {exc}",
            ) from exc
        if not isinstance(doc, dict):
            raise RepositoryError(
                500,
                "REVIEW_STORE_CORRUPT",
                f"Corrupt review file structure for {run_id}",
            )
        return doc

    def _compute_progress_from_doc(
        self, keyframes: list[dict[str, Any]], doc: dict[str, Any]
    ) -> dict[str, Any]:
        frames_map = doc.get("frames")
        if not isinstance(frames_map, dict):
            frames_map = {}

        counts = {status: 0 for status in ALLOWED_REVIEW_STATUSES}
        for kf in keyframes:
            fidx_key = str(int(kf["frame_index"]))
            entry = frames_map.get(fidx_key)
            status = entry.get("status") if isinstance(entry, dict) else "unreviewed"
            if status not in counts:
                status = "unreviewed"
            counts[status] += 1

        total = len(keyframes)
        decided = total - counts["unreviewed"]
        progress_pct = round(decided * 100.0 / total, 1) if total > 0 else 0.0
        completed_count = counts["reviewed"]
        completed_pct = round(completed_count * 100.0 / total, 1) if total > 0 else 0.0
        return {
            "total_keyframes": total,
            "decided_count": decided,
            "progress_pct": progress_pct,
            "status_input_count": decided,
            "status_input_pct": progress_pct,
            "completed_count": completed_count,
            "completed_pct": completed_pct,
            "counts": counts,
        }

    def _merge_item(
        self, run_id: str, keyframe: dict[str, Any], frames_map: dict[str, Any]
    ) -> dict[str, Any]:
        fidx = int(keyframe["frame_index"])
        entry = frames_map.get(str(fidx))
        if isinstance(entry, dict):
            status = entry.get("status", "unreviewed")
            if status not in ALLOWED_REVIEW_STATUSES:
                status = "unreviewed"
            memo = entry.get("memo", "")
            if not isinstance(memo, str):
                memo = ""
            updated_at = entry.get("updated_at")
            saved = True
        else:
            status = "unreviewed"
            memo = ""
            updated_at = None
            saved = False

        return {
            "run_id": run_id,
            "keyframe_index": int(keyframe["index"]),
            "frame_index": fidx,
            "time_s": keyframe.get("time_s"),
            "status": status,
            "memo": memo,
            "updated_at": updated_at,
            "saved": saved,
        }

    def compute_progress(
        self, run_id: str, keyframes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Compute keyframe review progress for a run."""
        with self._lock:
            doc = self._read_doc_unlocked(run_id)
            return self._compute_progress_from_doc(keyframes, doc)

    def list_run_reviews(
        self, run_id: str, keyframes: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Return merged review items and progress ordered by keyframes."""
        with self._lock:
            doc = self._read_doc_unlocked(run_id)
            frames_map = doc.get("frames")
            if not isinstance(frames_map, dict):
                frames_map = {}
            items = [self._merge_item(run_id, kf, frames_map) for kf in keyframes]
            progress = self._compute_progress_from_doc(keyframes, doc)
            return {
                "run_id": run_id,
                "available": True,
                "storage_file": self.storage_file_label(run_id),
                "progress": progress,
                "items": items,
            }

    def get_frame_review(
        self, run_id: str, keyframe: dict[str, Any]
    ) -> dict[str, Any]:
        """Return merged review record for a single keyframe."""
        with self._lock:
            doc = self._read_doc_unlocked(run_id)
            frames_map = doc.get("frames")
            if not isinstance(frames_map, dict):
                frames_map = {}
            return self._merge_item(run_id, keyframe, frames_map)

    def upsert_frame_review(
        self,
        run_id: str,
        keyframe: dict[str, Any],
        keyframes: list[dict[str, Any]],
        status: str,
        memo: str,
    ) -> dict[str, Any]:
        """Persist review status and memo atomically and return updated item + progress."""
        if status not in ALLOWED_REVIEW_STATUSES:
            raise RepositoryError(
                400,
                "INVALID_REVIEW_STATUS",
                f"status must be one of {list(ALLOWED_REVIEW_STATUSES)}",
            )

        with self._lock:
            doc = self._read_doc_unlocked(run_id)
            now_iso = datetime.now(timezone.utc).isoformat()
            fidx = int(keyframe["frame_index"])

            frames_map = doc.get("frames")
            if not isinstance(frames_map, dict):
                frames_map = {}
                doc["frames"] = frames_map

            frames_map[str(fidx)] = {
                "run_id": run_id,
                "frame_index": fidx,
                "status": status,
                "memo": memo,
                "updated_at": now_iso,
            }
            doc["schema_version"] = SCHEMA_VERSION
            doc["run_id"] = run_id
            doc["updated_at"] = now_iso

            write_json(self._storage_path(run_id), doc)
            progress = self._compute_progress_from_doc(keyframes, doc)
            item = self._merge_item(run_id, keyframe, frames_map)
            return {"item": item, "progress": progress}
