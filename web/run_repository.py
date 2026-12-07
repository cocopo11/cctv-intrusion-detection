"""Read-only repository for drive review run artifacts, caching, and path security."""

from __future__ import annotations

import json
import statistics
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
for _p in (str(_REPO_ROOT), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline_schema import (  # noqa: E402
    validate_descriptions,
    validate_detections,
    validate_keyframes,
    validate_summary,
)

ALLOWED_LOG_NAMES = frozenset({"pipeline", "yolo", "inkling"})
ALLOWED_MEDIA_KINDS = frozenset({"raw", "review"})


class RepositoryError(Exception):
    """Domain error carrying HTTP status code and structured error code."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class JsonFileCache:
    """Thread-safe in-memory JSON and derived-data cache keyed by (path, mtime_ns, size)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._json_cache: dict[str, tuple[int, int, Any]] = {}
        self._derived_cache: dict[tuple[str, str], tuple[int, int, Any]] = {}

    def load_json(self, path: Path) -> tuple[Any, tuple[int, int]]:
        """Load JSON from disk using (path, mtime_ns, size) cache."""
        resolved = path.resolve()
        key = str(resolved)
        stat = resolved.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)

        with self._lock:
            cached = self._json_cache.get(key)
            if cached is not None and (cached[0], cached[1]) == stamp:
                return cached[2], stamp

        with resolved.open("r", encoding="utf-8") as f:
            parsed = json.load(f)

        with self._lock:
            self._json_cache[key] = (stamp[0], stamp[1], parsed)
        return parsed, stamp

    def get_derived(
        self, path: Path, kind: str, stamp: tuple[int, int]
    ) -> Any | None:
        """Retrieve cached derived computation if file stamp still matches."""
        key = (str(path.resolve()), kind)
        with self._lock:
            entry = self._derived_cache.get(key)
            if entry is not None and (entry[0], entry[1]) == stamp:
                return entry[2]
        return None

    def set_derived(
        self, path: Path, kind: str, stamp: tuple[int, int], value: Any
    ) -> None:
        """Store derived computation keyed by (resolved_path, kind) and file stamp."""
        key = (str(path.resolve()), kind)
        with self._lock:
            self._derived_cache[key] = (stamp[0], stamp[1], value)


def _validate_single_segment(value: str, label: str, code: str) -> None:
    if (
        not value
        or value in (".", "..")
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or ".." in value
    ):
        raise RepositoryError(400, code, f"Invalid {label}: {value!r}")


class RunRepository:
    """Read-only accessor for runs under runs_root with strict path validation."""

    def __init__(self, runs_root: str | Path, project_root: str | Path = ".") -> None:
        self.project_root = Path(project_root).resolve()
        runs_path = Path(runs_root)
        if not runs_path.is_absolute():
            runs_path = self.project_root / runs_path
        self.runs_root = runs_path.resolve()
        self.cache = JsonFileCache()

    def resolve_run_dir(self, run_id: str) -> Path:
        """Validate run_id and return resolved run directory."""
        _validate_single_segment(run_id, "run_id", "INVALID_RUN_ID")
        candidate = (self.runs_root / run_id).resolve()
        if candidate.parent != self.runs_root:
            raise RepositoryError(400, "INVALID_RUN_ID", f"Invalid run_id: {run_id!r}")
        if not candidate.is_dir():
            raise RepositoryError(404, "RUN_NOT_FOUND", f"Run not found: {run_id}")
        return candidate

    def _try_load_json(
        self, path: Path, warnings: list[str], label: str
    ) -> tuple[Any | None, tuple[int, int] | None]:
        if not path.is_file():
            return None, None
        try:
            data, stamp = self.cache.load_json(path)
            return data, stamp
        except Exception as exc:
            warnings.append(f"Failed to load {label}: {exc}")
            return None, None

    def _load_required_json(
        self, path: Path, artifact_name: str
    ) -> tuple[Any, tuple[int, int]]:
        if not path.is_file():
            raise RepositoryError(
                404, "ARTIFACT_MISSING", f"Required artifact missing: {artifact_name}"
            )
        try:
            return self.cache.load_json(path)
        except Exception as exc:
            raise RepositoryError(
                500, "ARTIFACT_CORRUPT", f"Failed to parse {artifact_name}: {exc}"
            ) from exc

    def _resolve_video_path(
        self,
        summary: dict[str, Any] | None,
        run_config: dict[str, Any] | None,
        detections: dict[str, Any] | None = None,
        keyframes: dict[str, Any] | None = None,
    ) -> tuple[str | None, str | None, Path | None, bool]:
        """Extract video paths and safely resolve against project_root.

        Returns (rel_or_recorded_path, recorded_abs_path, resolved_file_or_None, forbidden_flag).
        """
        rel_path: str | None = None
        abs_path: str | None = None

        if isinstance(summary, dict):
            vid = summary.get("input", {}).get("video")
            if isinstance(vid, dict):
                rel_path = vid.get("path") or rel_path
                abs_path = vid.get("abs_path") or abs_path

        if isinstance(run_config, dict):
            rel_path = rel_path or run_config.get("video")
            abs_path = abs_path or run_config.get("video_abs_path")

        for doc in (detections, keyframes):
            if isinstance(doc, dict) and isinstance(doc.get("video"), dict):
                vid = doc["video"]
                rel_path = rel_path or vid.get("path")
                abs_path = abs_path or vid.get("abs_path")

        candidates: list[Path] = []
        if rel_path:
            p = Path(rel_path)
            candidates.append(p.resolve() if p.is_absolute() else (self.project_root / p).resolve())
        if abs_path:
            p_abs = Path(abs_path)
            if p_abs.is_absolute():
                candidates.append(p_abs.resolve())

        if not candidates:
            return rel_path, abs_path, None, False

        for cand in candidates:
            if not cand.is_relative_to(self.project_root):
                return rel_path, abs_path, None, True

        for cand in candidates:
            if cand.is_file():
                return rel_path, abs_path, cand, False

        return rel_path, abs_path, None, False

    def _compute_stats_and_tracks(
        self, det_path: Path, detections: dict[str, Any], stamp: tuple[int, int]
    ) -> dict[str, Any]:
        cached = self.cache.get_derived(det_path, "stats_and_tracks", stamp)
        if cached is not None:
            return cached

        frames = detections.get("frames") or []
        model_classes = detections.get("model", {}).get("classes") or {}
        known_class_names = [str(v) for v in model_classes.values()]

        class_detections: Counter[str] = Counter()
        class_ids_seen: dict[str, set[int]] = defaultdict(set)
        track_class_counts: dict[int, Counter[str]] = defaultdict(Counter)
        track_first_frame: dict[int, int] = {}
        track_last_frame: dict[int, int] = {}
        track_first_time: dict[int, float] = {}
        track_last_time: dict[int, float] = {}
        track_frames_seen: dict[int, set[int]] = defaultdict(set)
        track_det_counts: Counter[int] = Counter()
        track_max_conf: dict[int, float] = {}

        frames_with_detections = 0
        total_detections = 0
        detections_without_track_id = 0
        frame_map: dict[int, dict[str, Any]] = {}
        counts_series: list[int] = []
        track_counts_series: list[int] = []

        for fr in frames:
            fidx = int(fr.get("frame_index", 0))
            ftime = float(fr.get("time_s", 0.0))
            dets = fr.get("detections") or []
            frame_map[fidx] = fr
            det_count = len(dets)
            counts_series.append(det_count)

            if det_count > 0:
                frames_with_detections += 1
                total_detections += det_count

            frame_tids: set[int] = set()
            for d in dets:
                cname = str(d.get("class_name", "unknown"))
                conf = float(d.get("confidence", 0.0))
                tid = d.get("track_id")
                class_detections[cname] += 1

                if tid is None:
                    detections_without_track_id += 1
                    continue

                tid_int = int(tid)
                frame_tids.add(tid_int)
                class_ids_seen[cname].add(tid_int)
                track_class_counts[tid_int][cname] += 1
                track_frames_seen[tid_int].add(fidx)
                track_det_counts[tid_int] += 1

                if tid_int not in track_first_frame or fidx < track_first_frame[tid_int]:
                    track_first_frame[tid_int] = fidx
                    track_first_time[tid_int] = ftime
                if tid_int not in track_last_frame or fidx > track_last_frame[tid_int]:
                    track_last_frame[tid_int] = fidx
                    track_last_time[tid_int] = ftime
                if tid_int not in track_max_conf or conf > track_max_conf[tid_int]:
                    track_max_conf[tid_int] = conf

            track_counts_series.append(len(frame_tids))

        majority_class_counts: Counter[str] = Counter()
        multi_class_ids: list[dict[str, Any]] = []
        tracks_list: list[dict[str, Any]] = []
        track_lengths: list[int] = []

        for tid_int in sorted(track_frames_seen):
            counts = track_class_counts[tid_int]
            # Deterministic tie-break: highest count, then alphabetical class name.
            majority_cls = sorted(
                counts.items(), key=lambda kv: (-kv[1], kv[0])
            )[0][0]
            majority_class_counts[majority_cls] += 1

            classes_dict = {
                cls_name: cnt
                for cls_name, cnt in sorted(
                    counts.items(), key=lambda kv: (-kv[1], kv[0])
                )
            }
            is_multi = len(counts) > 1
            frames_seen_cnt = len(track_frames_seen[tid_int])
            track_lengths.append(frames_seen_cnt)
            first_f = track_first_frame[tid_int]
            last_f = track_last_frame[tid_int]

            if is_multi:
                multi_class_ids.append(
                    {
                        "track_id": tid_int,
                        "classes": classes_dict,
                        "first_frame": first_f,
                        "last_frame": last_f,
                        "frames_seen": frames_seen_cnt,
                    }
                )

            tracks_list.append(
                {
                    "track_id": tid_int,
                    "classes": classes_dict,
                    "majority_class": majority_cls,
                    "multi_class": is_multi,
                    "first_frame": first_f,
                    "last_frame": last_f,
                    "first_time_s": round(track_first_time[tid_int], 3),
                    "last_time_s": round(track_last_time[tid_int], 3),
                    "frames_seen": frames_seen_cnt,
                    "detections_count": track_det_counts[tid_int],
                    "max_conf": round(track_max_conf[tid_int], 4),
                }
            )

        all_classes = set(known_class_names) | set(class_detections.keys())
        per_class_list = [
            {
                "class": cls_name,
                "detections": int(class_detections.get(cls_name, 0)),
                "ids_seen_as_class": len(class_ids_seen.get(cls_name, set())),
                "majority_id_count": int(majority_class_counts.get(cls_name, 0)),
            }
            for cls_name in sorted(
                all_classes,
                key=lambda c: (-class_detections.get(c, 0), c),
            )
        ]

        if track_lengths:
            track_length_summary = {
                "min": min(track_lengths),
                "median": float(statistics.median(track_lengths)),
                "max": max(track_lengths),
            }
            short_tracks_le_5 = sum(1 for length in track_lengths if length <= 5)
        else:
            track_length_summary = {"min": 0, "median": 0.0, "max": 0}
            short_tracks_le_5 = 0

        stats_view = {
            "tracker_unique_ids": len(track_frames_seen),
            "per_class": per_class_list,
            "class_id_sum": sum(item["ids_seen_as_class"] for item in per_class_list),
            "multi_class_id_count": len(multi_class_ids),
            "multi_class_ids": multi_class_ids,
            "majority_class_counts": {
                k: int(v)
                for k, v in sorted(
                    majority_class_counts.items(), key=lambda kv: (-kv[1], kv[0])
                )
            },
            "short_tracks_le_5": short_tracks_le_5,
            "track_length": track_length_summary,
            "detections_without_track_id": detections_without_track_id,
            "frames_processed": len(frames),
            "frames_with_detections": frames_with_detections,
            "total_detections": total_detections,
        }

        fps = float(detections.get("video", {}).get("fps") or 0.0)
        timeline = {
            "fps": fps,
            "frame_count": len(frames),
            "counts": counts_series,
            "track_counts": track_counts_series,
        }

        bundle = {
            "stats_view": stats_view,
            "timeline": timeline,
            "tracks": tracks_list,
            "frame_map": frame_map,
        }
        self.cache.set_derived(det_path, "stats_and_tracks", stamp, bundle)
        return bundle

    def list_runs(
        self, review_store: Any = None
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """List run directories directly under runs_root sorted newest first."""
        warnings: list[str] = []
        if not self.runs_root.exists():
            warnings.append(f"Runs root directory does not exist: {self.runs_root}")
            return [], warnings

        entries: list[dict[str, Any]] = []
        for child in self.runs_root.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue

            run_id = child.name
            summary, _ = self._try_load_json(
                child / "summary.json", warnings, f"{run_id}/summary.json"
            )
            run_config, _ = self._try_load_json(
                child / "run_config.json", warnings, f"{run_id}/run_config.json"
            )

            det_path = child / "detections.json"
            kf_path = child / "keyframes.json"
            desc_path = child / "inkling" / "descriptions.json"
            has_detections = det_path.is_file()
            has_keyframes = kf_path.is_file()
            has_descriptions = desc_path.is_file()

            status = (
                str(summary.get("status"))
                if isinstance(summary, dict) and summary.get("status")
                else "incomplete"
            )
            dry_run = bool(
                (summary or {}).get("config", {}).get("dry_run")
                if isinstance(summary, dict)
                else (run_config or {}).get("dry_run", False)
            )
            started_at = (
                summary.get("started_at")
                if isinstance(summary, dict)
                else None
            ) or (run_config.get("started_at") if isinstance(run_config, dict) else None)
            finished_at = (
                summary.get("finished_at") if isinstance(summary, dict) else None
            )

            video_path = None
            if isinstance(summary, dict):
                video_path = summary.get("input", {}).get("video", {}).get("path")
            if not video_path and isinstance(run_config, dict):
                video_path = run_config.get("video")
            video_name = Path(video_path).name if video_path else None
            total_s = (
                summary.get("timing", {}).get("total_s")
                if isinstance(summary, dict)
                else None
            )

            validation_ok = self._check_validation_ok(
                child, status, summary, warnings, run_id
            )

            review_progress = None
            if review_store is not None and has_keyframes:
                kf_doc, _ = self._try_load_json(
                    kf_path, warnings, f"{run_id}/keyframes.json"
                )
                if isinstance(kf_doc, dict):
                    review_progress = review_store.compute_progress(
                        run_id, kf_doc.get("keyframes") or []
                    )

            det_doc_summary = None
            if has_detections:
                det_doc_summary, _ = self._try_load_json(
                    det_path, warnings, f"{run_id}/detections.json"
                )
            yolo_model = self._extract_yolo_model_summary(summary, run_config, det_doc_summary)

            inkling_health = None
            if has_descriptions:
                desc_doc_summary, _ = self._try_load_json(
                    desc_path, warnings, f"{run_id}/inkling/descriptions.json"
                )
                if isinstance(desc_doc_summary, dict):
                    ink_agg = self._summarize_inkling_doc(desc_doc_summary)
                    inkling_health = {
                        "frame_count": ink_agg["frame_count"],
                        "first_attempt_ok_count": ink_agg["first_attempt_ok_count"],
                        "retry_recovered_count": ink_agg["retry_recovered_count"],
                        "final_ok_count": ink_agg["final_ok_count"],
                        "final_failed_count": ink_agg["final_failed_count"],
                        "skipped_count": ink_agg["skipped_count"],
                        "has_degraded": ink_agg["has_degraded_inkling"],
                    }

            entries.append(
                {
                    "run_id": run_id,
                    "status": status,
                    "dry_run": dry_run,
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "video_name": video_name,
                    "video_path": video_path,
                    "total_s": total_s,
                    "yolo_model": yolo_model,
                    "inkling_health": inkling_health,
                    "has_detections": has_detections,
                    "has_keyframes": has_keyframes,
                    "has_descriptions": has_descriptions,
                    "validation_ok": validation_ok,
                    "review_progress": review_progress,
                }
            )

        entries.sort(
            key=lambda item: (item["started_at"] or "", item["run_id"]),
            reverse=True,
        )
        return entries, warnings

    @staticmethod
    def _classify_inkling_frame(fr: dict[str, Any]) -> dict[str, Any]:
        """Normalize Stage 21 and legacy Inkling frame records without mutating artifacts."""
        res = fr.get("resolution")
        if res is None:
            if fr.get("status") == "skipped" or fr.get("parse_status") == "skipped":
                res = "skipped"
            elif fr.get("status") == "ok" and fr.get("parse_status") == "ok" and not fr.get("truncated"):
                res = "first_attempt_ok"
            else:
                res = "failed_no_retry"

        raw_attempts = fr.get("attempts")
        if isinstance(raw_attempts, list) and raw_attempts:
            attempts = raw_attempts
            attempt_count = len(raw_attempts)
        elif res == "skipped":
            attempts = []
            attempt_count = 0
        else:
            attempt_count = int(fr.get("attempt_count")) if isinstance(fr.get("attempt_count"), int) else 1
            attempts = [
                {
                    "attempt": 1,
                    "sampling": {},
                    "prompt_tokens": fr.get("prompt_tokens"),
                    "generated_tokens": fr.get("generated_tokens"),
                    "finish_reason": fr.get("finish_reason"),
                    "truncated": bool(fr.get("truncated")),
                    "parse_status": fr.get("parse_status"),
                    "parse_error": fr.get("parse_error"),
                    "failure_reason": fr.get("error") or fr.get("parse_error"),
                    "raw_output": fr.get("raw_output"),
                    "inference_s": fr.get("inference_s"),
                    "accepted": res == "first_attempt_ok",
                }
            ]

        retry_used = bool(fr.get("retry_used")) if "retry_used" in fr else attempt_count > 1
        initial_failure_reason = fr.get("initial_failure_reason")
        if initial_failure_reason is None and res not in ("first_attempt_ok", "skipped"):
            initial_failure_reason = fr.get("error") or fr.get("parse_error")

        initial_truncated = bool(attempts[0].get("truncated")) if attempts else bool(fr.get("truncated"))
        total_p_tok = fr.get("total_prompt_tokens")
        if not isinstance(total_p_tok, int):
            total_p_tok = fr.get("prompt_tokens") if isinstance(fr.get("prompt_tokens"), int) else 0
        total_g_tok = fr.get("total_generated_tokens")
        if not isinstance(total_g_tok, int):
            total_g_tok = fr.get("generated_tokens") if isinstance(fr.get("generated_tokens"), int) else 0

        return {
            "resolution": res,
            "attempt_count": attempt_count,
            "retry_used": retry_used,
            "initial_failure_reason": initial_failure_reason,
            "initial_truncated": initial_truncated,
            "total_prompt_tokens": total_p_tok,
            "total_generated_tokens": total_g_tok,
            "attempts": attempts,
            "detection_input": fr.get("detection_input"),
        }

    @classmethod
    def _summarize_inkling_doc(cls, descriptions: dict[str, Any]) -> dict[str, Any]:
        """Compute consistent Inkling quality and retry stats for both Stage 21 and legacy runs."""
        desc_frames = descriptions.get("frames") or []
        first_ok = 0
        retry_triggered = 0
        retry_recovered = 0
        final_ok = 0
        final_failed = 0
        skipped = 0
        initial_truncated = 0

        for fr in desc_frames:
            norm = cls._classify_inkling_frame(fr)
            res = norm["resolution"]
            if norm["initial_truncated"]:
                initial_truncated += 1
            if res == "skipped":
                skipped += 1
            elif res == "first_attempt_ok":
                first_ok += 1
                final_ok += 1
            elif res == "retry_recovered":
                retry_triggered += 1
                retry_recovered += 1
                final_ok += 1
            elif res == "failed_after_retry":
                retry_triggered += 1
                final_failed += 1
            else:
                final_failed += 1

        error_count = sum(1 for fr in desc_frames if fr.get("status") == "error")
        truncated_count = sum(1 for fr in desc_frames if fr.get("truncated") is True)
        parse_failed_count = sum(1 for fr in desc_frames if fr.get("parse_status") == "failed")
        return {
            "model": descriptions.get("model"),
            "retry_policy": descriptions.get("retry_policy"),
            "summary": descriptions.get("summary"),
            "model_load_count": descriptions.get("model_load_count"),
            "model_load_s": descriptions.get("model_load_s"),
            "total_inference_s": descriptions.get("total_inference_s"),
            "gpu": descriptions.get("gpu"),
            "frame_count": len(desc_frames),
            "first_attempt_ok_count": first_ok,
            "retry_triggered_count": retry_triggered,
            "retry_recovered_count": retry_recovered,
            "final_ok_count": final_ok,
            "final_failed_count": final_failed,
            "truncated_count": truncated_count,
            "initial_truncated_count": initial_truncated,
            "parse_failed_count": parse_failed_count,
            "error_count": error_count,
            "skipped_count": skipped,
            "has_degraded_inkling": final_failed > 0 or error_count > 0,
        }

    @staticmethod
    def _extract_yolo_model_summary(
        summary: dict[str, Any] | None,
        run_config: dict[str, Any] | None,
        detections: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Extract YOLO model metadata strictly from a run's own artifacts (never fabricates hashes)."""
        det_model = detections.get("model") if isinstance(detections, dict) and isinstance(detections.get("model"), dict) else {}
        cfg = (
            run_config
            if isinstance(run_config, dict)
            else (summary.get("config") if isinstance(summary, dict) and isinstance(summary.get("config"), dict) else {})
        )
        model_id = det_model.get("model_id") or cfg.get("model_id")
        model_version = det_model.get("model_version") or cfg.get("model_version")
        model_label = det_model.get("model_label") or cfg.get("model_label")
        weights = det_model.get("weights") or cfg.get("model")
        weights_sha256 = det_model.get("weights_sha256") or cfg.get("weights_sha256")
        experimental = bool(model_id and "exp" in str(model_id).lower())
        legacy = model_id is None
        if not model_label:
            model_label = f"기본 모델 ({Path(str(weights)).name})" if weights else "기록 없음 (이전 실행)"
        return {
            "model_id": model_id,
            "model_version": model_version,
            "model_label": model_label,
            "weights": weights,
            "weights_sha256": weights_sha256,
            "experimental": experimental,
            "legacy": legacy,
        }

    def _check_validation_ok(
        self,
        run_dir: Path,
        status: str,
        summary: dict[str, Any] | None,
        warnings: list[str],
        run_id: str,
    ) -> bool:
        if summary is None or status in ("failed", "incomplete"):
            return False
        if validate_summary(summary):
            return False

        validators = [
            ("detections.json", run_dir / "detections.json", validate_detections),
            ("keyframes.json", run_dir / "keyframes.json", validate_keyframes),
            (
                "inkling/descriptions.json",
                run_dir / "inkling" / "descriptions.json",
                validate_descriptions,
            ),
        ]
        for label, path, fn in validators:
            if not path.is_file():
                continue
            doc, _ = self._try_load_json(path, warnings, f"{run_id}/{label}")
            if doc is None or fn(doc):
                return False
        return True

    def get_run_detail(
        self, run_id: str, review_store: Any = None
    ) -> tuple[dict[str, Any], list[str]]:
        """Return detailed metadata, validation results, video metadata, and stats_view."""
        run_dir = self.resolve_run_dir(run_id)
        warnings: list[str] = []

        summary, _ = self._try_load_json(
            run_dir / "summary.json", warnings, "summary.json"
        )
        run_config, _ = self._try_load_json(
            run_dir / "run_config.json", warnings, "run_config.json"
        )
        det_path = run_dir / "detections.json"
        detections, det_stamp = self._try_load_json(
            det_path, warnings, "detections.json"
        )
        keyframes, _ = self._try_load_json(
            run_dir / "keyframes.json", warnings, "keyframes.json"
        )
        descriptions, _ = self._try_load_json(
            run_dir / "inkling" / "descriptions.json",
            warnings,
            "inkling/descriptions.json",
        )

        if summary is None:
            warnings.append("summary.json is missing; run is treated as incomplete.")
        if detections is None:
            warnings.append("detections.json is missing; stats_view and YOLO meta are unavailable.")
        if keyframes is None:
            warnings.append("keyframes.json is missing.")
        if descriptions is None:
            warnings.append("inkling/descriptions.json is missing.")

        status = (
            str(summary.get("status"))
            if isinstance(summary, dict) and summary.get("status")
            else "incomplete"
        )
        dry_run = bool(
            (summary or {}).get("config", {}).get("dry_run")
            if isinstance(summary, dict)
            else (run_config or {}).get("dry_run", False)
        )

        validation = {
            "summary": validate_summary(summary) if summary is not None else None,
            "detections": (
                validate_detections(detections) if detections is not None else None
            ),
            "keyframes": validate_keyframes(keyframes) if keyframes is not None else None,
            "descriptions": (
                validate_descriptions(descriptions) if descriptions is not None else None
            ),
        }

        inkling_meta = (
            self._summarize_inkling_doc(descriptions)
            if isinstance(descriptions, dict)
            else None
        )

        yolo_model_summary = self._extract_yolo_model_summary(summary, run_config, detections)
        model_meta = {
            "yolo": detections.get("model") if isinstance(detections, dict) else None,
            "yolo_summary": yolo_model_summary,
            "inkling": inkling_meta,
        }

        stats_view = None
        if isinstance(detections, dict) and det_stamp is not None:
            bundle = self._compute_stats_and_tracks(det_path, detections, det_stamp)
            stats_view = bundle["stats_view"]

        rel_vid, abs_vid, resolved_vid, forbidden_vid = self._resolve_video_path(
            summary, run_config, detections, keyframes
        )
        if forbidden_vid:
            warnings.append("Recorded video path resolves outside project_root.")

        raw_vid_meta: dict[str, Any] = {}
        if isinstance(summary, dict) and isinstance(summary.get("input", {}).get("video"), dict):
            raw_vid_meta = summary["input"]["video"]
        elif isinstance(detections, dict) and isinstance(detections.get("video"), dict):
            raw_vid_meta = detections["video"]
        elif isinstance(keyframes, dict) and isinstance(keyframes.get("video"), dict):
            raw_vid_meta = keyframes["video"]

        video_meta = {
            "path": rel_vid or raw_vid_meta.get("path"),
            "abs_path": abs_vid or raw_vid_meta.get("abs_path"),
            "width": raw_vid_meta.get("width"),
            "height": raw_vid_meta.get("height"),
            "fps": raw_vid_meta.get("fps"),
            "duration_s": raw_vid_meta.get("duration_s"),
            "frame_count": raw_vid_meta.get("frame_count"),
            "available": resolved_vid is not None,
            "url": f"/media/runs/{run_id}/video" if (rel_vid or abs_vid) else None,
        }

        review_progress = (
            review_store.compute_progress(run_id, keyframes.get("keyframes") or [])
            if review_store is not None and isinstance(keyframes, dict)
            else None
        )

        data = {
            "run_id": run_id,
            "status": status,
            "dry_run": dry_run,
            "summary": summary,
            "run_config": run_config,
            "model_meta": model_meta,
            "validation": validation,
            "video": video_meta,
            "stats_view": stats_view,
            "review_progress": review_progress,
        }
        return data, warnings

    def get_keyframes_list(
        self, run_id: str, required: bool = True
    ) -> tuple[list[dict[str, Any]] | None, list[str]]:
        """Load raw keyframes list from keyframes.json."""
        run_dir = self.resolve_run_dir(run_id)
        kf_path = run_dir / "keyframes.json"
        if required:
            kf_doc, _ = self._load_required_json(kf_path, "keyframes.json")
            return list(kf_doc.get("keyframes") or []), []
        warnings: list[str] = []
        kf_doc, _ = self._try_load_json(kf_path, warnings, "keyframes.json")
        if not isinstance(kf_doc, dict):
            if not kf_path.is_file():
                warnings.append("keyframes.json is missing; reviews are unavailable.")
            return None, warnings
        return list(kf_doc.get("keyframes") or []), warnings

    def get_keyframes(self, run_id: str) -> tuple[list[dict[str, Any]], list[str]]:
        """Join keyframes.json with inkling/descriptions.json by (index, frame_index)."""
        run_dir = self.resolve_run_dir(run_id)
        warnings: list[str] = []

        kf_doc, _ = self._load_required_json(
            run_dir / "keyframes.json", "keyframes.json"
        )
        desc_doc, _ = self._try_load_json(
            run_dir / "inkling" / "descriptions.json",
            warnings,
            "inkling/descriptions.json",
        )

        desc_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
        if isinstance(desc_doc, dict):
            for fr in desc_doc.get("frames") or []:
                pair = (int(fr.get("index", -1)), int(fr.get("frame_index", -1)))
                desc_by_pair[pair] = fr
        else:
            warnings.append("inkling/descriptions.json is missing; inkling field is null.")

        matched_pairs: set[tuple[int, int]] = set()
        joined: list[dict[str, Any]] = []

        for kf in kf_doc.get("keyframes") or []:
            idx = int(kf.get("index", 0))
            fidx = int(kf.get("frame_index", 0))
            pair = (idx, fidx)
            desc = desc_by_pair.get(pair)
            if desc is not None:
                matched_pairs.add(pair)
                norm = self._classify_inkling_frame(desc)
                inkling_entry = {
                    "status": desc.get("status"),
                    "observation": desc.get("observation"),
                    "review_notes": desc.get("review_notes"),
                    "parse_status": desc.get("parse_status"),
                    "parse_error": desc.get("parse_error"),
                    "finish_reason": desc.get("finish_reason"),
                    "truncated": desc.get("truncated"),
                    "prompt_tokens": desc.get("prompt_tokens"),
                    "generated_tokens": desc.get("generated_tokens"),
                    "inference_s": desc.get("inference_s"),
                    "raw_output": desc.get("raw_output"),
                    "prompt": desc.get("prompt"),
                    "error": desc.get("error"),
                    "resolution": norm["resolution"],
                    "attempt_count": norm["attempt_count"],
                    "retry_used": norm["retry_used"],
                    "initial_failure_reason": norm["initial_failure_reason"],
                    "total_prompt_tokens": norm["total_prompt_tokens"],
                    "total_generated_tokens": norm["total_generated_tokens"],
                    "attempts": norm["attempts"],
                    "detection_input": norm["detection_input"],
                }
            else:
                inkling_entry = None
                if isinstance(desc_doc, dict):
                    warnings.append(
                        f"No matching inkling description for keyframe (index={idx}, frame_index={fidx})."
                    )

            raw_rel = str(kf.get("raw_image") or "")
            rev_rel = str(kf.get("review_image") or "")
            raw_name = Path(raw_rel).name
            rev_name = Path(rev_rel).name

            joined.append(
                {
                    "index": idx,
                    "frame_index": fidx,
                    "time_s": kf.get("time_s"),
                    "raw_image": raw_rel,
                    "review_image": rev_rel,
                    "raw_url": (
                        f"/media/runs/{run_id}/keyframes/raw/{raw_name}"
                        if raw_name
                        else None
                    ),
                    "review_url": (
                        f"/media/runs/{run_id}/keyframes/review/{rev_name}"
                        if rev_name
                        else None
                    ),
                    "detection_count": kf.get("detection_count", 0),
                    "detections": kf.get("detections") or [],
                    "inkling": inkling_entry,
                }
            )

        if isinstance(desc_doc, dict):
            unmatched = set(desc_by_pair.keys()) - matched_pairs
            for idx, fidx in sorted(unmatched):
                warnings.append(
                    f"Extra inkling description without keyframe (index={idx}, frame_index={fidx})."
                )

        return joined, warnings

    def get_frame(self, run_id: str, frame_index: int) -> tuple[dict[str, Any], list[str]]:
        """Return detections for a single frame_index."""
        run_dir = self.resolve_run_dir(run_id)
        det_path = run_dir / "detections.json"
        detections, stamp = self._load_required_json(det_path, "detections.json")
        bundle = self._compute_stats_and_tracks(det_path, detections, stamp)

        fr = bundle["frame_map"].get(frame_index)
        if fr is None:
            raise RepositoryError(
                404,
                "FRAME_NOT_FOUND",
                f"Frame index {frame_index} not found in run {run_id}",
            )
        return {
            "frame_index": fr.get("frame_index"),
            "time_s": fr.get("time_s"),
            "detection_count": fr.get("detection_count"),
            "detections": fr.get("detections") or [],
        }, []

    def get_timeline(self, run_id: str) -> tuple[dict[str, Any], list[str]]:
        """Return per-frame detection and unique track count series."""
        run_dir = self.resolve_run_dir(run_id)
        det_path = run_dir / "detections.json"
        detections, stamp = self._load_required_json(det_path, "detections.json")
        bundle = self._compute_stats_and_tracks(det_path, detections, stamp)
        return bundle["timeline"], []

    def get_tracks(self, run_id: str) -> tuple[list[dict[str, Any]], list[str]]:
        """Return track summaries sorted by track_id ascending."""
        run_dir = self.resolve_run_dir(run_id)
        det_path = run_dir / "detections.json"
        detections, stamp = self._load_required_json(det_path, "detections.json")
        bundle = self._compute_stats_and_tracks(det_path, detections, stamp)
        return bundle["tracks"], []

    def get_log_tail(
        self, run_id: str, log_name: str, lines_limit: int
    ) -> tuple[dict[str, Any], list[str]]:
        """Return tail lines of pipeline|yolo|inkling log file."""
        run_dir = self.resolve_run_dir(run_id)
        if log_name not in ALLOWED_LOG_NAMES:
            raise RepositoryError(
                400,
                "INVALID_LOG_NAME",
                f"log_name must be one of {sorted(ALLOWED_LOG_NAMES)}",
            )

        clamped = max(1, min(2000, lines_limit))
        log_path = (run_dir / "logs" / f"{log_name}.log").resolve()
        expected_parent = (run_dir / "logs").resolve()
        if log_path.parent != expected_parent:
            raise RepositoryError(400, "INVALID_LOG_NAME", "Invalid log path")
        if not log_path.is_file():
            raise RepositoryError(
                404, "LOG_NOT_FOUND", f"Log file not found: logs/{log_name}.log"
            )

        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            all_lines = [line.rstrip("\r\n") for line in f]

        total_lines = len(all_lines)
        tail = all_lines[-clamped:] if total_lines > 0 else []
        truncated = total_lines > clamped

        return {
            "name": log_name,
            "total_lines": total_lines,
            "lines": tail,
            "truncated": truncated,
        }, []

    def resolve_keyframe_image(
        self, run_id: str, kind: str, filename: str
    ) -> Path:
        """Validate and resolve keyframe JPEG path inside run_dir/keyframes/<kind>."""
        run_dir = self.resolve_run_dir(run_id)
        if kind not in ALLOWED_MEDIA_KINDS:
            raise RepositoryError(
                400, "INVALID_MEDIA_KIND", "kind must be 'raw' or 'review'"
            )
        _validate_single_segment(filename, "filename", "INVALID_FILENAME")
        if not filename.lower().endswith(".jpg"):
            raise RepositoryError(
                400, "INVALID_FILENAME", "Only .jpg keyframe images are allowed"
            )

        base_dir = (run_dir / "keyframes" / kind).resolve()
        target = (base_dir / filename).resolve()
        if target.parent != base_dir or not target.is_relative_to(base_dir):
            raise RepositoryError(
                400, "INVALID_FILENAME", f"Path traversal blocked: {filename!r}"
            )
        if not target.is_file():
            raise RepositoryError(
                404, "MEDIA_NOT_FOUND", f"Keyframe image not found: {filename}"
            )
        return target

    def resolve_video_file(self, run_id: str) -> Path:
        """Validate and resolve run input video file inside project_root."""
        run_dir = self.resolve_run_dir(run_id)
        warnings: list[str] = []
        summary, _ = self._try_load_json(
            run_dir / "summary.json", warnings, "summary.json"
        )
        run_config, _ = self._try_load_json(
            run_dir / "run_config.json", warnings, "run_config.json"
        )
        detections, _ = self._try_load_json(
            run_dir / "detections.json", warnings, "detections.json"
        )
        keyframes, _ = self._try_load_json(
            run_dir / "keyframes.json", warnings, "keyframes.json"
        )

        _, _, resolved_vid, forbidden_vid = self._resolve_video_path(
            summary, run_config, detections, keyframes
        )
        if forbidden_vid:
            raise RepositoryError(
                403,
                "FORBIDDEN_VIDEO_PATH",
                "Video path is outside project_root and cannot be served",
            )
        if resolved_vid is None:
            raise RepositoryError(
                404, "VIDEO_NOT_FOUND", f"Video file not found for run {run_id}"
            )
        return resolved_vid
