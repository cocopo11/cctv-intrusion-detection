#!/usr/bin/env python3
"""Read-only Flask web server for local drive review inspection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, send_file

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TOOLS_DIR = _REPO_ROOT / "tools"
for _p in (str(_REPO_ROOT), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from web.job_store import JobStore  # noqa: E402
from web.review_store import (  # noqa: E402
    ReviewStore,
    parse_frame_index,
    validate_review_payload,
)
from web.run_repository import RepositoryError, RunRepository  # noqa: E402
from yolo_model_registry import DEFAULT_MODEL_ID  # noqa: E402

HEAVY_MODULES = ("torch", "ultralytics", "vllm", "cv2")

_FALLBACK_HTML = """<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <title>Drive Review API Server</title>
</head>
<body>
  <h1>Drive Review API Server</h1>
  <p>API is running. Template <code>web/templates/review.html</code> is not present yet.</p>
  <ul>
    <li><a href="/api/health">/api/health</a></li>
    <li><a href="/api/runs">/api/runs</a></li>
  </ul>
</body>
</html>
"""


def _ok(
    data: Any, warnings: list[str] | None = None, status_code: int = 200
) -> tuple[Any, int]:
    return jsonify({"data": data, "warnings": warnings or []}), status_code


def _err(status_code: int, code: str, message: str) -> tuple[Any, int]:
    return jsonify({"error": {"code": code, "message": message}}), status_code


def create_app(
    runs_root: str | Path = "runs/drive_review",
    project_root: str | Path = ".",
    reviews_root: str | Path = "runs/user_reviews",
    uploads_root: str | Path = "runs/uploads",
    jobs_db: str | Path = "runs/jobs/jobs.sqlite3",
    max_upload_mb: float = 200.0,
    max_video_duration_s: float = 180.0,
    yolo_python: str = "~/.venvs/cctv-yolo/bin/python",
    probe_runner: Any = None,
    model_registry: dict[str, dict[str, Any]] | None = None,
) -> Flask:
    """Create and configure the Flask review application."""
    web_dir = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(web_dir / "templates"),
        static_folder=str(web_dir / "static"),
    )
    app.json.sort_keys = False

    repo = RunRepository(runs_root=runs_root, project_root=project_root)
    review_store = ReviewStore(reviews_root=reviews_root, project_root=project_root)
    job_store = JobStore(
        jobs_db=jobs_db,
        uploads_root=uploads_root,
        runs_root=runs_root,
        project_root=project_root,
        max_upload_mb=max_upload_mb,
        max_video_duration_s=max_video_duration_s,
        yolo_python=yolo_python,
        probe_runner=probe_runner,
        model_registry=model_registry,
    )
    app.extensions["run_repository"] = repo
    app.extensions["review_store"] = review_store
    app.extensions["job_store"] = job_store

    @app.errorhandler(RepositoryError)
    def handle_repo_error(exc: RepositoryError) -> tuple[Any, int]:
        return _err(exc.status_code, exc.code, exc.message)

    @app.errorhandler(404)
    def handle_404(_exc: Any) -> tuple[Any, int]:
        return _err(404, "NOT_FOUND", "Requested endpoint or resource was not found")

    @app.errorhandler(405)
    def handle_405(_exc: Any) -> tuple[Any, int]:
        return _err(405, "METHOD_NOT_ALLOWED", "Method not allowed for this endpoint")

    @app.errorhandler(500)
    def handle_500(_exc: Any) -> tuple[Any, int]:
        return _err(500, "INTERNAL_ERROR", "Internal server error")

    @app.route("/", methods=["GET"])
    def index() -> Any:
        template_path = web_dir / "templates" / "review.html"
        if template_path.is_file():
            return render_template("review.html")
        return _FALLBACK_HTML, 200, {"Content-Type": "text/html; charset=utf-8"}

    @app.route("/api/health", methods=["GET"])
    def api_health() -> tuple[Any, int]:
        loaded_heavy = sorted(set(HEAVY_MODULES) & set(sys.modules))
        return _ok(
            {
                "status": "ok",
                "runs_root": str(repo.runs_root),
                "reviews_root": str(review_store.reviews_root),
                "uploads_root": str(job_store.uploads_root),
                "jobs_db": str(job_store.jobs_db),
                "upload_limits": {
                    "max_upload_mb": job_store.max_upload_mb,
                    "max_video_duration_s": job_store.max_video_duration_s,
                    "allowed_extensions": [".mp4"],
                },
                "default_model_id": DEFAULT_MODEL_ID,
                "model_loaded": bool(loaded_heavy),
                "loaded_heavy_modules": loaded_heavy,
            }
        )

    @app.route("/api/models", methods=["GET"])
    def api_models() -> tuple[Any, int]:
        return _ok(
            {
                "default_model_id": DEFAULT_MODEL_ID,
                "models": job_store.list_models(),
            }
        )

    @app.route("/api/uploads", methods=["POST"])
    def api_uploads() -> tuple[Any, int]:
        file_storage = request.files.get("file")
        data = job_store.save_upload(file_storage)
        return _ok(data, status_code=201)

    @app.route("/api/jobs", methods=["GET", "POST"])
    def api_jobs() -> tuple[Any, int]:
        if request.method == "POST":
            payload = request.get_json(force=True, silent=True)
            job, deduplicated = job_store.create_job(payload)
            return _ok(
                {"job": job, "deduplicated": deduplicated},
                status_code=200 if deduplicated else 201,
            )

        raw_limit = request.args.get("limit", "20")
        try:
            limit = int(raw_limit)
        except ValueError:
            return _err(
                400,
                "INVALID_QUERY_PARAM",
                f"Query parameter 'limit' must be an integer, got {raw_limit!r}",
            )
        return _ok(job_store.list_jobs(limit=limit))

    @app.route("/api/jobs/<job_id>", methods=["GET"])
    def api_job_detail(job_id: str) -> tuple[Any, int]:
        return _ok(job_store.get_job(job_id))

    @app.route("/api/runs", methods=["GET"])
    def api_runs() -> tuple[Any, int]:
        runs, warnings = repo.list_runs(review_store=review_store)
        return _ok(runs, warnings)

    @app.route("/api/runs/<run_id>", methods=["GET"])
    def api_run_detail(run_id: str) -> tuple[Any, int]:
        data, warnings = repo.get_run_detail(run_id, review_store=review_store)
        return _ok(data, warnings)

    @app.route("/api/runs/<run_id>/reviews", methods=["GET"])
    def api_run_reviews(run_id: str) -> tuple[Any, int]:
        keyframes, warnings = repo.get_keyframes_list(run_id, required=False)
        if keyframes is None:
            return _ok(
                {
                    "run_id": run_id,
                    "available": False,
                    "storage_file": None,
                    "progress": None,
                    "items": [],
                },
                warnings,
            )
        return _ok(review_store.list_run_reviews(run_id, keyframes), warnings)

    @app.route("/api/runs/<run_id>/reviews/<frame_index_str>", methods=["GET", "PUT"])
    def api_run_frame_review(run_id: str, frame_index_str: str) -> tuple[Any, int]:
        repo.resolve_run_dir(run_id)
        frame_idx = parse_frame_index(frame_index_str)
        keyframes, _ = repo.get_keyframes_list(run_id, required=True)
        assert keyframes is not None

        matching_kf = next(
            (kf for kf in keyframes if int(kf.get("frame_index", -1)) == frame_idx),
            None,
        )
        if matching_kf is None:
            raise RepositoryError(
                404,
                "FRAME_NOT_FOUND",
                f"Keyframe index {frame_idx} not found in run {run_id}",
            )

        if request.method == "GET":
            return _ok(review_store.get_frame_review(run_id, matching_kf))

        payload = request.get_json(force=True, silent=True)
        status, memo = validate_review_payload(payload)
        saved_result = review_store.upsert_frame_review(
            run_id=run_id,
            keyframe=matching_kf,
            keyframes=keyframes,
            status=status,
            memo=memo,
        )
        return _ok(saved_result)

    @app.route("/api/runs/<run_id>/keyframes", methods=["GET"])
    def api_run_keyframes(run_id: str) -> tuple[Any, int]:
        data, warnings = repo.get_keyframes(run_id)
        return _ok(data, warnings)

    @app.route("/api/runs/<run_id>/frames/<int:frame_index>", methods=["GET"])
    def api_run_frame(run_id: str, frame_index: int) -> tuple[Any, int]:
        data, warnings = repo.get_frame(run_id, frame_index)
        return _ok(data, warnings)

    @app.route("/api/runs/<run_id>/timeline", methods=["GET"])
    def api_run_timeline(run_id: str) -> tuple[Any, int]:
        data, warnings = repo.get_timeline(run_id)
        return _ok(data, warnings)

    @app.route("/api/runs/<run_id>/tracks", methods=["GET"])
    def api_run_tracks(run_id: str) -> tuple[Any, int]:
        data, warnings = repo.get_tracks(run_id)
        return _ok(data, warnings)

    @app.route("/api/runs/<run_id>/logs/<log_name>", methods=["GET"])
    def api_run_logs(run_id: str, log_name: str) -> tuple[Any, int]:
        raw_lines = request.args.get("lines", "200")
        try:
            lines_limit = int(raw_lines)
        except ValueError:
            return _err(
                400,
                "INVALID_QUERY_PARAM",
                f"Query parameter 'lines' must be an integer, got {raw_lines!r}",
            )
        data, warnings = repo.get_log_tail(run_id, log_name, lines_limit)
        return _ok(data, warnings)

    @app.route(
        "/media/runs/<run_id>/keyframes/<kind>/<path:filename>",
        methods=["GET"],
    )
    def media_keyframe_image(run_id: str, kind: str, filename: str) -> Any:
        target = repo.resolve_keyframe_image(run_id, kind, filename)
        return send_file(target, mimetype="image/jpeg")

    @app.route("/media/runs/<run_id>/video", methods=["GET"])
    def media_video(run_id: str) -> Any:
        video_path = repo.resolve_video_file(run_id)
        return send_file(video_path, mimetype="video/mp4", conditional=True)

    return app


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the review web server."""
    parser = argparse.ArgumentParser(
        description="Run read-only local web review server for drive review runs."
    )
    parser.add_argument(
        "--runs-root",
        default="runs/drive_review",
        help="Directory containing drive review run folders (default: runs/drive_review)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind port (default: 8765)",
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root used to validate relative/video paths (default: .)",
    )
    parser.add_argument(
        "--reviews-root",
        default="runs/user_reviews",
        help="Directory for storing user review statuses and memos (default: runs/user_reviews)",
    )
    parser.add_argument(
        "--uploads-root",
        default="runs/uploads",
        help="Directory for uploaded MP4 videos (default: runs/uploads)",
    )
    parser.add_argument(
        "--jobs-db",
        default="runs/jobs/jobs.sqlite3",
        help="SQLite database path for uploads and jobs (default: runs/jobs/jobs.sqlite3)",
    )
    parser.add_argument(
        "--max-upload-mb",
        type=float,
        default=200.0,
        help="Maximum allowed upload file size in MiB (default: 200.0)",
    )
    parser.add_argument(
        "--max-video-duration-s",
        type=float,
        default=180.0,
        help="Maximum allowed uploaded video duration in seconds (default: 180.0)",
    )
    parser.add_argument(
        "--yolo-python",
        default="~/.venvs/cctv-yolo/bin/python",
        help="Python executable for YOLO probe subprocess (default: ~/.venvs/cctv-yolo/bin/python)",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    app = create_app(
        runs_root=args.runs_root,
        project_root=args.project_root,
        reviews_root=args.reviews_root,
        uploads_root=args.uploads_root,
        jobs_db=args.jobs_db,
        max_upload_mb=args.max_upload_mb,
        max_video_duration_s=args.max_video_duration_s,
        yolo_python=args.yolo_python,
    )
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
