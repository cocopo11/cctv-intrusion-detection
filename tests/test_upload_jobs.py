"""Unit tests for Stage 10 MP4 upload, SQLite job queue, and single-worker runner."""

from __future__ import annotations

import io
import json
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from web.job_store import JobStore, default_probe_video  # noqa: E402
from web.job_worker import JobWorker, WorkerLockError  # noqa: E402
from web.review_server import HEAVY_MODULES, create_app  # noqa: E402


def _make_stub_probe(duration_s: float = 12.0, ok: bool = True) -> Any:
    def _probe(video_path: Path, yolo_python: str, project_root: Path) -> dict[str, Any]:
        if not ok:
            from web.run_repository import RepositoryError

            raise RepositoryError(400, "VIDEO_DECODE_FAILED", "stub decode failure")
        return {
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "frame_count": int(duration_s * 30),
            "duration_s": duration_s,
        }

    return _probe


class TestUploadAndJobsApi(unittest.TestCase):
    """Test MP4 upload validation, SQLite job deduplication, worker execution, and recovery."""

    def test_upload_validation_and_duplicate_filenames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = create_app(
                runs_root=tmp_path / "runs" / "drive_review",
                project_root=REPO_ROOT,
                reviews_root=tmp_path / "runs" / "user_reviews",
                uploads_root=tmp_path / "runs" / "uploads",
                jobs_db=tmp_path / "runs" / "jobs" / "jobs.sqlite3",
                max_upload_mb=0.002,  # 2048 bytes limit for test
                max_video_duration_s=60.0,
                probe_runner=_make_stub_probe(duration_s=10.0, ok=True),
            )
            client = app.test_client()

            # Missing file -> 400 MISSING_FILE
            r_miss = client.post("/api/uploads", data={}, content_type="multipart/form-data")
            self.assertEqual(r_miss.status_code, 400)
            self.assertEqual(r_miss.get_json()["error"]["code"], "MISSING_FILE")

            # Invalid filename -> 400 INVALID_FILENAME
            r_bad_name = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"123"), ".hidden.mp4")},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_bad_name.status_code, 400)
            self.assertEqual(r_bad_name.get_json()["error"]["code"], "INVALID_FILENAME")

            # Unsupported extension -> 400 UNSUPPORTED_EXTENSION
            r_ext = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"123"), "clip.avi")},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_ext.status_code, 400)
            self.assertEqual(r_ext.get_json()["error"]["code"], "UNSUPPORTED_EXTENSION")

            # Empty 0-byte MP4 -> 400 EMPTY_FILE
            r_empty = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b""), "empty.mp4")},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_empty.status_code, 400)
            self.assertEqual(r_empty.get_json()["error"]["code"], "EMPTY_FILE")

            # Exceeds max_upload_mb -> 413 FILE_TOO_LARGE and no leftover .part
            r_big = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"x" * 4096), "big.mp4")},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_big.status_code, 413)
            self.assertEqual(r_big.get_json()["error"]["code"], "FILE_TOO_LARGE")
            self.assertEqual(list((tmp_path / "runs" / "uploads").glob("*.part")), [])

            # Duplicate original filename "dashcam.mp4" twice -> both succeed with unique upload_id
            r_ok1 = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"fake-mp4-bytes-1"), "dashcam.mp4")},
                content_type="multipart/form-data",
            )
            r_ok2 = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"fake-mp4-bytes-2"), "dashcam.mp4")},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_ok1.status_code, 201)
            self.assertEqual(r_ok2.status_code, 201)
            u1 = r_ok1.get_json()["data"]
            u2 = r_ok2.get_json()["data"]
            self.assertNotEqual(u1["upload_id"], u2["upload_id"])
            self.assertNotEqual(u1["stored_path"], u2["stored_path"])
            self.assertEqual(u1["video"]["duration_s"], 10.0)

        # Corrupt MP4 decode failure + over-duration rejection
        with tempfile.TemporaryDirectory() as tmp2:
            tmp_path2 = Path(tmp2)
            app_bad_dec = create_app(
                runs_root=tmp_path2 / "runs" / "drive_review",
                project_root=REPO_ROOT,
                reviews_root=tmp_path2 / "runs" / "user_reviews",
                uploads_root=tmp_path2 / "runs" / "uploads",
                jobs_db=tmp_path2 / "runs" / "jobs" / "jobs.sqlite3",
                probe_runner=_make_stub_probe(duration_s=10.0, ok=False),
            )
            r_dec = app_bad_dec.test_client().post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"corrupt"), "corrupt.mp4")},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_dec.status_code, 400)
            self.assertEqual(r_dec.get_json()["error"]["code"], "VIDEO_DECODE_FAILED")
            self.assertEqual(list((tmp_path2 / "runs" / "uploads").glob("*.part")), [])

            app_long = create_app(
                runs_root=tmp_path2 / "runs" / "drive_review",
                project_root=REPO_ROOT,
                reviews_root=tmp_path2 / "runs" / "user_reviews",
                uploads_root=tmp_path2 / "runs" / "uploads2",
                jobs_db=tmp_path2 / "runs" / "jobs" / "jobs2.sqlite3",
                max_video_duration_s=30.0,
                probe_runner=_make_stub_probe(duration_s=45.0, ok=True),
            )
            r_long = app_long.test_client().post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"long"), "long.mp4")},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_long.status_code, 400)
            self.assertEqual(r_long.get_json()["error"]["code"], "VIDEO_TOO_LONG")
            self.assertEqual(list((tmp_path2 / "runs" / "uploads2").glob("*.part")), [])

    def test_real_probe_rejects_corrupt_mp4(self) -> None:
        # Run actual default_probe_video against a fake corrupt file using sys.executable or yolo probe
        with tempfile.TemporaryDirectory() as tmp:
            bad_mp4 = Path(tmp) / "corrupt.mp4"
            bad_mp4.write_bytes(b"not-a-valid-mp4")
            from web.run_repository import RepositoryError

            # Even using sys.executable, probe fails if cv2 missing or video invalid -> VIDEO_DECODE_FAILED / PROBE_EXEC_FAILED
            with self.assertRaises(RepositoryError):
                default_probe_video(bad_mp4, sys.executable, REPO_ROOT)

    def test_job_creation_dedup_worker_serial_and_restart_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_root = tmp_path / "runs" / "drive_review"
            uploads_root = tmp_path / "runs" / "uploads"
            jobs_db = tmp_path / "runs" / "jobs" / "jobs.sqlite3"
            reviews_root = tmp_path / "runs" / "user_reviews"

            app = create_app(
                runs_root=runs_root,
                project_root=REPO_ROOT,
                reviews_root=reviews_root,
                uploads_root=uploads_root,
                jobs_db=jobs_db,
                probe_runner=_make_stub_probe(duration_s=15.0, ok=True),
            )
            client = app.test_client()

            up_res1 = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"mp4-a"), "clip_a.mp4")},
                content_type="multipart/form-data",
            ).get_json()["data"]
            up_res2 = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"mp4-b"), "clip_b.mp4")},
                content_type="multipart/form-data",
            ).get_json()["data"]

            # Invalid config checks
            for bad_cfg in (
                {"conf": 0},
                {"conf": 1.2},
                {"max_keyframes": 0},
                {"max_keyframes": 21},
                {"skip_inkling": "no"},
            ):
                r_bad = client.post(
                    "/api/jobs",
                    json={"upload_id": up_res1["upload_id"], "config": bad_cfg},
                )
                self.assertEqual(r_bad.status_code, 400)
                self.assertEqual(r_bad.get_json()["error"]["code"], "INVALID_JOB_CONFIG")

            # Missing upload -> 404
            self.assertEqual(
                client.post("/api/jobs", json={"upload_id": "up_missing"}).status_code,
                404,
            )

            # Create job 1
            r_j1 = client.post(
                "/api/jobs",
                json={
                    "upload_id": up_res1["upload_id"],
                    "idempotency_key": "idem-key-1",
                    "config": {"conf": 0.4, "max_keyframes": 5, "dry_run": True},
                },
            )
            self.assertEqual(r_j1.status_code, 201)
            j1_data = r_j1.get_json()["data"]
            self.assertFalse(j1_data["deduplicated"])
            j1 = j1_data["job"]
            self.assertEqual(j1["status"], "queued")
            self.assertEqual(j1["status_label"], "대기")

            # Same idempotency_key -> 200 deduplicated=True
            r_j1_idem = client.post(
                "/api/jobs",
                json={
                    "upload_id": up_res1["upload_id"],
                    "idempotency_key": "idem-key-1",
                    "config": {"conf": 0.4, "max_keyframes": 5, "dry_run": True},
                },
            )
            self.assertEqual(r_j1_idem.status_code, 200)
            self.assertTrue(r_j1_idem.get_json()["data"]["deduplicated"])
            self.assertEqual(r_j1_idem.get_json()["data"]["job"]["job_id"], j1["job_id"])

            # Different idempotency_key but same active (upload_id, config_hash) -> 200 deduplicated=True
            r_j1_active = client.post(
                "/api/jobs",
                json={
                    "upload_id": up_res1["upload_id"],
                    "idempotency_key": "idem-key-other",
                    "config": {"conf": 0.4, "max_keyframes": 5, "dry_run": True},
                },
            )
            self.assertEqual(r_j1_active.status_code, 200)
            self.assertTrue(r_j1_active.get_json()["data"]["deduplicated"])
            self.assertEqual(r_j1_active.get_json()["data"]["job"]["job_id"], j1["job_id"])

            # Create job 2 on upload 2
            r_j2 = client.post(
                "/api/jobs",
                json={
                    "upload_id": up_res2["upload_id"],
                    "idempotency_key": "idem-key-2",
                    "config": {"conf": 0.5, "max_keyframes": 3, "skip_inkling": True},
                },
            )
            self.assertEqual(r_j2.status_code, 201)
            j2 = r_j2.get_json()["data"]["job"]

            # Stub runner script writing real markers & summary.json (rc=0 for j1, rc=2 for j2)
            stub_script = tmp_path / "stub_drive_review.py"
            stub_script.write_text(
                """import json, sys, time
from pathlib import Path

run_dir = Path(sys.argv[1])
rc = int(sys.argv[2])
conc_file = Path(sys.argv[3])
conc_file.parent.mkdir(parents=True, exist_ok=True)
with conc_file.open("a", encoding="utf-8") as f:
    f.write(f"START {run_dir.name}\\n")
(run_dir / "logs").mkdir(parents=True, exist_ok=True)
(run_dir / "inkling").mkdir(parents=True, exist_ok=True)
(run_dir / "logs" / "pipeline.log").write_text(
    "[video_check] OK\\n[yolo] START\\n[yolo] OK\\n[inkling] START\\n[inkling] OK\\n",
    encoding="utf-8",
)
(run_dir / "keyframes.json").write_text(json.dumps({"keyframes": [{"index": 0, "frame_index": 1}]}), encoding="utf-8")
(run_dir / "inkling" / "kf_00.json").write_text(json.dumps({"index": 0}), encoding="utf-8")
status = "success" if rc == 0 else "partial"
(run_dir / "summary.json").write_text(
    json.dumps({
        "status": status,
        "steps": {
            "video_check": {"status": "ok"},
            "yolo": {"status": "ok"},
            "inkling": {"status": "ok" if rc == 0 else "failed"},
        }
    }),
    encoding="utf-8",
)
print(f"Stub completed {run_dir.name} rc={rc}")
with conc_file.open("a", encoding="utf-8") as f:
    f.write(f"END {run_dir.name}\\n")
sys.exit(rc)
""",
                encoding="utf-8",
            )

            conc_log = tmp_path / "concurrency.log"
            store = app.extensions["job_store"]

            def _build_stub_cmd(job: dict[str, Any]) -> list[str]:
                rc = 0 if job["job_id"] == j1["job_id"] else 2
                return [
                    sys.executable,
                    str(stub_script),
                    str(runs_root / job["run_id"]),
                    str(rc),
                    str(conc_log),
                ]

            worker1 = JobWorker(store=store, command_builder=_build_stub_cmd)
            worker2 = JobWorker(store=store, command_builder=_build_stub_cmd)

            # Verify worker.lock blocks second concurrent worker
            worker1.acquire_lock()
            try:
                with self.assertRaises(WorkerLockError):
                    worker2.acquire_lock()
            finally:
                worker1.release_lock()

            # Run worker1 once to drain both queued jobs sequentially
            self.assertEqual(worker1.run(once=True), 0)

            # Assert strictly sequential execution: START j1, END j1, START j2, END j2
            conc_lines = conc_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                conc_lines,
                [
                    f"START {j1['run_id']}",
                    f"END {j1['run_id']}",
                    f"START {j2['run_id']}",
                    f"END {j2['run_id']}",
                ],
            )

            # Inspect GET /api/jobs and GET /api/jobs/<id>
            jobs_list = client.get("/api/jobs?limit=20").get_json()["data"]
            self.assertEqual(len(jobs_list), 2)
            j1_after = client.get(f"/api/jobs/{j1['job_id']}").get_json()["data"]
            j2_after = client.get(f"/api/jobs/{j2['job_id']}").get_json()["data"]

            self.assertEqual(j1_after["status"], "succeeded")
            self.assertEqual(j1_after["status_label"], "성공")
            self.assertTrue(j1_after["run_available"])
            self.assertEqual(j1_after["observed_stage"]["steps"]["summary"], "ok")
            self.assertEqual(j1_after["observed_stage"]["inkling_saved_frames"], 1)
            self.assertEqual(j1_after["observed_stage"]["inkling_target_frames"], 1)
            self.assertTrue(any("Stub completed" in ln for ln in j1_after["log_tail"]))

            self.assertEqual(j2_after["status"], "partial")
            self.assertEqual(j2_after["status_label"], "부분 성공")
            self.assertEqual(j2_after["return_code"], 2)
            self.assertTrue(j2_after["run_available"])

            # Simulate server restart: state preserved & idempotency_key still deduplicates
            app_restarted = create_app(
                runs_root=runs_root,
                project_root=REPO_ROOT,
                reviews_root=reviews_root,
                uploads_root=uploads_root,
                jobs_db=jobs_db,
                probe_runner=_make_stub_probe(duration_s=15.0, ok=True),
            )
            client2 = app_restarted.test_client()
            r_after_restart = client2.post(
                "/api/jobs",
                json={
                    "upload_id": up_res1["upload_id"],
                    "idempotency_key": "idem-key-1",
                    "config": {"conf": 0.4, "max_keyframes": 5, "dry_run": True},
                },
            )
            self.assertEqual(r_after_restart.status_code, 200)
            self.assertTrue(r_after_restart.get_json()["data"]["deduplicated"])
            self.assertEqual(
                r_after_restart.get_json()["data"]["job"]["status"], "succeeded"
            )

    def test_reconcile_interrupted_jobs_and_signal_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            runs_root = tmp_path / "runs" / "drive_review"
            uploads_root = tmp_path / "runs" / "uploads"
            jobs_db = tmp_path / "runs" / "jobs" / "jobs.sqlite3"
            reviews_root = tmp_path / "runs" / "user_reviews"

            app = create_app(
                runs_root=runs_root,
                project_root=REPO_ROOT,
                reviews_root=reviews_root,
                uploads_root=uploads_root,
                jobs_db=jobs_db,
                probe_runner=_make_stub_probe(duration_s=10.0, ok=True),
            )
            client = app.test_client()
            up_a = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"a"), "a.mp4")},
                content_type="multipart/form-data",
            ).get_json()["data"]
            up_b = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"b"), "b.mp4")},
                content_type="multipart/form-data",
            ).get_json()["data"]

            store: JobStore = app.extensions["job_store"]
            job_a, _ = store.create_job({"upload_id": up_a["upload_id"]})
            job_b, _ = store.create_job({"upload_id": up_b["upload_id"]})

            # Manually mark both running with dead PIDs; job_b gets summary.json(partial)
            conn = store._connect()
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    "UPDATE jobs SET status='running', child_pid=999998 WHERE job_id=?",
                    (job_a["job_id"],),
                )
                conn.execute(
                    "UPDATE jobs SET status='running', child_pid=999999 WHERE job_id=?",
                    (job_b["job_id"],),
                )
                conn.execute("COMMIT;")
            finally:
                conn.close()

            run_b_dir = runs_root / job_b["run_id"]
            run_b_dir.mkdir(parents=True, exist_ok=True)
            (run_b_dir / "summary.json").write_text(
                json.dumps({"status": "partial", "steps": {"yolo": {"status": "ok"}, "inkling": {"status": "failed"}}}),
                encoding="utf-8",
            )

            recovered = store.reconcile_interrupted_jobs(pid_checker=lambda _p, _r: False)
            self.assertEqual(len(recovered), 2)

            got_a = store.get_job(job_a["job_id"])
            got_b = store.get_job(job_b["job_id"])
            self.assertEqual(got_a["status"], "aborted")
            self.assertEqual(got_a["status_label"], "중단")
            self.assertEqual(got_b["status"], "partial")
            self.assertEqual(got_b["return_code"], 2)

            # Verify no auto-retry queued jobs remain
            worker = JobWorker(store=store)
            self.assertEqual(worker.run(once=True), 0)
            self.assertEqual(store.get_job(job_a["job_id"])["status"], "aborted")

            # Now test SIGTERM/request_stop abort on a live sleeping stub job
            up_c = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"c"), "c.mp4")},
                content_type="multipart/form-data",
            ).get_json()["data"]
            job_c, _ = store.create_job({"upload_id": up_c["upload_id"]})

            sleep_script = tmp_path / "sleep_stub.py"
            sleep_script.write_text("import time; time.sleep(30)", encoding="utf-8")

            sig_worker = JobWorker(
                store=store,
                command_builder=lambda _j: [sys.executable, str(sleep_script)],
            )

            def _stop_soon() -> None:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    cur = store.get_job(job_c["job_id"])
                    if cur["status"] == "running":
                        time.sleep(0.2)
                        sig_worker.request_stop(signal.SIGTERM)
                        return
                    time.sleep(0.05)

            stopper = threading.Thread(target=_stop_soon, daemon=True)
            stopper.start()
            sig_worker.run(once=True)
            stopper.join(timeout=5.0)

            got_c = store.get_job(job_c["job_id"])
            self.assertEqual(got_c["status"], "aborted")
            self.assertEqual(got_c["status_label"], "중단")

    def test_worker_cli_help_and_no_heavy_modules(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "web.job_worker", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(set(HEAVY_MODULES) & set(sys.modules), set())


if __name__ == "__main__":
    unittest.main()
