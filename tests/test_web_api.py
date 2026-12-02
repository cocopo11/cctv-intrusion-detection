"""Unit and API tests for the read-only drive review Flask server."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from web.review_server import HEAVY_MODULES, create_app  # noqa: E402


class TestWebApiRealRuns(unittest.TestCase):
    """Validate API contracts against real runs under runs/drive_review."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._reviews_tmp = tempfile.TemporaryDirectory()
        tmp_root = Path(cls._reviews_tmp.name)
        cls.app = create_app(
            runs_root="runs/drive_review",
            project_root=REPO_ROOT,
            reviews_root=tmp_root / "reviews",
            uploads_root=tmp_root / "uploads",
            jobs_db=tmp_root / "jobs" / "jobs.sqlite3",
        )
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._reviews_tmp.cleanup()

    def test_no_heavy_ml_modules_loaded(self) -> None:
        loaded = set(HEAVY_MODULES) & set(sys.modules)
        self.assertEqual(loaded, set(), f"Heavy modules unexpectedly loaded: {loaded}")

    def test_index_and_health(self) -> None:
        res_idx = self.client.get("/")
        self.assertEqual(res_idx.status_code, 200)
        self.assertIn("text/html", res_idx.content_type)

        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["warnings"], [])
        data = payload["data"]
        self.assertEqual(data["status"], "ok")
        tmp_root = Path(self._reviews_tmp.name).resolve()
        self.assertEqual(data["reviews_root"], str(tmp_root / "reviews"))
        self.assertEqual(data["uploads_root"], str(tmp_root / "uploads"))
        self.assertEqual(data["jobs_db"], str(tmp_root / "jobs" / "jobs.sqlite3"))
        self.assertEqual(
            data["upload_limits"],
            {
                "max_upload_mb": 200.0,
                "max_video_duration_s": 180.0,
                "allowed_extensions": [".mp4"],
            },
        )
        self.assertFalse(data["model_loaded"])
        self.assertEqual(data["loaded_heavy_modules"], [])

    def test_list_runs_contains_expected_three_runs_sorted(self) -> None:
        res = self.client.get("/api/runs")
        self.assertEqual(res.status_code, 200)
        runs = res.get_json()["data"]
        by_id = {item["run_id"]: item for item in runs}

        for expected_id in (
            "20261201_230426_driving_01",
            "dryrun",
            "20261201_230238_driving_01",
        ):
            self.assertIn(expected_id, by_id)

        # Verify descending sort order by (started_at or "", run_id)
        sort_keys = [(r["started_at"] or "", r["run_id"]) for r in runs]
        self.assertEqual(sort_keys, sorted(sort_keys, reverse=True))

        ok_run = by_id["20261201_230426_driving_01"]
        self.assertEqual(ok_run["status"], "success")
        self.assertFalse(ok_run["dry_run"])
        self.assertTrue(ok_run["has_detections"])
        self.assertTrue(ok_run["has_keyframes"])
        self.assertTrue(ok_run["has_descriptions"])
        self.assertTrue(ok_run["validation_ok"])

        dry_run = by_id["dryrun"]
        self.assertEqual(dry_run["status"], "success")
        self.assertTrue(dry_run["dry_run"])
        self.assertTrue(dry_run["validation_ok"])

        failed_run = by_id["20261201_230238_driving_01"]
        self.assertEqual(failed_run["status"], "failed")
        self.assertFalse(failed_run["has_detections"])
        self.assertFalse(failed_run["validation_ok"])

    def test_success_run_detail_and_stats_view_numbers(self) -> None:
        res = self.client.get("/api/runs/20261201_230426_driving_01")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertEqual(payload["warnings"], [])
        data = payload["data"]

        self.assertEqual(data["status"], "success")
        self.assertFalse(data["dry_run"])
        self.assertEqual(
            data["validation"],
            {"summary": [], "detections": [], "keyframes": [], "descriptions": []},
        )
        self.assertIsNotNone(data["model_meta"]["yolo"])
        inkling = data["model_meta"]["inkling"]
        self.assertIsNotNone(inkling)
        self.assertEqual(inkling["frame_count"], 5)
        self.assertEqual(inkling["truncated_count"], 0)
        self.assertEqual(inkling["parse_failed_count"], 0)
        self.assertEqual(inkling["error_count"], 0)
        self.assertEqual(inkling["skipped_count"], 0)

        self.assertTrue(data["video"]["available"])
        self.assertEqual(
            data["video"]["url"], "/media/runs/20261201_230426_driving_01/video"
        )

        sv = data["stats_view"]
        self.assertEqual(sv["tracker_unique_ids"], 122)
        self.assertEqual(sv["class_id_sum"], 129)
        self.assertEqual(sv["multi_class_id_count"], 7)
        self.assertEqual(len(sv["multi_class_ids"]), 7)
        self.assertEqual(sv["short_tracks_le_5"], 36)
        self.assertEqual(
            sv["majority_class_counts"], {"car": 119, "truck": 2, "person": 1}
        )
        self.assertEqual(sv["track_length"], {"min": 1, "median": 10.0, "max": 508})
        self.assertEqual(sv["detections_without_track_id"], 0)
        self.assertEqual(sv["frames_processed"], 600)
        self.assertEqual(sv["frames_with_detections"], 595)
        self.assertEqual(sv["total_detections"], 3119)

        per_class_map = {row["class"]: row for row in sv["per_class"]}
        self.assertEqual(per_class_map["car"]["ids_seen_as_class"], 120)
        self.assertEqual(per_class_map["car"]["majority_id_count"], 119)
        self.assertEqual(per_class_map["truck"]["ids_seen_as_class"], 8)
        self.assertEqual(per_class_map["truck"]["majority_id_count"], 2)
        self.assertEqual(per_class_map["person"]["ids_seen_as_class"], 1)
        self.assertEqual(per_class_map["person"]["majority_id_count"], 1)

    def test_dryrun_detail_and_keyframes(self) -> None:
        res_detail = self.client.get("/api/runs/dryrun")
        self.assertEqual(res_detail.status_code, 200)
        data = res_detail.get_json()["data"]
        self.assertTrue(data["dry_run"])
        self.assertEqual(data["model_meta"]["inkling"]["skipped_count"], 5)

        res_kf = self.client.get("/api/runs/dryrun/keyframes")
        self.assertEqual(res_kf.status_code, 200)
        kfs = res_kf.get_json()["data"]
        self.assertEqual(len(kfs), 5)
        for item in kfs:
            self.assertEqual(item["inkling"]["status"], "skipped")

    def test_failed_run_without_detections_returns_200_with_warnings(self) -> None:
        res = self.client.get("/api/runs/20261201_230238_driving_01")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        data = payload["data"]
        self.assertEqual(data["status"], "failed")
        self.assertIsNone(data["stats_view"])
        self.assertIsNone(data["model_meta"]["yolo"])
        self.assertIsNone(data["model_meta"]["inkling"])
        self.assertGreater(len(payload["warnings"]), 0)

        for sub in ("keyframes", "timeline", "tracks", "frames/0"):
            err_res = self.client.get(f"/api/runs/20261201_230238_driving_01/{sub}")
            self.assertEqual(err_res.status_code, 404)
            self.assertEqual(err_res.get_json()["error"]["code"], "ARTIFACT_MISSING")

        log_res = self.client.get("/api/runs/20261201_230238_driving_01/logs/yolo")
        self.assertEqual(log_res.status_code, 200)

    def test_keyframes_join_and_frames_timeline_tracks_logs(self) -> None:
        res_kf = self.client.get("/api/runs/20261201_230426_driving_01/keyframes")
        self.assertEqual(res_kf.status_code, 200)
        kf_payload = res_kf.get_json()
        self.assertEqual(kf_payload["warnings"], [])
        kfs = kf_payload["data"]
        self.assertEqual(len(kfs), 5)
        self.assertEqual([k["frame_index"] for k in kfs], [60, 180, 300, 420, 540])
        for item in kfs:
            self.assertIsNotNone(item["inkling"])
            self.assertEqual(item["inkling"]["parse_status"], "ok")
            self.assertTrue(item["raw_url"].startswith("/media/runs/"))
            self.assertTrue(item["review_url"].startswith("/media/runs/"))

        res_fr = self.client.get("/api/runs/20261201_230426_driving_01/frames/60")
        self.assertEqual(res_fr.status_code, 200)
        fr_data = res_fr.get_json()["data"]
        self.assertEqual(fr_data["frame_index"], 60)
        self.assertEqual(fr_data["detection_count"], 7)

        res_fr_miss = self.client.get("/api/runs/20261201_230426_driving_01/frames/9999")
        self.assertEqual(res_fr_miss.status_code, 404)

        res_tl = self.client.get("/api/runs/20261201_230426_driving_01/timeline")
        self.assertEqual(res_tl.status_code, 200)
        tl = res_tl.get_json()["data"]
        self.assertEqual(tl["frame_count"], 600)
        self.assertEqual(len(tl["counts"]), 600)
        self.assertEqual(len(tl["track_counts"]), 600)

        res_tr = self.client.get("/api/runs/20261201_230426_driving_01/tracks")
        self.assertEqual(res_tr.status_code, 200)
        tracks = res_tr.get_json()["data"]
        self.assertEqual(len(tracks), 122)
        track_ids = [t["track_id"] for t in tracks]
        self.assertEqual(track_ids, sorted(track_ids))
        track_6 = next(t for t in tracks if t["track_id"] == 6)
        self.assertTrue(track_6["multi_class"])
        self.assertEqual(track_6["majority_class"], "car")

        res_log = self.client.get(
            "/api/runs/20261201_230426_driving_01/logs/yolo?lines=3"
        )
        self.assertEqual(res_log.status_code, 200)
        log_data = res_log.get_json()["data"]
        self.assertEqual(log_data["name"], "yolo")
        self.assertLessEqual(len(log_data["lines"]), 3)
        self.assertTrue(log_data["truncated"])

        res_bad_log = self.client.get(
            "/api/runs/20261201_230426_driving_01/logs/other"
        )
        self.assertEqual(res_bad_log.status_code, 400)

        res_bad_lines = self.client.get(
            "/api/runs/20261201_230426_driving_01/logs/yolo?lines=abc"
        )
        self.assertEqual(res_bad_lines.status_code, 400)

    def test_media_images_video_range_and_security(self) -> None:
        raw_res = self.client.get(
            "/media/runs/20261201_230426_driving_01/keyframes/raw/kf_00_f000060.jpg"
        )
        self.assertEqual(raw_res.status_code, 200)
        self.assertEqual(raw_res.mimetype, "image/jpeg")
        raw_res.close()

        rev_res = self.client.get(
            "/media/runs/20261201_230426_driving_01/keyframes/review/kf_00_f000060.jpg"
        )
        self.assertEqual(rev_res.status_code, 200)
        self.assertEqual(rev_res.mimetype, "image/jpeg")
        rev_res.close()

        vid_res = self.client.get(
            "/media/runs/20261201_230426_driving_01/video",
            headers={"Range": "bytes=0-1023"},
        )
        self.assertEqual(vid_res.status_code, 206)
        self.assertEqual(vid_res.mimetype, "video/mp4")
        self.assertEqual(len(vid_res.data), 1024)
        vid_res.close()

        # Path traversal & invalid filename checks -> 400
        for bad_url in (
            "/api/runs/..",
            "/media/runs/20261201_230426_driving_01/keyframes/raw/..%2Fsecret.jpg",
            "/media/runs/20261201_230426_driving_01/keyframes/raw/sub/kf_00_f000060.jpg",
            "/media/runs/20261201_230426_driving_01/keyframes/raw/not_an_image.png",
            "/media/runs/20261201_230426_driving_01/keyframes/other/kf_00_f000060.jpg",
        ):
            bad_res = self.client.get(bad_url)
            self.assertEqual(bad_res.status_code, 400, f"Expected 400 for {bad_url}")

        # Read-only method enforcement -> 405
        for post_url in ("/api/runs", "/api/health"):
            post_res = self.client.post(post_url)
            self.assertEqual(post_res.status_code, 405)
            self.assertEqual(post_res.get_json()["error"]["code"], "METHOD_NOT_ALLOWED")


class TestWebApiEdgeCasesAndEntrypoints(unittest.TestCase):
    """Test forbidden external video paths, incomplete runs, cache invalidation, and CLI entrypoints."""

    def test_external_video_forbidden_incomplete_run_and_cache_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proj_root = tmp_path / "proj"
            runs_root = proj_root / "runs" / "drive_review"
            run_dir = runs_root / "incomplete_run"
            run_dir.mkdir(parents=True)

            # Write run_config pointing outside project_root
            outside_file = tmp_path / "outside.mp4"
            outside_file.write_bytes(b"fake-mp4")
            cfg_path = run_dir / "run_config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "run_id": "incomplete_run",
                        "started_at": "2026-12-02T00:00:00+00:00",
                        "video": str(outside_file),
                    }
                ),
                encoding="utf-8",
            )

            app = create_app(
                runs_root=runs_root,
                project_root=proj_root,
                reviews_root=tmp_path / "reviews",
                uploads_root=tmp_path / "uploads",
                jobs_db=tmp_path / "jobs" / "jobs.sqlite3",
            )
            client = app.test_client()

            runs_res = client.get("/api/runs")
            self.assertEqual(runs_res.status_code, 200)
            items = runs_res.get_json()["data"]
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["status"], "incomplete")
            self.assertFalse(items[0]["validation_ok"])

            detail_res = client.get("/api/runs/incomplete_run")
            self.assertEqual(detail_res.status_code, 200)
            self.assertFalse(detail_res.get_json()["data"]["video"]["available"])

            vid_res = client.get("/media/runs/incomplete_run/video")
            self.assertEqual(vid_res.status_code, 403)
            self.assertEqual(vid_res.get_json()["error"]["code"], "FORBIDDEN_VIDEO_PATH")

            # Verify JSON cache invalidates when file content changes
            cfg_path.write_text(
                json.dumps(
                    {
                        "run_id": "incomplete_run",
                        "started_at": "2026-12-02T00:00:00+00:00",
                        "video": "samples/missing_inside.mp4",
                    }
                ),
                encoding="utf-8",
            )
            vid_res2 = client.get("/media/runs/incomplete_run/video")
            self.assertEqual(vid_res2.status_code, 404)

    def test_keyframe_inkling_mismatch_emits_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proj_root = tmp_path / "proj"
            runs_root = proj_root / "runs" / "drive_review"
            run_dir = runs_root / "mismatch_run"
            (run_dir / "inkling").mkdir(parents=True)

            (run_dir / "keyframes.json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "video": {
                            "path": "samples/driving_01.mp4",
                            "abs_path": "samples/driving_01.mp4",
                            "duration_s": 1.0,
                            "width": 640,
                            "height": 480,
                            "fps": 20.0,
                            "frame_count": 20,
                        },
                        "selection": {
                            "method": "uniform_time",
                            "max_keyframes": 1,
                            "target_times_s": [0.5],
                        },
                        "keyframes": [
                            {
                                "index": 0,
                                "frame_index": 10,
                                "time_s": 0.5,
                                "raw_image": "keyframes/raw/kf_00_f000010.jpg",
                                "review_image": "keyframes/review/kf_00_f000010.jpg",
                                "detection_count": 0,
                                "detections": [],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "inkling" / "descriptions.json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "frames": [
                            {
                                "index": 0,
                                "frame_index": 12,
                                "status": "ok",
                                "observation": "mismatch",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            app = create_app(
                runs_root=runs_root,
                project_root=proj_root,
                reviews_root=tmp_path / "reviews",
                uploads_root=tmp_path / "uploads",
                jobs_db=tmp_path / "jobs" / "jobs.sqlite3",
            )
            client = app.test_client()
            res = client.get("/api/runs/mismatch_run/keyframes")
            self.assertEqual(res.status_code, 200)
            payload = res.get_json()
            self.assertEqual(len(payload["data"]), 1)
            self.assertIsNone(payload["data"][0]["inkling"])
            self.assertGreaterEqual(len(payload["warnings"]), 2)

    def test_cli_entrypoints_help(self) -> None:
        for cmd in (
            [sys.executable, "-m", "web.review_server", "--help"],
            [sys.executable, "web/review_server.py", "--help"],
        ):
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{cmd} failed: {proc.stderr}")


class TestWebReviewStoreApi(unittest.TestCase):
    """Test Stage 9 per-frame user review status/memo store and API endpoints."""

    def test_put_get_progress_persistence_and_source_immutability(self) -> None:
        import hashlib

        run_id = "20261201_230426_driving_01"
        src_dir = REPO_ROOT / "runs" / "drive_review" / run_id
        tracked_files = [
            src_dir / "summary.json",
            src_dir / "run_config.json",
            src_dir / "detections.json",
            src_dir / "keyframes.json",
            src_dir / "inkling" / "descriptions.json",
        ]
        before_hashes = {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in tracked_files
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            reviews_root = tmp_path / "user_reviews"
            uploads_root = tmp_path / "uploads"
            jobs_db = tmp_path / "jobs" / "jobs.sqlite3"
            app = create_app(
                runs_root="runs/drive_review",
                project_root=REPO_ROOT,
                reviews_root=reviews_root,
                uploads_root=uploads_root,
                jobs_db=jobs_db,
            )
            client = app.test_client()

            # Initial GET /reviews -> 5 unreviewed items, 0.0%
            res_init = client.get(f"/api/runs/{run_id}/reviews")
            self.assertEqual(res_init.status_code, 200)
            init_data = res_init.get_json()["data"]
            self.assertTrue(init_data["available"])
            self.assertEqual(init_data["progress"]["total_keyframes"], 5)
            self.assertEqual(init_data["progress"]["decided_count"], 0)
            self.assertEqual(init_data["progress"]["progress_pct"], 0.0)
            self.assertEqual(
                [item["frame_index"] for item in init_data["items"]],
                [60, 180, 300, 420, 540],
            )
            for item in init_data["items"]:
                self.assertEqual(item["status"], "unreviewed")
                self.assertEqual(item["memo"], "")
                self.assertIsNone(item["updated_at"])
                self.assertFalse(item["saved"])

            # Save 4 statuses across different keyframes, including \r\n normalization and omitted memo
            updates = [
                (60, {"status": "reviewed", "memo": "line1\r\nline2"}),
                (180, {"status": "needs_fix", "memo": "bbox check needed"}),
                (300, {"status": "on_hold"}),
                (420, {"status": "unreviewed", "memo": "reopened"}),
            ]
            for fidx, body in updates:
                put_res = client.put(f"/api/runs/{run_id}/reviews/{fidx}", json=body)
                self.assertEqual(put_res.status_code, 200)
                put_data = put_res.get_json()["data"]
                self.assertEqual(put_data["item"]["frame_index"], fidx)
                self.assertEqual(put_data["item"]["status"], body["status"])
                self.assertTrue(put_data["item"]["saved"])
                self.assertIsNotNone(put_data["item"]["updated_at"])

            # Check single frame GET & \r\n normalization & omitted memo
            r60 = client.get(f"/api/runs/{run_id}/reviews/60").get_json()["data"]
            self.assertEqual(r60["status"], "reviewed")
            self.assertEqual(r60["memo"], "line1\nline2")
            self.assertTrue(r60["saved"])

            r300 = client.get(f"/api/runs/{run_id}/reviews/300").get_json()["data"]
            self.assertEqual(r300["status"], "on_hold")
            self.assertEqual(r300["memo"], "")

            r540 = client.get(f"/api/runs/{run_id}/reviews/540").get_json()["data"]
            self.assertEqual(r540["status"], "unreviewed")
            self.assertFalse(r540["saved"])

            # Check progress: 3 decided (reviewed=1, needs_fix=1, on_hold=1), 2 unreviewed -> 60.0% / 20.0%
            res_all = client.get(f"/api/runs/{run_id}/reviews").get_json()["data"]
            self.assertEqual(
                res_all["progress"],
                {
                    "total_keyframes": 5,
                    "decided_count": 3,
                    "progress_pct": 60.0,
                    "status_input_count": 3,
                    "status_input_pct": 60.0,
                    "completed_count": 1,
                    "completed_pct": 20.0,
                    "counts": {
                        "unreviewed": 2,
                        "reviewed": 1,
                        "needs_fix": 1,
                        "on_hold": 1,
                    },
                },
            )

            # Check /api/runs and /api/runs/<run_id> expose review_progress
            runs_list = client.get("/api/runs").get_json()["data"]
            by_id = {r["run_id"]: r for r in runs_list}
            self.assertEqual(by_id[run_id]["review_progress"], res_all["progress"])
            self.assertIsNone(by_id["20261201_230238_driving_01"]["review_progress"])

            detail_data = client.get(f"/api/runs/{run_id}").get_json()["data"]
            self.assertEqual(detail_data["review_progress"], res_all["progress"])

            # Check failed run GET /reviews returns 200 available=False
            failed_res = client.get("/api/runs/20261201_230238_driving_01/reviews")
            self.assertEqual(failed_res.status_code, 200)
            failed_payload = failed_res.get_json()
            self.assertFalse(failed_payload["data"]["available"])
            self.assertIsNone(failed_payload["data"]["storage_file"])
            self.assertIsNone(failed_payload["data"]["progress"])
            self.assertEqual(failed_payload["data"]["items"], [])
            self.assertGreater(len(failed_payload["warnings"]), 0)

            # Simulate server restart by creating a new app instance on same reviews_root
            app2 = create_app(
                runs_root="runs/drive_review",
                project_root=REPO_ROOT,
                reviews_root=reviews_root,
                uploads_root=uploads_root,
                jobs_db=jobs_db,
            )
            client2 = app2.test_client()
            reloaded = client2.get(f"/api/runs/{run_id}/reviews/180").get_json()["data"]
            self.assertEqual(reloaded["status"], "needs_fix")
            self.assertEqual(reloaded["memo"], "bbox check needed")
            self.assertTrue(reloaded["saved"])

        # Verify source files under runs/drive_review were not touched
        after_hashes = {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in tracked_files
        }
        self.assertEqual(before_hashes, after_hashes)
        self.assertEqual(set(HEAVY_MODULES) & set(sys.modules), set())

    def test_isolation_across_runs_with_same_frame_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proj_root = tmp_path / "proj"
            runs_root = proj_root / "runs" / "drive_review"
            reviews_root = proj_root / "runs" / "user_reviews"

            for rid in ("run_a", "run_b"):
                rdir = runs_root / rid
                rdir.mkdir(parents=True)
                (rdir / "keyframes.json").write_text(
                    json.dumps(
                        {
                            "schema_version": "1.0",
                            "video": {
                                "path": "samples/v.mp4",
                                "abs_path": "samples/v.mp4",
                                "duration_s": 5.0,
                                "width": 640,
                                "height": 480,
                                "fps": 20.0,
                                "frame_count": 100,
                            },
                            "selection": {
                                "method": "uniform_time",
                                "max_keyframes": 1,
                                "target_times_s": [3.0],
                            },
                            "keyframes": [
                                {
                                    "index": 0,
                                    "frame_index": 60,
                                    "time_s": 3.0,
                                    "raw_image": "keyframes/raw/kf_00_f000060.jpg",
                                    "review_image": "keyframes/review/kf_00_f000060.jpg",
                                    "detection_count": 0,
                                    "detections": [],
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

            app = create_app(
                runs_root=runs_root,
                project_root=proj_root,
                reviews_root=reviews_root,
                uploads_root=proj_root / "runs" / "uploads",
                jobs_db=proj_root / "runs" / "jobs" / "jobs.sqlite3",
            )
            client = app.test_client()

            res_a = client.put(
                "/api/runs/run_a/reviews/60",
                json={"status": "reviewed", "memo": "run A memo"},
            )
            self.assertEqual(res_a.status_code, 200)

            got_a = client.get("/api/runs/run_a/reviews/60").get_json()["data"]
            got_b = client.get("/api/runs/run_b/reviews/60").get_json()["data"]
            self.assertEqual(got_a["status"], "reviewed")
            self.assertEqual(got_a["memo"], "run A memo")
            self.assertEqual(got_b["status"], "unreviewed")
            self.assertEqual(got_b["memo"], "")
            self.assertFalse(got_b["saved"])

    def test_review_validation_and_error_responses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = create_app(
                runs_root="runs/drive_review",
                project_root=REPO_ROOT,
                reviews_root=tmp_path / "reviews",
                uploads_root=tmp_path / "uploads",
                jobs_db=tmp_path / "jobs" / "jobs.sqlite3",
            )
            client = app.test_client()
            run_id = "20261201_230426_driving_01"

            # Missing & invalid run_id
            self.assertEqual(client.get("/api/runs/nonexistent_run/reviews").status_code, 404)
            self.assertEqual(client.get("/api/runs/../reviews").status_code, 400)
            self.assertEqual(
                client.put("/api/runs/nonexistent_run/reviews/60", json={"status": "reviewed"}).status_code,
                404,
            )

            # Invalid frame_index (negative / non-integer) -> 400 INVALID_FRAME_INDEX
            for bad_fidx in ("-1", "abc", "1.5"):
                r_get = client.get(f"/api/runs/{run_id}/reviews/{bad_fidx}")
                self.assertEqual(r_get.status_code, 400)
                self.assertEqual(r_get.get_json()["error"]["code"], "INVALID_FRAME_INDEX")

                r_put = client.put(
                    f"/api/runs/{run_id}/reviews/{bad_fidx}",
                    json={"status": "reviewed"},
                )
                self.assertEqual(r_put.status_code, 400)
                self.assertEqual(r_put.get_json()["error"]["code"], "INVALID_FRAME_INDEX")

            # Non-keyframe frame_index -> 404 FRAME_NOT_FOUND
            r_non_kf = client.get(f"/api/runs/{run_id}/reviews/61")
            self.assertEqual(r_non_kf.status_code, 404)
            self.assertEqual(r_non_kf.get_json()["error"]["code"], "FRAME_NOT_FOUND")

            # Failed run without keyframes.json -> 404 ARTIFACT_MISSING for single frame
            r_missing_kf = client.put(
                "/api/runs/20261201_230238_driving_01/reviews/60",
                json={"status": "reviewed"},
            )
            self.assertEqual(r_missing_kf.status_code, 404)
            self.assertEqual(r_missing_kf.get_json()["error"]["code"], "ARTIFACT_MISSING")

            # Invalid JSON body -> 400 INVALID_JSON
            for raw_body in (b"{broken", b"[]", b"null"):
                r_json = client.put(
                    f"/api/runs/{run_id}/reviews/60",
                    data=raw_body,
                    content_type="application/json",
                )
                self.assertEqual(r_json.status_code, 400)
                self.assertEqual(r_json.get_json()["error"]["code"], "INVALID_JSON")

            # Invalid status -> 400 INVALID_REVIEW_STATUS
            for bad_status in ("approved", "", 123, None):
                r_st = client.put(
                    f"/api/runs/{run_id}/reviews/60",
                    json={"status": bad_status},
                )
                self.assertEqual(r_st.status_code, 400)
                self.assertEqual(r_st.get_json()["error"]["code"], "INVALID_REVIEW_STATUS")

            # Non-string memo -> 400 INVALID_REVIEW_MEMO
            for bad_memo in (123, None, ["a"]):
                r_memo = client.put(
                    f"/api/runs/{run_id}/reviews/60",
                    json={"status": "reviewed", "memo": bad_memo},
                )
                self.assertEqual(r_memo.status_code, 400)
                self.assertEqual(r_memo.get_json()["error"]["code"], "INVALID_REVIEW_MEMO")

            # Memo > 4000 chars -> 400 MEMO_TOO_LONG
            r_long = client.put(
                f"/api/runs/{run_id}/reviews/60",
                json={"status": "reviewed", "memo": "a" * 4001},
            )
            self.assertEqual(r_long.status_code, 400)
            self.assertEqual(r_long.get_json()["error"]["code"], "MEMO_TOO_LONG")

            # Method not allowed on read-only endpoints & collection endpoint -> 405
            for method, url in (
                ("PUT", "/api/runs"),
                ("POST", f"/api/runs/{run_id}/keyframes"),
                ("PUT", f"/api/runs/{run_id}/frames/60"),
                ("POST", f"/api/runs/{run_id}/reviews"),
                ("POST", f"/api/runs/{run_id}/reviews/60"),
            ):
                resp = client.open(url, method=method)
                self.assertEqual(resp.status_code, 405, f"Expected 405 for {method} {url}")
                err = resp.get_json()["error"]
                self.assertEqual(err["code"], "METHOD_NOT_ALLOWED")
                self.assertEqual(err["message"], "Method not allowed for this endpoint")


if __name__ == "__main__":
    unittest.main()
