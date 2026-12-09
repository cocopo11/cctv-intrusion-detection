"""Unit & API integration tests for YOLO model selection, class mapping, and compatibility."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from web.job_worker import JobWorker, build_drive_review_command  # noqa: E402
from web.review_server import create_app  # noqa: E402
from yolo_model_registry import (  # noqa: E402
    DEFAULT_MODEL_ID,
    V2_DRIVE_MODEL_ID,
    MODEL_REGISTRY,
    V3_DRIVE_MODEL_ID,
    normalize_canonical_class_names,
    resolve_model_classes,
)


def _fake_probe(_video_path: Path, _yolo_python: str, _project_root: Path) -> dict:
    return {
        "width": 1164,
        "height": 874,
        "fps": 20.0,
        "frame_count": 600,
        "duration_s": 30.0,
    }


class TestModelSelection(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.registry = {}
        for model_id, spec in MODEL_REGISTRY.items():
            path = self.root / f"{model_id}.pt"
            content = model_id.encode()
            path.write_bytes(content)
            self.registry[model_id] = {
                **spec, "weights_relpath": path.name,
                "expected_sha256": hashlib.sha256(content).hexdigest(),
            }
        self.app = create_app(
            runs_root=self.root / "runs",
            project_root=self.root,
            reviews_root=self.root / "reviews",
            uploads_root=self.root / "uploads",
            jobs_db=self.root / "jobs" / "jobs.sqlite3",
            probe_runner=_fake_probe,
            model_registry=self.registry,
        )
        self.client = self.app.test_client()
        self.store = self.app.extensions["job_store"]

    def upload(self):
        response = self.client.post(
            "/api/uploads", data={"file": (io.BytesIO(b"mp4"), "sample.mp4")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 201)
        return response.get_json()["data"]["upload_id"]

    def test_production_registry_pins(self):
        pins = {
            "yolo11n_coco_default": ("yolo11n.pt", "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
            "yolo11n_drive_v2_exp": ("runs/yolo_finetune/train_v2_50ep_seed42/weights/best.pt", "96e4b3b1d622394d6661c6415b7bafe1b3c06299a52a958567f3b54f8c595e2c"),
            "yolo11n_drive_v3_exp": ("runs/yolo_finetune/train_v3_50ep_seed42/weights/best.pt", "6f46b4f41c33350fae079b6373ef181aeed57dde3551fa3e232961891b0d4229"),
        }
        self.assertEqual(list(MODEL_REGISTRY), list(pins))
        self.assertEqual(DEFAULT_MODEL_ID, "yolo11n_coco_default")
        classes = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
        for model_id, (path, digest) in pins.items():
            with self.subTest(model_id=model_id):
                spec = MODEL_REGISTRY[model_id]
                default = model_id == DEFAULT_MODEL_ID
                self.assertEqual(spec["is_default"], default)
                self.assertEqual(spec["experimental"], not default)
                self.assertEqual(spec["weights_relpath"], path)
                self.assertEqual(spec["expected_sha256"], digest)
                self.assertEqual(spec["supported_classes"], classes)
                self.assertEqual(spec["class_schema"], "coco80" if default else "bdd100k_6cls")
                ids = [0, 1, 2, 3, 5, 7] if default else range(6)
                self.assertEqual(spec["class_id_map"], dict(zip(classes, ids)))

    def test_class_mapping_coco80_vs_bdd6cls_bus_truck(self) -> None:
        coco_names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane", 5: "bus", 6: "train", 7: "truck"}
        v2_names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "bus", 5: "truck"}
        cls_arg = "person,bicycle,car,motorcycle,bus,truck"

        ids_coco, map_coco = resolve_model_classes(cls_arg, coco_names)
        ids_v2, map_v2 = resolve_model_classes(cls_arg, v2_names)

        self.assertEqual(ids_coco, [0, 1, 2, 3, 5, 7])
        self.assertEqual(map_coco, {"0": "person", "1": "bicycle", "2": "car", "3": "motorcycle", "5": "bus", "7": "truck"})

        self.assertEqual(ids_v2, [0, 1, 2, 3, 4, 5])
        self.assertEqual(map_v2, {"0": "person", "1": "bicycle", "2": "car", "3": "motorcycle", "4": "bus", "5": "truck"})

        # Alias normalization works for both models
        self.assertEqual(normalize_canonical_class_names("pedestrian,bike,motor,truck"), ["person", "bicycle", "motorcycle", "truck"])
        ids_alias, _ = resolve_model_classes("bike,motor,bus,truck", v2_names)
        self.assertEqual(ids_alias, [1, 3, 4, 5])

    def test_api_models_reject_unregistered_and_arbitrary_paths(self) -> None:
        client = self.client
        # Health & models endpoints do not load heavy modules
        r_health = client.get("/api/health").get_json()["data"]
        self.assertFalse(r_health["model_loaded"])
        self.assertEqual(r_health["default_model_id"], DEFAULT_MODEL_ID)

        r_models = client.get("/api/models").get_json()["data"]
        self.assertEqual(r_models["default_model_id"], DEFAULT_MODEL_ID)
        self.assertEqual([m["model_id"] for m in r_models["models"]], list(MODEL_REGISTRY))
        self.assertEqual(client.get("/api/health").get_json()["data"]["loaded_heavy_modules"], [])
        self.assertTrue(all(m["available"] for m in r_models["models"]))

        upload_id = self.upload()

        # Reject unregistered model_id
        r_bad = client.post(
            "/api/jobs",
            json={"upload_id": upload_id, "config": {"model_id": "unknown_model"}},
        )
        self.assertEqual(r_bad.status_code, 400)
        self.assertEqual(r_bad.get_json()["error"]["code"], "INVALID_MODEL_ID")

        # Reject arbitrary weights path or URL
        for bad_field, bad_val in (
            ("weights", "/etc/passwd"),
            ("model", "https://evil.example/a.pt"),
            ("weights_path", "runs/other.pt"),
            ("model_url", "http://example.com/m.pt"),
        ):
            r_arb = client.post(
                "/api/jobs",
                json={"upload_id": upload_id, "config": {bad_field: bad_val}},
            )
            self.assertEqual(r_arb.status_code, 400)
            self.assertEqual(r_arb.get_json()["error"]["code"], "ARBITRARY_MODEL_NOT_ALLOWED")

    def test_missing_weights_and_hash_mismatch_never_fallback(self) -> None:
        upload_id = self.upload()
        worker = JobWorker(store=self.store, poll_interval=0.1)
        for model_id in (V2_DRIVE_MODEL_ID, V3_DRIVE_MODEL_ID):
            path = self.root / self.registry[model_id]["weights_relpath"]
            payload = {"upload_id": upload_id, "config": {"model_id": model_id}}
            for reason, message in (("WEIGHTS_MISSING", "missing"), ("WEIGHTS_HASH_MISMATCH", "SHA-256 mismatch")):
                with self.subTest(model_id=model_id, reason=reason):
                    queued = self.client.post("/api/jobs", json=payload)
                    self.assertEqual(queued.status_code, 201)
                    job_id = queued.get_json()["data"]["job"]["job_id"]
                    if reason == "WEIGHTS_MISSING":
                        path.unlink()
                    else:
                        path.write_bytes(b"tampered")
                    before = len(self.store.list_jobs())
                    models = self.client.get("/api/models").get_json()["data"]["models"]
                    entry = next(m for m in models if m["model_id"] == model_id)
                    self.assertFalse(entry["available"])
                    self.assertEqual(entry["unavailable_reason"], reason)
                    refused = self.client.post("/api/jobs", json=payload)
                    self.assertEqual(refused.status_code, 409)
                    self.assertEqual(refused.get_json()["error"]["code"], reason)
                    self.assertEqual(len(self.store.list_jobs()), before)

                    with patch("web.job_worker.subprocess.Popen") as launch:
                        worker.run(once=True)
                        launch.assert_not_called()
                    job = self.store.get_job(job_id)
                    self.assertEqual(job["status"], "failed")
                    self.assertIn(message, job["error_message"])
                    path.write_bytes(model_id.encode())

    def test_per_model_dedup_and_idempotency_conflict(self) -> None:
        upload_id = self.upload()
        job_ids = set()
        for model_id, spec in self.registry.items():
            with self.subTest(model_id=model_id):
                payload = {"upload_id": upload_id, "idempotency_key": model_id, "config": {"model_id": model_id}}
                response = self.client.post("/api/jobs", json=payload)
                self.assertEqual(response.status_code, 201)
                job = response.get_json()["data"]["job"]
                self.assertEqual(job["model"]["model_id"], model_id)
                self.assertNotIn(job["job_id"], job_ids)
                job_ids.add(job["job_id"])

                duplicate = self.client.post("/api/jobs", json={**payload, "idempotency_key": model_id + "_retry"})
                self.assertEqual(duplicate.status_code, 200)
                self.assertTrue(duplicate.get_json()["data"]["deduplicated"])
                self.assertEqual(duplicate.get_json()["data"]["job"]["job_id"], job["job_id"])

                cmd = build_drive_review_command(
                    job={"abs_path": "sample.mp4", "run_id": job["run_id"], "config_json": json.dumps(job["config"])},
                    project_root=self.root, runs_root=self.root / "runs", yolo_python="python3", inkling_python="python3",
                )
                self.assertEqual(cmd[cmd.index("--model-id") + 1], model_id)
                self.assertEqual(cmd[cmd.index("--model") + 1], str(self.root / spec["weights_relpath"]))
                self.assertEqual(cmd[cmd.index("--expected-weights-sha256") + 1], spec["expected_sha256"])

        conflict = self.client.post("/api/jobs", json={
            "upload_id": upload_id, "idempotency_key": DEFAULT_MODEL_ID, "config": {"model_id": V3_DRIVE_MODEL_ID},
        })
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(conflict.get_json()["error"]["code"], "IDEMPOTENCY_KEY_CONFLICT")
        self.assertEqual(self.client.get("/api/health").get_json()["data"]["loaded_heavy_modules"], [])

    def test_legacy_job_and_legacy_run_compatibility_no_fabricated_hash(self) -> None:
        root = self.root
        client = self.client
        runs_root = root / "runs"
        legacy_run = runs_root / "20261201_legacy_run"
        legacy_run.mkdir(parents=True)
        # Legacy COCO run: bus=5, truck=7, NO model_id, NO weights_sha256
        det_doc = {
            "schema_version": "1.0",
            "video": {"path": "samples/driving_01.mp4", "abs_path": str(root / "s.mp4"), "duration_s": 1.0, "width": 640, "height": 360, "fps": 20.0, "frame_count": 1},
            "model": {"weights": "yolo11n.pt", "device": "cpu", "imgsz": 640, "conf": 0.4, "iou": 0.5, "tracker": "bytetrack.yaml", "classes": {"5": "bus", "7": "truck"}},
            "timing": {"model_load_s": 0.1, "inference_s": 0.1, "total_s": 0.2, "throughput_fps": 10.0},
            "gpu": {"torch_max_allocated_mib": None, "torch_max_reserved_mib": None, "nvidia_smi_baseline_mib": None, "nvidia_smi_peak_mib": None},
            "stats": {"frames_processed": 1, "frames_with_detections": 1, "total_detections": 2, "unique_track_ids_total": 2, "per_class": {"bus": {"detections": 1, "unique_track_ids": 1}, "truck": {"detections": 1, "unique_track_ids": 1}}},
            "frames": [{"frame_index": 0, "time_s": 0.0, "detection_count": 2, "detections": [
                {"class_id": 5, "class_name": "bus", "confidence": 0.9, "bbox_xyxy": [10, 10, 100, 100], "track_id": 1},
                {"class_id": 7, "class_name": "truck", "confidence": 0.85, "bbox_xyxy": [120, 10, 220, 100], "track_id": 2},
            ]}],
        }
        (legacy_run / "detections.json").write_text(json.dumps(det_doc), encoding="utf-8")

        # Legacy run preserves original class_id 5/7 and does NOT fabricate weights_sha256
        detail = client.get("/api/runs/20261201_legacy_run").get_json()["data"]
        ysum = detail["model_meta"]["yolo_summary"]
        self.assertTrue(ysum["legacy"])
        self.assertIsNone(ysum["weights_sha256"])
        fr = client.get("/api/runs/20261201_legacy_run/frames/0").get_json()["data"]
        self.assertEqual([(d["class_id"], d["class_name"]) for d in fr["detections"]], [(5, "bus"), (7, "truck")])

        self.assertIsNone(ysum["model_id"])
        (legacy_run / "keyframes.json").write_text(json.dumps({
            "keyframes": [{"frame_index": 0, "index": 0, "time_s": 0.0}],
        }), encoding="utf-8")
        review_url = "/api/runs/20261201_legacy_run/reviews/0"
        review = {"status": "reviewed", "memo": "bus and truck"}
        self.assertEqual(client.put(review_url, json=review).status_code, 200)
        saved = client.get(review_url).get_json()["data"]
        self.assertEqual((saved["status"], saved["memo"]), ("reviewed", "bus and truck"))

        # Insert legacy job row directly into SQLite (no model_id in config_json)
        job_store = self.store
        up_id = client.post(
            "/api/uploads",
            data={"file": (io.BytesIO(b"mp4"), "s.mp4")},
            content_type="multipart/form-data",
        ).get_json()["data"]["upload_id"]
        conn = sqlite3.connect(str(job_store.jobs_db))
        conn.execute(
            """INSERT INTO jobs (job_id, upload_id, idempotency_key, config_json, config_hash, status, run_id, log_path, created_at)
               VALUES ('job_legacy_01', ?, NULL, ?, 'legacyhash', 'succeeded', '20261201_legacy_run', 'jobs/logs/legacy.log', '2026-12-01T00:00:00+00:00')""",
            (up_id, json.dumps({"classes": "person,car", "conf": 0.4, "max_keyframes": 5, "skip_inkling": False, "dry_run": False})),
        )
        conn.commit()
        conn.close()

        lj = client.get("/api/jobs/job_legacy_01").get_json()["data"]
        self.assertTrue(lj["model"]["legacy"])
        self.assertIsNone(lj["model"]["weights_sha256"])
        self.assertIsNone(lj["model"]["model_id"])


if __name__ == "__main__":
    unittest.main()
