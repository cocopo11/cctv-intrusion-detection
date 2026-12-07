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
    compute_file_sha256,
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


def _build_test_registry(tmp_root: Path) -> tuple[dict, Path, Path]:
    w_def = tmp_root / "weights_default.pt"
    w_v2 = tmp_root / "weights_v2.pt"
    w_def.write_bytes(b"FAKE_DEFAULT_COCO_WEIGHTS_V1")
    w_v2.write_bytes(b"FAKE_DRIVE_V2_WEIGHTS_EP49")
    sha_def = hashlib.sha256(w_def.read_bytes()).hexdigest()
    sha_v2 = hashlib.sha256(w_v2.read_bytes()).hexdigest()

    registry = {
        DEFAULT_MODEL_ID: {
            "model_id": DEFAULT_MODEL_ID,
            "label": "기본 모델 (YOLO11n COCO)",
            "short_label": "기본 모델",
            "version": "yolo11n-coco-v1",
            "experimental": False,
            "is_default": True,
            "weights_relpath": w_def.name,
            "expected_sha256": sha_def,
            "class_schema": "coco80",
            "supported_classes": ["person", "bicycle", "car", "motorcycle", "bus", "truck"],
            "class_id_map": {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7},
            "description": "default",
        },
        V2_DRIVE_MODEL_ID: {
            "model_id": V2_DRIVE_MODEL_ID,
            "label": "주행 특화 v2 — 실험 (BDD100K 5k)",
            "short_label": "주행 특화 v2 — 실험",
            "version": "yolo11n-bdd100k-2018-v2-ep49",
            "experimental": True,
            "is_default": False,
            "weights_relpath": w_v2.name,
            "expected_sha256": sha_v2,
            "class_schema": "bdd100k_6cls",
            "supported_classes": ["person", "bicycle", "car", "motorcycle", "bus", "truck"],
            "class_id_map": {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 4, "truck": 5},
            "description": "v2 exp",
        },
    }
    return registry, w_def, w_v2


class TestModelSelectionStage20(unittest.TestCase):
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
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg, _, _ = _build_test_registry(root)
            app = create_app(
                runs_root=root / "runs",
                project_root=root,
                reviews_root=root / "reviews",
                uploads_root=root / "uploads",
                jobs_db=root / "jobs" / "jobs.sqlite3",
                probe_runner=_fake_probe,
                model_registry=reg,
            )
            client = app.test_client()

            # Health & models endpoints do not load heavy modules
            r_health = client.get("/api/health").get_json()["data"]
            self.assertFalse(r_health["model_loaded"])
            self.assertEqual(r_health["default_model_id"], DEFAULT_MODEL_ID)

            r_models = client.get("/api/models").get_json()["data"]
            self.assertEqual(r_models["default_model_id"], DEFAULT_MODEL_ID)
            self.assertEqual(len(r_models["models"]), 2)
            self.assertTrue(all(m["available"] for m in r_models["models"]))

            # Upload dummy mp4
            up = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"fake mp4 bytes"), "sample.mp4")},
                content_type="multipart/form-data",
            )
            self.assertEqual(up.status_code, 201)
            upload_id = up.get_json()["data"]["upload_id"]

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
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg, _, w_v2 = _build_test_registry(root)
            app = create_app(
                runs_root=root / "runs",
                project_root=root,
                reviews_root=root / "reviews",
                uploads_root=root / "uploads",
                jobs_db=root / "jobs" / "jobs.sqlite3",
                probe_runner=_fake_probe,
                model_registry=reg,
            )
            client = app.test_client()
            up_id = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"mp4"), "s.mp4")},
                content_type="multipart/form-data",
            ).get_json()["data"]["upload_id"]

            # 1) Missing v2 weights -> 409 WEIGHTS_MISSING (no silent fallback)
            w_v2.unlink()
            models_data = client.get("/api/models").get_json()["data"]["models"]
            v2_entry = next(m for m in models_data if m["model_id"] == V2_DRIVE_MODEL_ID)
            self.assertFalse(v2_entry["available"])
            self.assertEqual(v2_entry["unavailable_reason"], "WEIGHTS_MISSING")

            r_miss = client.post("/api/jobs", json={"upload_id": up_id, "config": {"model_id": V2_DRIVE_MODEL_ID}})
            self.assertEqual(r_miss.status_code, 409)
            self.assertEqual(r_miss.get_json()["error"]["code"], "WEIGHTS_MISSING")

            # 2) Tampered v2 weights -> 409 WEIGHTS_HASH_MISMATCH
            w_v2.write_bytes(b"TAMPERED_WEIGHTS_CONTENT")
            r_tamper = client.post("/api/jobs", json={"upload_id": up_id, "config": {"model_id": V2_DRIVE_MODEL_ID}})
            self.assertEqual(r_tamper.status_code, 409)
            self.assertEqual(r_tamper.get_json()["error"]["code"], "WEIGHTS_HASH_MISMATCH")

            # 3) Worker pre-execution hash check fails job if weights tampered AFTER enqueue
            w_v2.write_bytes(b"FAKE_DRIVE_V2_WEIGHTS_EP49")
            r_ok = client.post("/api/jobs", json={"upload_id": up_id, "config": {"model_id": V2_DRIVE_MODEL_ID}})
            self.assertEqual(r_ok.status_code, 201)
            job_id = r_ok.get_json()["data"]["job"]["job_id"]

            # Tamper after enqueue!
            w_v2.write_bytes(b"TAMPERED_AFTER_ENQUEUE")
            job_store = app.extensions["job_store"]
            worker = JobWorker(store=job_store, poll_interval=0.1)
            worker.run(once=True)
            j_after = job_store.get_job(job_id)
            self.assertEqual(j_after["status"], "failed")
            self.assertIn("SHA-256 mismatch", j_after["error_message"] or "")

    def test_per_model_dedup_and_idempotency_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg, _, _ = _build_test_registry(root)
            app = create_app(
                runs_root=root / "runs",
                project_root=root,
                reviews_root=root / "reviews",
                uploads_root=root / "uploads",
                jobs_db=root / "jobs" / "jobs.sqlite3",
                probe_runner=_fake_probe,
                model_registry=reg,
            )
            client = app.test_client()
            up_id = client.post(
                "/api/uploads",
                data={"file": (io.BytesIO(b"mp4"), "s.mp4")},
                content_type="multipart/form-data",
            ).get_json()["data"]["upload_id"]

            # Default model job
            r1 = client.post(
                "/api/jobs",
                json={"upload_id": up_id, "idempotency_key": "k_shared", "config": {"model_id": DEFAULT_MODEL_ID}},
            )
            self.assertEqual(r1.status_code, 201)
            j1 = r1.get_json()["data"]["job"]

            # Same idempotency_key + DIFFERENT model -> 409 IDEMPOTENCY_KEY_CONFLICT
            r_conf = client.post(
                "/api/jobs",
                json={"upload_id": up_id, "idempotency_key": "k_shared", "config": {"model_id": V2_DRIVE_MODEL_ID}},
            )
            self.assertEqual(r_conf.status_code, 409)
            self.assertEqual(r_conf.get_json()["error"]["code"], "IDEMPOTENCY_KEY_CONFLICT")

            # Same upload + SAME model (different key) -> active deduplication (200)
            r_dedup = client.post(
                "/api/jobs",
                json={"upload_id": up_id, "idempotency_key": "k_other", "config": {"model_id": DEFAULT_MODEL_ID}},
            )
            self.assertEqual(r_dedup.status_code, 200)
            self.assertTrue(r_dedup.get_json()["data"]["deduplicated"])
            self.assertEqual(r_dedup.get_json()["data"]["job"]["job_id"], j1["job_id"])

            # Same upload + DIFFERENT model (new key) -> separate job (201)
            r2 = client.post(
                "/api/jobs",
                json={"upload_id": up_id, "idempotency_key": "k_v2", "config": {"model_id": V2_DRIVE_MODEL_ID}},
            )
            self.assertEqual(r2.status_code, 201)
            j2 = r2.get_json()["data"]["job"]
            self.assertNotEqual(j1["job_id"], j2["job_id"])
            self.assertEqual(j2["model"]["model_id"], V2_DRIVE_MODEL_ID)

            # Verify worker command passes pinned model path & expected SHA-256
            raw_job = {
                "abs_path": str(root / "uploads" / "s.mp4"),
                "run_id": j2["run_id"],
                "config_json": json.dumps(j2["config"]),
            }
            cmd = build_drive_review_command(
                job=raw_job,
                project_root=root,
                runs_root=root / "runs",
                yolo_python="python3",
                inkling_python="python3",
            )
            self.assertIn("--model-id", cmd)
            self.assertIn(V2_DRIVE_MODEL_ID, cmd)
            self.assertIn("--expected-weights-sha256", cmd)

    def test_legacy_job_and_legacy_run_compatibility_no_fabricated_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            reg, _, _ = _build_test_registry(root)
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

            app = create_app(
                runs_root=runs_root,
                project_root=root,
                reviews_root=root / "reviews",
                uploads_root=root / "uploads",
                jobs_db=root / "jobs" / "jobs.sqlite3",
                probe_runner=_fake_probe,
                model_registry=reg,
            )
            client = app.test_client()

            # Legacy run preserves original class_id 5/7 and does NOT fabricate weights_sha256
            detail = client.get("/api/runs/20261201_legacy_run").get_json()["data"]
            ysum = detail["model_meta"]["yolo_summary"]
            self.assertTrue(ysum["legacy"])
            self.assertIsNone(ysum["weights_sha256"])
            fr = client.get("/api/runs/20261201_legacy_run/frames/0").get_json()["data"]
            self.assertEqual([(d["class_id"], d["class_name"]) for d in fr["detections"]], [(5, "bus"), (7, "truck")])

            # Insert legacy job row directly into SQLite (no model_id in config_json)
            job_store = app.extensions["job_store"]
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
