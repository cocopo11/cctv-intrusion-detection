"""Unit tests for public static demo export sanitization and data integrity."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from export_public_demo import (  # noqa: E402
    DEMO_FORMAT_VERSION,
    FORBIDDEN_EXPORT_RE,
    MULTI_DEMO_FORMAT_VERSION,
    default_multi_model_specs,
    export_multi_model_public_demo,
    export_public_demo,
)

SOURCE_RUN_DIR = REPO_ROOT / "runs" / "drive_review" / "20261201_230426_driving_01"
SOURCE_VIDEO = REPO_ROOT / "samples" / "driving_01.mp4"


class PublicDemoExportTests(unittest.TestCase):
    """Verify public demo exporter without mutating original runs/ or samples/."""

    @unittest.skipUnless(
        SOURCE_RUN_DIR.is_dir() and SOURCE_VIDEO.is_file(),
        "Local verified run and comma2k19 sample video are required.",
    )
    def test_export_sanitized_bundle_and_preserve_originals(self) -> None:
        orig_summary_hash = hashlib.sha256(
            (SOURCE_RUN_DIR / "summary.json").read_bytes()
        ).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "demo"
            res = export_public_demo(
                run_dir=SOURCE_RUN_DIR,
                video_path=SOURCE_VIDEO,
                out_dir=out_dir,
                project_root=REPO_ROOT,
            )
            self.assertEqual(res["source_run_id"], "20261201_230426_driving_01")
            self.assertEqual(res["demo_format_version"], DEMO_FORMAT_VERSION)
            self.assertEqual(res["keyframes_exported"], 5)
            self.assertEqual(res["images_copied"], 10)
            self.assertTrue((out_dir / ".nojekyll").is_file())
            self.assertTrue((out_dir / "media" / "driving_01.mp4").is_file())

            # Check JSON contents and strict sanitization
            manifest = json.loads((out_dir / "data" / "manifest.json").read_text("utf-8"))
            detail = json.loads((out_dir / "data" / "run_detail.json").read_text("utf-8"))
            keyframes = json.loads((out_dir / "data" / "keyframes.json").read_text("utf-8"))
            tracks = json.loads((out_dir / "data" / "tracks.json").read_text("utf-8"))

            self.assertEqual(manifest["demo_format_version"], "1.0")
            self.assertEqual(manifest["source_run_id"], "20261201_230426_driving_01")
            self.assertEqual(manifest["sample_source"]["dataset"], "commaai/comma2k19")
            self.assertEqual(manifest["sample_source"]["license"], "MIT")

            sv = detail["stats_view"]
            self.assertEqual(sv["tracker_unique_ids"], 122)
            self.assertEqual(sv["class_id_sum"], 129)
            self.assertEqual(sv["multi_class_id_count"], 7)
            self.assertEqual(sv["short_tracks_le_5"], 36)
            self.assertEqual(detail["video"]["url"], "./media/driving_01.mp4")

            self.assertEqual(len(keyframes), 5)
            for kf in keyframes:
                self.assertTrue(kf["raw_url"].startswith("./media/keyframes/raw/"))
                self.assertTrue(kf["review_url"].startswith("./media/keyframes/review/"))
                self.assertTrue((out_dir / kf["raw_image"]).is_file())
                self.assertTrue((out_dir / kf["review_image"]).is_file())
                self.assertEqual(kf["inkling"]["status"], "ok")

            self.assertEqual(len(tracks), 122)

            # No personal/absolute paths, logs, uploads, or DB references in exported JSON
            for name in ("manifest.json", "run_detail.json", "keyframes.json", "tracks.json"):
                raw_text = (out_dir / "data" / name).read_text(encoding="utf-8")
                self.assertEqual(
                    FORBIDDEN_EXPORT_RE.findall(raw_text),
                    [],
                    f"Unexpected forbidden token in {name}",
                )

            # Original run file untouched
            after_summary_hash = hashlib.sha256(
                (SOURCE_RUN_DIR / "summary.json").read_bytes()
            ).hexdigest()
            self.assertEqual(orig_summary_hash, after_summary_hash)

    @unittest.skipUnless(SOURCE_RUN_DIR.is_dir(), "Source run required.")
    def test_reject_unverified_upload_video_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            uploads_dir = Path(tmp) / "runs" / "uploads"
            uploads_dir.mkdir(parents=True)
            fake_vid = uploads_dir / "driving_01.mp4"
            fake_vid.write_bytes(b"fake-mp4")
            with self.assertRaises(ValueError):
                export_public_demo(
                    run_dir=SOURCE_RUN_DIR,
                    video_path=fake_vid,
                    out_dir=Path(tmp) / "demo",
                    project_root=REPO_ROOT,
                )

    @unittest.skipUnless(
        all(
            Path(s["yolo_run_dir"]).is_dir() and Path(s["inkling_run_dir"]).is_dir()
            for s in default_multi_model_specs(REPO_ROOT)
        )
        and SOURCE_VIDEO.is_file(),
        "Verified default and v2 real GPU runs are required for multi-model export test.",
    )
    def test_multi_model_export_isolation_provenance_and_fault_rejection(self) -> None:
        specs = default_multi_model_specs(REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            out_dir = tmp_root / "demo"
            res = export_multi_model_public_demo(
                specs=specs,
                video_path=SOURCE_VIDEO,
                out_dir=out_dir,
                project_root=REPO_ROOT,
                backup_dir=tmp_root / "backup",
            )
            self.assertEqual(res["demo_format_version"], MULTI_DEMO_FORMAT_VERSION)
            self.assertEqual(res["runs_exported"], ["demo_default_coco", "demo_drive_v2_exp"])
            self.assertTrue(res["shared_raw_keyframes"])
            self.assertEqual(res["images_copied"], 15)  # 5 shared raw + 5 default review + 5 v2 review

            manifest = json.loads((out_dir / "data" / "manifest.json").read_text("utf-8"))
            self.assertEqual(manifest["default_run_id"], "demo_default_coco")
            self.assertEqual(len(manifest["runs"]), 2)
            self.assertIn("finetune_benchmark_summary", manifest)

            def_detail = json.loads((out_dir / "data" / "runs" / "demo_default_coco" / "run_detail.json").read_text("utf-8"))
            v2_detail = json.loads((out_dir / "data" / "runs" / "demo_drive_v2_exp" / "run_detail.json").read_text("utf-8"))
            def_kfs = json.loads((out_dir / "data" / "runs" / "demo_default_coco" / "keyframes.json").read_text("utf-8"))
            v2_kfs = json.loads((out_dir / "data" / "runs" / "demo_drive_v2_exp" / "keyframes.json").read_text("utf-8"))

            # Model stats & class IDs strictly isolated
            self.assertEqual(def_detail["stats_view"]["total_detections"], 3119)
            self.assertEqual(def_detail["stats_view"]["tracker_unique_ids"], 122)
            self.assertEqual(def_detail["model_meta"]["yolo"]["classes"]["5"], "bus")
            self.assertEqual(def_detail["model_meta"]["yolo"]["classes"]["7"], "truck")

            self.assertEqual(v2_detail["stats_view"]["total_detections"], 5464)
            self.assertEqual(v2_detail["stats_view"]["tracker_unique_ids"], 184)
            self.assertEqual(v2_detail["model_meta"]["yolo"]["classes"]["4"], "bus")
            self.assertEqual(v2_detail["model_meta"]["yolo"]["classes"]["5"], "truck")

            # Identical frame_index alignment & shared raw URLs vs isolated review URLs
            self.assertEqual([k["frame_index"] for k in def_kfs], [60, 180, 300, 420, 540])
            self.assertEqual([k["frame_index"] for k in v2_kfs], [60, 180, 300, 420, 540])
            self.assertEqual(def_kfs[2]["detection_count"], 3)
            self.assertEqual(v2_kfs[2]["detection_count"], 7)
            for k_def, k_v2 in zip(def_kfs, v2_kfs):
                self.assertEqual(k_def["raw_url"], k_v2["raw_url"])
                self.assertNotEqual(k_def["review_url"], k_v2["review_url"])
                self.assertTrue((out_dir / k_def["raw_image"]).is_file())
                self.assertTrue((out_dir / k_def["review_image"]).is_file())
                self.assertTrue((out_dir / k_v2["review_image"]).is_file())

            # Honest combined provenance: no fabricated end-to-end total_s
            for det in (def_detail, v2_detail):
                self.assertEqual(det["status"], "combined_verified")
                self.assertTrue(det["provenance"]["combined_artifacts"])
                self.assertIsNone(det["summary"]["timing"]["total_s"])
                self.assertIsNotNone(det["summary"]["timing"]["yolo_step_s"])
                self.assertIsNotNone(det["summary"]["timing"]["inkling_step_s"])

            # Zero forbidden tokens across all exported JSON files
            for json_file in (out_dir / "data").rglob("*.json"):
                raw = json_file.read_text(encoding="utf-8")
                self.assertEqual(FORBIDDEN_EXPORT_RE.findall(raw), [], f"Forbidden token in {json_file}")

            # Reject synthetic fault-injection run
            fault_dir = REPO_ROOT / "runs" / "web" / "stage21_eval" / "runs" / "stage21_injected_fault_demo"
            if fault_dir.is_dir():
                bad_specs = [
                    specs[0],
                    {**specs[1], "inkling_run_dir": fault_dir},
                ]
                with self.assertRaises(ValueError):
                    export_multi_model_public_demo(
                        specs=bad_specs,
                        video_path=SOURCE_VIDEO,
                        out_dir=tmp_root / "demo_bad",
                        project_root=REPO_ROOT,
                    )


if __name__ == "__main__":
    unittest.main()
