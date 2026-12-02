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


if __name__ == "__main__":
    unittest.main()
