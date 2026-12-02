#!/usr/bin/env python3
"""Download comma2k19 Example_1 sample and convert ~30s to H.264 MP4."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

REPO_URL = "https://github.com/commaai/comma2k19"
COMMIT_API_URL = "https://api.github.com/repos/commaai/comma2k19/commits/master"
RAW_BASE = (
    "https://raw.githubusercontent.com/commaai/comma2k19/master/"
    "Example_1/b0c9d2329ad1606b%7C2018-08-02--08-34-47/40"
)
VIDEO_HEVC_URL = f"{RAW_BASE}/video.hevc"
FRAME_TIMES_URL = f"{RAW_BASE}/global_pose/frame_times"
EXPECTED_HEVC_SIZE = 37_491_754
EXPECTED_TIMES_SIZE = 9_728
LICENSE_SPDX = "MIT"
DEFAULT_FPS = 20.0


def download_file(url: str, dest: Path, expected_size: int | None = None) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        actual = dest.stat().st_size
        if expected_size is None or actual == expected_size:
            return {"path": str(dest), "size_bytes": actual, "reused": True}
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "cctv-drive-review/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out_f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
    os.replace(tmp, dest)
    actual = dest.stat().st_size
    if expected_size is not None and actual != expected_size:
        raise ValueError(
            f"Downloaded size mismatch for {dest.name}: expected {expected_size}, got {actual}"
        )
    return {"path": str(dest), "size_bytes": actual, "reused": False}


def fetch_repo_commit() -> str | None:
    try:
        req = urllib.request.Request(
            COMMIT_API_URL, headers={"User-Agent": "cctv-drive-review/1.0"}
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("sha")
    except Exception:
        return None


def analyze_frame_times(times_path: Path) -> dict[str, Any]:
    try:
        arr = np.load(times_path, allow_pickle=False)
        arr = np.asarray(arr, dtype=np.float64).reshape(-1)
        if arr.size < 2:
            raise ValueError(f"Too few frame_times entries: {arr.size}")
        diffs = np.diff(arr)
        median_diff = float(np.median(diffs))
        mean_diff = float(np.mean(diffs))
        std_diff = float(np.std(diffs))
        fps = float(1.0 / median_diff) if median_diff > 0 else DEFAULT_FPS
        return {
            "loaded": True,
            "count": int(arr.size),
            "start_time_s": float(arr[0]),
            "end_time_s": float(arr[-1]),
            "duration_s": round(float(arr[-1] - arr[0]), 4),
            "diff_mean_s": round(mean_diff, 6),
            "diff_median_s": round(median_diff, 6),
            "diff_std_s": round(std_diff, 6),
            "estimated_fps": round(fps, 6),
            "fps_source": "frame_times_median_diff",
            "error": None,
        }
    except Exception as exc:
        return {
            "loaded": False,
            "count": None,
            "duration_s": None,
            "diff_mean_s": None,
            "diff_median_s": None,
            "diff_std_s": None,
            "estimated_fps": DEFAULT_FPS,
            "fps_source": "comma2k19_default_20fps",
            "error": str(exc),
        }


def decode_verify_mp4(mp4_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open converted video: {mp4_path}")
    reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    decoded_frames = 0
    first_shape: list[int] | None = None
    last_shape: list[int] | None = None
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if first_shape is None:
            first_shape = list(frame.shape)
        last_shape = list(frame.shape)
        decoded_frames += 1
    cap.release()

    if decoded_frames == 0:
        raise RuntimeError(f"Decoded 0 frames from {mp4_path}")

    fps_for_duration = reported_fps if reported_fps > 0 else DEFAULT_FPS
    duration_s = round(decoded_frames / fps_for_duration, 4)
    return {
        "decode_ok": True,
        "width": width,
        "height": height,
        "reported_fps": round(reported_fps, 6),
        "reported_frame_count": reported_frames,
        "decoded_frame_count": decoded_frames,
        "duration_s": duration_s,
        "first_frame_shape": first_shape,
        "last_frame_shape": last_shape,
        "file_size_bytes": mp4_path.stat().st_size,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download comma2k19 Example_1 video.hevc and convert ~30s to H.264 MP4."
    )
    parser.add_argument(
        "--cache-dir",
        default=str(Path.home() / "datasets" / "comma2k19" / "Example_1_seg40"),
        help="Outside-repo directory for raw comma2k19 files.",
    )
    parser.add_argument(
        "--out-video",
        default="samples/driving_01.mp4",
        help="Output H.264 MP4 path.",
    )
    parser.add_argument(
        "--out-meta",
        default="samples/driving_01.json",
        help="Output metadata JSON path.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Target duration in seconds (default: 30.0).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    out_video = Path(args.out_video)
    out_meta = Path(args.out_meta)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)

    hevc_path = cache_dir / "video.hevc"
    times_path = cache_dir / "frame_times"

    print(f"[1/4] Downloading comma2k19 files to {cache_dir} ...")
    hevc_info = download_file(VIDEO_HEVC_URL, hevc_path, EXPECTED_HEVC_SIZE)
    times_info = download_file(FRAME_TIMES_URL, times_path, EXPECTED_TIMES_SIZE)
    commit_sha = fetch_repo_commit()
    print(f"      video.hevc: {hevc_info['size_bytes']} bytes (reused={hevc_info['reused']})")
    print(f"      frame_times: {times_info['size_bytes']} bytes (reused={times_info['reused']})")

    print("[2/4] Reading frame_times metadata ...")
    times_stats = analyze_frame_times(times_path)
    fps = float(times_stats["estimated_fps"])
    print(
        f"      loaded={times_stats['loaded']} count={times_stats['count']} "
        f"fps={fps:.4f} source={times_stats['fps_source']}"
    )

    print(f"[3/4] Converting first {args.duration:.1f}s to H.264 MP4 ({out_video}) ...")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-y",
        "-r",
        f"{fps:.6f}",
        "-i",
        str(hevc_path),
        "-t",
        f"{args.duration:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(out_video),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"ffmpeg failed with exit code {proc.returncode}")

    print("[4/4] Verifying full frame decode with OpenCV ...")
    verify_info = decode_verify_mp4(out_video)
    print(
        f"      decoded={verify_info['decoded_frame_count']} frames, "
        f"{verify_info['width']}x{verify_info['height']} @ {verify_info['reported_fps']} fps, "
        f"duration={verify_info['duration_s']}s"
    )

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "repository": REPO_URL,
            "commit_sha": commit_sha,
            "license": LICENSE_SPDX,
            "segment": "Example_1/b0c9d2329ad1606b|2018-08-02--08-34-47/40",
            "video_hevc_url": VIDEO_HEVC_URL,
            "frame_times_url": FRAME_TIMES_URL,
            "hevc_local_cache": hevc_info,
            "frame_times_local_cache": times_info,
        },
        "frame_times_stats": times_stats,
        "conversion": {
            "ffmpeg_executable": ffmpeg_exe,
            "command": cmd,
            "target_duration_s": args.duration,
            "input_fps_flag": round(fps, 6),
        },
        "output": {
            "path": str(out_video.as_posix()),
            "abs_path": str(out_video.resolve()),
            **verify_info,
        },
    }

    tmp_meta = out_meta.with_suffix(out_meta.suffix + ".tmp")
    with open(tmp_meta, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    os.replace(tmp_meta, out_meta)
    print(f"Metadata written to {out_meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
