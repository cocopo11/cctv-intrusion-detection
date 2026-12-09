"""Run the pinned seven-clip comparison. Launch from any directory in WSL."""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from drive_review import _signal_handler, query_nvidia_smi_memory_mib, run_step_subprocess, wait_for_gpu_release
from inkling_frames_describe import build_frame_prompt, build_retry_frame_prompt
from yolo_model_registry import (
    CANONICAL_DRIVE_CLASSES,
    DEFAULT_MODEL_ID,
    V2_DRIVE_MODEL_ID,
    V3_DRIVE_MODEL_ID,
    inspect_model_entry,
)

MODELS = (DEFAULT_MODEL_ID, V2_DRIVE_MODEL_ID, V3_DRIVE_MODEL_ID)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/stage27_multivideo"
MANIFEST = BASE / "freeze/video_manifest_frozen.json"
PIN = "83f34b3a4e4beb6447926f04da6ef9c4d58b700bd3d8b9daa0df91c4563a3e9a"
INK = dict(model="thinkingmachines/Inkling-2-Mini", max_new_tokens=768, retry_max_new_tokens=896,
           max_retries=1, max_run_retries=5, reasoning_effort="none", temperature=0.2,
           retry_temperature=0.1, max_model_len=4096, gpu_memory_utilization=0.86)
YOLO = dict(classes=",".join(CANONICAL_DRIVE_CLASSES), conf=0.4, iou=0.5, imgsz=640,
            tracker="bytetrack.yaml", device=0)
OUTCOMES = ("first_attempt_ok", "retry_recovered", "failed_after_retry")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def flags(settings):
    return [arg for k, v in settings.items() for arg in ("--" + k.replace("_", "-"), str(v))]


def idle():
    processes = subprocess.check_output(["nvidia-smi", "--id=0", "--query-compute-apps=pid",
                                         "--format=csv,noheader,nounits"], text=True).strip()
    require(not processes, f"Active compute processes: {processes}")
    memory = query_nvidia_smi_memory_mib()
    require(memory is not None, "GPU memory unavailable")
    return memory


def stage(name, cmd, out, baseline, allowed):
    rc, seconds, error = run_step_subprocess(list(map(str, cmd)), out / (name + ".log"), 1200, ROOT)
    release = wait_for_gpu_release(baseline, 120)
    record = dict(returncode=rc, wall_s=seconds, release=release, baseline_mib=baseline)
    save(out / (name + "_stage.json"), record)
    require(release["status"] == "ok", str(release))
    idle()
    require(rc in allowed, f"{name} exited {rc}: {error}. See {out}/{name}.log")


def verify(out, video, spec, indices, with_ink=True):
    det = read(out / "detections.json")
    kf = read(out / "keyframes.json")
    frames = det["frames"]
    require([f["frame_index"] for f in frames] == list(range(video["decoded_frame_count"])), "Incomplete full clip")
    expected = dict(conf=0.4, iou=0.5, imgsz=640, tracker="bytetrack.yaml", device="cuda:0",
                    model_id=spec["model_id"], model_version=spec["version"], weights_sha256=spec["expected_sha256"],
                    classes={str(v): k for k, v in spec["class_id_map"].items()})
    require(all(det["model"].get(k) == v for k, v in expected.items()), "YOLO configuration mismatch")
    require([k["frame_index"] for k in kf["keyframes"]] == indices, "Frozen frame mismatch")
    for k in kf["keyframes"]:
        require(k["detections"] == frames[k["frame_index"]]["detections"], "Keyframe join mismatch")
        for image in ("raw_image", "review_image"):
            require((out / k[image]).stat().st_size > 0, "Missing frame")
    if not with_ink:
        return
    desc = read(out / "inkling/descriptions.json")
    require(desc["model_load_count"] == 1, "Expected one live model load")
    for k in ("max_model_len", "gpu_memory_utilization", "temperature", "reasoning_effort", "max_new_tokens"):
        require(desc["model"][k] == INK[k], "Inkling mismatch: " + k)
    require(desc["model"]["model_id"] == INK["model"], "Inkling model mismatch")
    policy = desc["retry_policy"]
    for k, val in dict(max_retries_per_frame=1, max_retries_per_run=5, retry_max_new_tokens=896,
                       retry_temperature=0.1, initial_max_new_tokens=768).items():
        require(policy[k] == val, "Retry mismatch: " + k)
    require([f["frame_index"] for f in desc["frames"]] == indices, "Description frame mismatch")
    for k, f in zip(kf["keyframes"], desc["frames"]):
        prompt = build_frame_prompt(kf["video"], k)
        require(f["resolution"] in OUTCOMES, "Missing final outcome")
        require(len(f["attempts"]) == (1 if f["resolution"] == OUTCOMES[0] else 2), "Attempt count mismatch")
        for n, a in enumerate(f["attempts"]):
            p = build_retry_frame_prompt(prompt, f["initial_failure_reason"]) if n else prompt
            require(a["prompt"] == p, "Prompt differs from current implementation")
            require(a["sampling"] == dict(max_new_tokens=896 if n else 768, temperature=0.1 if n else 0.2,
                                         reasoning_effort="none"), "Sampling mismatch")
            require(not a.get("runtime_error"), "Generation runtime failure")


def artifacts(out):
    files = ["detections.json", "keyframes.json", "inkling/descriptions.json"]
    for k in read(out / "keyframes.json")["keyframes"]:
        files.extend([k["raw_image"], k["review_image"]])
    return {f: digest(out / f) for f in files}


def run_pair(video, mid, args):
    spec = inspect_model_entry(mid, ROOT)
    require(spec["available"], str(spec["unavailable_reason"]))
    indices = [k["frame_index"] for k in video["keyframes"]]
    out = BASE / "comparison" / video["role"] / mid
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(manifest=PIN, video_sha256=video["sha256"], model_sha256=spec["expected_sha256"],
                    indices=indices, inkling=INK, yolo=YOLO)
    done = out / "completed.json"
    if done.exists():
        try:
            old = read(done)
            require(old["identity"] == identity, "Comparison settings changed")
            require(artifacts(out) == old["artifacts"], "Saved artifact digest mismatch")
            verify(out, video, spec, indices)
            if not read(out / "decision.json")["reused"]:
                for name in ("yolo", "inkling"):
                    require(read(out / (name + "_stage.json"))["release"]["status"] == "ok",
                            "Missing verified GPU release")
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(f"Rebuilding incomplete pair {out.name}: {exc}", flush=True)
            done.unlink()
        else:
            return
    reused = False
    reason = "No historical candidate"
    historical_run = None
    history_checks = {}
    if video["role"] == "driving_01" and mid in (DEFAULT_MODEL_ID, V2_DRIVE_MODEL_ID):
        suffix = "default" if spec["is_default"] else "v2"
        src = ROOT / f"runs/web/stage21_eval/runs/stage21_{suffix}_5kf"
        historical_run = src.name
        try:
            provenance = read(src / "stage21_source_provenance.json")
            require(provenance["synthetic_fault_injection"] is False, "Synthetic history")
            require(digest(src / "keyframes.json") == provenance["keyframes_sha256"], "Historical keyframe digest mismatch")
            require(digest(read(src / "detections.json")["video"]["abs_path"]) == video["sha256"], "Video hash mismatch")
            verify(src, video, spec, indices)
            history_checks = dict(video_sha256=video["sha256"], frame_indices=indices,
                                  weights_sha256=spec["expected_sha256"], frames=video["decoded_frame_count"],
                                  keyframes_sha256=provenance["keyframes_sha256"], yolo=YOLO, inkling=INK,
                                  prompt_match="All saved attempt prompts equal current rendered prompts")
        except (OSError, KeyError, ValueError) as exc:
            reason = str(exc)
        else:
            for name in ("detections.json", "keyframes.json", "inkling", "keyframes"):
                if (src / name).is_dir():
                    shutil.copytree(src / name, out / name, dirs_exist_ok=True)
                else:
                    shutil.copy2(src / name, out / name)
            reused = True
            reason = "Verified historical video hash, full frames, weights, settings, frozen join, prompts and retry policy"
    save(out / "decision.json", dict(reused=reused, reason=reason, historical_candidate=historical_run, history_checks=history_checks))
    if not reused:
        baseline = idle()
        stage("yolo", [args.yolo_python, "tools/yolo_video_detect.py", "--video", video["path"], "--out", out,
                       "--model", spec["weights_abs_path"], "--model-id", mid, "--model-version", spec["version"],
                       "--model-label", spec["label"], "--expected-sha256", spec["expected_sha256"],
                       *flags(YOLO), "--frame-indices", *indices], out, baseline, {0})
        verify(out, video, spec, indices, with_ink=False)
        stage("inkling", [args.inkling_python, "tools/inkling_frames_describe.py", "--keyframes", out / "keyframes.json",
                          "--out", out / "inkling", *flags(INK)], out, baseline, {0, 2})
    verify(out, video, spec, indices)
    save(done, dict(identity=identity, artifacts=artifacts(out)))


def summarize(out):
    det = read(out / "detections.json")
    ink = read(out / "inkling/descriptions.json")
    tracks = defaultdict(dict)
    counts = Counter()
    for frame in det["frames"]:
        for box in frame["detections"]:
            cls = box["class_name"]
            counts[cls] += 1
            tid = box["track_id"]
            if tid is not None:
                tracks[tid][frame["frame_index"]] = cls
    switches = {}
    for tid, trajectory in tracks.items():
        labels = list(trajectory.values())
        switches[tid] = sum(a != b for a, b in zip(labels, labels[1:]))
    resolutions = Counter(f["resolution"] for f in ink["frames"])
    return dict(detections=sum(counts.values()), classes={k: counts[k] for k in CANONICAL_DRIVE_CLASSES},
                observed_ids=len(tracks), short_3=sum(len(t) <= 3 for t in tracks.values()),
                short_5=sum(len(t) <= 5 for t in tracks.values()), switches=sum(switches.values()),
                switches_per_id=switches, yolo_timing=det["timing"], yolo_gpu=det["gpu"],
                inkling_load_s=ink["model_load_s"], inkling_inference_s=ink["total_inference_s"],
                inkling_gpu=ink["gpu"], parse={k: resolutions[k] for k in OUTCOMES},
                decision=read(out / "decision.json"))


def aggregate(videos):
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    dest = BASE / "aggregates"
    grids = dest / "visual_grids"
    grids.mkdir(parents=True, exist_ok=True)
    stats = {}
    for video in videos:
        clip = video["role"]
        stats[clip] = {}
        expected_images = []
        for k in video["keyframes"]:
            require(digest(k["raw_image"]) == k["raw_image_sha256"], "Frozen PNG changed")
            pixels = cv2.imread(k["raw_image"])
            ok, jpg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 95])
            require(ok, "Could not encode frozen frame")
            expected_images.append(hashlib.sha256(jpg.tobytes()).hexdigest())
        columns = []
        for mid in MODELS:
            out = BASE / "comparison" / clip / mid
            stats[clip][mid] = summarize(out)
            entries = read(out / "keyframes.json")["keyframes"]
            observed = [digest(out / k["raw_image"]) for k in entries]
            require(observed == expected_images, f"Raw frame pixels differ from freeze for {clip}/{mid}")
            stats[clip][mid]["verified_raw_jpeg_sha256"] = observed
            if not columns:
                columns.append([out / k["raw_image"] for k in entries])
            columns.append([out / k["review_image"] for k in entries])
        for n, k in enumerate(video["keyframes"]):
            width, height = video["width"], video["height"]
            grid = Image.new("RGB", (4 * width, height + 44))
            draw = ImageDraw.Draw(grid)
            for c, label in enumerate(("Raw", "Original", "v2", "v3")):
                with Image.open(columns[c][n]) as panel:
                    grid.paste(panel, (c * width, 44))
                draw.text((c * width + 12, 5), f"{label}  |  {clip}  {k['frame_index']}",
                          font=ImageFont.load_default(size=27), fill="white")
            grid.save(grids / f"{clip}_{k['frame_index']:04d}.jpg", quality=91)
    save(dest / "observations.json", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for env in ("yolo", "inkling"):
        parser.add_argument(f"--{env}-python", default=Path.home() / f".venvs/cctv-{env}/bin/python")
    parser.add_argument("--aggregate-only", action="store_true", help="Rebuild statistics and images from verified runs")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.chdir(ROOT)
    require(digest(MANIFEST) == PIN, "Frozen manifest digest mismatch")
    videos = read(MANIFEST)["videos"]
    if args.aggregate_only:
        if not all(importlib.util.find_spec(mod) for mod in ("cv2", "PIL")):
            python = str(Path(args.yolo_python).expanduser())
            require(os.path.abspath(python) != os.path.abspath(sys.executable),
                    "Aggregation needs Pillow and OpenCV in the YOLO environment")
            os.execv(python, [python, str(Path(__file__).resolve()), "--aggregate-only", "--yolo-python", python])
        for video in videos:
            for mid in MODELS:
                out = BASE / "comparison" / video["role"] / mid
                require(read(out / "completed.json")["artifacts"] == artifacts(out), "Changed pair")
        aggregate(videos)
        return
    with (BASE / ".comparison.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for video in videos:
            require(digest(video["path"]) == video["sha256"], "Frozen clip changed")
            for mid in MODELS:
                print(video["role"], mid, flush=True)
                run_pair(video, mid, args)
        subprocess.run([str(args.yolo_python), str(Path(__file__).resolve()), "--aggregate-only"], check=True)


if __name__ == "__main__":
    main()
