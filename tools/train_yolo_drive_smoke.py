#!/usr/bin/env python3
"""Short 1-2 epoch RTX 5090 YOLO11n fine-tuning smoke test runner.

Guarantees:
  - Checks GPU compute process occupancy before starting (never kills unrelated processes).
  - Starts from root yolo11n.pt read-only and verifies its SHA-256 is unchanged afterward.
  - Writes all outputs strictly under runs/yolo_finetune/<run_name>/.
  - Measures training losses, validation pass, checkpoint creation (best.pt/last.pt),
    saved checkpoint reload & inference on val sample images, timing, and peak VRAM.
  - Explicitly marks results as a short smoke test (NOT final accuracy/improvement).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def query_gpu_state() -> tuple[float | None, list[str]]:
    mem_mib = None
    apps: list[str] = []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        mem_mib = float(out.strip().splitlines()[0].strip())
    except Exception:
        pass
    try:
        out_apps = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        apps = [ln.strip() for ln in out_apps.splitlines() if ln.strip()]
    except Exception:
        pass
    return mem_mib, apps


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a short 1-2 epoch YOLO11n fine-tuning smoke test.")
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "configs" / "yolo_finetune" / "bdd100k_6cls_s15.yaml",
    )
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "yolo11n.pt")
    parser.add_argument("--project", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune")
    parser.add_argument("--name", default="smoke_2ep_seed42")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.epochs > 5:
        raise ValueError(f"Smoke test runner is limited to 1..5 epochs (got {args.epochs})")

    weights_path = args.weights.resolve()
    data_yaml = args.data.resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(f"Base weights not found: {weights_path}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    baseline_mib, active_apps = query_gpu_state()
    if active_apps:
        raise RuntimeError(
            f"GPU already has active compute processes; refusing to run concurrently: {active_apps}"
        )

    base_weights_sha_before = hashlib.sha256(weights_path.read_bytes()).hexdigest()

    # Non-destructive run name if directory already exists
    run_name = args.name
    run_dir = args.project.resolve() / run_name
    if run_dir.exists():
        run_name = f"{args.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_dir = args.project.resolve() / run_name

    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import YAML

    peak_mib_holder = [baseline_mib or 0.0]
    stop_poll = threading.Event()

    def poll_vram() -> None:
        while not stop_poll.is_set():
            m, _ = query_gpu_state()
            if m is not None and m > peak_mib_holder[0]:
                peak_mib_holder[0] = m
            time.sleep(0.25)

    poll_th = threading.Thread(target=poll_vram, daemon=True)
    poll_th.start()

    t_train0 = time.monotonic()
    try:
        if torch.cuda.is_available() and str(args.device) != "cpu":
            dev_idx = int(str(args.device).split(",")[0])
            torch.cuda.set_device(dev_idx)
            torch.cuda.init()
            _ = torch.empty(1, device=f"cuda:{dev_idx}")
            torch.cuda.reset_peak_memory_stats(dev_idx)

        model = YOLO(str(weights_path))
        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            seed=args.seed,
            deterministic=True,
            project=str(args.project.resolve()),
            name=run_name,
            exist_ok=False,
            val=True,
            save=True,
            plots=True,
            verbose=True,
        )
        train_elapsed_s = round(time.monotonic() - t_train0, 3)

        best_pt = run_dir / "weights" / "best.pt"
        last_pt = run_dir / "weights" / "last.pt"
        if not best_pt.is_file() or not last_pt.is_file():
            raise RuntimeError(f"Expected checkpoints missing under {run_dir / 'weights'}")

        # Verify saved checkpoint reload and inference on 3 val images
        ds_cfg = YAML.load(data_yaml)
        val_dir = Path(ds_cfg["path"]) / ds_cfg["val"]
        sample_imgs = sorted(val_dir.glob("*.jpg"))[:3]
        infer_out_dir = run_dir / "checkpoint_infer_check"
        infer_out_dir.mkdir(parents=True, exist_ok=True)

        reloaded = YOLO(str(best_pt))
        infer_results_summary: list[dict[str, Any]] = []
        t_inf0 = time.monotonic()
        preds = reloaded.predict(
            source=[str(p) for p in sample_imgs],
            imgsz=args.imgsz,
            conf=0.4,
            iou=0.5,
            device=args.device,
            save=True,
            project=str(infer_out_dir),
            name="pred",
            exist_ok=True,
            verbose=False,
        )
        infer_elapsed_s = round(time.monotonic() - t_inf0, 3)
        for p, r in zip(sample_imgs, preds):
            n_det = int(len(r.boxes)) if r.boxes is not None else 0
            infer_results_summary.append({"image": p.name, "detections_at_conf_0_4": n_det})

        torch_alloc = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            if torch.cuda.is_available() and str(args.device) != "cpu"
            else 0.0
        )
        torch_res = (
            round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
            if torch.cuda.is_available() and str(args.device) != "cpu"
            else 0.0
        )
    finally:
        stop_poll.set()
        poll_th.join(timeout=2)

    base_weights_sha_after = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if base_weights_sha_before != base_weights_sha_after:
        raise RuntimeError("Root yolo11n.pt SHA-256 changed unexpectedly!")

    # Parse results.csv for per-epoch losses and validation metrics
    epoch_rows: list[dict[str, Any]] = []
    results_csv = run_dir / "results.csv"
    if results_csv.is_file():
        with results_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cleaned = {k.strip(): v.strip() for k, v in row.items() if k}
                epoch_rows.append(
                    {
                        "epoch": int(float(cleaned.get("epoch", 0))),
                        "time_s": float(cleaned.get("time", 0.0)),
                        "train_box_loss": float(cleaned.get("train/box_loss", 0.0)),
                        "train_cls_loss": float(cleaned.get("train/cls_loss", 0.0)),
                        "train_dfl_loss": float(cleaned.get("train/dfl_loss", 0.0)),
                        "val_box_loss": float(cleaned.get("val/box_loss", 0.0)),
                        "val_cls_loss": float(cleaned.get("val/cls_loss", 0.0)),
                        "val_mAP50": float(cleaned.get("metrics/mAP50(B)", 0.0)),
                        "val_mAP50_95": float(cleaned.get("metrics/mAP50-95(B)", 0.0)),
                    }
                )

    per_epoch_s = round(train_elapsed_s / args.epochs, 2)
    est_50ep_1k_min = round((per_epoch_s * 50) / 60.0, 1)
    est_50ep_5k_min = round((per_epoch_s * 5 * 50) / 60.0, 1)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Short 2-epoch pipeline smoke test ONLY (NOT final accuracy or performance improvement).",
        "run_dir": run_dir.as_posix(),
        "data_yaml": data_yaml.as_posix(),
        "base_weights": {
            "path": weights_path.as_posix(),
            "sha256_before": base_weights_sha_before,
            "sha256_after": base_weights_sha_after,
            "unchanged": base_weights_sha_before == base_weights_sha_after,
        },
        "config": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "device": str(args.device),
            "seed": args.seed,
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "ultralytics": ultralytics.__version__,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "checkpoints": {
            "best_pt": best_pt.as_posix(),
            "best_pt_bytes": best_pt.stat().st_size,
            "best_pt_sha256": hashlib.sha256(best_pt.read_bytes()).hexdigest(),
            "last_pt": last_pt.as_posix(),
            "last_pt_bytes": last_pt.stat().st_size,
            "reloaded_model_names": {int(k): str(v) for k, v in reloaded.names.items()},
            "checkpoint_inference_check": {
                "elapsed_s": infer_elapsed_s,
                "samples": infer_results_summary,
            },
        },
        "epoch_metrics": epoch_rows,
        "timing": {
            "train_total_s": train_elapsed_s,
            "avg_per_epoch_s": per_epoch_s,
            "estimated_full_train_note": "Extrapolated linearly from short 2-epoch smoke test; actual time varies with mosaic/close_mosaic, validation frequency, and I/O caching.",
            "estimated_50ep_1000imgs_min": est_50ep_1k_min,
            "estimated_50ep_5000imgs_min": est_50ep_5k_min,
        },
        "gpu": {
            "nvidia_smi_baseline_mib": baseline_mib,
            "nvidia_smi_peak_mib": peak_mib_holder[0],
            "torch_max_allocated_mib": torch_alloc,
            "torch_max_reserved_mib": torch_res,
        },
    }

    report_path = run_dir / "smoke_test_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
