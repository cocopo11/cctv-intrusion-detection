#!/usr/bin/env python3
"""Full YOLO11n driving-dataset fine-tuning runner on RTX 5090.

Guarantees:
  - Refuses to run concurrently if nvidia-smi reports active GPU compute processes.
  - Starts strictly from the specified base pretrained weights (default: root yolo11n.pt)
    read-only and asserts its SHA-256 is unchanged after training.
  - Non-destructive run directory creation under runs/yolo_finetune/<run_name>/.
  - Captures resolved optimizer/LR/weight_decay via trainer callback, full args.yaml,
    per-epoch results.csv metrics, best.pt selection epoch & criterion, wall-clock time,
    and GPU VRAM (nvidia-smi polling + PyTorch peak).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_detect_head(model_obj: Any) -> dict[str, Any]:
    inner = getattr(model_obj, "model", model_obj)
    detect_layer = None
    for m in inner.modules():
        if m.__class__.__name__ == "Detect":
            detect_layer = m
            break
    cv3_channels: list[int] = []
    detect_nc = None
    if detect_layer is not None:
        detect_nc = int(getattr(detect_layer, "nc", -1))
        cv3 = getattr(detect_layer, "cv3", None)
        if cv3 is not None:
            for branch in cv3:
                last_conv = None
                for sub in branch.modules():
                    if hasattr(sub, "out_channels"):
                        last_conv = sub
                if last_conv is not None:
                    cv3_channels.append(int(last_conv.out_channels))
    names_raw = getattr(model_obj, "names", {})
    names = {int(k): str(v) for k, v in names_raw.items()} if isinstance(names_raw, dict) else {
        i: str(v) for i, v in enumerate(names_raw)
    }
    return {
        "nc": len(names),
        "detect_nc": detect_nc,
        "detect_cv3_out_channels": cv3_channels,
        "names": names,
    }


V3_RUN = Path("runs/yolo_finetune/train_v3_50ep_seed42")
METADATA = {"config", "expected_environment", "expected_weights_sha256"}
FIXED_SETTINGS = {"task": "detect", "mode": "train", "split": "val", "resume": False, "exist_ok": False, "cfg": None}
EXTRA_SETTINGS = set("""
    source vid_stride stream_buffer visualize augment agnostic_nms classes retina_masks embed
    show save_frames save_txt save_conf save_crop show_labels show_conf show_boxes line_width
    format optimize dynamic simplify opset workspace tracker quantize dnn
    time patience save save_period cache pretrained cls_remap verbose deterministic single_cls rect
    amp fraction profile freeze multi_scale compile channels_last overlap_mask mask_ratio dropout
    val save_json conf iou max_det plots nms tile tile_overlap distill_model dis box cls cls_pw dfl
    pose kobj rle angle dlog dgrad dlam nbs hsv_h hsv_s hsv_v degrees translate scale shear
    perspective flipud fliplr bgr mosaic mixup cutmix copy_paste copy_paste_mode auto_augment erasing
""".split())


@contextmanager
def resolved_yaml(source: Path):
    """Expand a top-level home-relative dataset root for the lifetime of training."""
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.startswith("path:"):
            root = line.partition(":")[2].split(" #", 1)[0].strip().strip("\"'")
            if root.startswith("~/"):
                lines[i] = "path: " + json.dumps(str(Path(root).expanduser())) + "\n"
                with tempfile.TemporaryDirectory() as tmp:
                    resolved = Path(tmp) / source.name
                    resolved.write_text("".join(lines), encoding="utf-8")
                    yield resolved
                return
    yield source


def attach_update_counter(trainer, steps):
    def after_step(optimizer, args, kwargs):
        # Fused AdamW receives found_inf even when GradScaler skips the update.
        if not getattr(optimizer, "found_inf", 0):
            epoch = trainer.epoch + 1
            steps[epoch] += 1

    trainer.optimizer.register_step_post_hook(after_step)


def parse_args(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    config_path = config_parser.parse_known_args(argv)[0].config
    parser = argparse.ArgumentParser(parents=[config_parser], description="Run full YOLO11n driving fine-tuning on RTX 5090.")
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "configs" / "yolo_finetune" / "bdd100k_6cls_s15.yaml",
    )
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "yolo11n.pt")
    parser.add_argument("--project", type=Path, default=REPO_ROOT / "runs" / "yolo_finetune")
    parser.add_argument("--name", default="train_50ep_seed42")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--lrf", type=float, default=None)
    parser.add_argument("--momentum", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=float, default=None)
    parser.add_argument("--warmup-momentum", type=float, default=None)
    parser.add_argument("--warmup-bias-lr", type=float, default=None)
    parser.add_argument("--cos-lr", action="store_true")
    parser.add_argument("--close-mosaic", type=int, default=None)
    if config_path:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        supported = EXTRA_SETTINGS | FIXED_SETTINGS.keys() | {a.dest for a in parser._actions} | METADATA
        if not isinstance(config, dict) or set(config) - (supported - {"config", "help"}):
            parser.error("Unsupported JSON config keys")
        for key, value in FIXED_SETTINGS.items():
            if key in config and config[key] != value:
                parser.error(f"Configured {key} must equal {value!r}")
        for key in ("expected_environment", "expected_weights_sha256", "project", "name", "data", "weights"):
            if key not in config:
                parser.error(f"Missing config key {key}")
        for key in ("data", "weights", "project"):
            config[key] = REPO_ROOT / Path(config[key]).expanduser()
        parser.set_defaults(**config)
    return parser.parse_args(argv)


def select_run(args):
    project = args.project.resolve()
    run_dir = project / args.name
    if args.config:
        if project != REPO_ROOT / V3_RUN.parent or args.name != V3_RUN.name:
            raise ValueError(f"Configured run must use {V3_RUN}")
        if run_dir.exists() or run_dir.is_symlink():
            raise FileExistsError(run_dir)
    elif run_dir.exists():
        run_dir = project / f"{args.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return run_dir


def main(argv=None) -> int:
    args = parse_args(argv)
    run_dir = select_run(args)
    project_dir, run_name = run_dir.parent, run_dir.name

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

    base_weights_sha_before = sha256_file(weights_path)

    if args.config and base_weights_sha_before != args.expected_weights_sha256:
        raise ValueError("Pretrained weights SHA-256 mismatch")

    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import YAML

    versions = {"python": sys.version.split()[0], "torch": str(torch.__version__), "ultralytics": ultralytics.__version__}
    if args.config and versions != args.expected_environment:
        raise ValueError(f"Environment mismatch: {versions}")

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

    steps: dict[int, int] = {}
    dataset_counts = {}
    resolved_optimizer: dict[str, Any] = {}
    t_train0 = time.monotonic()

    try:
        if torch.cuda.is_available() and str(args.device) != "cpu":
            dev_idx = int(str(args.device).split(",")[0])
            torch.cuda.set_device(dev_idx)
            torch.cuda.init()
            _ = torch.empty(1, device=f"cuda:{dev_idx}")
            torch.cuda.reset_peak_memory_stats(dev_idx)

        model = YOLO(str(weights_path))

        def on_train_start(trainer: Any) -> None:
            attach_update_counter(trainer, steps)
            dataset_counts.update(train=len(trainer.train_loader.dataset), val=len(trainer.test_loader.dataset))
            opt = getattr(trainer, "optimizer", None)
            if opt is not None:
                groups = []
                for idx, pg in enumerate(opt.param_groups):
                    groups.append(
                        {
                            "group_index": idx,
                            "num_params": len(pg.get("params", [])),
                            "lr": float(pg.get("lr", 0.0)),
                            "initial_lr": float(pg.get("initial_lr", pg.get("lr", 0.0))),
                            "weight_decay": float(pg.get("weight_decay", 0.0)),
                            "momentum": float(pg["momentum"]) if "momentum" in pg else None,
                            "betas": list(pg["betas"]) if "betas" in pg else None,
                        }
                    )
                resolved_optimizer["class"] = opt.__class__.__name__
                resolved_optimizer["param_groups"] = groups
            t_args = getattr(trainer, "args", None)
            if t_args is not None:
                resolved_optimizer["trainer_batch_size"] = int(getattr(trainer, "batch_size", args.batch))
                resolved_optimizer["accumulate"] = int(getattr(trainer, "accumulate", 1))
                resolved_optimizer["amp"] = bool(getattr(trainer, "amp", True))
                resolved_optimizer["epochs"] = int(getattr(trainer, "epochs", args.epochs))
                train_loader = getattr(trainer, "train_loader", None)
                if train_loader is not None:
                    nb = len(train_loader)
                    acc = max(int(getattr(trainer, "accumulate", 1)), 1)
                    resolved_optimizer["mini_batches_per_epoch"] = nb
                    resolved_optimizer["total_mini_batches"] = nb * int(getattr(trainer, "epochs", args.epochs))
                    resolved_optimizer["estimated_effective_updates"] = round(
                        (nb * int(getattr(trainer, "epochs", args.epochs))) / acc
                    )

        model.add_callback("on_train_start", on_train_start)

        def start_epoch(trainer):
            steps.setdefault(trainer.epoch + 1, 0)

        model.add_callback("on_train_epoch_start", start_epoch)
        train_kwargs = {"deterministic": True, "val": True, "save": True, "plots": True, "verbose": True}
        runner_keys = METADATA | {"weights", "data", "project", "name", "exist_ok"}
        train_kwargs.update({
            key: value for key, value in vars(args).items()
            if key not in runner_keys and (value is not None or key in EXTRA_SETTINGS or key in FIXED_SETTINGS)
        })
        if args.config:
            run_dir.mkdir(parents=True, exist_ok=False)
            train_kwargs["save_dir"] = str(run_dir)
        with resolved_yaml(data_yaml) as dataset:
            model.train(data=str(dataset), project=str(project_dir), name=run_name, exist_ok=False, **train_kwargs)
        train_elapsed_s = round(time.monotonic() - t_train0, 3)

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

        best_pt = run_dir / "weights" / "best.pt"
        last_pt = run_dir / "weights" / "last.pt"
        if not best_pt.is_file() or not last_pt.is_file():
            raise RuntimeError(f"Expected checkpoints missing under {run_dir / 'weights'}")

        best_model = YOLO(str(best_pt))
        best_head = inspect_detect_head(best_model)
        best_ckpt_raw = torch.load(str(best_pt), map_location="cpu", weights_only=False)
        best_ckpt_epoch_raw = best_ckpt_raw.get("epoch")
        del best_ckpt_raw
        del best_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        stop_poll.set()
        poll_th.join(timeout=2)

    post_exit_mib, _ = query_gpu_state()
    base_weights_sha_after = sha256_file(weights_path)
    if base_weights_sha_before != base_weights_sha_after:
        raise RuntimeError("Root yolo11n.pt SHA-256 changed unexpectedly!")

    # Load full resolved args.yaml written by Ultralytics
    args_yaml_path = run_dir / "args.yaml"
    applied_args = YAML.load(args_yaml_path)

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
                        "val_dfl_loss": float(cleaned.get("val/dfl_loss", 0.0)),
                        "val_precision": float(cleaned.get("metrics/precision(B)", 0.0)),
                        "val_recall": float(cleaned.get("metrics/recall(B)", 0.0)),
                        "val_mAP50": float(cleaned.get("metrics/mAP50(B)", 0.0)),
                        "val_mAP50_95": float(cleaned.get("metrics/mAP50-95(B)", 0.0)),
                        "lr_pg0": float(cleaned.get("lr/pg0", 0.0)),
                        "lr_pg1": float(cleaned.get("lr/pg1", 0.0)),
                        "lr_pg2": float(cleaned.get("lr/pg2", 0.0)),
                    }
                )

    best_row_map50_95 = max(epoch_rows, key=lambda r: r["val_mAP50_95"]) if epoch_rows else None
    best_row_map50 = max(epoch_rows, key=lambda r: r["val_mAP50"]) if epoch_rows else None
    final_row = epoch_rows[-1] if epoch_rows else None

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_counts": dataset_counts,
        "optimizer_steps_per_epoch": steps,
        "total_optimizer_updates": sum(steps.values()),
        "run_dir": run_dir.as_posix(),
        "data_yaml": data_yaml.as_posix(),
        "base_weights": {
            "path": weights_path.as_posix(),
            "sha256_before": base_weights_sha_before,
            "sha256_after": base_weights_sha_after,
            "unchanged": base_weights_sha_before == base_weights_sha_after,
        },
        "requested_cli_config": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "device": str(args.device),
            "seed": args.seed,
            "deterministic": train_kwargs["deterministic"],
        },
        "resolved_optimizer": resolved_optimizer,
        "applied_args_yaml": applied_args,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "ultralytics": ultralytics.__version__,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "best_pt_selection": {
            "criterion": "Ultralytics 8.4.224 Metric.fitness weights [0.0, 0.0, 0.0, 1.0] -> max val metrics/mAP50-95(B)",
            "selected_epoch_by_val_mAP50_95": best_row_map50_95["epoch"] if best_row_map50_95 else None,
            "selected_epoch_val_metrics": best_row_map50_95,
            "best_val_mAP50_epoch": best_row_map50["epoch"] if best_row_map50 else None,
            "best_val_mAP50_value": best_row_map50["val_mAP50"] if best_row_map50 else None,
            "final_epoch_val_metrics": final_row,
            "best_pt_raw_epoch_field": best_ckpt_epoch_raw,
        },
        "checkpoints": {
            "best_pt": best_pt.as_posix(),
            "best_pt_bytes": best_pt.stat().st_size,
            "best_pt_sha256": sha256_file(best_pt),
            "best_pt_head": best_head,
            "last_pt": last_pt.as_posix(),
            "last_pt_bytes": last_pt.stat().st_size,
            "last_pt_sha256": sha256_file(last_pt),
        },
        "timing": {
            "train_total_s": train_elapsed_s,
            "train_total_min": round(train_elapsed_s / 60.0, 2),
            "epochs_completed": len(epoch_rows),
            "avg_per_epoch_s": round(train_elapsed_s / max(len(epoch_rows), 1), 2),
        },
        "gpu": {
            "nvidia_smi_baseline_mib": baseline_mib,
            "nvidia_smi_peak_mib": peak_mib_holder[0],
            "nvidia_smi_post_exit_mib": post_exit_mib,
            "torch_max_allocated_mib": torch_alloc,
            "torch_max_reserved_mib": torch_res,
        },
        "epoch_metrics": epoch_rows,
    }

    report_path = run_dir / "train_run_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_stdout = {
        "run_dir": report["run_dir"],
        "base_weights_unchanged": report["base_weights"]["unchanged"],
        "resolved_optimizer_class": resolved_optimizer.get("class"),
        "selected_epoch": report["best_pt_selection"]["selected_epoch_by_val_mAP50_95"],
        "selected_epoch_val_mAP50": best_row_map50_95["val_mAP50"] if best_row_map50_95 else None,
        "selected_epoch_val_mAP50_95": best_row_map50_95["val_mAP50_95"] if best_row_map50_95 else None,
        "best_pt_head": best_head,
        "timing": report["timing"],
        "gpu": report["gpu"],
        "report_path": report_path.as_posix(),
    }
    print(json.dumps(summary_stdout, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
