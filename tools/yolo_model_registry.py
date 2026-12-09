"""Explicit allowlist registry for local YOLO driving-review models (stdlib-only).

Guarantees:
  - Imports ONLY Python standard library modules so the Flask web server never loads
    torch, ultralytics, vllm, or cv2.
  - Rejects arbitrary user-supplied weights paths or URLs; callers must select a
    registered model_id.
  - Verifies weights existence and exact SHA-256 against the registered digest;
    never silently substitutes another model when a selected checkpoint is missing
    or has a mismatched hash.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any

CANONICAL_DRIVE_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
)

CLASS_NAME_ALIASES: dict[str, str] = {
    "person": "person",
    "pedestrian": "person",
    "bicycle": "bicycle",
    "bike": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "motor": "motorcycle",
    "motorbike": "motorcycle",
    "bus": "bus",
    "truck": "truck",
}

DEFAULT_MODEL_ID = "yolo11n_coco_default"
V2_DRIVE_MODEL_ID = "yolo11n_drive_v2_exp"
V3_DRIVE_MODEL_ID = "yolo11n_drive_v3_exp"

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    DEFAULT_MODEL_ID: {
        "model_id": DEFAULT_MODEL_ID,
        "label": "기본 모델 (YOLO11n COCO)",
        "short_label": "기본 모델",
        "version": "yolo11n-coco-v1",
        "experimental": False,
        "is_default": True,
        "weights_relpath": "yolo11n.pt",
        "expected_sha256": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
        "class_schema": "coco80",
        "supported_classes": list(CANONICAL_DRIVE_CLASSES),
        "class_id_map": {
            "person": 0,
            "bicycle": 1,
            "car": 2,
            "motorcycle": 3,
            "bus": 5,
            "truck": 7,
        },
        "description": "사전학습 COCO 80클래스 기본 모델 (6개 주행 대상 클래스 필터 적용)",
    },
    V2_DRIVE_MODEL_ID: {
        "model_id": V2_DRIVE_MODEL_ID,
        "label": "주행 특화 v2 — 실험 (BDD100K 5k)",
        "short_label": "주행 특화 v2 — 실험",
        "version": "yolo11n-bdd100k-2018-v2-ep49",
        "experimental": True,
        "is_default": False,
        "weights_relpath": "runs/yolo_finetune/train_v2_50ep_seed42/weights/best.pt",
        "expected_sha256": "96e4b3b1d622394d6661c6415b7bafe1b3c06299a52a958567f3b54f8c595e2c",
        "class_schema": "bdd100k_6cls",
        "supported_classes": list(CANONICAL_DRIVE_CLASSES),
        "class_id_map": {
            "person": 0,
            "bicycle": 1,
            "car": 2,
            "motorcycle": 3,
            "bus": 4,
            "truck": 5,
        },
        "description": "BDD100K 2018 6클래스 5,000장 파인튜닝 실험 모델 (Epoch 49 best.pt)",
    },
    V3_DRIVE_MODEL_ID: {
        "model_id": V3_DRIVE_MODEL_ID,
        "label": "주행 특화 v3 — 실험 (BDD100K 20k)",
        "short_label": "주행 특화 v3 — 실험",
        "version": "yolo11n-bdd100k-2018-v3-ep39",
        "experimental": True,
        "is_default": False,
        "weights_relpath": "runs/yolo_finetune/train_v3_50ep_seed42/weights/best.pt",
        "expected_sha256": "6f46b4f41c33350fae079b6373ef181aeed57dde3551fa3e232961891b0d4229",
        "class_schema": "bdd100k_6cls",
        "supported_classes": list(CANONICAL_DRIVE_CLASSES),
        "class_id_map": {
            "person": 0,
            "bicycle": 1,
            "car": 2,
            "motorcycle": 3,
            "bus": 4,
            "truck": 5,
        },
        "description": "BDD100K 2018 6클래스 20,000장 파인튜닝 실험 모델 (Epoch 39 best.pt)",
    },
}

_HASH_CACHE_LOCK = threading.Lock()
_HASH_CACHE: dict[str, tuple[int, int, str]] = {}


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 of a file using (resolved_path, mtime_ns, size) cache."""
    resolved = path.resolve()
    stat = resolved.stat()
    key = str(resolved)
    stamp = (stat.st_mtime_ns, stat.st_size)

    with _HASH_CACHE_LOCK:
        cached = _HASH_CACHE.get(key)
        if cached is not None and (cached[0], cached[1]) == stamp:
            return cached[2]

    h = hashlib.sha256()
    with resolved.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()

    with _HASH_CACHE_LOCK:
        _HASH_CACHE[key] = (stamp[0], stamp[1], digest)
    return digest


def resolve_weights_path(spec: dict[str, Any], project_root: Path) -> Path:
    """Resolve model weights path safely under project_root."""
    rel = Path(str(spec["weights_relpath"]))
    root = project_root.resolve()
    if rel.is_absolute():
        return rel.resolve()
    return (root / rel).resolve()


def inspect_model_entry(
    model_id: str,
    project_root: Path,
    registry: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Inspect a registered model's availability and SHA-256 integrity."""
    reg = registry if registry is not None else MODEL_REGISTRY
    if model_id not in reg:
        raise KeyError(f"Unregistered model_id: {model_id!r}")

    spec = dict(reg[model_id])
    weights_path = resolve_weights_path(spec, project_root)
    expected_sha = str(spec["expected_sha256"]).lower()

    available = False
    actual_sha: str | None = None
    size_bytes: int | None = None
    unavailable_reason: str | None = None
    unavailable_message: str | None = None

    if not weights_path.is_file():
        unavailable_reason = "WEIGHTS_MISSING"
        unavailable_message = (
            f"가중치 파일이 없습니다 ({spec['weights_relpath']}). "
            "다른 모델로 자동 대체하지 않습니다."
        )
    else:
        try:
            size_bytes = weights_path.stat().st_size
            actual_sha = compute_file_sha256(weights_path).lower()
            if actual_sha != expected_sha:
                unavailable_reason = "WEIGHTS_HASH_MISMATCH"
                unavailable_message = (
                    f"가중치 SHA-256 해시가 등록된 기준과 일치하지 않습니다 "
                    f"(expected {expected_sha[:12]}..., got {actual_sha[:12]}...). "
                    "다른 모델로 자동 대체하지 않습니다."
                )
            else:
                available = True
        except OSError as exc:
            unavailable_reason = "WEIGHTS_UNREADABLE"
            unavailable_message = f"가중치 파일을 읽을 수 없습니다: {exc}"

    return {
        "model_id": spec["model_id"],
        "label": spec["label"],
        "short_label": spec.get("short_label", spec["label"]),
        "version": spec["version"],
        "experimental": bool(spec.get("experimental", False)),
        "is_default": bool(spec.get("is_default", False)),
        "weights_relpath": spec["weights_relpath"],
        "weights_abs_path": str(weights_path),
        "expected_sha256": expected_sha,
        "actual_sha256": actual_sha,
        "size_bytes": size_bytes,
        "class_schema": spec.get("class_schema"),
        "supported_classes": list(spec.get("supported_classes") or CANONICAL_DRIVE_CLASSES),
        "class_id_map": dict(spec.get("class_id_map") or {}),
        "description": spec.get("description", ""),
        "available": available,
        "unavailable_reason": unavailable_reason,
        "unavailable_message": unavailable_message,
    }


def list_registered_models(
    project_root: Path,
    registry: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """List all registered models (default first) with live availability."""
    reg = registry if registry is not None else MODEL_REGISTRY
    entries = [inspect_model_entry(mid, project_root, registry=reg) for mid in reg]
    entries.sort(key=lambda item: (0 if item["is_default"] else 1, item["model_id"]))
    return entries


def verify_pinned_weights(
    weights_path: Path, expected_sha256: str
) -> tuple[bool, str | None, str | None]:
    """Verify a pinned weights file exists and matches expected_sha256."""
    expected = expected_sha256.strip().lower()
    if not weights_path.is_file():
        return (
            False,
            None,
            f"Pinned model weights file is missing: {weights_path}",
        )
    try:
        actual = compute_file_sha256(weights_path).lower()
    except OSError as exc:
        return False, None, f"Failed to read pinned weights {weights_path}: {exc}"
    if actual != expected:
        return (
            False,
            actual,
            f"Pinned model weights SHA-256 mismatch for {weights_path.name}: "
            f"expected {expected[:12]}..., got {actual[:12]}...",
        )
    return True, actual, None


def normalize_canonical_class_names(classes_arg: str) -> list[str]:
    """Parse comma-separated class names and normalize aliases to canonical names."""
    if not isinstance(classes_arg, str) or not classes_arg.strip():
        raise ValueError("classes must be a non-empty comma-separated string")
    tokens = [tok.strip() for tok in classes_arg.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("classes must contain at least one class name")
    out: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower()
        canonical = CLASS_NAME_ALIASES.get(low)
        if canonical is None:
            raise ValueError(
                f"Unsupported class filter {tok!r}. Use canonical class names: {', '.join(CANONICAL_DRIVE_CLASSES)}"
            )
        if canonical not in seen:
            seen.add(canonical)
            out.append(canonical)
    return out


def resolve_model_classes(
    classes_arg: str, model_names: dict[int, str] | list[str]
) -> tuple[list[int], dict[str, str]]:
    """Resolve comma-separated class names (or IDs) against a model's names map."""
    if isinstance(model_names, list):
        names_map = {idx: str(name) for idx, name in enumerate(model_names)}
    else:
        names_map = {int(k): str(v) for k, v in model_names.items()}

    name_to_id: dict[str, int] = {}
    for cid, name in names_map.items():
        low = name.strip().lower()
        name_to_id[low] = cid
        canon = CLASS_NAME_ALIASES.get(low)
        if canon and canon not in name_to_id:
            name_to_id[canon] = cid

    tokens = [tok.strip() for tok in classes_arg.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("--classes must contain at least one class name or ID")

    class_ids: list[int] = []
    seen: set[int] = set()
    for tok in tokens:
        try:
            cid = int(tok)
        except ValueError:
            low = tok.lower()
            lookup = CLASS_NAME_ALIASES.get(low, low)
            cid_opt = name_to_id.get(lookup)
            if cid_opt is None:
                cid_opt = name_to_id.get(low)
            if cid_opt is None:
                raise ValueError(
                    f"Unknown class name '{tok}'. Available sample: {list(names_map.values())[:10]}"
                )
            cid = cid_opt
        else:
            if cid not in names_map:
                raise ValueError(
                    f"Class ID {cid} out of range (valid IDs: 0..{max(names_map) if names_map else -1})"
                )

        if cid not in seen:
            seen.add(cid)
            class_ids.append(cid)

    classes_dict = {str(cid): names_map[cid] for cid in class_ids}
    return class_ids, classes_dict
