#!/usr/bin/env python3
"""Sequential multi-keyframe description generator using Inkling 2 Mini (vLLM)."""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from inkling_image_test import (  # noqa: E402
    DEFAULT_GPU_MEM_UTIL,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_MODEL_ID,
    DEFAULT_REASONING_EFFORT,
    NvidiaSmiMonitor,
    parse_inkling_output,
    query_nvidia_smi_mib,
)
from pipeline_schema import (  # noqa: E402
    SCHEMA_VERSION,
    read_json,
    validate_descriptions,
    write_json,
)

MAX_PROMPT_DETECTIONS = 30
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_TEMPERATURE = 0.2

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_KOREAN_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:[#*\->]+\s*)?(?:관찰(?:\s*내용)?|장면\s*관찰)\s*(?:[*_`]*)\s*[:：]?\s*\n?(.*?)"
    r"\n\s*(?:[#*\->]+\s*)?(?:검수(?:\s*참고)?(?:\s*의견)?|검수\s*결과)\s*(?:[*_`]*)\s*[:：]?\s*\n?(.*)\Z",
    re.DOTALL,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments without importing CUDA or vLLM."""
    parser = argparse.ArgumentParser(
        description="Generate Korean observation & review notes for YOLO keyframes using Inkling 2 Mini."
    )
    parser.add_argument(
        "--keyframes",
        required=True,
        type=Path,
        help="Path to RUN_DIR/keyframes.json produced by YOLO step.",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory (e.g., RUN_DIR/inkling) for kf_XX.json and descriptions.json.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID or local path (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=f"Maximum generated tokens per keyframe (default: {DEFAULT_MAX_NEW_TOKENS}).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=DEFAULT_MAX_MODEL_LEN,
        help=f"Maximum context length for vLLM KV cache (default: {DEFAULT_MAX_MODEL_LEN}).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=DEFAULT_GPU_MEM_UTIL,
        help=f"vLLM GPU memory utilization fraction (default: {DEFAULT_GPU_MEM_UTIL}).",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=DEFAULT_REASONING_EFFORT,
        help=f"Inkling reasoning effort (default: {DEFAULT_REASONING_EFFORT}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs, build prompts, run parser unit tests, and emit skipped outputs without GPU/vLLM.",
    )
    return parser.parse_args(argv)


def log_msg(message: str) -> None:
    """Print a timestamped status line to stdout."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{ts} [INFO] {message}", flush=True)


def resolve_raw_image_path(keyframes_path: Path, raw_image: str) -> Path:
    """Resolve keyframe raw_image relative to the RUN_DIR containing keyframes.json."""
    candidate = Path(raw_image)
    if candidate.is_absolute():
        return candidate
    return (keyframes_path.resolve().parent / candidate).resolve()


def build_frame_prompt(video_info: dict[str, Any], keyframe: dict[str, Any]) -> str:
    """Build a bounded-length Korean review prompt with YOLO detections in original pixel coordinates."""
    width = video_info.get("width", "unknown")
    height = video_info.get("height", "unknown")
    time_s = keyframe.get("time_s", 0.0)
    frame_index = keyframe.get("frame_index", 0)
    detections = list(keyframe.get("detections") or [])
    total_det = len(detections)

    sorted_dets = sorted(
        detections,
        key=lambda d: float(d.get("confidence", 0.0)),
        reverse=True,
    )
    shown_dets = sorted_dets[:MAX_PROMPT_DETECTIONS]
    truncated_notice = ""
    if total_det > MAX_PROMPT_DETECTIONS:
        truncated_notice = (
            f" (전체 {total_det}건 중 신뢰도 상위 {MAX_PROMPT_DETECTIONS}건만 표시되며 나머지는 잘림)"
        )

    det_lines: list[str] = []
    if not shown_dets:
        det_lines.append("- 탐지된 객체 없음 (0건)")
    else:
        for i, det in enumerate(shown_dets, start=1):
            cls_name = det.get("class_name", "unknown")
            conf = float(det.get("confidence", 0.0))
            bbox = det.get("bbox_xyxy", [])
            track_id = det.get("track_id")
            bbox_str = ", ".join(f"{float(v):.1f}" for v in bbox) if len(bbox) == 4 else str(bbox)
            det_lines.append(
                f"- #{i}: class={cls_name}, confidence={conf:.4f}, "
                f"bbox_xyxy=[{bbox_str}], track_id={track_id}"
            )

    det_block = "\n".join(det_lines)
    return (
        "당신은 주행·CCTV 영상 검수 분석가입니다. 첨부된 원본 이미지를 보고 아래 YOLO 탐지 정보와 대조하여 "
        "한국어로 JSON만 출력하세요.\n\n"
        f"[프레임 메타데이터]\n"
        f"- 원본 해상도: {width} x {height} (아래 bbox_xyxy 좌표는 모두 원본 이미지 픽셀 기준 [x1, y1, x2, y2]임)\n"
        f"- 프레임 번호: {frame_index}, 시각: {time_s}초\n"
        f"- YOLO 탐지 건수: 총 {total_det}건{truncated_notice}\n\n"
        f"[YOLO 탐지 목록]\n"
        f"{det_block}\n\n"
        "[출력 형식 요구사항]\n"
        '반드시 아래와 같이 "observation"과 "review_notes" 두 키만 가진 유효한 JSON 객체 하나만 출력하세요.\n'
        '{"observation": "<장면 배경, 도로/실내 환경, 보이는 사람·차량·객체 위치 및 행동에 대한 객관적 관찰>", '
        '"review_notes": "<YOLO 탐지 결과와 대조한 누락·오탐·추적 ID 오류 가능성 및 안전·주행 주의점 검수 의견>"}\n'
    )


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from fenced code blocks or raw text."""
    for match in _FENCED_JSON_RE.finditer(text):
        snippet = match.group(1).strip()
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        brace_pos = text.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, _ = decoder.raw_decode(text, brace_pos)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = brace_pos + 1
    return None


def parse_description_response(raw_output: str) -> tuple[str | None, str | None, str, str | None]:
    """Parse Inkling output into (observation, review_notes, parse_status, parse_error).

    1st pass: Extract first JSON object (including ```json ... ``` fenced blocks).
    2nd pass: Regex fallback on Korean '관찰' / '검수' section headers.
    """
    response_text, _ = parse_inkling_output(raw_output)
    candidate = response_text.strip() if response_text.strip() else re.sub(r"<\|[^|]+\|>", "", raw_output).strip()

    if not candidate:
        return None, None, "failed", "empty model output"

    obj = _extract_first_json_object(candidate)
    if obj is not None:
        obs_val = obj.get("observation")
        rev_val = obj.get("review_notes")
        obs_str = str(obs_val).strip() if obs_val is not None else ""
        rev_str = str(rev_val).strip() if rev_val is not None else ""
        if obs_str and rev_str:
            return obs_str, rev_str, "ok", None
        return (
            None,
            None,
            "failed",
            "json parsed but missing non-empty 'observation' or 'review_notes'",
        )

    header_match = _KOREAN_HEADER_RE.search(candidate)
    if header_match:
        obs_str = header_match.group(1).strip().strip('"').strip()
        rev_str = header_match.group(2).strip().strip('"').strip()
        if obs_str and rev_str:
            return obs_str, rev_str, "ok", None

    return None, None, "failed", "could not parse JSON or Korean observation/review headers"


def run_parser_unit_tests() -> list[dict[str, Any]]:
    """Verify parser behavior on 4 required cases without GPU."""
    cases = [
        (
            "valid_json",
            '{"observation": "2차선 도로에 승용차 1대가 주행 중입니다.", "review_notes": "YOLO 탐지와 일치합니다."}',
            "ok",
        ),
        (
            "fenced_json",
            '아래는 검수 결과입니다.\n```json\n{"observation": "횡단보도 앞 보행자 1명 확인.", "review_notes": "person 탐지 정상."}\n```',
            "ok",
        ),
        (
            "truncated_output",
            '{"observation": "전방 교차로에 차량이 정차 중이며',
            "failed",
        ),
        (
            "korean_headers",
            "관찰: 어두운 실내 로비에 사람 1명이 서 있습니다.\n검수 의견: YOLO person 1건과 일치하며 추가 오탐은 없습니다.",
            "ok",
        ),
    ]
    results: list[dict[str, Any]] = []
    for name, sample, expected_status in cases:
        obs, rev, status, err = parse_description_response(sample)
        passed = status == expected_status and (
            status == "failed" or (bool(obs) and bool(rev))
        )
        results.append(
            {
                "case": name,
                "expected_status": expected_status,
                "actual_status": status,
                "passed": passed,
                "parse_error": err,
            }
        )
        if not passed:
            raise AssertionError(f"Parser unit test failed for {name}: got status={status}, err={err}")
    return results


def build_descriptions_payload(
    *,
    args: argparse.Namespace,
    engine_version: str,
    model_load_count: int,
    model_load_s: float,
    total_inference_s: float,
    torch_max_allocated_mib: float | None,
    baseline_mib: int | None,
    peak_mib: int | None,
    frames: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble descriptions.json matching tools/pipeline_schema.py."""
    return {
        "schema_version": SCHEMA_VERSION,
        "model": {
            "model_id": args.model,
            "engine": "vllm",
            "engine_version": engine_version,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "max_new_tokens": args.max_new_tokens,
            "reasoning_effort": args.reasoning_effort,
            "temperature": args.temperature,
        },
        "model_load_count": model_load_count,
        "model_load_s": round(model_load_s, 4),
        "total_inference_s": round(total_inference_s, 4),
        "gpu": {
            "torch_max_allocated_mib": torch_max_allocated_mib,
            "nvidia_smi_baseline_mib": baseline_mib,
            "nvidia_smi_peak_mib": peak_mib,
        },
        "frames": frames,
    }


def make_skipped_frame_record(keyframe: dict[str, Any], prompt: str) -> dict[str, Any]:
    """Create a schema-compliant skipped frame entry for --dry-run."""
    return {
        "index": int(keyframe["index"]),
        "frame_index": int(keyframe["frame_index"]),
        "time_s": float(keyframe["time_s"]),
        "raw_image": str(keyframe["raw_image"]),
        "prompt": prompt,
        "observation": None,
        "review_notes": None,
        "raw_output": None,
        "parse_status": "skipped",
        "parse_error": None,
        "finish_reason": None,
        "truncated": False,
        "prompt_tokens": None,
        "generated_tokens": None,
        "inference_s": 0.0,
        "status": "skipped",
        "error": None,
    }


def run_dry_run(args: argparse.Namespace) -> int:
    """Validate keyframes & images, build prompts, test parser, and write skipped outputs."""
    keyframes_data = read_json(args.keyframes)
    video_info = keyframes_data.get("video") or {}
    keyframes = keyframes_data.get("keyframes")
    if not isinstance(keyframes, list):
        raise ValueError("keyframes.json must contain a 'keyframes' list")

    parser_results = run_parser_unit_tests()
    log_msg(f"Parser unit tests passed ({len(parser_results)}/4 cases)")

    args.out.mkdir(parents=True, exist_ok=True)
    frames_out: list[dict[str, Any]] = []
    for kf in keyframes:
        img_path = resolve_raw_image_path(args.keyframes, str(kf["raw_image"]))
        if not img_path.is_file():
            raise FileNotFoundError(f"Keyframe image not found: {img_path} (from {kf['raw_image']})")
        prompt = build_frame_prompt(video_info, kf)
        record = make_skipped_frame_record(kf, prompt)
        frames_out.append(record)

        kf_path = args.out / f"kf_{int(kf['index']):02d}.json"
        write_json(kf_path, {"schema_version": SCHEMA_VERSION, **record})

        desc_payload = build_descriptions_payload(
            args=args,
            engine_version="dry-run",
            model_load_count=0,
            model_load_s=0.0,
            total_inference_s=0.0,
            torch_max_allocated_mib=None,
            baseline_mib=None,
            peak_mib=None,
            frames=frames_out,
        )
        write_json(args.out / "descriptions.json", desc_payload)

    final_desc = read_json(args.out / "descriptions.json")
    errors = validate_descriptions(final_desc)
    if errors:
        raise ValueError(f"validate_descriptions failed in dry-run: {errors}")

    log_msg(
        f"Dry-run completed | keyframes={len(frames_out)} | validate_descriptions=OK | out={args.out}"
    )
    return 0


def run_live_inference(args: argparse.Namespace) -> int:
    """Load Inkling 2 Mini once in vLLM and sequentially describe all keyframes."""
    args.out.mkdir(parents=True, exist_ok=True)
    desc_path = args.out / "descriptions.json"

    try:
        keyframes_data = read_json(args.keyframes)
        video_info = keyframes_data.get("video") or {}
        keyframes = keyframes_data.get("keyframes")
        if not isinstance(keyframes, list):
            raise ValueError("keyframes.json must contain a 'keyframes' list")
    except Exception as exc:
        log_msg(f"Fatal error reading keyframes.json: {exc}")
        write_json(
            desc_path,
            build_descriptions_payload(
                args=args,
                engine_version="unknown",
                model_load_count=0,
                model_load_s=0.0,
                total_inference_s=0.0,
                torch_max_allocated_mib=None,
                baseline_mib=None,
                peak_mib=None,
                frames=[],
            ),
        )
        return 1

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from PIL import Image
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        log_msg("Fatal error: CUDA GPU is required for live Inkling inference.")
        write_json(
            desc_path,
            build_descriptions_payload(
                args=args,
                engine_version=vllm.__version__,
                model_load_count=0,
                model_load_s=0.0,
                total_inference_s=0.0,
                torch_max_allocated_mib=None,
                baseline_mib=None,
                peak_mib=None,
                frames=[],
            ),
        )
        return 1

    baseline_mib, _ = query_nvidia_smi_mib()
    torch.cuda.reset_peak_memory_stats()
    monitor = NvidiaSmiMonitor(interval_s=0.2)
    monitor.start()

    llm: LLM | None = None
    model_load_count = 0
    model_load_s = 0.0
    total_inference_s = 0.0
    frames_out: list[dict[str, Any]] = []
    any_frame_error = False

    try:
        log_msg("MODEL_LOAD_START")
        load_start = time.perf_counter()
        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=False,
        )
        model_load_s = time.perf_counter() - load_start
        model_load_count = 1
        log_msg(f"MODEL_LOAD_DONE count=1 load_s={model_load_s:.3f}")
    except Exception as exc:
        peak_mib, _ = monitor.stop()
        log_msg(f"Fatal error loading vLLM model: {type(exc).__name__}: {exc}")
        write_json(
            desc_path,
            build_descriptions_payload(
                args=args,
                engine_version=vllm.__version__,
                model_load_count=model_load_count,
                model_load_s=model_load_s,
                total_inference_s=0.0,
                torch_max_allocated_mib=round(
                    torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2
                ),
                baseline_mib=baseline_mib,
                peak_mib=peak_mib,
                frames=frames_out,
            ),
        )
        return 1

    use_direct_text = args.reasoning_effort.strip().lower() in {"none", "0", "0.0"}
    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
        skip_special_tokens=False,
    )

    try:
        for kf in keyframes:
            kf_idx = int(kf["index"])
            prompt = build_frame_prompt(video_info, kf)
            img_path = resolve_raw_image_path(args.keyframes, str(kf["raw_image"]))
            frame_start = time.perf_counter()

            try:
                if not img_path.is_file():
                    raise FileNotFoundError(f"Keyframe image not found: {img_path}")
                with Image.open(img_path) as img:
                    pil_image = img.convert("RGB")

                messages: list[dict[str, Any]] = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_pil", "image_pil": pil_image},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                if use_direct_text:
                    messages.append({"role": "assistant", "content": ""})

                outputs = llm.chat(
                    messages=messages,
                    sampling_params=sampling_params,
                    add_generation_prompt=not use_direct_text,
                    continue_final_message=use_direct_text,
                    chat_template_kwargs={"reasoning_effort": args.reasoning_effort},
                    use_tqdm=False,
                )
                inference_s = time.perf_counter() - frame_start
                total_inference_s += inference_s

                out_item = outputs[0].outputs[0]
                raw_output = out_item.text
                finish_reason = out_item.finish_reason
                truncated = finish_reason == "length"
                prompt_tokens = len(outputs[0].prompt_token_ids or [])
                generated_tokens = len(out_item.token_ids)

                obs, rev, parse_status, parse_error = parse_description_response(raw_output)
                record = {
                    "index": kf_idx,
                    "frame_index": int(kf["frame_index"]),
                    "time_s": float(kf["time_s"]),
                    "raw_image": str(kf["raw_image"]),
                    "prompt": prompt,
                    "observation": obs,
                    "review_notes": rev,
                    "raw_output": raw_output,
                    "parse_status": parse_status,
                    "parse_error": parse_error,
                    "finish_reason": finish_reason,
                    "truncated": truncated,
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": generated_tokens,
                    "inference_s": round(inference_s, 4),
                    "status": "ok",
                    "error": None,
                }
                log_msg(
                    f"Keyframe {kf_idx:02d} done | status=ok | parse={parse_status} | "
                    f"tokens={generated_tokens} | time={inference_s:.2f}s"
                )
            except Exception as exc:
                inference_s = time.perf_counter() - frame_start
                total_inference_s += inference_s
                any_frame_error = True
                err_msg = f"{type(exc).__name__}: {exc}"
                record = {
                    "index": kf_idx,
                    "frame_index": int(kf["frame_index"]),
                    "time_s": float(kf["time_s"]),
                    "raw_image": str(kf["raw_image"]),
                    "prompt": prompt,
                    "observation": None,
                    "review_notes": None,
                    "raw_output": None,
                    "parse_status": "failed",
                    "parse_error": err_msg,
                    "finish_reason": None,
                    "truncated": False,
                    "prompt_tokens": None,
                    "generated_tokens": None,
                    "inference_s": round(inference_s, 4),
                    "status": "error",
                    "error": err_msg,
                }
                log_msg(f"Keyframe {kf_idx:02d} error | {err_msg}")

            frames_out.append(record)
            write_json(args.out / f"kf_{kf_idx:02d}.json", {"schema_version": SCHEMA_VERSION, **record})
            write_json(
                desc_path,
                build_descriptions_payload(
                    args=args,
                    engine_version=vllm.__version__,
                    model_load_count=model_load_count,
                    model_load_s=model_load_s,
                    total_inference_s=total_inference_s,
                    torch_max_allocated_mib=round(
                        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2
                    ),
                    baseline_mib=baseline_mib,
                    peak_mib=monitor.peak_used_mib,
                    frames=frames_out,
                ),
            )
    finally:
        peak_mib, _ = monitor.stop()
        torch_peak_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        if llm is not None:
            del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json(
        desc_path,
        build_descriptions_payload(
            args=args,
            engine_version=vllm.__version__,
            model_load_count=model_load_count,
            model_load_s=model_load_s,
            total_inference_s=total_inference_s,
            torch_max_allocated_mib=torch_peak_mib,
            baseline_mib=baseline_mib,
            peak_mib=peak_mib,
            frames=frames_out,
        ),
    )
    return 2 if any_frame_error else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return run_dry_run(args)
    return run_live_inference(args)


if __name__ == "__main__":
    raise SystemExit(main())
