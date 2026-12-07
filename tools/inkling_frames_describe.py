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
from typing import Any, Callable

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
DEFAULT_MAX_NEW_TOKENS = 768
DEFAULT_RETRY_MAX_NEW_TOKENS = 896
DEFAULT_MAX_RETRIES = 1
DEFAULT_TEMPERATURE = 0.2
DEFAULT_RETRY_TEMPERATURE = 0.1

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
        help=f"Maximum generated tokens per keyframe on first attempt (default: {DEFAULT_MAX_NEW_TOKENS}).",
    )
    parser.add_argument(
        "--retry-max-new-tokens",
        type=int,
        default=DEFAULT_RETRY_MAX_NEW_TOKENS,
        help=f"Maximum generated tokens per keyframe on retry attempt (default: {DEFAULT_RETRY_MAX_NEW_TOKENS}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Maximum retries per failed/truncated keyframe (0..2, default: {DEFAULT_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--max-run-retries",
        type=int,
        default=None,
        help="Optional run-wide retry cap (default: num_keyframes * max_retries).",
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
        help=f"Sampling temperature on first attempt (default: {DEFAULT_TEMPERATURE}).",
    )
    parser.add_argument(
        "--retry-temperature",
        type=float,
        default=DEFAULT_RETRY_TEMPERATURE,
        help=f"Sampling temperature on retry attempt (default: {DEFAULT_RETRY_TEMPERATURE}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs, build prompts, run parser unit tests, and emit skipped outputs without GPU/vLLM.",
    )
    args = parser.parse_args(argv)
    if args.max_retries < 0 or args.max_retries > 2:
        parser.error("--max-retries must be between 0 and 2")
    if args.max_new_tokens < 64 or args.retry_max_new_tokens < 64:
        parser.error("--max-new-tokens and --retry-max-new-tokens must be >= 64")
    return args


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


def clamp_max_new_tokens(requested: int, max_model_len: int, det_count: int) -> int:
    """Clamp requested max_new_tokens so prompt + generation fits inside max_model_len."""
    shown_count = min(max(0, int(det_count)), MAX_PROMPT_DETECTIONS)
    est_prompt_tokens = 1150 + 52 * shown_count + 128
    available = max(128, int(max_model_len) - est_prompt_tokens)
    return max(128, min(int(requested), available))


def build_detection_input_block(
    video_info: dict[str, Any],
    keyframe: dict[str, Any],
    max_detections: int = MAX_PROMPT_DETECTIONS,
) -> tuple[str, dict[str, Any]]:
    """Format YOLO detections and return (prompt_block, detection_input_meta).

    Never omits detections when total_det <= max_detections. When capped, explicitly records
    total/passed/omitted counts and selection rule, and instructs the model not to treat
    omitted detections as missed objects.
    """
    detections = list(keyframe.get("detections") or [])
    total_det = len(detections)

    sorted_dets = sorted(
        detections,
        key=lambda d: float(d.get("confidence", 0.0)),
        reverse=True,
    )
    shown_dets = sorted_dets[:max_detections]
    passed_count = len(shown_dets)
    omitted_count = max(0, total_det - passed_count)
    truncated_for_budget = omitted_count > 0
    selection_rule = (
        "all_detections_confidence_desc"
        if not truncated_for_budget
        else f"top_{max_detections}_by_confidence_desc"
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

    if truncated_for_budget:
        det_lines.append(
            f"- 입력 길이 제한 안내: 전체 {total_det}건 중 신뢰도 내림차순 상위 {passed_count}건만 "
            f"전달되었으며 나머지 {omitted_count}건은 생략되었습니다. "
            f"전달되지 않은 {omitted_count}건을 탐지 누락(미탐지)으로 판단하지 마세요."
        )

    meta = {
        "total_count": total_det,
        "passed_count": passed_count,
        "omitted_count": omitted_count,
        "truncated_for_budget": truncated_for_budget,
        "selection_rule": selection_rule,
    }
    return "\n".join(det_lines), meta


def build_frame_prompt(
    video_info: dict[str, Any],
    keyframe: dict[str, Any],
    max_detections: int = MAX_PROMPT_DETECTIONS,
) -> str:
    """Build a concise Korean JSON review prompt with YOLO detections in original pixel coordinates."""
    width = video_info.get("width", "unknown")
    height = video_info.get("height", "unknown")
    time_s = keyframe.get("time_s", 0.0)
    frame_index = keyframe.get("frame_index", 0)
    det_block, det_meta = build_detection_input_block(
        video_info, keyframe, max_detections=max_detections
    )

    count_line = f"- YOLO 탐지 건수: 총 {det_meta['total_count']}건"
    if det_meta["truncated_for_budget"]:
        count_line += (
            f" (전달 {det_meta['passed_count']}건 / 생략 {det_meta['omitted_count']}건, "
            f"기준: 신뢰도 내림차순 상위 {det_meta['passed_count']}건)"
        )

    return (
        "당신은 주행·CCTV 영상 검수 분석가입니다. 첨부된 원본 이미지를 보고 아래 YOLO 탐지 정보와 대조하여 "
        "한국어로 간결한 단일 JSON 객체만 출력하세요.\n\n"
        f"[프레임 메타데이터]\n"
        f"- 원본 해상도: {width} x {height} (bbox_xyxy는 원본 픽셀 기준 [x1, y1, x2, y2])\n"
        f"- 프레임 번호: {frame_index}, 시각: {time_s}초\n"
        f"{count_line}\n\n"
        f"[YOLO 탐지 목록]\n"
        f"{det_block}\n\n"
        "[대조 및 작성 원칙]\n"
        f"- 미탐지(누락) 의심을 적기 전에 [YOLO 탐지 목록]의 bbox_xyxy 좌표(가로 0~{width}, 세로 0~{height})를 먼저 확인하세요. "
        "특정 차량·객체 위치에 이미 대응하는 bbox(#번호)가 있으면 '이미 탐지됨(#번호)'으로 구분하고 누락으로 적지 마세요. "
        "목록의 어느 bbox와도 대응하지 않는 객체만 '미탐지 의심'으로 구분하세요.\n"
        "- observation: 2~3문장(약 180자 이내)으로 도로·날씨·주요 차량/보행자 배치만 객관적이고 간결하게 요약하세요.\n"
        "- review_notes: 2~3문장(약 220자 이내)으로 작성하되, 탐지 번호(#1, #2, ...)를 하나씩 길게 나열하지 말고 "
        "인접하거나 같은 역할의 객체는 묶어서(예: #1~#3) 오탐·중복·미탐지 의심·안전 주의점만 핵심 위주로 적으세요.\n"
        "- 코드 펜스(```), 서문, 후문 없이 반드시 아래 두 키만 가진 유효한 JSON 객체 하나만 출력하세요.\n"
        '{"observation": "<간결한 객관적 관찰>", "review_notes": "<간결한 대조 검수 의견>"}\n'
    )


def build_retry_frame_prompt(base_prompt: str, first_failure_reason: str) -> str:
    """Append a strict compression and JSON-validity directive for a single retry attempt."""
    return (
        f"{base_prompt}\n"
        f"[재시도 지시 — 이전 출력 검증 실패: {first_failure_reason}]\n"
        "- 이번에는 반드시 출력 길이를 줄여 observation 1~2문장(130자 이내), "
        "review_notes 1~2문장(150자 이내)으로 핵심만 작성하세요.\n"
        "- 코드 펜스나 부연 설명 없이 닫는 따옴표와 중괄호(})까지 완결된 "
        '단일 유효 JSON {"observation": "...", "review_notes": "..."}만 출력하세요.\n'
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


def parse_description_response(
    raw_output: str,
    *,
    truncated: bool = False,
) -> tuple[str | None, str | None, str, str | None]:
    """Parse Inkling output into (observation, review_notes, parse_status, parse_error).

    Strict policy:
    - Never auto-closes or repairs truncated JSON.
    - If truncated is True (finish_reason == 'length'), immediately returns 'failed'.
    - Otherwise tries valid JSON first, then Korean section headers fallback.
    """
    if truncated:
        return (
            None,
            None,
            "failed",
            "output truncated at max_new_tokens limit (finish_reason=length)",
        )

    response_text, _ = parse_inkling_output(raw_output)
    candidate = response_text.strip() if response_text.strip() else re.sub(r"<\|[^|]+\|>", "", raw_output).strip()

    if not candidate:
        return None, None, "failed", "empty model output"

    obj = _extract_first_json_object(candidate)
    if obj is not None:
        obs_val = obj.get("observation")
        rev_val = obj.get("review_notes")
        obs_str = str(obs_val).strip() if isinstance(obs_val, str) else ""
        rev_str = str(rev_val).strip() if isinstance(rev_val, str) else ""
        if obs_str and rev_str:
            return obs_str, rev_str, "ok", None
        return (
            None,
            None,
            "failed",
            "json parsed but missing non-empty string 'observation' or 'review_notes'",
        )

    header_match = _KOREAN_HEADER_RE.search(candidate)
    if header_match:
        obs_str = header_match.group(1).strip().strip('"').strip()
        rev_str = header_match.group(2).strip().strip('"').strip()
        if obs_str and rev_str:
            return obs_str, rev_str, "ok", None

    return None, None, "failed", "could not parse JSON or Korean observation/review headers"


def run_parser_unit_tests() -> list[dict[str, Any]]:
    """Verify parser behavior on required valid/invalid/truncated cases without GPU."""
    cases = [
        (
            "valid_json",
            '{"observation": "2차선 도로에 승용차 1대가 주행 중입니다.", "review_notes": "YOLO 탐지와 일치합니다."}',
            False,
            "ok",
        ),
        (
            "fenced_json",
            '아래는 검수 결과입니다.\n```json\n{"observation": "횡단보도 앞 보행자 1명 확인.", "review_notes": "person 탐지 정상."}\n```',
            False,
            "ok",
        ),
        (
            "truncated_output",
            '{"observation": "전방 교차로에 차량이 정차 중이며',
            True,
            "failed",
        ),
        (
            "korean_headers",
            "관찰: 어두운 실내 로비에 사람 1명이 서 있습니다.\n검수 의견: YOLO person 1건과 일치하며 추가 오탐은 없습니다.",
            False,
            "ok",
        ),
        (
            "truncated_korean_headers_rejected",
            "관찰: 도로 전방에 차량이 보입니다.\n검수 의견: 좌측 차량은 중복 가능성 있",
            True,
            "failed",
        ),
        (
            "empty_review_notes_rejected",
            '{"observation": "차량 1대 주행 중", "review_notes": ""}',
            False,
            "failed",
        ),
    ]
    results: list[dict[str, Any]] = []
    for name, sample, is_trunc, expected_status in cases:
        obs, rev, status, err = parse_description_response(sample, truncated=is_trunc)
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


def _format_failure_reason(
    *,
    finish_reason: str | None,
    truncated: bool,
    generated_tokens: int | None,
    parse_error: str | None,
    runtime_error: str | None,
) -> str:
    if runtime_error:
        return runtime_error
    if truncated:
        tok_part = f" ({generated_tokens} tokens)" if generated_tokens is not None else ""
        return f"finish_reason={finish_reason or 'length'}{tok_part}: {parse_error or 'truncated output'}"
    return parse_error or "invalid or unparseable model output"


def execute_frame_with_retry(
    *,
    keyframe: dict[str, Any],
    base_prompt: str,
    detection_input: dict[str, Any],
    generate_fn: Callable[[str, int, float], dict[str, Any]],
    initial_max_tokens: int,
    retry_max_tokens: int,
    temperature: float,
    retry_temperature: float,
    reasoning_effort: str,
    allow_retry: bool,
) -> dict[str, Any]:
    """Execute Inkling generation for one keyframe with at most 1 bounded retry.

    Records every attempt's prompt, raw_output, sampling settings, token usage, finish_reason,
    failure_reason, and final adopted outcome without fabricating or repairing truncated JSON.
    """
    kf_idx = int(keyframe["index"])
    attempts: list[dict[str, Any]] = []
    total_inference_s = 0.0
    total_prompt_tokens = 0
    total_generated_tokens = 0
    had_runtime_error = False

    def _run_one(attempt_num: int, prompt_text: str, max_tok: int, temp: float) -> dict[str, Any]:
        nonlocal total_inference_s, total_prompt_tokens, total_generated_tokens, had_runtime_error
        sampling_meta = {
            "max_new_tokens": int(max_tok),
            "temperature": float(temp),
            "reasoning_effort": str(reasoning_effort),
        }
        t0 = time.perf_counter()
        try:
            gen = generate_fn(prompt_text, int(max_tok), float(temp))
            inf_s = float(gen.get("inference_s", time.perf_counter() - t0))
            raw_out = str(gen.get("raw_output") or "")
            fin_reason = gen.get("finish_reason")
            trunc = fin_reason == "length"
            p_tok = gen.get("prompt_tokens")
            g_tok = gen.get("generated_tokens")
            obs, rev, p_status, p_err = parse_description_response(raw_out, truncated=trunc)
            accepted = (not trunc) and p_status == "ok" and bool(obs) and bool(rev)
            fail_reason = (
                None
                if accepted
                else _format_failure_reason(
                    finish_reason=fin_reason,
                    truncated=trunc,
                    generated_tokens=g_tok,
                    parse_error=p_err,
                    runtime_error=None,
                )
            )
            total_inference_s += inf_s
            if isinstance(p_tok, int):
                total_prompt_tokens += p_tok
            if isinstance(g_tok, int):
                total_generated_tokens += g_tok
            return {
                "attempt": attempt_num,
                "prompt": prompt_text,
                "sampling": sampling_meta,
                "raw_output": raw_out,
                "observation": obs if accepted else None,
                "review_notes": rev if accepted else None,
                "parse_status": "ok" if accepted else "failed",
                "parse_error": None if accepted else (p_err or fail_reason),
                "finish_reason": fin_reason,
                "truncated": trunc,
                "prompt_tokens": p_tok,
                "generated_tokens": g_tok,
                "inference_s": round(inf_s, 4),
                "failure_reason": fail_reason,
                "runtime_error": None,
                "accepted": accepted,
            }
        except Exception as exc:
            inf_s = time.perf_counter() - t0
            total_inference_s += inf_s
            had_runtime_error = True
            err_msg = f"{type(exc).__name__}: {exc}"
            return {
                "attempt": attempt_num,
                "prompt": prompt_text,
                "sampling": sampling_meta,
                "raw_output": None,
                "observation": None,
                "review_notes": None,
                "parse_status": "failed",
                "parse_error": err_msg,
                "finish_reason": None,
                "truncated": False,
                "prompt_tokens": None,
                "generated_tokens": None,
                "inference_s": round(inf_s, 4),
                "failure_reason": err_msg,
                "runtime_error": err_msg,
                "accepted": False,
            }

    att1 = _run_one(1, base_prompt, initial_max_tokens, temperature)
    attempts.append(att1)

    initial_failure_reason: str | None = None
    if att1["accepted"]:
        adopted = att1
        resolution = "first_attempt_ok"
    else:
        initial_failure_reason = att1["failure_reason"]
        if allow_retry:
            retry_prompt = build_retry_frame_prompt(base_prompt, initial_failure_reason or "invalid JSON")
            att2 = _run_one(2, retry_prompt, retry_max_tokens, retry_temperature)
            attempts.append(att2)
            if att2["accepted"]:
                adopted = att2
                resolution = "retry_recovered"
            else:
                adopted = att2
                resolution = "failed_after_retry"
        else:
            adopted = att1
            resolution = "failed_no_retry"

    final_ok = adopted["accepted"]
    frame_status = "ok" if final_ok else ("error" if adopted.get("runtime_error") else "ok")
    frame_error = adopted.get("runtime_error") if not final_ok else None

    return {
        "index": kf_idx,
        "frame_index": int(keyframe["frame_index"]),
        "time_s": float(keyframe["time_s"]),
        "raw_image": str(keyframe["raw_image"]),
        "prompt": adopted["prompt"],
        "observation": adopted["observation"] if final_ok else None,
        "review_notes": adopted["review_notes"] if final_ok else None,
        "raw_output": adopted["raw_output"],
        "parse_status": "ok" if final_ok else "failed",
        "parse_error": None if final_ok else adopted["parse_error"],
        "finish_reason": adopted["finish_reason"],
        "truncated": bool(adopted["truncated"]),
        "prompt_tokens": adopted["prompt_tokens"],
        "generated_tokens": adopted["generated_tokens"],
        "inference_s": round(total_inference_s, 4),
        "status": frame_status,
        "error": frame_error,
        "resolution": resolution,
        "attempt_count": len(attempts),
        "retry_used": len(attempts) > 1,
        "initial_failure_reason": initial_failure_reason,
        "total_prompt_tokens": total_prompt_tokens,
        "total_generated_tokens": total_generated_tokens,
        "detection_input": detection_input,
        "attempts": attempts,
    }


def summarize_description_frames(frames: list[dict[str, Any]]) -> dict[str, int]:
    """Aggregate frame-level outcomes into a consistent run-level Inkling summary."""
    first_ok = 0
    retry_triggered = 0
    retry_recovered = 0
    final_ok = 0
    final_failed = 0
    skipped = 0
    total_attempts = 0
    total_prompt_tokens = 0
    total_generated_tokens = 0

    for fr in frames:
        res = fr.get("resolution")
        if res is None:
            if fr.get("status") == "skipped" or fr.get("parse_status") == "skipped":
                res = "skipped"
            elif fr.get("status") == "ok" and fr.get("parse_status") == "ok" and not fr.get("truncated"):
                res = "first_attempt_ok"
            else:
                res = "failed_no_retry"

        if res == "skipped":
            skipped += 1
        elif res == "first_attempt_ok":
            first_ok += 1
            final_ok += 1
        elif res == "retry_recovered":
            retry_triggered += 1
            retry_recovered += 1
            final_ok += 1
        elif res == "failed_after_retry":
            retry_triggered += 1
            final_failed += 1
        else:
            final_failed += 1

        att_cnt = fr.get("attempt_count")
        if isinstance(att_cnt, int):
            total_attempts += att_cnt
        elif res != "skipped":
            total_attempts += 1

        p_tok = fr.get("total_prompt_tokens")
        if not isinstance(p_tok, int):
            p_tok = fr.get("prompt_tokens") if isinstance(fr.get("prompt_tokens"), int) else 0
        g_tok = fr.get("total_generated_tokens")
        if not isinstance(g_tok, int):
            g_tok = fr.get("generated_tokens") if isinstance(fr.get("generated_tokens"), int) else 0
        total_prompt_tokens += p_tok
        total_generated_tokens += g_tok

    return {
        "total_frames": len(frames),
        "first_attempt_ok_count": first_ok,
        "retry_triggered_count": retry_triggered,
        "retry_recovered_count": retry_recovered,
        "final_ok_count": final_ok,
        "final_failed_count": final_failed,
        "skipped_count": skipped,
        "total_attempts": total_attempts,
        "total_prompt_tokens": total_prompt_tokens,
        "total_generated_tokens": total_generated_tokens,
    }


def build_retry_policy(args: argparse.Namespace, total_keyframes: int) -> dict[str, Any]:
    """Build explicit retry and generation cap metadata for descriptions.json."""
    max_retries = int(getattr(args, "max_retries", DEFAULT_MAX_RETRIES))
    retry_max_tok = int(getattr(args, "retry_max_new_tokens", DEFAULT_RETRY_MAX_NEW_TOKENS))
    retry_temp = float(getattr(args, "retry_temperature", DEFAULT_RETRY_TEMPERATURE))
    run_retry_cap = getattr(args, "max_run_retries", None)
    if run_retry_cap is None:
        run_retry_cap = total_keyframes * max_retries
    else:
        run_retry_cap = max(0, int(run_retry_cap))

    max_gen_cap = (
        total_keyframes * int(args.max_new_tokens)
        + run_retry_cap * retry_max_tok
    )
    return {
        "max_retries_per_frame": max_retries,
        "max_attempts_per_frame": 1 + max_retries,
        "max_retries_per_run": run_retry_cap,
        "initial_max_new_tokens": int(args.max_new_tokens),
        "retry_max_new_tokens": retry_max_tok,
        "retry_temperature": retry_temp,
        "max_generated_tokens_per_run": max_gen_cap,
    }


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
    retry_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble descriptions.json matching tools/pipeline_schema.py."""
    summary = summarize_description_frames(frames)
    policy = retry_policy if retry_policy is not None else build_retry_policy(args, len(frames))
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
        "retry_policy": policy,
        "summary": summary,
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


def make_skipped_frame_record(
    keyframe: dict[str, Any],
    prompt: str,
    detection_input: dict[str, Any] | None = None,
) -> dict[str, Any]:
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
        "resolution": "skipped",
        "attempt_count": 0,
        "retry_used": False,
        "initial_failure_reason": None,
        "total_prompt_tokens": 0,
        "total_generated_tokens": 0,
        "detection_input": detection_input,
        "attempts": [],
    }


def run_dry_run(args: argparse.Namespace) -> int:
    """Validate keyframes & images, build prompts, test parser, and write skipped outputs."""
    keyframes_data = read_json(args.keyframes)
    video_info = keyframes_data.get("video") or {}
    keyframes = keyframes_data.get("keyframes")
    if not isinstance(keyframes, list):
        raise ValueError("keyframes.json must contain a 'keyframes' list")

    parser_results = run_parser_unit_tests()
    log_msg(f"Parser unit tests passed ({len(parser_results)}/{len(parser_results)} cases)")

    args.out.mkdir(parents=True, exist_ok=True)
    retry_policy = build_retry_policy(args, len(keyframes))
    frames_out: list[dict[str, Any]] = []
    for kf in keyframes:
        img_path = resolve_raw_image_path(args.keyframes, str(kf["raw_image"]))
        if not img_path.is_file():
            raise FileNotFoundError(f"Keyframe image not found: {img_path} (from {kf['raw_image']})")
        _, det_meta = build_detection_input_block(video_info, kf)
        prompt = build_frame_prompt(video_info, kf)
        record = make_skipped_frame_record(kf, prompt, detection_input=det_meta)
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
            retry_policy=retry_policy,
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
    """Load Inkling 2 Mini once in vLLM and sequentially describe all keyframes with bounded retry."""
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

    retry_policy = build_retry_policy(args, len(keyframes))
    llm: LLM | None = None
    model_load_count = 0
    model_load_s = 0.0
    total_inference_s = 0.0
    frames_out: list[dict[str, Any]] = []
    retries_used_in_run = 0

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
                retry_policy=retry_policy,
            ),
        )
        return 1

    use_direct_text = args.reasoning_effort.strip().lower() in {"none", "0", "0.0"}

    try:
        for kf in keyframes:
            kf_idx = int(kf["index"])
            _, det_meta = build_detection_input_block(video_info, kf)
            base_prompt = build_frame_prompt(video_info, kf)
            img_path = resolve_raw_image_path(args.keyframes, str(kf["raw_image"]))

            if not img_path.is_file():
                err_msg = f"FileNotFoundError: Keyframe image not found: {img_path}"
                record = execute_frame_with_retry(
                    keyframe=kf,
                    base_prompt=base_prompt,
                    detection_input=det_meta,
                    generate_fn=lambda _p, _m, _t: (_ for _ in ()).throw(FileNotFoundError(err_msg)),
                    initial_max_tokens=args.max_new_tokens,
                    retry_max_tokens=args.retry_max_new_tokens,
                    temperature=args.temperature,
                    retry_temperature=args.retry_temperature,
                    reasoning_effort=args.reasoning_effort,
                    allow_retry=False,
                )
            else:
                with Image.open(img_path) as img:
                    pil_image = img.convert("RGB")

                eff_initial_tok = clamp_max_new_tokens(
                    args.max_new_tokens, args.max_model_len, det_meta["passed_count"]
                )
                eff_retry_tok = clamp_max_new_tokens(
                    args.retry_max_new_tokens, args.max_model_len, det_meta["passed_count"]
                )
                can_retry = (
                    retry_policy["max_retries_per_frame"] >= 1
                    and retries_used_in_run < retry_policy["max_retries_per_run"]
                )

                def _generate_on_llm(prompt_text: str, max_tok: int, temp: float) -> dict[str, Any]:
                    assert llm is not None
                    messages: list[dict[str, Any]] = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_pil", "image_pil": pil_image},
                                {"type": "text", "text": prompt_text},
                            ],
                        }
                    ]
                    if use_direct_text:
                        messages.append({"role": "assistant", "content": ""})
                    sp = SamplingParams(
                        temperature=temp,
                        max_tokens=max_tok,
                        skip_special_tokens=False,
                    )
                    t_gen = time.perf_counter()
                    outputs = llm.chat(
                        messages=messages,
                        sampling_params=sp,
                        add_generation_prompt=not use_direct_text,
                        continue_final_message=use_direct_text,
                        chat_template_kwargs={"reasoning_effort": args.reasoning_effort},
                        use_tqdm=False,
                    )
                    inf_s = time.perf_counter() - t_gen
                    out_item = outputs[0].outputs[0]
                    return {
                        "raw_output": out_item.text,
                        "finish_reason": out_item.finish_reason,
                        "prompt_tokens": len(outputs[0].prompt_token_ids or []),
                        "generated_tokens": len(out_item.token_ids),
                        "inference_s": inf_s,
                    }

                record = execute_frame_with_retry(
                    keyframe=kf,
                    base_prompt=base_prompt,
                    detection_input=det_meta,
                    generate_fn=_generate_on_llm,
                    initial_max_tokens=eff_initial_tok,
                    retry_max_tokens=eff_retry_tok,
                    temperature=args.temperature,
                    retry_temperature=args.retry_temperature,
                    reasoning_effort=args.reasoning_effort,
                    allow_retry=can_retry,
                )
                if record["retry_used"]:
                    retries_used_in_run += 1

            total_inference_s += float(record["inference_s"])
            log_msg(
                f"Keyframe {kf_idx:02d} done | resolution={record['resolution']} | "
                f"attempts={record['attempt_count']} | parse={record['parse_status']} | "
                f"tokens={record['prompt_tokens']}->{record['generated_tokens']} | "
                f"time={record['inference_s']:.2f}s"
            )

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
                    retry_policy=retry_policy,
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

    final_payload = build_descriptions_payload(
        args=args,
        engine_version=vllm.__version__,
        model_load_count=model_load_count,
        model_load_s=model_load_s,
        total_inference_s=total_inference_s,
        torch_max_allocated_mib=torch_peak_mib,
        baseline_mib=baseline_mib,
        peak_mib=peak_mib,
        frames=frames_out,
        retry_policy=retry_policy,
    )
    write_json(desc_path, final_payload)
    final_summary = final_payload["summary"]
    has_failures = final_summary["final_failed_count"] > 0 or any(
        fr.get("status") == "error" for fr in frames_out
    )
    return 2 if has_failures else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return run_dry_run(args)
    return run_live_inference(args)


if __name__ == "__main__":
    raise SystemExit(main())
