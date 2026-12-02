#!/usr/bin/env python3
"""Local single-image inference test for thinkingmachines/Inkling-2-Mini via vLLM."""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


DEFAULT_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
DEFAULT_MAX_MODEL_LEN = 4096
DEFAULT_GPU_MEM_UTIL = 0.86
DEFAULT_REASONING_EFFORT = "none"

_THINKING_BLOCK_RE = re.compile(
    r"<\|content_thinking\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)",
    re.DOTALL,
)
_TEXT_BLOCK_RE = re.compile(
    r"<\|content_text\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)",
    re.DOTALL,
)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments without importing CUDA or ML frameworks."""
    parser = argparse.ArgumentParser(
        description="Run local multimodal inference on an image using Inkling 2 Mini (vLLM)."
    )
    parser.add_argument(
        "--image",
        required=True,
        type=Path,
        help="Path to the input image file.",
    )
    parser.add_argument(
        "--prompt",
        required=True,
        type=str,
        help="User prompt text for analyzing the image.",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory where result.json and run.log will be written.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum number of generated tokens (default: 256).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID or local path (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=DEFAULT_MAX_MODEL_LEN,
        help=f"Maximum context length for KV cache sizing (default: {DEFAULT_MAX_MODEL_LEN}).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=DEFAULT_GPU_MEM_UTIL,
        help=f"vLLM GPU memory utilization fraction (default: {DEFAULT_GPU_MEM_UTIL}).",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA graph capture in vLLM to reduce GPU memory overhead.",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=DEFAULT_REASONING_EFFORT,
        help="Inkling reasoning effort (none, minimal, low, medium, high, or 0.0-0.99; default: none).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2).",
    )
    return parser.parse_args(argv)


def query_nvidia_smi_mib() -> tuple[int | None, int | None]:
    """Return (memory_used_mib, memory_total_mib) from nvidia-smi for GPU 0."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        line = proc.stdout.strip().splitlines()[0]
        used_str, total_str = [part.strip() for part in line.split(",", maxsplit=1)]
        return int(used_str), int(total_str)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None, None


class NvidiaSmiMonitor:
    """Background sampler tracking peak GPU memory usage via nvidia-smi."""

    def __init__(self, interval_s: float = 0.2) -> None:
        self.interval_s = interval_s
        self.peak_used_mib: int | None = None
        self.total_mib: int | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        used, total = query_nvidia_smi_mib()
        self.peak_used_mib = used
        self.total_mib = total
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.is_set():
            used, total = query_nvidia_smi_mib()
            if used is not None:
                if self.peak_used_mib is None or used > self.peak_used_mib:
                    self.peak_used_mib = used
            if total is not None and self.total_mib is None:
                self.total_mib = total
            self._stop_event.wait(self.interval_s)

    def stop(self) -> tuple[int | None, int | None]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.peak_used_mib, self.total_mib


def parse_inkling_output(raw_text: str) -> tuple[str, str]:
    """Extract (response_text, reasoning_text) from Inkling structured output."""
    reasoning_parts = [m.strip() for m in _THINKING_BLOCK_RE.findall(raw_text) if m.strip()]
    text_parts = [m.strip() for m in _TEXT_BLOCK_RE.findall(raw_text) if m.strip()]

    reasoning_text = "\n".join(reasoning_parts)
    if text_parts:
        response_text = "\n".join(text_parts)
    else:
        cleaned = _SPECIAL_TOKEN_RE.sub("", raw_text).strip()
        if reasoning_text and cleaned == reasoning_text:
            response_text = ""
        else:
            response_text = cleaned
    return response_text, reasoning_text


def log_event(log_path: Path, message: str, *, reset: bool = False) -> None:
    """Append a timestamped log line to run.log and stdout, immune to vLLM logging reconfiguration."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
    line = f"{timestamp} [INFO] {message}"
    mode = "w" if reset else "a"
    with log_path.open(mode, encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line, flush=True)


def run_inference(args: argparse.Namespace) -> dict[str, Any]:
    """Load Inkling 2 Mini with vLLM, run single-image chat inference, and return metrics."""
    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "run.log"
    result_path = args.out / "result.json"

    # Run EngineCore in-process so torch.cuda.max_memory_allocated() captures GPU allocations.
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    from PIL import Image
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    baseline_mib, total_mib = query_nvidia_smi_mib()
    log_event(
        log_path,
        f"Starting Inkling inference | model={args.model} | image={args.image} | "
        f"max_model_len={args.max_model_len} | gpu_memory_utilization={args.gpu_memory_utilization} | "
        f"enforce_eager={args.enforce_eager} | baseline_vram={baseline_mib} MiB / {total_mib} MiB",
        reset=True,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Inkling 2 Mini inference.")

    torch.cuda.reset_peak_memory_stats()
    monitor = NvidiaSmiMonitor(interval_s=0.2)
    monitor.start()

    llm: LLM | None = None
    try:
        load_start = time.perf_counter()
        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=args.enforce_eager,
            trust_remote_code=False,
        )
        load_time_s = time.perf_counter() - load_start
        log_event(log_path, f"Model loaded in {load_time_s:.3f} s (vllm={vllm.__version__})")

        with Image.open(args.image) as img:
            pil_image = img.convert("RGB")
            image_size = pil_image.size

        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "image_pil", "image_pil": pil_image},
                    {"type": "text", "text": args.prompt},
                ],
            }
        ]
        use_direct_text = args.reasoning_effort.strip().lower() in {"none", "0", "0.0"}
        if use_direct_text:
            # Prefill <|message_model|><|content_text|> so short max_new_tokens produces visible output directly.
            messages.append({"role": "assistant", "content": ""})

        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_new_tokens,
            skip_special_tokens=False,
        )

        gen_start = time.perf_counter()
        outputs = llm.chat(
            messages=messages,
            sampling_params=sampling_params,
            add_generation_prompt=not use_direct_text,
            continue_final_message=use_direct_text,
            chat_template_kwargs={"reasoning_effort": args.reasoning_effort},
            use_tqdm=False,
        )
        generation_time_s = time.perf_counter() - gen_start

        output_item = outputs[0].outputs[0]
        raw_output_text = output_item.text
        generated_tokens = len(output_item.token_ids)
        prompt_tokens = len(outputs[0].prompt_token_ids or [])
        tokens_per_s = generated_tokens / generation_time_s if generation_time_s > 0 else 0.0

        response_text, reasoning_text = parse_inkling_output(raw_output_text)
        torch_max_alloc_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    finally:
        peak_mib, _ = monitor.stop()
        if llm is not None:
            del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    after_unload_mib, _ = query_nvidia_smi_mib()

    result: dict[str, Any] = {
        "model_id": args.model,
        "engine": "vllm",
        "engine_version": vllm.__version__,
        "dtype": "bfloat16",
        "quantization": "NVFP4 + MXFP8 (native modelopt / inkling2)",
        "reasoning_effort": args.reasoning_effort,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": args.enforce_eager,
        "image_path": str(args.image),
        "image_size_wh": list(image_size),
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "load_time_s": round(load_time_s, 4),
        "generation_time_s": round(generation_time_s, 4),
        "tokens_per_s": round(tokens_per_s, 3),
        "torch_cuda_max_memory_allocated_mib": round(torch_max_alloc_mib, 2),
        "nvidia_smi_baseline_mib": baseline_mib,
        "nvidia_smi_peak_mib": peak_mib,
        "nvidia_smi_after_unload_mib": after_unload_mib,
        "nvidia_smi_total_mib": total_mib,
        "response_text": response_text,
        "reasoning_text": reasoning_text,
        "raw_output_text": raw_output_text,
    }

    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log_event(
        log_path,
        f"Done | load={result['load_time_s']:.2f}s | gen={result['generation_time_s']:.2f}s | "
        f"tokens={generated_tokens} | tok/s={tokens_per_s:.2f} | "
        f"torch_peak={result['torch_cuda_max_memory_allocated_mib']:.1f} MiB | "
        f"smi_base={baseline_mib} MiB | smi_peak={peak_mib} MiB | smi_after={after_unload_mib} MiB",
    )
    log_event(log_path, f"Response text: {response_text}")
    log_event(log_path, f"Saved result to {result_path}")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_inference(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

