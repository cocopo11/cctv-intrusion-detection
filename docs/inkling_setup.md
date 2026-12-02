# Inkling 2 Mini Local Inference Setup

## 1. Model & Official References

- **Model ID**: `thinkingmachines/Inkling-2-Mini` (Apache 2.0, non-gated public weights)
- **Architecture**: `Inkling2LoopForConditionalGeneration` (`model_type: inkling2_loop`), 26.4B total parameters / 3.4B base active (5.4B effective active across 3 loop passes over layers 6–17), multimodal (text + image in, text out), up to 1M context.
- **Checkpoint Format**: Single ~18.19 GiB weight file (`model-00001-of-00001.safetensors`) + ~0.59 GiB DSpark draft file (`mtp.safetensors`), distributed in mixed **NVFP4** (uint8 packed E2M1 + FP8 scales) and **MXFP8** (float8_e4m3fn + ue8m0 scales) (`quant_method: "modelopt"` / `hf_quant_config.json`: `"inkling2"`).
- **Official Documentation**:
  - Hugging Face Model Card: https://huggingface.co/thinkingmachines/Inkling-2-Mini
  - Hugging Face Release Blog: https://huggingface.co/blog/inkling2mini
  - vLLM Official Recipe: https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini
  - Thinking Machines Blog: https://thinkingmachines.ai/news/inkling-2-mini/

## 2. Engine Selection & Memory Constraint Analysis

- **Hardware Constraints**:
  - GPU: NVIDIA GeForce RTX 5090 (Blackwell, SM120), 32,607 MiB total VRAM (~29 GiB free after desktop allocation)
  - WSL System RAM: 15 GiB (+ 4 GiB swap)
- **Why `vLLM` (nightly) was selected over `transformers`**:
  - In `transformers==5.24.1`, `Inkling2LoopDequantizeExperts` (`transformers/core_model_loading.py`) dequantizes NVFP4/MXFP8 expert tensors to `bfloat16` on load (`26.4B × 2 bytes ≈ 52.8 GB`), which exceeds the combined ~29 GiB free VRAM + 15 GiB WSL RAM (`~44 GiB`). Additionally, `AutoQuantizationConfig` does not register `"modelopt"`.
  - Official `vLLM` (`0.35.0+` / nightly wheel `0.34.1rc1.dev457+g08c86d273` @ commit `08c86d2`) includes day-0 native support for `Inkling2LoopForConditionalGeneration` with SM120 Blackwell kernels (`vllm/models/inkling2/nvidia/loop.py`), keeping weights in **NVFP4 + MXFP8 (~18.2 GiB)** directly on GPU without BF16 expansion.
  - **Memory Budget & KV Cache Sizing History**:
    - Because Inkling 2 Mini executes 48 logical layer visits per token (24 physical layers with 12 middle layers looped 3×), each pass requires its own KV and conv-state caches (~0.92 GiB KV cache per 1,000 tokens).
    - Earlier attempts with `gpu_memory_utilization=0.80` (25.45 GiB cap) hit KV cache allocation `ValueError`s: `max_model_len=8192` needed 7.52 GiB (only 5.03 GiB available), and `max_model_len=4096` needed 3.77 GiB (only 3.37 GiB available after warmup & CUDA graph capture).
    - Raising `gpu_memory_utilization=0.86` (27.36 GiB cap on 31.84 GiB / 32,607 MiB total, leaving safe headroom for ~3.0 GiB desktop VRAM usage) with `max_model_len=4096` and `enforce_eager=False` yielded **5.28 GiB** KV cache (2,704 blocks / 5,735 tokens, 1.40× concurrency at 4,096).
    - For `--max-new-tokens 256`, `--reasoning-effort none` prefills `<|message_model|><|content_text|>` (`continue_final_message=True`) so the model writes visible output directly instead of spending the entire token budget inside `<|content_thinking|>`.

## 3. Isolated WSL Environment Installation

Created outside the repository at `~/.venvs/cctv-inkling` (existing `venv/` untouched):

```bash
mkdir -p ~/.venvs
python3 -m venv --without-pip ~/.venvs/cctv-inkling
curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
~/.venvs/cctv-inkling/bin/python /tmp/get-pip.py

~/.venvs/cctv-inkling/bin/pip install "transformers>=5.24.0" huggingface_hub pillow safetensors uv
~/.venvs/cctv-inkling/bin/uv pip install --python ~/.venvs/cctv-inkling/bin/python \
  -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
```

Key installed versions:
- `vllm==0.34.1rc1.dev457+g08c86d273`
- `torch==2.14.0+cu132`
- `nvidia-cudnn-cu13==9.24.0.43` (>= 9.23, avoiding cuDNN mismatch)
- `transformers==5.24.1`, `huggingface_hub==2.5.0`, `pillow==13.0.0`, `safetensors==0.8.0`

## 4. Model Pre-download & Test Command

Pre-download weights to `~/.cache/huggingface/hub` (network only, no GPU):

```bash
~/.venvs/cctv-inkling/bin/python -c \
  "from huggingface_hub import snapshot_download; print(snapshot_download('thinkingmachines/Inkling-2-Mini'))"
```

Run single-image inference (verified on RTX 5090):

```bash
~/.venvs/cctv-inkling/bin/python /mnt/d/Programming/cctv_project/tools/inkling_image_test.py \
  --image snapshots/intrusion_20260619_181436.jpg \
  --prompt "Describe what you see in this CCTV image in detail, including any people, their actions, and the surrounding scene." \
  --out runs/inkling \
  --max-new-tokens 256 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.86
```

### Verified Run Metrics (`runs/inkling/result.json`, `runs/inkling/run.log`)

- **Model / Engine**: `thinkingmachines/Inkling-2-Mini` on `vllm==0.34.1rc1.dev457+g08c86d273` (`bfloat16`, NVFP4 + MXFP8 native)
- **Parameters**: `max_model_len=4096`, `gpu_memory_utilization=0.86`, `enforce_eager=False`, `reasoning_effort=none`, `max_new_tokens=256`
- **Performance**: `load_time_s=36.3671 s`, `generation_time_s=1.9492 s`, `prompt_tokens=619`, `generated_tokens=256`, `tokens_per_s=131.338 tok/s`
- **GPU Memory**:
  - `torch.cuda.max_memory_allocated`: `20000.95 MiB`
  - `nvidia-smi` baseline / peak / post-exit: `3116 MiB` → `30726 MiB` → `3101 MiB / 32607 MiB` (0 compute processes remaining after exit)
- **Output Verification**: Accurately described the high-angle CCTV entryway/lobby scene, glass double doors, curved white reception desk, and the person in a dark sweater/white collared shirt inside the yellow bounding box.

## 5. Multi-Keyframe Drive Review Description Module (`tools/inkling_frames_describe.py`)

`tools/inkling_frames_describe.py` reads `RUN_DIR/keyframes.json`, loads `thinkingmachines/Inkling-2-Mini` once (`MODEL_LOAD_START` / `MODEL_LOAD_DONE count=1`), and sequentially generates Korean `observation` & `review_notes` JSON per keyframe, writing `OUT/kf_{index:02d}.json` and `OUT/descriptions.json` via `tools/pipeline_schema.py`.

```bash
~/.venvs/cctv-inkling/bin/python tools/inkling_frames_describe.py \
  --keyframes RUN_DIR/keyframes.json \
  --out RUN_DIR/inkling \
  --max-new-tokens 512 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.86 \
  --reasoning-effort none \
  --temperature 0.2 \
  [--dry-run]
```


