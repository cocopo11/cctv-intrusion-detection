# 실행 환경 및 재현 가이드 (`docs/environment_repro.md`)

## 1. 검증된 하드웨어 · OS · 드라이버 사양

- **OS / WSL 커널**: Ubuntu 24.04.4 LTS (Noble Numbat), WSL2 `6.6.87.2-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64`
- **CPU / 메모리**: AMD Ryzen 7 9800X3D 8-Core Processor (16 논리 CPU), WSL RAM `15 GiB` + Swap `4.0 GiB`
- **GPU / 드라이버**: NVIDIA GeForce RTX 5090 (`32607 MiB` VRAM), KMD Driver `621.01`, `NVIDIA-SMI 620.67.01`, CUDA UMD `13.5`
- **모델 캐시 · 가중치 경로**:
  - Hugging Face 캐시 (`HF_HOME` 미설정 기본값): `~/.cache/huggingface/hub` (`models--thinkingmachines--Inkling-2-Mini` 및 `blobs/`)
  - YOLO 가중치: `<PROJECT_ROOT>/yolo11n.pt`

## 2. 3개 격리 가상환경 및 잠금 파일 (`envs/*.lock.txt`)

기존 저장소 루트 `venv/`는 수정하지 않고, 목적별로 3개의 WSL 가상환경을 `~/.venvs/` 아래에 분리했습니다. 전체 패키지 목록은 각 잠금 파일(`pip list --format=freeze` 출력)에 저장되어 있습니다.

| 가상환경 | 용도 | 베이스 Python | 핵심 패키지 (실제 설치 버전) | 잠금 파일 |
| --- | --- | --- | --- | --- |
| `~/.venvs/cctv-web` | 웹 서버(`web.review_server`) · 워커(`web.job_worker`) | `/home/sunyang/miniconda/bin/python3.13` (`Python 3.13.13`) | `Flask==3.1.3`, `Werkzeug==3.1.9`, `Jinja2==3.1.6` (ML/GPU 패키지 없음) | [`envs/web-requirements.lock.txt`](../envs/web-requirements.lock.txt) |
| `~/.venvs/cctv-yolo` | YOLO 탐지·추적(`tools/yolo_*.py`) | `/home/sunyang/miniconda/bin/python3.13` (`Python 3.13.13`) | `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`, `nvidia-cudnn-cu13==9.24.0.43`, `ultralytics==8.4.224`, `opencv-python-headless==5.1.0.95`, `lap==0.5.14` | [`envs/yolo-requirements.lock.txt`](../envs/yolo-requirements.lock.txt) |
| `~/.venvs/cctv-inkling` | Inkling-2-Mini vLLM 추론(`tools/inkling_*.py`) | `/usr/bin/python3.12` (`Python 3.12.3`) | `vllm==0.34.1rc1.dev457+g08c86d273` (commit `08c86d2`), `torch==2.14.0+cu132`, `nvidia-cudnn-cu13==9.24.0.43`, `transformers==5.24.1`, `huggingface_hub==2.5.0`, `pillow==13.0.0`, `safetensors==0.8.0`, `uv==0.13.10` | [`envs/inkling-requirements.lock.txt`](../envs/inkling-requirements.lock.txt) |

## 3. 설치 출처 및 환경 이슈 해결 근거

1. **YOLO (`~/.venvs/cctv-yolo`) — cuDNN 서브라이브러리 충돌 해결**:
   - 기존 `venv/`의 `nvidia-cudnn-cu13==9.20.0.48`에는 `libcudnn_engines_tensor_ir.so.9`, `libcudnn_ext.so.9`가 누락되어 `dlopen` 시 WSL 시스템 경로(`/usr/lib/x86_64-linux-gnu/`)의 `libcudnn9-cuda-12 9.23.2`가 혼재 로드되며 `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH`가 발생했습니다.
   - PyTorch `cu130` 인덱스(`https://download.pytorch.org/whl/cu130`)로 설치한 `torch==2.14.1+cu130`은 `nvidia-cudnn-cu13==9.24.0.43`을 포함하여 모든 서브라이브러리가 venv 내부에 갖추어져 충돌 없이 동작합니다.
2. **Inkling (`~/.venvs/cctv-inkling`) — `get-pip.py` 및 vLLM nightly 사용 근거**:
   - 시스템 `/usr/bin/python3.12`에 `ensurepip`/`python3.12-venv`가 없어 `python3 -m venv --without-pip` 생성 후 `https://bootstrap.pypa.io/get-pip.py`로 `pip`를 부트스트랩했습니다.
   - `transformers==5.24.1` 단독 로드는 NVFP4/MXFP8 가중치를 `bfloat16`으로 역양자화(`~52.8 GB`)해 RTX 5090 여유 VRAM + 15 GiB RAM을 초과하므로, NVFP4/MXFP8 네이티브 SM120 커널을 지원하는 `https://wheels.vllm.ai/nightly`의 `vllm==0.34.1rc1.dev457+g08c86d273`을 사용했습니다(`docs/inkling_setup.md` 참조).

## 4. 재현 절차 (참고)

```bash
# 1) Web 전용 venv
/home/sunyang/miniconda/bin/python3.13 -m venv ~/.venvs/cctv-web
~/.venvs/cctv-web/bin/pip install "flask>=3.1,<3.2"

# 2) YOLO 전용 venv (PyTorch cu130 인덱스 + Ultralytics)
/home/sunyang/miniconda/bin/python3.13 -m venv ~/.venvs/cctv-yolo
~/.venvs/cctv-yolo/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
~/.venvs/cctv-yolo/bin/pip install ultralytics opencv-python-headless lap

# 3) Inkling 전용 venv (system python3.12 --without-pip + get-pip.py + vLLM nightly)
/usr/bin/python3 -m venv --without-pip ~/.venvs/cctv-inkling
curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
~/.venvs/cctv-inkling/bin/python /tmp/get-pip.py
~/.venvs/cctv-inkling/bin/pip install "transformers>=5.24.0" huggingface_hub pillow safetensors uv
~/.venvs/cctv-inkling/bin/uv pip install --python ~/.venvs/cctv-inkling/bin/python \
  -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
```

## 5. 통합 실행·종료 스크립트 (`scripts/run_mvp.sh`, `scripts/stop_mvp.sh`)

```bash
# 사전 점검만 수행 (서버·워커·GPU 미실행)
./scripts/run_mvp.sh --check-only

# 웹 서버 + 단일 분석 워커 동시 실행 (기본 127.0.0.1:8765)
./scripts/run_mvp.sh

# 별도 터미널에서 안전 종료 (server.pid / worker.pid cmdline 확인 후 종료)
./scripts/stop_mvp.sh
```

## 6. 검증 정직성 (검증 완료 vs 미검증 범위)

- **현재 PC에서 실제 구축·검증 완료된 항목**:
  - 3개 가상환경(`cctv-web`, `cctv-yolo`, `cctv-inkling`) 실제 생성 및 `envs/*.lock.txt` 동결 추출 완료.
  - RTX 5090 기반 `tools/yolo_video_detect.py`, `tools/inkling_frames_describe.py`, `tools/drive_review.py` 통합 실행(`runs/drive_review/20261201_230426_driving_01`) 검증 완료.
  - `~/.venvs/cctv-web` 기반 API 단위 테스트(`tests/test_web_api.py`, `tests/test_upload_jobs.py` 19건) 및 `scripts/run_mvp.sh --check-only` 검증 완료.
- **새 클린 PC/환경에서 처음부터 재설치 검증하지 않은 항목**:
  - 본 문서의 설치 절차와 `envs/*.lock.txt`를 **새 클린 머신/컨테이너에서 처음부터 끝까지 재실행해 검증하지는 않았습니다.**
  - 특히 `vllm==0.34.1rc1.dev457+g08c86d273`은 `https://wheels.vllm.ai/nightly`의 개발 빌드이므로 시간이 경과하면 동일 파일이 내려가거나 API/의존성이 바뀔 수 있으며, `torch==2.14.1+cu130` / `2.14.0+cu132`는 기본 PyPI가 아닌 각 전용 인덱스를 함께 지정해야 설치됩니다.
