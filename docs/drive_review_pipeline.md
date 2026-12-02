# 주행영상 분석·검수 통합 CLI 파이프라인 (`tools/drive_review.py`)

## 1. 아키텍처 개요

기존 CCTV 탐지 저장소의 YOLO GPU 추론과 Inkling 2 Mini 로컬 멀티모달 추론을 단일 CLI 명령으로 연결한 헤드리스 파이프라인입니다. RTX 5090 (32 GiB) 환경에서 두 모델의 VRAM 충돌을 막기 위해 전용 가상환경을 프로세스 단위로 직렬 실행합니다.

```text
[1] 입력 영상 확인 (yolo_video_detect.py --probe-only)
        ↓
[2] YOLO 전용 프로세스 (~/.venvs/cctv-yolo) → detections.json, keyframes.json, raw/review JPG
        ↓
[3] YOLO 프로세스 종료 & GPU 메모리 반환 확인 (baseline + 512 MiB 이하)
        ↓
[4] Inkling 전용 프로세스 (~/.venvs/cctv-inkling) → 모델 1회 로드, 대표 프레임 순차 분석 → inkling/descriptions.json
        ↓
[5] 전체 결과 집계 (summary.json) & 프로세스 그룹 정리 / GPU 메모리 반환 확인
```

- Inkling 단계가 실패해도 완료된 YOLO 산출물은 보존되며 `summary.json`의 `status`는 `"partial"`(종료 코드 `2`)로 기록됩니다.
- 모든 실행은 GUI 없이 헤드리스로 동작하며, `SIGINT`/`SIGTERM` 수신 시 자식 프로세스 그룹(`os.killpg`)까지 정리합니다.

## 2. 재현 명령 (WSL)

### 2-1. 주행영상 샘플 준비 (`comma2k19` Example_1, 30초 H.264 MP4)

```bash
cd /mnt/d/Programming/cctv_project
~/.venvs/cctv-yolo/bin/python tools/prepare_driving_sample.py
```

### 2-2. 비-GPU 연결 검증 (`--dry-run`)

```bash
cd /mnt/d/Programming/cctv_project
python3 tools/drive_review.py \
  --video samples/driving_01.mp4 \
  --dry-run \
  --run-name dryrun
```

### 2-3. 전체 GPU 통합 실행

```bash
cd /mnt/d/Programming/cctv_project
python3 tools/drive_review.py \
  --video samples/driving_01.mp4
```

주요 옵션: `--classes`, `--conf` (기본 `0.4`), `--max-keyframes` (기본 `5`), `--yolo-device` (기본 `0`), `--inkling-max-new-tokens` (기본 `512`), `--max-model-len` (기본 `4096`), `--gpu-memory-utilization` (기본 `0.86`), `--skip-inkling`.

## 3. 실행 결과 폴더 구조

```text
runs/drive_review/<run_id>/
├── run_config.json            # 입력 정보와 실행 설정
├── detections.json            # 전체 프레임 탐지·추적 결과 (600프레임)
├── keyframes.json             # 균등 시간 간격 대표 프레임 목록 (최대 5장)
├── keyframes/
│   ├── raw/kf_XX_fNNNNNN.jpg      # 원본 프레임 (JPEG q95)
│   └── review/kf_XX_fNNNNNN.jpg   # 바운딩박스·클래스·신뢰도·ID·시간 표시 검수 이미지
├── inkling/
│   ├── kf_XX.json                 # 프레임별 Inkling 분석 결과 (즉시 저장)
│   └── descriptions.json          # 전체 대표 프레임 Inkling 분석 집계
├── summary.json               # 단계별 상태·타이밍·GPU 메모리·출력 경로
└── logs/
    ├── pipeline.log
    ├── yolo.log
    └── inkling.log
```

## 4. 주행영상 통합 검증 결과 (`20261201_230426_driving_01`)

- **입력 영상**: `samples/driving_01.mp4` (`1164×874`, `20.0004 fps`, `600` 프레임, `29.999 s`, `comma2k19` MIT)
- **전체 상태**: `status="success"` (종료 코드 `0`), 4종 JSON 스키마 검증(`validate_*`) 오류 0건
- **탐지·추적 요약**: `600`프레임 중 `595`프레임 탐지, 총 `3,119`건 / 고유 추적 ID `122`개 (`car` 3,097건·120 ID, `truck` 21건·8 ID, `person` 1건·1 ID)
- **대표 프레임**: `[60, 180, 300, 420, 540]` (`3.0s, 9.0s, 15.0s, 21.0s, 26.999s`)
- **Inkling 분석 요약**: `model_load_count=1`, 5장 모두 `status="ok"`, `parse_status="ok"`, `finish_reason="stop"`, `truncated=false` (생성 토큰 합계 `2,049` tokens: `497 / 400 / 335 / 378 / 439`)

| 단계 / 항목 | 소요 시간 | GPU 메모리 (`nvidia-smi`) |
| --- | ---: | ---: |
| 기준선 (실행 전) | - | `3,613 MiB` / `32,607 MiB` |
| ① 영상 확인 (`video_check`) | `0.501 s` | - |
| ② YOLO 단계 전체 (로드 `0.1378 s` + 추론 `9.8497 s`) | `13.635 s` | 피크 `4,418 MiB` |
| ③ YOLO 후 GPU 반환 | `0.057 s` | `3,649 MiB` |
| ④ Inkling 단계 전체 (로드 `38.2818 s` + 5장 추론 `23.3237 s`) | `73.784 s` | 피크 `31,175 MiB` (`torch` max alloc `20,000.95 MiB`) |
| ⑤ Inkling 후 GPU 반환 | `0.075 s` | `3,591 MiB` (종료 후 `3,573 MiB`) |
| **전체 파이프라인 (`total_s`)** | **`88.272 s`** | 잔여 GPU 프로세스 0개 |

## 5. 남은 문제 및 후속 과제

1. **Inkling bbox-객체 매핑 미세 오차**: 원본 이미지와 텍스트 좌표를 함께 전달했을 때 전반적인 장면·차량 묘사는 정확하나, `kf_00`에서 이미 YOLO가 탐지한 좌측 빨간 차량(`#2 / track_id=5`)을 누락 가능성으로 언급하는 등 미세 좌표 대조 오차가 간헐적으로 발생할 수 있습니다.
2. **Inkling VRAM 여유 한계**: 피크 `31,175 / 32,607 MiB`(여유 약 `1.4 GiB`)로 데스크톱 VRAM 사용량이 더 늘어나면 `gpu_memory_utilization=0.86`에서 OOM 위험이 있으며, 두 모델 동시 상주는 불가합니다.
3. **vLLM Nightly 의존 및 기존 `venv/` cuDNN 충돌**: Inkling은 `vllm` nightly에 의존하며, 기존 저장소 루트 `venv/`는 `nvidia-cudnn-cu13==9.20`과 시스템 cu12 cuDNN `9.23.2` 충돌로 GPU 실행이 불가합니다.
4. **CLI 파이프라인 범위**: 본 문서는 헤드리스 CLI 파이프라인(`tools/drive_review.py`) 범위를 다루며(로컬 웹 검수·업로드 작업 큐는 [`docs/web_review_api.md`](web_review_api.md) 참고), 바운딩박스 편집·프레임 단위 재추론·대규모 학습/파인튜닝은 범위 외입니다.
