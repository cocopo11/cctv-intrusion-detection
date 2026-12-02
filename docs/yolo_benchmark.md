# YOLO GPU Benchmark Report (`test.mp4` / `yolo11n.pt`)

## 1. 기존 `intrusion.py` 분석 요약 (헤드리스 불가 원인)

- **추론/트래킹 구조**: `YOLO("yolo11n.pt")` 로드 후 `model.track(source="test.mp4", stream=True, persist=True, classes=[0])`로 person 클래스(`classes=[0]`)를 추적하고, 바운딩 박스 중심점이 ROI 다각형 내부(`cv2.pointPolygonTest >= 0`)이면 `snapshots/`에 이미지를 저장하고 `alerts.json` 갱신 및 Discord 웹훅을 전송합니다.
- **참고 사항**: 상단에 `CONFIDENCE = 0.4`가 정의되어 있으나 `model.track(...)` 호출에는 전달되지 않으며 `device`도 명시되어 있지 않습니다.
- **헤드리스 실행 불가 원인**:
  1. 모듈 최상위에서 즉시 실행되며(`if __name__ == "__main__"` 가드 없음), 시작 직후 `cv2.namedWindow("ROI Select")`, `cv2.setMouseCallback`, `cv2.imshow`, `cv2.waitKey(1)`로 마우스 좌/우클릭 ROI 입력을 대기합니다(GUI 디스플레이 필수).
  2. 탐지 루프 내에서도 매 프레임 `cv2.imshow("Intrusion Detection", frame)` 및 `cv2.waitKey(1)`을 호출합니다.
  3. 비데몬(non-daemon) Flask 서버 스레드(`port=5000`)와 종료 방지 `while True: time.sleep(1)` 루프로 프로세스가 자동 종료되지 않으며, 침입 감지 시 동기 `requests.post`로 Discord 웹훅을 호출합니다.

## 2. cuDNN 충돌 원인 및 해결 방법

- **원인**: 기존 저장소 `venv/`의 `nvidia-cudnn-cu13==9.20.0.48`에는 `libcudnn_engines_tensor_ir.so.9`, `libcudnn_ext.so.9`가 누락되어 있어, `dlopen` 시 WSL 시스템 경로(`/usr/lib/x86_64-linux-gnu/`)의 `libcudnn9-cuda-12 9.23.2` 서브라이브러리가 혼재 로드되며 `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH`가 발생했습니다.
- **해결**: 기존 `venv/` 및 시스템 패키지는 수정하지 않고, YOLO 전용 WSL venv(`~/.venvs/cctv-yolo`, Python 3.13.13)를 생성해 `torch==2.14.1+cu130` (`nvidia-cudnn-cu13==9.24.0.43`, `cudnn=92400`) 및 `ultralytics==8.4.224`, `opencv-python-headless`, `lap`를 설치해 충돌을 해소했습니다.

## 3. 실행 명령 및 환경

- **환경**: WSL2 Ubuntu, NVIDIA GeForce RTX 5090, `/home/sunyang/.venvs/cctv-yolo/bin/python` (Python `3.13.13`, `torch 2.14.1+cu130`, `cudnn 92400`)
- **입력 영상**: `test.mp4` (`320x240`, `29.969 fps`, `649` 프레임)
- **실행 명령**:
  ```bash
  ~/.venvs/cctv-yolo/bin/python tools/yolo_benchmark.py \
    --source test.mp4 --model yolo11n.pt --device 0 --imgsz 640 --conf 0.4 --out runs/yolo_bench
  ```
- **산출물**: `runs/yolo_bench/result.json`, `runs/yolo_bench/run.log`

## 4. 측정 결과 요약 (워밍업 3회 제외)

| 항목 | Pass A (`predict`, 전체 클래스) | Pass B (`track`, `persist=True`, `classes=[0]`) |
| --- | ---: | ---: |
| 처리 프레임 수 | 649 | 649 |
| 모델 로드 시간 (s) | 0.1935 | 0.1178 |
| 총 Wall Time (s) | 6.8970 | 12.4871 |
| 처리 FPS | 94.10 | 51.97 |
| 평균 Speed (pre / inf / post ms) | 0.586 / 8.704 / 1.196 (합계 10.487) | 0.595 / 8.933 / 5.548 (합계 15.076) |
| 총 탐지 수 (고유 Track ID) | 795 (-) | 306 (7) |
| 모델 / 결과 텐서 Device | `cuda:0` / `cuda:0` (`is_cuda=True`) | `cuda:0` / `cuda:0` (`is_cuda=True`) |
| PyTorch CUDA Max Allocated / Reserved (MiB) | 72.86 / 108.00 | 72.86 / 108.00 |
| `nvidia-smi` Baseline → Peak (Delta, MiB) | 3103.0 → 3869.0 (+766.0) | 3103.0 → 3955.0 (+852.0) |

## 5. 주행영상 탐지·추적 모듈 (`tools/yolo_video_detect.py`)

- `tools/pipeline_schema.py`(`schema_version: "1.0"`)를 준수하여 `detections.json`, `keyframes.json`, `keyframes/raw/`, `keyframes/review/`를 생성하고 저장 전 `validate_detections`·`validate_keyframes` 검증을 수행합니다.
- `--probe-only` 및 CPU(`--device cpu --max-frames 60`) 검증 완료(`samples/driving_01.mp4`, `1164x874`, `20.0004 fps`, `600` 프레임; 60프레임 처리 시 `493`건 탐지, 고유 ID `30`개, 대표 프레임 `[6, 18, 30, 42, 54]`).
