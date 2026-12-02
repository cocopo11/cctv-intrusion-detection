# 주행영상 분석·검수 파이프라인 공통 스키마 (`schema_version: "1.0"`)

공통 상수·원자적 JSON 저장·검증 함수는 [`tools/pipeline_schema.py`](../tools/pipeline_schema.py)에 정의되어 있으며 Python 표준 라이브러리만 사용합니다.

## 1. 실행 결과 폴더 구조

```text
runs/drive_review/<YYYYmmdd_HHMMSS>_<video_stem>/
├── run_config.json            # 입력 정보와 실행 설정 (drive_review.py)
├── detections.json            # 전체 프레임 탐지·추적 결과 (YOLO)
├── keyframes.json             # 대표 프레임 목록 및 탐지 정보 (YOLO)
├── keyframes/
│   ├── raw/kf_00_f000060.jpg      # 원본 프레임 (JPEG q95)
│   └── review/kf_00_f000060.jpg   # 바운딩박스·라벨·시간 표시 검수 이미지
├── inkling/
│   ├── kf_00.json                 # 프레임별 Inkling 결과 (즉시 저장)
│   └── descriptions.json          # 전체 대표 프레임 Inkling 결과 요약
├── summary.json               # 단계별 상태·타이밍·GPU 메모리·출력 경로
└── logs/
    ├── pipeline.log
    ├── yolo.log
    └── inkling.log
```

JSON 내부의 모든 산출물 경로는 **실행 폴더 기준 상대 경로**이며, 입력 영상(`video`)만 `abs_path`를 함께 기록합니다.

## 2. 공통 객체 정의

- **Video**: `{"path", "abs_path", "duration_s", "width", "height", "fps", "frame_count"}`
- **Detection**:
  ```json
  {
    "class_id": 2,
    "class_name": "car",
    "confidence": 0.8742,
    "bbox_xyxy": [412.5, 480.0, 560.2, 598.4],
    "track_id": 14
  }
  ```
  - `confidence`: 소수 4자리 반올림
  - `bbox_xyxy`: 원본 이미지 픽셀 기준 `[x1, y1, x2, y2]` (소수 1자리)
  - `track_id`: 정수 또는 `null`
- **기본 지원 클래스 (`DEFAULT_CLASSES`)**: `["person", "bicycle", "car", "motorcycle", "bus", "truck"]` (모델 `model.names`에서 동적 해석)

## 3. 산출물별 스키마

### `detections.json` (`validate_detections`)
- `schema_version`, `video`, `model` (`weights`, `device`, `imgsz`, `conf`, `iou`, `tracker`, `classes: {"<id>": "<name>"}`)
- `timing` (`model_load_s`, `inference_s`, `total_s`, `throughput_fps`)
- `gpu` (`torch_max_allocated_mib`, `torch_max_reserved_mib`, `nvidia_smi_baseline_mib`, `nvidia_smi_peak_mib`)
- `stats` (`frames_processed`, `frames_with_detections`, `total_detections`, `unique_track_ids_total`, `per_class: {"car": {"detections": int, "unique_track_ids": int}}`)
- `frames`: 탐지 0건 프레임 포함, 각 항목 `{frame_index (0-based), time_s (=frame_index/fps, 소수 3자리), detection_count, detections}`

### `keyframes.json` (`validate_keyframes`)
- `schema_version`, `video`, `selection` (`method: "uniform_time"`, `max_keyframes`, `target_times_s`)
- 선택 규칙: `N = min(max_keyframes, frame_count)`, `t_k = (k + 0.5) * duration / N`, `frame_index = clamp(round(t_k * fps), 0, frame_count - 1)`
- `keyframes`: `[{index, frame_index, time_s, raw_image, review_image, detection_count, detections}]`

### `inkling/descriptions.json` & `inkling/kf_XX.json` (`validate_descriptions`)
- `schema_version`, `model` (`model_id`, `engine`, `engine_version`, `max_model_len`, `gpu_memory_utilization`, `max_new_tokens`, `reasoning_effort`, `temperature`)
- `model_load_count`, `model_load_s`, `total_inference_s`, `gpu` (`torch_max_allocated_mib`, `nvidia_smi_baseline_mib`, `nvidia_smi_peak_mib`)
- `frames`: `[{index, frame_index, time_s, raw_image, prompt, observation, review_notes, raw_output, parse_status ("ok"|"failed"|"skipped"), parse_error, finish_reason, truncated (bool), prompt_tokens, generated_tokens, inference_s, status ("ok"|"error"|"skipped"), error}]`

### `summary.json` (`validate_summary`)
- `schema_version`, `run_id`, `run_dir`, `started_at`, `finished_at`, `status ("success"|"partial"|"failed")`, `input`, `config`
- `steps`: `video_check`, `yolo`, `gpu_release_after_yolo`, `inkling`, `gpu_release_after_inkling` (각 `{status, duration_s, returncode?, log?, error?, ...}`)
- `outputs`: `{run_config, detections, keyframes, inkling_descriptions, logs}`
- `timing`: `{total_s, yolo_model_load_s, yolo_inference_s, yolo_step_s, inkling_model_load_s, inkling_inference_s, inkling_step_s}`
- `gpu`: `{baseline_mib, yolo_peak_mib, inkling_peak_mib, after_yolo_mib, after_inkling_mib}`
