# 로컬 웹 검수 서버 API 명세 (`docs/web_review_api.md`)

## 1. 개요 및 실행 방법

- **패키지 구성**:
  - `web/run_repository.py`: 읽기 전용 분석 아티팩트 조회, `(path, mtime_ns, size)` 인메모리 캐시, 스키마 검증, `stats_view`/트랙/타임라인 집계, 경로 보안 검증.
  - `web/review_store.py`: `runs/drive_review/` 원본과 분리된 `<reviews_root>/<run_id>.json` (`threading.Lock()` + `pipeline_schema.write_json` 원자적 저장) 사용자 검수 상태·메모 저장소 및 2종 진행률(`status_input_*`, `completed_*`) 계산.
  - `web/job_store.py`: WSL `/mnt/d/` DrvFS 호환 SQLite(`PRAGMA journal_mode=DELETE; synchronous=FULL; busy_timeout=15000;` + `BEGIN IMMEDIATE`) 기반 MP4 업로드·영속 작업 큐·중복 방지·`observed_stage`·중단 복구 저장소.
  - `web/job_worker.py`: 별도 단일 프로세스 분석 워커(`worker.lock` `fcntl.flock`, `tools/drive_review.py` 직렬 실행, 시그널 종료·중단 복구).
  - `web/review_server.py`: Flask 3.1.3 기반 조회/검수/업로드/작업 큐 API 및 미디어 서빙 서버.
- **의존성 격리**: 웹 서버·워커 프로세스는 `flask`, Python 표준 라이브러리, `tools/pipeline_schema.py`만 import합니다(`torch`, `ultralytics`, `vllm`, `cv2`, `intrusion.py` 미사용).
- **실행 명령**:
  ```bash
  # 웹 서버
  ~/.venvs/cctv-web/bin/python -m web.review_server \
    --runs-root runs/drive_review --reviews-root runs/user_reviews \
    --uploads-root runs/uploads --jobs-db runs/jobs/jobs.sqlite3 \
    --max-upload-mb 200.0 --max-video-duration-s 180.0 \
    --yolo-python ~/.venvs/cctv-yolo/bin/python \
    --host 127.0.0.1 --port 8765 --project-root .

  # 별도 분석 워커 (직렬 1건씩 처리)
  ~/.venvs/cctv-web/bin/python -m web.job_worker \
    --jobs-db runs/jobs/jobs.sqlite3 --runs-root runs/drive_review \
    --project-root . --yolo-python ~/.venvs/cctv-yolo/bin/python \
    --inkling-python ~/.venvs/cctv-inkling/bin/python --poll-interval 1.5
  ```

## 2. 공통 응답 규격 및 보안 규칙

- **성공 (`200` / `201`)**: `{"data": ..., "warnings": ["..."]}`
- **오류 (`400` / `403` / `404` / `405` / `413` / `500`)**: `{"error": {"code": "...", "message": "..."}}`
- **메서드 제한**: 기존 분석·미디어 엔드포인트와 `/api/runs/<run_id>/reviews`는 `GET` 전용, `/api/runs/<run_id>/reviews/<frame_index>`는 `GET`/`PUT`, `/api/uploads`는 `POST`, `/api/jobs`는 `GET`/`POST`, `/api/jobs/<job_id>`는 `GET` 전용입니다. 비허용 메서드는 `405 METHOD_NOT_ALLOWED` (`"Method not allowed for this endpoint"`)를 반환합니다.
- **경로·업로드 보안**:
  - `run_id`는 `runs_root` 직하위 단일 디렉터리만 허용(`400 INVALID_RUN_ID`).
  - 대표 프레임 이미지는 `<run_dir>/keyframes/{raw|review}/<filename>.jpg`만 허용(`400`/`404`), 입력 영상은 `project_root` 내부 실제 파일만 허용(`403`/`404`).
  - 업로드 MP4는 `.mp4` 확장자, 0바이트/크기 초과(`413 FILE_TOO_LARGE` 스트리밍 즉시 중단), `yolo_video_detect.py --probe-only` 디코딩(`400 VIDEO_DECODE_FAILED`) 및 길이(`400 VIDEO_TOO_LONG`) 검증 후 고유 `upload_id`로 원자적 저장합니다.

## 3. 엔드포인트 목록

| 메서드·경로 | 설명 | 주요 응답 / 오류 |
| --- | --- | --- |
| `GET /` | 검수 UI HTML | `web/templates/review.html` 또는 fallback HTML (`200`) |
| `GET /api/health` | 서버 상태·경로·모델 비로딩 확인 | `runs_root`, `reviews_root`, `uploads_root`, `jobs_db`, `upload_limits`, `model_loaded: false`, `loaded_heavy_modules: []` |
| `GET /api/runs` | 실행 폴더 목록 (최신순) | 각 항목에 `review_progress: {...} \| null` 포함 |
| `GET /api/runs/<run_id>` | 실행 상세·메타·검증·`stats_view`·`review_progress` | `detections.json` 누락(`failed`) 시 `stats_view: null`, `model_meta.yolo: null` + `warnings` (`200`) |
| `GET /api/runs/<run_id>/keyframes` | `keyframes.json` + `inkling/descriptions.json` 조인 | `(index, frame_index)` 기준 조인, 불일치 시 `warnings` |
| `GET /api/runs/<run_id>/frames/<int:frame_index>` | 단일 프레임 탐지 결과 | `{frame_index, time_s, detection_count, detections}` (`404`) |
| `GET /api/runs/<run_id>/timeline` | 프레임별 탐지·고유 트랙 수 시계열 | `{fps, frame_count, counts, track_counts}` (`404`) |
| `GET /api/runs/<run_id>/tracks` | `track_id` 오름차순 트랙 요약 목록 | `[{track_id, classes, majority_class, multi_class, ...}]` |
| `GET /api/runs/<run_id>/logs/<log_name>?lines=200` | `pipeline\|yolo\|inkling` tail 조회 (`1..2000` 클램프) | `{name, total_lines, lines, truncated}` (`400`/`404`) |
| `GET /media/runs/<run_id>/keyframes/<raw\|review>/<filename>` | 대표 프레임 JPEG 서빙 | `image/jpeg` (`200`, 이탈/비JPG `400`, 미존재 `404`) |
| `GET /media/runs/<run_id>/video` | 입력 영상 Range 스트리밍 | `video/mp4`, `Range` 요청 시 `206 Partial Content` (`403`/`404`) |
| `GET /api/runs/<run_id>/reviews` | 대표 프레임별 검수 상태·메모 목록 및 진행률 | `keyframes.json` 미존재 시 `200` (`available: false`, `items: []`) + `warnings` |
| `GET /api/runs/<run_id>/reviews/<frame_index>` | 단일 대표 프레임 검수 상태·메모 조회 | 비정수/음수 `400 INVALID_FRAME_INDEX`, 미존재 `404` |
| `PUT /api/runs/<run_id>/reviews/<frame_index>` | 단일 대표 프레임 검수 상태·메모 저장 | `{status, memo?}`, `200` `{"item": {...}, "progress": {...}}` |
| `POST /api/uploads` | MP4 파일 업로드 (`multipart/form-data`, `file`) | 검증·프로브 통과 시 `201` `{upload_id, original_filename, stored_path, size_bytes, sha256, created_at, video}` |
| `POST /api/jobs` | 분석 작업 등록 (`idempotency_key`·활성 중복 방지) | 신규 `201` / 중복 `200` `{"job": <job_dict>, "deduplicated": bool}` |
| `GET /api/jobs?limit=20` | 최근 작업 목록 (최신순) | `[<job_dict>, ...]` (`log_tail: []`) |
| `GET /api/jobs/<job_id>` | 단일 작업 상세 (`log_tail` 마지막 80줄 포함) | `<job_dict>` (관찰 기반 `observed_stage` 포함, `404 JOB_NOT_FOUND`) |

### 검수 진행률(`progress`) 및 작업 상태(`status`)
- **검수 진행률 2종**:
  - `status_input_count` / `status_input_pct` (`decided_count` / `progress_pct`): `reviewed + needs_fix + on_hold` 비율
  - `completed_count` / `completed_pct`: `reviewed` 완료 비율
- **작업 6종 상태**: `"queued"`(`대기`), `"running"`(`실행 중`), `"succeeded"`(`성공`), `"partial"`(`부분 성공`), `"failed"`(`실패`), `"aborted"`(`중단`)

## 4. 테스트 및 검증

```bash
~/.venvs/cctv-web/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```
- `tests/test_web_api.py`(14건) + `tests/test_upload_jobs.py`(5건) 총 19개 테스트가 모두 `TemporaryDirectory` 격리 환경에서 GPU 미사용으로 실행됩니다.
