# 로컬 웹 검수 화면 설계서 (`docs/web_review_plan.md`)

> 작성일: `2026-12-02` | 기준 분석 결과: `runs/drive_review/20261201_230426_driving_01/` (초기 읽기 전용 v1 화면 설계서; 이후 검수 상태 저장·MP4 업로드·작업 큐 확장은 [`docs/web_review_api.md`](web_review_api.md) 참고)

---

## 1. 결과 데이터 확인과 화면 재사용 매핑

### 1-1. 파일별 재사용 매핑

| 파일 (`run_dir` 기준) | 크기(기준 실행) | 화면/API 재사용 용도 | 주의·처리 방식 |
| --- | ---: | --- | --- |
| `run_config.json` | 835 B | 분석 설정 패널 (YOLO 모델/클래스/conf/iou/imgsz, Inkling 모델/max_model_len/gpu_util/max_new_tokens/reasoning) | 실행 목록 메타 보조에도 활용 |
| `summary.json` | 2.9 KB | 실행 목록 상태, 입력 영상 정보(`input.video`), 5단계 `steps`, `timing`, `gpu`, `outputs` | 없는 폴더는 `incomplete`로 분류 |
| `detections.json` | 843 KB | 전체/클래스별 통계(`stats`), 트랙 목록, 타임라인, 프레임별 탐지 조회 | **화면에 통째로 전송 금지** — API에서 요약(`stats_view`, `timeline`, `tracks`) 또는 프레임 단위 조회(`/frames/<idx>`)로 제공 |
| `keyframes.json` | 7.6 KB | 대표 프레임 5장 목록, `frame_index`, `time_s`, `raw_image`/`review_image` 경로, 해당 프레임 탐지 목록 | `index`와 `frame_index` 기준으로 `descriptions.json`과 조인 |
| `inkling/descriptions.json` | 20.4 KB | 모델 메타(`model`, `model_load_count`, `model_load_s`), 프레임별 `observation`, `review_notes`, `parse_status`, `finish_reason`, `truncated`, 토큰 수, `raw_output` | `keyframes.json`과 `index`/`frame_index` 불일치 시 `warnings`에 기록하고 화면에 경고 배지 표시 |
| `keyframes/raw/*.jpg`, `keyframes/review/*.jpg` | 각 5장 | 원본/검수 이미지 비교 뷰어 및 썸네일 | 전용 미디어 엔드포인트로 정적 서빙 |
| `logs/{pipeline,yolo,inkling}.log` | 3개 | 접힘 로그 패널 (tail 조회) | 기본 마지막 200줄 반환, 초과 시 `truncated=true` |

### 1-2. 경로 규칙 및 누락·비정상 실행 처리
- **경로 규칙**: JSON 내부 산출물 경로는 `run_dir` 기준 상대 경로로 해석하며, 입력 영상만 `video.abs_path`(또는 `video.path`를 프로젝트 루트 기준 해석)를 사용한다.
- **누락·특수 실행 처리**:
  - `failed` 실행(예: `20261201_230238_driving_01`, `detections.json`/`keyframes.json` 없음): 실행 목록과 상단 `summary`/`steps` 오류·로그는 정상 표시하고, 대표 프레임·통계 영역은 "산출물 없음" 빈 상태 안내를 표시한다.
  - `dry_run=true` 실행(예: `dryrun`): 실행 목록에 `dry-run` 배지를 별도 표시하고, `inkling` 프레임의 `status="skipped"` 상태를 그대로 노출한다.
  - `summary.json`이 없는 폴더: 목록에서 `status="incomplete"` 배지로 표시하며 존재하는 파일만 부분 조회하고 `warnings`를 반환한다.

---

## 2. ID 통계 차이 분석과 표시 규칙

### 2-1. 차이 원인 조사 (`20261201_230426_driving_01/detections.json`)

- 전체 고유 `track_id` 수: **122개** (`track_id == null`인 탐지 **0건**, 전체 프레임 600 중 595프레임 탐지, 총 3,119건, 프레임당 최대 13건).
- 클래스별 `unique_track_ids` 합계: `car 120 + truck 8 + person 1 =` **129개** (차이 `+7`).
- **원인**: ByteTrack이 동일 객체에 하나의 `track_id`를 유지하는 동안, YOLO 프레임별 분류 결과가 `car ↔ truck` 사이에서 바뀐 ID가 **정확히 7개** 존재한다. `detections.json`의 `stats.per_class[cls].unique_track_ids`는 각 클래스에 등장한 ID 집합 크기를 개별 집계하므로 7개 ID가 `car`와 `truck` 양쪽에 중복 집계되었다 (`122 + 7 = 129`).

| `track_id` | 클래스별 프레임 수 | 등장 프레임 범위 (`frame_index`) | 총 등장 프레임 수 |
| ---: | --- | --- | ---: |
| `6` | `car: 90, truck: 4` | `0 ~ 97` | 94 |
| `25` | `truck: 3, car: 2` | `22 ~ 26` | 5 |
| `30` | `truck: 1, car: 4` | `29 ~ 33` | 5 |
| `36` | `car: 13, truck: 6` | `34 ~ 52` | 19 |
| `44` | `car: 82, truck: 1` | `42 ~ 125` | 83 |
| `67` | `car: 32, truck: 2` | `116 ~ 150` | 34 |
| `74` | `car: 3, truck: 2` | `122 ~ 128` | 5 |

- **참고 집계 (ID별 최빈 클래스 기준)**: 각 ID를 가장 많이 분류된 단일 클래스에 배정하면 `car 119, truck 2, person 1 = 122` (`track_id=25`만 `truck` 우세).
- **트랙 길이 분포**: 최소 `1`, 중앙값 `10.0`, 최대 `508` 프레임이며 **5프레임 이하 짧은 트랙이 36개**이다. 가림·재진입·화면 이탈 등으로 동일 객체가 새 ID를 부여받는 파편화가 발생할 수 있다.
- **해석 결론**: **고유 추적 ID 수는 트래커가 부여한 ID 개수일 뿐 실제 차량 대수가 아니다.**

### 2-2. 웹 화면 표시 규칙
1. 상단 핵심 지표는 반드시 **`고유 추적 ID 122 (트래커 기준)`**으로 표기한다.
2. 클래스 표의 ID 열 이름은 **`클래스별 ID 출현 수 (중복 포함)`**으로 표기하고, 합계 `129`와 각주 **`클래스 변동 ID 7개 (car↔truck 중복 집계)`**를 함께 표시한다.
3. 최빈 클래스 기준(`car 119 / truck 2 / person 1`)은 **`참고 (ID별 최빈 클래스)`** 보조 행/툴팁으로만 제공한다.
4. 트랙 품질 참고 지표로 **`짧은 트랙(≤5프레임) 36개`**와 트랙 길이(`min / median / max`)를 함께 표시한다.
5. UI 텍스트 어디에도 **`차량 대수`**, **`실제 객체 수`** 같은 표현은 사용하지 않는다.

---

## 3. 로컬 웹 화면 구성 (단일 페이지, Vanilla JS)

프론트엔드 빌드 도구 없이 HTML5 + Vanilla JS + CSS로 단일 페이지(`review.html`)를 구성한다.

```mermaid
flowchart LR
    subgraph Left["좌측 사이드바: 실행 목록"]
        R1["실행 목록 (최신순)<br/>배지: success / partial / failed / dry-run / incomplete<br/>시작 시각 · 영상명"]
    end
    subgraph Main["우측 메인 영역"]
        Top["상단 헤더: 입력 영상 메타 + 분석 설정 (YOLO / Inkling)"]
        Status["단계 상태 패널: 5단계 status·시간·오류 | timing | GPU | 잘림/파싱실패 수 | ID 통계 요약"]
        VideoKF["영상 플레이어 (HTML5 video) + 대표 프레임 썸네일 5장 (t=초, frame 번호)"]
        Compare["이미지 비교 뷰어: 원본(Canvas bbox 오버레이) vs 검수 이미지 (나란히 / 토글)"]
        subgraph Bottom["하단 상세 2단"]
            DetTbl["YOLO 탐지 목록 표 (#, class, conf, track_id, bbox, 변동ID 배지, 트랙 범위)<br/>행 클릭 시 Canvas bbox 강조"]
            InkPanel["Inkling 패널: 관찰 내용(모델 생성) | 검수 참고 의견(AI 제안·사람 확인 필요) | 메타·원문(접힘)"]
        end
        Logs["하단 로그 패널 (기본 접힘): pipeline / yolo / inkling tail"]
    end
    Left --> Main
```

### 영역별 상세 동작
- **좌측 실행 목록**: `/api/runs`를 최신순으로 나열. `success` / `partial` / `failed` / `dry-run` / `incomplete` 배지, 시작 시각, 영상 이름을 표시하며 클릭 시 해당 실행 전체를 로드.
- **상단 입력 영상·설정 패널**: 영상 경로, 해상도(`1164×874`), FPS(`20.0004`), 길이(`29.999s`), 프레임 수(`600`)와 YOLO(`weights`, `classes`, `conf`, `iou`, `imgsz`, `tracker`) 및 Inkling(`model_id`, `max_model_len`, `gpu_memory_utilization`, `max_new_tokens`, `reasoning_effort`) 설정 표시.
- **단계 상태·성능·ID 통계 패널**:
  - 5단계(`video_check`, `yolo`, `gpu_release_after_yolo`, `inkling`, `gpu_release_after_inkling`)의 상태, 소요 시간, `returncode`, 오류 메시지.
  - `timing` (`total_s`, YOLO 로드/추론, Inkling 로드/추론), GPU 메모리(`baseline`, YOLO 피크, Inkling 피크, 단계별 반환값), Inkling 출력 잘림(`truncated`) 수 및 파싱 실패(`parse_status=="failed"`) 수.
  - 2절 규칙을 준수한 ID 통계 요약 카드 및 클래스별 표.
- **영상과 대표 프레임 5장**:
  - HTML5 `<video controls>` (`/media/runs/<run_id>/video`)와 대표 프레임 썸네일 5개(`t=3.000s | frame=60` 등).
  - 썸네일 클릭 시 해당 대표 프레임을 선택하고 `video.currentTime = time_s; video.pause()`를 호출.
  - 플레이어 하단에 **"브라우저 영상 탐색(seek)은 키프레임 단위의 근사치입니다. 정확한 검수는 아래 추출 프레임(frame_index) 이미지를 확인하세요."** 안내문과 정확한 `frame_index`를 함께 표시.
- **원본 / 검수 이미지 비교 뷰어**:
  - **나란히 보기(Side-by-side)**와 **단일 토글(원본 ↔ 검수)** 모드 전환 지원.
  - 원본 이미지 위에 `<canvas>` 레이어로 선택된 프레임의 YOLO `bbox_xyxy`를 그림(원본 픽셀 좌표를 현재 렌더 크기 비율로 스케일링, 오버레이 On/Off 토글 가능).
- **YOLO 탐지 목록 표**:
  - 열: `#`, `class`, `conf`, `track_id`, `bbox_xyxy`, `변동 ID` 배지(7개 다중 클래스 ID 해당 시 표시), `트랙 범위`(첫~마지막 시각·프레임).
  - 표의 행을 클릭하면 `<canvas>`에서 해당 bbox를 강조 표시(선택 해제 가능).
- **로그 패널**: 기본 접힘 상태. `pipeline` / `yolo` / `inkling` 탭 전환으로 마지막 200줄 조회.
- **빈 상태·오류 상태**: 실행 폴더가 비어 있거나 `failed`/`incomplete` 실행 선택 시, 또는 영상 파일 누락 시 크래시 없이 안내 배너와 가용 섹션만 표시.

---

## 4. Inkling 의견 표시 원칙

1. **관찰 vs 제안 명확 분리**:
   - 카드 1: **`관찰 내용 (모델 생성)`** (`observation`)
   - 카드 2: **`검수 참고 의견 — AI 제안, 사람 확인 필요`** (`review_notes`)
2. **고정 주의 안내문**: Inkling 패널 상단에 상시 안내를 표시한다.
   > *"AI가 원본 이미지와 텍스트 bbox 좌표를 대조해 생성한 참고 의견입니다. bbox 번호와 실제 객체를 잘못 대응시킬 수 있으므로(예: `kf_00`에서 이미 탐지된 좌측 빨간 차량 `#2 / track_id=5`를 누락 가능성으로 언급) 반드시 원본·검수 이미지와 직접 대조해 사람이 확인하세요."*
3. **확정 오류·정답 라벨 취급 금지**:
   - Inkling 의견을 확정 오류나 정답 라벨로 표시·저장하지 않는다.
   - 검수 참고 의견 카드에는 오류 색상(빨강)이나 `'오류'`/`'오탐 확정'` 같은 단정 문구를 사용하지 않고 중립 정보/참고 톤(파랑·회색 계열)을 사용한다.
4. **생성 메타·원문 노출**: `parse_status`, `finish_reason`, `truncated` 배지(잘림 시 주의 강조), `prompt_tokens` / `generated_tokens`, `inference_s`를 표시하고, `raw_output`은 기본 접힘 `<details>`로 전체 원문을 확인할 수 있게 한다.
5. **v1 범위**: 초기 v1은 완전 **읽기 전용**으로 설계되었으며, 사람의 검수 판정(상태·메모) 저장 기능은 별도 저장소(`web/review_store.py`)로 확장함([`docs/web_review_api.md`](web_review_api.md) 참고).

---

## 5. 기존 웹 코드 재사용 검토

- **`intrusion.py` 재사용 불가**: 모듈 최상위에서 `YOLO(MODEL_PATH)`를 즉시 로드하고, `cv2.namedWindow`/`imshow`/`waitKey` ROI GUI와 전역 상태를 사용하므로 import하거나 재사용할 수 없다. 기존 파일은 수정하지 않는다.
- **루트 `templates/index.html` 보존**: 기존 CCTV 알림 대시보드용이므로 건드리지 않는다.
- **재사용 요소**: Python 웹 프레임워크로 **Flask**를 채택하고 `send_from_directory`/`send_file` 정적 서빙 패턴을 사용한다. 새 웹 앱은 `Flask(__name__, template_folder="templates", static_folder="static")`으로 `web/templates/`, `web/static/`에 완전히 분리한다.
- **전용 가상환경**: 기존 루트 `venv/`에는 Flask 3.1.3이 있으나 cuDNN 충돌 및 YOLO 의존성과 섞여 있으므로, Flask만 설치한 경량 전용 venv **`~/.venvs/cctv-web`**을 생성해 사용한다.

---

## 6. 서버 구조와 모델 비로딩 보장

- **환경 격리**: `~/.venvs/cctv-web`에는 `flask>=3.1,<3.2`만 설치한다(`torch`, `ultralytics`, `vllm`, `cv2` 미설치).
- **Import 제한**: `web/` 패키지는 `flask`, Python 표준 라이브러리, `tools/pipeline_schema.py`만 import한다. `tools/yolo_*`, `tools/inkling_*`, `intrusion.py`는 절대 import하지 않는다.
- **읽기 전용 GET API**: 모든 엔드포인트는 `GET`만 허용한다. 분석 실행(POST) API는 두지 않으며, 분석 실행은 기존 CLI(`tools/drive_review.py`)로만 수행한다.
- **바인딩 및 캐시**: 기본 `127.0.0.1:8765` 바인딩. JSON 파일은 `(path, mtime_ns, size)` 기준 인메모리 캐시로 반복 조회 비용을 줄인다.
- **경로 보안**:
  - `run_id`: `runs_root` 바로 아래 실제 디렉터리 이름만 허용(`..`, `/`, `\` 등 경로 이탈 차단 → `400`).
  - 키프레임 이미지: `<run_dir>/keyframes/{raw|review}/<basename>.jpg`만 허용(`resolve()` 후 상위 디렉터리 탈출 차단 → `400`/`404`).
  - 영상 파일: `summary.json`/`run_config.json`에 기록된 경로를 `resolve()`했을 때 `project_root` 내부에 존재하는 실제 파일만 허용(외부 경로 차단 → `403`/`404`).
- **모델 비로딩 검증 방법**:
  1. `import web.review_server` 후 `sys.modules`에 `torch`, `ultralytics`, `vllm`, `cv2`가 없음을 assert.
  2. 서버 기동·API 조회 전후 `nvidia-smi` `memory.used` 변동이 `100 MiB` 이하임을 확인.

---

## 7. API 목록 (초기 읽기 전용 GET 설계)

### 공통 규격
- 성공 응답 (`200`): `{"data": ..., "warnings": ["..."]}`
- 오류 응답 (`400` / `403` / `404` / `500`): `{"error": {"code": "NOT_FOUND", "message": "..."}}`

### 엔드포인트 명세

| 메서드·경로 | 설명 | 주요 응답 예시 (`data`) |
| --- | --- | --- |
| `GET /` | 검수 화면 HTML 렌더링 | `web/templates/review.html` |
| `GET /api/health` | 서버 상태·모델 비로딩 확인 | `{"status":"ok","runs_root":"runs/drive_review","model_loaded":false}` |
| `GET /api/runs` | 실행 목록 (최신순) | `[{"run_id":"20261201_230426_driving_01","status":"success","dry_run":false,"started_at":"...","finished_at":"...","video_name":"driving_01.mp4","total_s":88.272,"has_detections":true,"has_keyframes":true,"has_descriptions":true,"validation_ok":true}]` |
| `GET /api/runs/<run_id>` | 실행 상세·검증·ID 통계 요약 | `{"summary":{...},"run_config":{...},"validation":{"detections":[],"keyframes":[],"descriptions":[],"summary":[]},"video":{"path":"samples/driving_01.mp4","width":1164,"height":874,"fps":20.0004,"duration_s":29.999,"frame_count":600,"url":"/media/runs/.../video"},"stats_view":{...}}` |
| `GET /api/runs/<run_id>/keyframes` | 대표 프레임 + Inkling 조인 목록 | `[{"index":0,"frame_index":60,"time_s":3.0,"raw_url":"/media/runs/.../raw/kf_00_f000060.jpg","review_url":"/media/runs/.../review/kf_00_f000060.jpg","detection_count":7,"detections":[...],"inkling":{"status":"ok","observation":"...","review_notes":"...","parse_status":"ok","parse_error":null,"finish_reason":"stop","truncated":false,"prompt_tokens":1321,"generated_tokens":497,"inference_s":7.1057,"raw_output":"...","error":null}}]` |
| `GET /api/runs/<run_id>/frames/<int:frame_index>` | 단일 프레임 탐지 조회 | `{"frame_index":60,"time_s":3.0,"detection_count":7,"detections":[...]}` |
| `GET /api/runs/<run_id>/timeline` | 프레임별 탐지·트랙 수 시계열 | `{"fps":20.0004,"counts":[...600개...],"track_counts":[...600개...]}` |
| `GET /api/runs/<run_id>/tracks` | 고유 트랙 요약 목록 | `[{"track_id":6,"classes":{"car":90,"truck":4},"multi_class":true,"first_frame":0,"last_frame":97,"first_time_s":0.0,"last_time_s":4.85,"frames_seen":94,"max_conf":0.91}]` |
| `GET /api/runs/<run_id>/logs/<pipeline\|yolo\|inkling>?lines=200` | 실행 로그 tail 조회 | `{"name":"pipeline","lines":["..."],"truncated":false}` |
| `GET /media/runs/<run_id>/keyframes/<raw\|review>/<filename>` | 대표 이미지 JPEG 서빙 | `image/jpeg` (`200`) |
| `GET /media/runs/<run_id>/video` | 입력 영상 Range 스트리밍 | `video/mp4`, `send_file(..., conditional=True)`로 Range 요청 시 `206 Partial Content` |

#### `stats_view` 구조 (`/api/runs/<run_id>`)
```json
{
  "tracker_unique_ids": 122,
  "per_class": [
    {"class": "car", "detections": 3097, "ids_seen_as_class": 120},
    {"class": "truck", "detections": 21, "ids_seen_as_class": 8},
    {"class": "person", "detections": 1, "ids_seen_as_class": 1}
  ],
  "class_id_sum": 129,
  "multi_class_ids": [
    {"track_id": 6, "classes": {"car": 90, "truck": 4}, "first_frame": 0, "last_frame": 97}
  ],
  "majority_class_counts": {"car": 119, "truck": 2, "person": 1},
  "short_tracks_le_5": 36,
  "track_length": {"min": 1, "median": 10.0, "max": 508},
  "detections_without_track_id": 0,
  "frames_with_detections": 595,
  "total_detections": 3119
}
```

---

## 8. 초기 읽기 전용 서버 검증 명령과 기준

1. **단위·API 테스트 (Flask test client)**:
   ```bash
   ~/.venvs/cctv-web/bin/python -m unittest tests/test_web_api.py
   ```
2. **모델 비로딩 검증**:
   ```bash
   ~/.venvs/cctv-web/bin/python -c \
     "import sys; sys.path[:0]=['.','tools']; import web.review_server; \
      assert not {'torch','ultralytics','vllm','cv2'} & set(sys.modules), 'model pkg loaded'"
   ```
3. **로컬 서버 기동·HTTP·Range 206·GPU 비변동 검증 (단일 명령 내에서 기동→호출→종료, 로그 `runs/web/review_server.log`)**:
   - `curl -fsS http://127.0.0.1:8765/api/health` (`model_loaded: false` 확인)
   - `curl -fsS http://127.0.0.1:8765/api/runs` (3개 실행 폴더 반환 확인)
   - `curl -fsS http://127.0.0.1:8765/api/runs/20261201_230426_driving_01/keyframes` (5장 조인 확인)
   - `curl -s -r 0-1023 -o /dev/null -w "%{http_code}" http://127.0.0.1:8765/media/runs/20261201_230426_driving_01/video` → `206`
   - 실행 전후 `nvidia-smi` `memory.used` 차이 `≤ 100 MiB` 확인.
4. **브라우저 확인**: 브라우저에서 `http://127.0.0.1:8765`로 접속해 실행 목록, 대표 프레임 비교, 영상 스트리밍 동작을 확인한다.

---

## 9. 위험과 남은 문제

1. **브라우저 영상 seek 정확도**: MP4 키프레임 간격 때문에 `video.currentTime = time_s`는 근사치로 이동할 수 있어 정확한 검수는 추출된 `raw`/`review` 이미지로 수행해야 함.
2. **대용량 `detections.json`**: 30초 기준 843 KB이나 긴 영상에서는 수십 MB로 커질 수 있어, v1부터 전체 JSON 전송을 막고 요약/프레임 단위 API로 분리함.
3. **Inkling bbox-객체 대응 오류**: 모델이 텍스트 좌표와 시각 객체를 혼동할 수 있으므로 AI 제안으로만 표시하고 사람 확인을 필수로 안내함.
4. **트래커 ID 파편화**: 짧은 트랙(≤5프레임 36개)과 클래스 변동(7개)이 있으므로 트래커 ID를 차량 대수로 오해하지 않도록 지표 라벨과 각주를 강제함.
5. **WSL localhost 접근**: Windows 브라우저에서 WSL의 `127.0.0.1:8765`로 접근할 때 방화벽·포트 포워딩 설정에 따라 확인이 필요할 수 있음.
6. **v1 읽기 전용 범위**: 초기 v1 설계 범위 밖이었던 검수 판정 저장·MP4 업로드·작업 큐는 이후 별도 확장되었으며([`docs/web_review_api.md`](web_review_api.md) 참고), 바운딩박스 편집·프레임 재추론·대규모 학습 연동은 범위 외임.
