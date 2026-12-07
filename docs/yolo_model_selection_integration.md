# YOLO 모델 선택 기능 통합 및 실제 영상 검증 보고서

## 1. 개요 및 서비스 정책

로컬 주행영상 분석·검수 웹 서비스에 **‘주행 특화 v2 — 실험’** YOLO 모델 선택 기능을 추가하고, 기존 사전학습 `YOLO11n`을 기본값으로 유지한 상태에서 실제 주행영상(`samples/driving_01.mp4`) 기반 직렬 GPU 및 브라우저 E2E 통합 검증을 수행했습니다.

### 등록된 모델 목록 (`tools/yolo_model_registry.py`)

| 모델 ID (`model_id`) | UI 표시 이름 | 역할 | 가중치 경로 | 버전 | SHA-256 | 클래스 체계 |
| --- | --- | --- | --- | --- | --- | --- |
| `yolo11n_coco_default` | 기본 모델 (YOLO11n COCO) | **기본값** | `yolo11n.pt` | `yolo11n-coco-v1` | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | COCO 80클래스 중 6개 주행 클래스 필터 (`0:person, 1:bicycle, 2:car, 3:motorcycle, 5:bus, 7:truck`) |
| `yolo11n_drive_v2_exp` | 주행 특화 v2 — 실험 (BDD100K 5k) | 실험 선택 | `runs/yolo_finetune/train_v2_50ep_seed42/weights/best.pt` | `yolo11n-bdd100k-2018-v2-ep49` | `96e4b3b1d622394d6661c6415b7bafe1b3c06299a52a958567f3b54f8c595e2c` | BDD100K 2018 6클래스 (`0:person, 1:bicycle, 2:car, 3:motorcycle, 4:bus, 5:truck`) |

- `yolo11n_drive_v2_exp`의 경로와 SHA-256은 [`docs/yolo_finetune_v2_final_eval.md`](yolo_finetune_v2_final_eval.md)의 최종 평가 체크포인트(Epoch 49 `best.pt`)와 일치하며, 추가 학습이나 체크포인트 변경은 수행하지 않았습니다.
- **허용 목록 및 조용한 대체 금지**:
  - `POST /api/jobs`는 레지스트리에 등록된 `model_id`만 허용합니다. 사용자가 임의 가중치 경로, 파일명, URL을 전달하면 `400 ARBITRARY_MODEL_NOT_ALLOWED` 또는 `400 INVALID_MODEL_ID`로 거부합니다.
  - 선택된 모델의 가중치 파일이 없거나 SHA-256이 일치하지 않으면 `GET /api/models`에 사용 불가 사유를 표시하고, 작업 등록 시 `409 WEIGHTS_MISSING` / `409 WEIGHTS_HASH_MISMATCH`로 거부합니다. 기본 모델 등 다른 모델로 조용히 대체하지 않습니다.
  - `web/job_worker.py`와 `tools/yolo_video_detect.py`도 실행 직전 고정된 가중치 경로와 SHA-256을 재검증합니다.
- **웹 서버 비로딩 유지**: `web/review_server.py`는 표준 라이브러리 기반 `tools/yolo_model_registry.py`만 참조하며 PyTorch/Ultralytics/vLLM을 로드하지 않습니다(`GET /api/health` → `model_loaded: false`).

---

## 2. 클래스 대응, 작업 큐 및 기존 결과 호환

### 이름 기반 클래스 대응 (`resolve_model_classes`)
- 요청·UI·작업 큐·통계에서는 표준 클래스 이름 6종(`person, bicycle, car, motorcycle, bus, truck`)을 공통 기준으로 사용합니다.
- 추론 시 각 모델의 `model.names`를 조회해 이름 기반으로 실제 `class_id`를 해석하므로 COCO(`bus=5, truck=7`)와 BDD100K 6클래스(`bus=4, truck=5`) 간 ID 차이를 안전하게 흡수합니다.
- `detections.json`, `run_config.json`, `summary.json`, 대표 프레임 JSON, Canvas BBox 렌더링, Inkling 프롬프트 모두 해당 실행의 실제 `model_id`, `model_version`, `weights_sha256`, `classes` 매핑을 그대로 기록·표시합니다.

### 작업 큐·중복 방지 및 기존 결과 호환
- 작업 레코드(`config_json`, `config_hash`)에 `model_id`, `model_version`, `weights_sha256`가 고정됩니다.
- 동일 업로드 영상이라도 모델이 다르면 별도 작업으로 생성되며, 동일 영상·동일 모델·동일 설정의 활성 작업은 중복 생성을 방지합니다.
- 동일 `idempotency_key`로 서로 다른 `model_id`를 요청하면 `409 IDEMPOTENCY_KEY_CONFLICT`를 반환합니다.
- 기존 실행 결과(`runs/drive_review/20261201_230426_driving_01` 등)와 기존 SQLite 작업 레코드는 구 `class_id`를 임의로 재해석하거나 누락된 SHA-256을 추정해 채우지 않고 그대로 조회할 수 있습니다.

### 자동화 테스트 결과
- 웹 API·업로드·작업 큐·모델 선택·레거시 호환 (`~/.venvs/cctv-web`): `tests/test_web_api.py`, `tests/test_upload_jobs.py`, `tests/test_public_demo_export.py`, `tests/test_model_selection.py` — **26/26 통과**
- YOLO 평가 도구 회귀 (`~/.venvs/cctv-yolo`): `tests/test_yolo_eval.py` — **5/5 통과**

---

## 3. 실제 주행영상(`samples/driving_01.mp4`) 격리 통합 검증

기존 운영 데이터(`runs/drive_review/`, `runs/user_reviews/`, `runs/uploads/`, `runs/jobs/`)를 변경하지 않고 격리 저장소(`runs/web/e2e_stage20_run/`)에서 실제 웹 서버(`web/review_server.py`), 단일 GPU 워커(`web/job_worker.py`), 실제 브라우저(Microsoft Edge Headless CDP)를 통해 두 모델을 직렬 실행·비교했습니다.

- 입력 영상: `samples/driving_01.mp4` (`1164×874`, `20.0004 fps`, `600`프레임, `29.999 s`)
- 공통 분석 설정: `classes=person,bicycle,car,motorcycle,bus,truck`, `conf=0.4`, `iou=0.5`, `imgsz=640`, `tracker=bytetrack.yaml`, `max_keyframes=5`, `Inkling-2-Mini` (`max_new_tokens=512`, `reasoning_effort=none`)
- 실행 ID:
  - 기본 모델(`yolo11n_coco_default`): `20261205_104120_driving_01_8b8f17`
  - 주행 특화 v2(`yolo11n_drive_v2_exp`): `20261205_104237_driving_01_f41e80`

### 3.1 클래스별 탐지 건수 및 관측 추적 통계

> **해석 주의**: `samples/driving_01.mp4`에는 정답 바운딩박스와 정답 추적 ID(GT)가 없으므로 아래 수치는 **트래커 출력에서 직접 관측된 통계**만 기록합니다. IDF1, HOTA, 추적 정확도, 오탐 트랙 수 등은 산출하거나 주장하지 않습니다.

| 항목 | 기본 모델 (`yolo11n_coco_default`) | 주행 특화 v2 (`yolo11n_drive_v2_exp`) |
| --- | ---: | ---: |
| 처리 프레임 / 탐지 포함 프레임 | `600` / `595` | `600` / `598` |
| 전체 탐지 건수 | `3,119` | `5,464` |
| `person` 탐지 / 고유 트랙 ID | `1` / `1` | `1` / `1` |
| `bicycle` 탐지 / 고유 트랙 ID | `0` / `0` | `0` / `0` |
| `car` 탐지 / 고유 트랙 ID | `3,097` / `120` | `5,452` / `184` |
| `motorcycle` 탐지 / 고유 트랙 ID | `0` / `0` | `0` / `0` |
| `bus` 탐지 / 고유 트랙 ID | `0` / `0` | `0` / `0` |
| `truck` 탐지 / 고유 트랙 ID | `21` / `8` | `11` / `3` |
| 전체 고유 트랙 ID 수 (관측치) | `122` | `184` |
| 5프레임 이하 짧은 트랙 수 (관측치) | `36` | `54` |
| 트랙 길이 최소 / 중앙값 / 최대 (프레임) | `1` / `10` / `508` | `1` / `14` / `521` |
| 다중 클래스 전환 트랙 ID 수 (`car↔truck` 등) | `7` | `4` |
| 기록된 모델 클래스 매핑 | `0:person, 1:bicycle, 2:car, 3:motorcycle, 5:bus, 7:truck` | `0:person, 1:bicycle, 2:car, 3:motorcycle, 4:bus, 5:truck` |

- `yolo11n_drive_v2_exp`는 동일 영상·동일 `conf=0.4` 조건에서 전체 탐지 건수(`5,464` vs `3,119`)와 관측 고유 트랙 ID(`184` vs `122`), 5프레임 이하 짧은 트랙(`54` vs `36`)이 모두 증가했고, 트랙 길이 중앙값(`14` vs `10`)과 최대 길이(`521` vs `508`)도 늘었습니다. 다중 클래스 전환 트랙 ID는 `4`개(기본 `7`개)로 관측됐습니다. 다만 GT가 없는 단일 영상이므로 탐지 증가분 중 실제 차량 포착과 오탐·중복 탐지 비율은 사람 검수 없이 단정할 수 없습니다.

### 3.2 Inkling 2 Mini 연계 결과 (파싱 성공 여부 vs 내용 정확도 분리)

| 항목 | 기본 모델 (`yolo11n_coco_default`) | 주행 특화 v2 (`yolo11n_drive_v2_exp`) |
| --- | ---: | ---: |
| 대표 프레임 수 / 모델 로드 횟수 | `5` / `1` | `5` / `1` |
| **JSON 파싱 성공 (`parse_status=ok`)** | **`5 / 5`** | **`4 / 5`** |
| **출력 잘림 (`truncated=true`)** | **`0`** | **`1`** (`kf_04`, `frame=540`) |
| 대표 프레임별 YOLO 탐지 건수 (`kf_00`~`kf_04`) | `7, 7, 3, 4, 3` | `10, 17, 7, 4, 6` |

- **출력 잘림 원인 확인 (`v2` `kf_04`, `frame=540`)**: `v2` 실행의 `kf_04`는 프롬프트에 6개 탐지(`prompt_tokens=1,271`, 기본 모델은 3개)가 전달되었고, 생성 토큰이 설정 상한인 `max_new_tokens=512`(`finish_reason="length"`)에 도달해 닫는 `"}` 직전(`"...검수 권"`)에서 잘리며 `parse_status="failed"`가 발생했습니다. 웹 UI 상단 배지(`출력 잘림 1건`, `파싱 실패 1건`)로 즉시 표시됨을 확인했습니다.
- **내용 정확도 확인 (파싱 성공과 별개)**:
  - `kf_00`(`t=3.0s`)에서 두 모델 모두 좌측 빨간 차량을 YOLO 목록 `#2`로 이미 탐지(`default: track_id=5`, `v2: track_id=6`)했으나, Inkling은 두 실행 모두 `review_notes`에 `"빨간 차량/SUV는 YOLO 목록에 명확히 포함되지 않아 누락 가능성"`이라고 서술하는 대조 오류를 보였습니다.
  - 따라서 JSON 파싱 성공 여부와 관계없이 Inkling 출력은 **참고 의견으로만 취급**해야 하며, 웹 UI의 주의 배너에서도 특정 과거 실행(`kf_00`, `track_id=5`)에 종속된 하드코딩 문구를 제거하고 모든 모델·실행에 공통 적용되는 안내 문구로 일반화했습니다.

### 3.3 단일 실행 처리 시간 및 GPU VRAM (참고 실측)

> **주의**: 아래 시간은 각 모델당 1회 단일 실행 결과이므로 모델 간 처리 속도 우열을 단정하는 근거로 사용하지 않습니다.

| 단계 | 기본 모델 (`yolo11n_coco_default`) | 주행 특화 v2 (`yolo11n_drive_v2_exp`) |
| --- | --- | --- |
| 입력 영상 확인 (`video_check`) | `0.37 s` | `0.31 s` |
| YOLO 탐지·추적 (`yolo`) | `12.35 s` (로드 `0.12 s`, 추론 `8.77 s`, 피크 `3,625 MiB` → 해제 `2,855 MiB`) | `14.15 s` (로드 `0.11 s`, 추론 `10.79 s`, 피크 `3,513 MiB` → 해제 `2,753 MiB`) |
| Inkling 설명 생성 (`inkling`) | `62.08 s` (로드 `35.52 s`, 5장 추론 `14.72 s`, 피크 `30,371 MiB` → 해제 `2,754 MiB`) | `66.79 s` (로드 `34.68 s`, 5장 추론 `21.96 s`, 피크 `30,346 MiB` → 해제 `2,766 MiB`) |
| 전체 파이프라인 합계 (`total_s`) | `75.11 s` | `81.56 s` |

- 두 실행 모두 `YOLO → GPU 해제 → Inkling → GPU 해제` 직렬 전환이 정상 동작했으며, 작업 종료 후 잔여 GPU 컴퓨트 프로세스는 0개였습니다.

### 3.4 실제 브라우저 E2E 및 영속성 점검

- **드롭다운·작업 분리**: 브라우저 UI(`#job-model-select`)에서 기본 모델과 `주행 특화 v2 — 실험`을 각각 선택해 동일 영상(`samples/driving_01.mp4`)을 제출한 결과 별도 작업 2건이 생성·완료됨.
- **배지·메타 표시**: 실행 목록, 작업 카드, 실행 상세 헤더, YOLO 분석 설정 카드에 모델 배지·`model_id`·버전·SHA-256·클래스 목록이 정확히 표시됨.
- **검수 저장 및 새로고침·서버 재시작 영속성**: `v2` 실행 `kf_00`에 사람 검수 상태(`검수 완료`)와 메모를 저장한 뒤, 페이지 새로고침 및 Flask 서버 재시작 후에도 선택 모델(`localStorage`), 작업 목록, 실행 상세, 사람 검수 기록이 모두 유지되고 `GET /api/health`의 `model_loaded`가 `false`로 유지됨을 확인함.
- **검증 산출물(로컬 전용 `runs/`)**:
  - E2E 리포트: `runs/web/e2e_stage20_run/stage20_e2e_report.json`
  - 기본 모델 화면 캡처: `runs/web/e2e_stage20_run/shot_default_result.png`
  - 주행 특화 v2 화면 캡처: `runs/web/e2e_stage20_run/shot_v2_result.png`

---

## 4. 알려진 한계 및 운영 권고

1. **기본 모델 유지**: `yolo11n_drive_v2_exp`는 BDD100K 2018 6클래스 5,000장 학습 기반 실험 모델이며, 공개 정적 데모나 기본 서비스 동작을 대체하지 않고 로컬 선택지로만 제공합니다.
2. **탐지 수 증가 시 Inkling 출력 잘림 가능성**: `v2` 모델은 동일 영상에서 더 많은 객체를 탐지할 수 있으며, `max_new_tokens=512` 설정에서는 일부 프레임(`kf_04`)에서 JSON 출력이 잘릴 수 있습니다. 필요 시 대표 프레임 프롬프트 요약 또는 `max_new_tokens` 조정이 후속 과제로 남아 있습니다.
3. **공개 정적 웹 데모와의 구분**: GitHub Pages 공개 정적 데모(`demo/`)는 사전 분석된 샘플 결과 조회 전용이며, 새 영상 업로드와 GPU 모델 선택·분석을 지원하지 않습니다.
