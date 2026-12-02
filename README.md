# 주행영상 분석·검수 로컬 웹 서비스 MVP (YOLO11n + Inkling 2 Mini)

기존 CCTV 침입 감지 저장소(`intrusion.py`)를 확장하여, **MP4 주행영상을 업로드하고 YOLO11n + ByteTrack 탐지·추적과 Inkling 2 Mini 멀티모달 분석을 별도 GPU 워커에서 직렬 실행한 뒤, 로컬 웹 화면에서 원본·검수 이미지와 AI 참고 의견을 대조하고 사람 검수 상태·메모를 저장하는 로컬 웹 서비스 MVP**입니다.

> **공개 정적 웹 데모 (GitHub Pages)**: https://cocopo11.github.io/cctv-intrusion-detection/ (사전 분석된 공개 샘플 체험 · 서버/GPU 불필요 · 구성 안내: [`docs/public_demo.md`](docs/public_demo.md))  
> 시연 절차 및 화면 캡처 안내: [`docs/demo_guide.md`](docs/demo_guide.md)  
> 환경 재현 및 패키지 잠금 파일: [`docs/environment_repro.md`](docs/environment_repro.md), `envs/*.lock.txt`

---

## 1. 프로젝트 목적과 실제 사용자 흐름

단일 RTX 5090 (32 GiB) 환경에서 두 무거운 AI 모델(YOLO11n, Inkling 2 Mini)을 안전하게 직렬 실행하고, 사람이 AI 결과를 맹신하지 않고 직접 확인·기록할 수 있도록 설계했습니다.

1. **영상 준비 또는 업로드**: 공개 주행영상 샘플(`samples/driving_01.mp4`)을 준비하거나 웹 UI에서 MP4 영상을 업로드(`POST /api/uploads`)하고 실제 디코딩·길이·용량을 검증합니다.
2. **영속 작업 큐 등록**: 검증을 통과한 업로드는 SQLite 작업 큐(`runs/jobs/jobs.sqlite3`)에 멱등성 키(`idempotency_key`)와 함께 등록(`POST /api/jobs`)됩니다.
3. **별도 단일-GPU 워커 직렬 추론**: `web/job_worker.py`가 `worker.lock`으로 동시 GPU 실행을 1건으로 제한하며 `tools/drive_review.py`를 호출합니다.
   - `YOLO11n + ByteTrack`(`~/.venvs/cctv-yolo`)로 전체 프레임 탐지·추적 및 균등 간격 대표 프레임 5장(`raw`/`review` JPG) 추출 → 프로세스 종료 및 VRAM 반환 확인
   - `Inkling 2 Mini`(`~/.venvs/cctv-inkling`, vLLM NVFP4+MXFP8) 1회 로드 후 대표 프레임 5장 순차 분석(한국어 `observation` / `review_notes`) → 프로세스 종료 및 VRAM 반환 확인
4. **로컬 웹 검수 및 사람 기록 저장**: 웹 브라우저(`http://127.0.0.1:8765`)에서 실행 요약·GPU·ID 통계를 확인하고, 원본(Canvas BBox 오버레이)과 검수 이미지를 나란히 대조하며 Inkling 참고 의견을 검토한 뒤, 프레임별 사람 검수 상태(4종)와 메모를 `runs/user_reviews/<run_id>.json`에 별도 저장합니다.

---

## 2. 완료된 기능 vs 미구현(범위 외) 기능

### 완료된 기능
- **주행영상 샘플 변환**: `commaai/comma2k19` 세그먼트 → `samples/driving_01.mp4` (`1164×874`, 20.0004fps, 600프레임 30초) 변환 스크립트 (`tools/prepare_driving_sample.py`)
- **YOLO11n + ByteTrack GPU 추론·대표 프레임 추출**: 전체 프레임 추적 JSON(`detections.json`) 및 대표 프레임 5장(`keyframes.json`, `raw`/`review` JPG) 생성 (`tools/yolo_video_detect.py`)
- **Inkling 2 Mini 로컬 vLLM 단일 로드 멀티모달 분석**: 프로세스당 1회 모델 로드, 순차 5프레임 JSON 생성 및 `kf_XX.json`/`descriptions.json` 즉시 저장 (`tools/inkling_frames_describe.py`)
- **통합 CLI 파이프라인**: 단계별 GPU 메모리 반환 확인과 프로세스 그룹 정리를 포함한 헤드리스 오케스트레이션 (`tools/drive_review.py`)
- **로컬 웹 조회·비교·Canvas 강조**: 실행 목록, 입력 메타/설정/단계 요약, 추적 ID 통계(`122` vs `129`), HTML5 `<video>` 근사 seek + 대표 프레임 썸네일, 원본+Canvas vs 검수 이미지 비교 및 탐지 행 강조 (`web/review_server.py`, `web/run_repository.py`, `web/templates/review.html`, `web/static/review.{js,css}`)
- **프레임별 사람 검수 기록 및 2종 진행률 구분**: 4종 상태(`미검수`/`검수 완료`/`수정 필요`/`보류`) 및 메모 별도 저장(`web/review_store.py`), `상태 입력률`과 `검수 완료율` 구분 표시
- **MP4 업로드·디코딩 검증·SQLite 작업 큐·단일 GPU 별도 워커**: XHR 실측 업로드 진행률, `--probe-only` 디코딩 검증, 영속 SQLite 큐(`web/job_store.py`), 별도 워커(`web/job_worker.py`)
- **원클릭 실행·종료 스크립트**: `./scripts/run_mvp.sh` 및 `./scripts/stop_mvp.sh`
- **정적 공개 웹 데모 및 GitHub Pages 배포**: 원본 `runs/`를 수정하지 않는 정제 내보내기 도구(`tools/export_public_demo.py`), 정적 데모(`demo/`), 자동 배포 워크플로(`.github/workflows/deploy-pages.yml`)

### 공개 정적 웹 데모 vs 로컬 GPU 서비스 구분

| 구분 | 공개 정적 웹 데모 (GitHub Pages) | 로컬 GPU 웹 서비스 (`./scripts/run_mvp.sh`) |
| --- | --- | --- |
| **접속 주소** | https://cocopo11.github.io/cctv-intrusion-detection/ | `http://127.0.0.1:8765` |
| **제공 데이터** | 사전 분석된 공개 샘플 1건(`20261201_230426_driving_01`, `comma2k19` MIT) | 사용자가 업로드한 MP4 영상의 실시간 분석 결과 |
| **새 영상 업로드·GPU 분석** | **미제공** (정적 페이지, 모델/서버/작업 큐 없음) | **제공** (MP4 디코딩 검증, SQLite 큐, 단일 GPU 직렬 워커) |
| **조회·비교·BBox 강조·AI 의견** | **제공** (영상 시점 이동, 대표 프레임 5장, Canvas 강조, Inkling 참고 의견) | **제공** |
| **사람 검수 상태·메모** | 방문자 브라우저 `localStorage` 전용 저장·복원·초기화 (서버 미전송) | 서버 로컬 파일(`runs/user_reviews/<run_id>.json`) 영속 저장 |

### 미구현 (범위 외 / 향후 과제)
- 바운딩박스(BBox) 좌표 직접 편집
- 웹 UI에서 특정 프레임 단위 모델 재추론 트리거
- 다중 사용자·로그인·권한 인증 및 외부 공개 배포
- 자체 주행 데이터 기반 대규모 학습·파인튜닝
- 실시간 RTSP 차량/CCTV 스트림 연동

---

## 3. 시스템 구조 및 구성 요소 역할

```mermaid
flowchart LR
    Browser["브라우저 UI<br/>(review.html / review.js)"] -->|"GET 조회 / PUT 검수 /<br/>POST 업로드·작업"| Web["웹 서버 (web/review_server.py)<br/>~/.venvs/cctv-web · Flask · 모델 비로딩"]
    Web -->|"업로드 MP4 저장"| Uploads["runs/uploads/"]
    Web -->|"상태·메모 저장"| Reviews["runs/user_reviews/&lt;run_id&gt;.json"]
    Web -->|"작업 등록·조회"| DB[("SQLite 큐<br/>runs/jobs/jobs.sqlite3")]
    Worker["별도 GPU 워커 (web/job_worker.py)<br/>worker.lock · 직렬 1건 실행"] -->|"폴링·상태 갱신"| DB
    Worker -->|"서브프로세스 실행"| Pipeline["통합 파이프라인<br/>tools/drive_review.py"]
    Pipeline -->|"1) 탐지·추적"| YOLO["YOLO11n + ByteTrack<br/>~/.venvs/cctv-yolo"]
    Pipeline -->|"2) GPU 해제 후 멀티모달 분석"| Inkling["Inkling 2 Mini (vLLM NVFP4+MXFP8)<br/>~/.venvs/cctv-inkling"]
    YOLO --> RunDir["runs/drive_review/&lt;run_id&gt;/"]
    Inkling --> RunDir
    Web -->|"읽기 전용 조회·미디어 서빙"| RunDir
```

| 구성 요소 | 파일 / 환경 | 핵심 역할 |
| --- | --- | --- |
| **웹 서버** | `web/review_server.py`, `~/.venvs/cctv-web` | Flask 읽기·검수·업로드·작업 큐 API 및 영상/이미지 서빙. AI 모델 패키지 미설치(GPU 모델 비로딩 보장). |
| **SQLite 영속 작업 큐** | `web/job_store.py`, `runs/jobs/jobs.sqlite3` | WSL DrvFS 호환 `journal_mode=DELETE` SQLite 큐, `idempotency_key` 중복 방지, 실측 단계(`observed_stage`)·중단 복구 관리. |
| **별도 분석 워커** | `web/job_worker.py`, `worker.lock` | `fcntl.flock` 잠금으로 단일 GPU 직렬 작업 보장, `tools/drive_review.py` 호출 및 시그널 종료 처리. |
| **YOLO11n 탐지·추적** | `tools/yolo_video_detect.py`, `~/.venvs/cctv-yolo` | COCO 사전학습 가중치(`yolo11n.pt`) + ByteTrack으로 프레임별 탐지·추적 및 대표 프레임 5장 추출. |
| **Inkling 2 Mini 설명** | `tools/inkling_frames_describe.py`, `~/.venvs/cctv-inkling` | 로컬 vLLM(NVFP4+MXFP8) 1회 로드 후 대표 프레임별 한국어 `observation`과 `review_notes` 생성. |

---

## 4. 설치·실행·종료 방법

가상환경(`~/.venvs/cctv-yolo`, `~/.venvs/cctv-inkling`, `~/.venvs/cctv-web`) 구성 및 패키지 재현 방법은 [`docs/environment_repro.md`](docs/environment_repro.md)와 `envs/*.lock.txt`를 참고하세요.

### 원클릭 실행 및 종료 (WSL 권장)

```bash
cd /mnt/d/Programming/cctv_project

# 1) 사전 환경·포트·잠금 점검 (기동 없이 확인)
./scripts/run_mvp.sh --check-only

# 2) 웹 서버 + 별도 GPU 워커 함께 기동
./scripts/run_mvp.sh
```

- 브라우저 접속 주소: **`http://127.0.0.1:8765`**
- 종료 방법: 실행 터미널에서 **`Ctrl+C`** 를 누르거나, 별도 터미널에서 아래 명령을 실행합니다.

```bash
./scripts/stop_mvp.sh
```

### 개별 실행 명령 (수동 분리 실행 시)

```bash
cd /mnt/d/Programming/cctv_project

# 터미널 1: 웹 서버 단독 실행 (모델 비로딩)
~/.venvs/cctv-web/bin/python -m web.review_server \
  --runs-root runs/drive_review \
  --reviews-root runs/user_reviews \
  --uploads-root runs/uploads \
  --jobs-db runs/jobs/jobs.sqlite3 \
  --max-upload-mb 200.0 --max-video-duration-s 180.0 \
  --yolo-python ~/.venvs/cctv-yolo/bin/python \
  --host 127.0.0.1 --port 8765 --project-root .

# 터미널 2: 별도 GPU 분석 워커 실행
~/.venvs/cctv-web/bin/python -m web.job_worker \
  --jobs-db runs/jobs/jobs.sqlite3 \
  --runs-root runs/drive_review \
  --project-root . \
  --yolo-python ~/.venvs/cctv-yolo/bin/python \
  --inkling-python ~/.venvs/cctv-inkling/bin/python \
  --poll-interval 1.5

# CLI 단독 통합 파이프라인 실행 (웹 큐 미사용 시)
python3 tools/drive_review.py --video samples/driving_01.mp4
```

---

## 5. 샘플 주행영상 준비 방법

```bash
cd /mnt/d/Programming/cctv_project
~/.venvs/cctv-yolo/bin/python tools/prepare_driving_sample.py
```

- 출처: `commaai/comma2k19` (MIT 라이선스), `Example_1` 세그먼트 1개(30초 H.264 MP4)
- 생성 파일: `samples/driving_01.mp4` (`1164×874`, `20.0004 fps`, `600`프레임, `29.999 s`, 약 `11.74 MB`) 및 `samples/driving_01.json`

---

## 6. 업로드 제한 및 분석 설정

| 구분 | 기본값 / 제한 | 비고 |
| --- | --- | --- |
| **업로드 형식·크기·길이** | `.mp4` 전용 · 최대 `200 MB` · 최대 `180초` | 스트리밍 중 크기 초과 시 `413` 즉시 중단, 0바이트·비MP4 거부 |
| **영상 디코딩 사전 검증** | `yolo_video_detect.py --probe-only` | 첫/마지막 프레임 실제 디코딩 실패 시 `400 VIDEO_DECODE_FAILED` 거부 |
| **YOLO 기본 설정** | `classes=person,bicycle,car,motorcycle,bus,truck`, `conf=0.4`, `iou=0.5`, `imgsz=640`, `max_keyframes=5` | UI에서 `classes`, `conf`, `max_keyframes`, `skip_inkling` 조정 가능 |
| **Inkling 기본 설정** | `thinkingmachines/Inkling-2-Mini`, `max_model_len=4096`, `gpu_memory_utilization=0.86`, `max_new_tokens=512`, `reasoning_effort=none`, `temperature=0.2` | NVFP4+MXFP8 네이티브 실행(vLLM), `skip_inkling` 선택 시 YOLO만 수행 |

---

## 7. 저장 위치 및 데이터 구분

`runs/` 디렉터리는 `.gitignore`에 등록되어 Git 추적에서 제외됩니다.

| 구분 | 경로 | 용도 |
| --- | --- | --- |
| **사용자 운영 데이터** | `runs/uploads/` | 업로드된 MP4 파일 (`<upload_id>_<filename>`) |
| **사용자 운영 데이터** | `runs/jobs/jobs.sqlite3`, `runs/jobs/logs/` | 영속 작업 큐 DB 및 워커/작업별 실행 로그 |
| **사용자 운영 데이터** | `runs/drive_review/<run_id>/` | 분석 원본 아티팩트 (`summary.json`, `detections.json`, `keyframes.json`, `keyframes/`, `inkling/`, `logs/`) |
| **사용자 운영 데이터** | `runs/user_reviews/<run_id>.json` | 프레임별 사람 검수 상태(4종)·메모(분석 원본 폴더와 분리 저장) |
| **검증용 격리 데이터** | `runs/web/e2e_*`, `runs/web/mvp_smoke_test/` | E2E·스모크 테스트 전용 임시 저장소(실제 운영 기록과 분리) |

---

## 8. 실패·중단·재시작 시 동작

- **업로드 검증 실패**: 임시 `.part` 파일을 즉시 삭제하고 업로드 레코드나 작업을 생성하지 않습니다.
- **Inkling 단계 실패**: 이미 완료된 YOLO 탐지·대표 프레임 산출물은 보존되며 실행 상태는 `partial`로 기록됩니다.
- **워커 비정상 중단 후 재기동**: `web/job_worker.py`가 시작 시 `running` 상태 작업의 PID 생존 여부와 `summary.json`/산출물 유무를 점검하여 `aborted`, `partial`, `succeeded` 중 하나로 복구합니다(자동 무한 재시도 없음).
- **웹 서버 재시작**: `runs/jobs/jobs.sqlite3`와 `runs/user_reviews/<run_id>.json`이 그대로 유지되며, `idempotency_key` 및 활성 작업 중복 검사로 중복 실행을 방지합니다.

---

## 9. 실측 처리 시간 및 GPU 메모리 표

기준 입력: `samples/driving_01.mp4` (`1164×874`, `20.0004 fps`, `600`프레임, `29.999 s`), NVIDIA GeForce RTX 5090 (32,607 MiB):

| 단계 / 프로세스 | 소요 시간 | GPU 메모리 (`nvidia-smi`) | 비고 |
| --- | ---: | --- | --- |
| **웹 서버 단독 조회 (`review_server.py`)** | - | `~2.6~2.9 GiB` (데스크톱 기본치) | AI 모델 미로딩 보장 (`model_loaded: false`) |
| **① 입력 영상 확인 (`video_check`)** | `0.50 s` (`0.501 s`) | - | 첫/마지막 프레임 디코딩 확인 |
| **② YOLO 단계 (`yolo`)** | `13.64 s` (`13.635 s`) | 피크 `4,418 MiB` | 모델 로드 `0.14 s` (`0.1378 s`) + 추론 `9.85 s` (`9.8497 s`), 종료 후 `3,649 MiB` |
| **③ Inkling 단계 (`inkling`)** | `73.78 s` (`73.784 s`) | 피크 `31,175 MiB` | 1회 로드 `38.28 s` (`38.2818 s`) + 5장 추론 `23.32 s` (`23.3237 s`), 종료 후 `3,591 MiB` |
| **전체 파이프라인 합계** | **`88.27 s`** (`88.272 s`) | 잔여 컴퓨트 프로세스 0개 | YOLO와 Inkling은 동시 상주 불가 → 직렬 전환 |

---

## 10. 알려진 한계 및 모델·데이터 출처

### 모델 및 데이터 출처
- **YOLO11n (`yolo11n.pt`)**: Ultralytics YOLO11n 사전학습 가중치 (AGPL-3.0 / COCO 사전학습)
- **Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`)**: Thinking Machines Lab 오픈 가중치 (Apache-2.0)
- **샘플 주행영상 (`samples/driving_01.mp4`)**: `commaai/comma2k19` 공개 데이터셋 (MIT 라이선스)

### 핵심 주의사항 및 한계
- **사전학습 모델 사용**: 본 MVP는 자체 주행 데이터셋으로 파인튜닝하지 않은 사전학습 가중치(`YOLO11n`, `Inkling-2-Mini`)를 그대로 사용합니다.
- **데이터 정합성 검증 ≠ 탐지 정확도 100%**: 파이프라인의 스키마·시간·파일 정합성 100% 통과는 시스템 무결성 검증일 뿐, 객체 탐지·분류·설명이 100% 정확함을 뜻하지 않습니다.
  - 기준 영상(`20261201_230426_driving_01`)에서 **`car↔truck` 클래스 변동 ID 7개**(`#6, #25, #30, #36, #44, #67, #74`)가 양쪽 클래스에 중복 집계되어 클래스별 ID 출현 합계는 `129`이지만, **고유 추적 ID `122`는 트래커 기준 ID 수이며 물리적인 실제 차량 대수가 아닙니다**.
  - 5프레임 이하 짧은 트랙(`36개`) 파편화 및 원거리 소형 차량 미탐지가 발생할 수 있습니다.
  - Inkling 2 Mini는 이미지와 텍스트 bbox 좌표를 대조할 때 객체·번호 매핑 미세 오차(예: `kf_00`에서 이미 탐지된 좌측 빨간 차량 `#2 / track_id=5`를 누락 가능성으로 언급)가 발생할 수 있으므로 **AI 제안·참고 의견으로만 취급**해야 합니다.
  - 사람 검수의 **`‘검수 완료’`는 사람이 해당 프레임과 탐지 결과를 직접 확인했다는 뜻이며, Inkling 제안에 동의한다는 의미가 아닙니다**.
- **VRAM 여유 한계**: Inkling 2 Mini 구동 시 RTX 5090 피크가 `31,175 / 32,607 MiB`(여유 약 `1.4 GiB`)에 달하므로 다른 GPU 작업과 병행할 수 없습니다.
- **재현 검증 범위 구분 (현재 PC 검증 vs 클린 환경 미검증)**: 본 저장소의 통합 실행·웹 검수 검증은 현재 로컬 환경(Windows 11 + WSL2 Ubuntu 24.04 + RTX 5090, 기구축된 `~/.venvs/cctv-{web,yolo,inkling}`)에서 수행되었으며, 새 클린 PC·컨테이너에서 처음부터 재설치하는 절차(특히 `vllm` nightly 개발 빌드 및 CUDA 전용 인덱스)는 별도 검증하지 않았습니다(상세: [`docs/environment_repro.md`](docs/environment_repro.md)).

---

## 11. 레거시: 기존 CCTV ROI 침입 감지 (`intrusion.py`)

저장소에 포함된 기존 `intrusion.py`는 사용자가 첫 프레임에서 마우스로 다각형 ROI를 지정(`zone.json`)하고, 사람의 바운딩 박스 중심점이 영역 내에 진입하면 `snapshots/` 저장, `alerts.json` 기록, 레거시 Flask 대시보드(`templates/index.html`, 포트 `5000`), Discord Webhook 알림을 수행하는 별도 데모 스크립트입니다.

```bash
# 기존 레거시 침입 감지 실행 (신규 주행영상 검수 MVP와 독립)
python intrusion.py
```
