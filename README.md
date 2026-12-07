# 주행영상 분석·검수 로컬 웹 서비스 (YOLO11n + Inkling 2 Mini)

기존 CCTV 침입 감지 저장소(`intrusion.py`)를 확장하여, **MP4 주행영상을 업로드하고 YOLO11n + ByteTrack 탐지·추적과 Inkling 2 Mini 멀티모달 분석을 별도 단일-GPU 워커에서 직렬 실행한 뒤, 로컬 웹 화면에서 원본·검수 이미지와 AI 참고 의견을 대조하고 사람 검수 상태·메모를 저장하는 주행영상 분석·검수 시스템**입니다.

> **공개 정적 웹 데모 (GitHub Pages)**: https://cocopo11.github.io/cctv-intrusion-detection/  
> *(사전 분석된 공개 샘플에서 **기본 모델 결과**와 **주행 특화 v2 결과**를 전환·비교 체험 · 서버/GPU 불필요 · 구성 안내: [`docs/public_demo.md`](docs/public_demo.md))*

### 핵심 문서 바로가기
- **시연 절차 및 화면 가이드**: [`docs/demo_guide.md`](docs/demo_guide.md)
- **YOLO11n 주행 파인튜닝 최종 평가 (`test_v2` 1,000장)**: [`docs/yolo_finetune_v2_final_eval.md`](docs/yolo_finetune_v2_final_eval.md) *(데이터 준비: [`yolo_finetune_prep.md`](docs/yolo_finetune_prep.md), v1 평가: [`yolo_finetune_final_eval.md`](docs/yolo_finetune_final_eval.md))*
- **로컬 모델 선택 통합 검증**: [`docs/yolo_model_selection_integration.md`](docs/yolo_model_selection_integration.md)
- **Inkling 출력 안정화·재시도·상태 집계**: [`docs/inkling_output_stabilization.md`](docs/inkling_output_stabilization.md)
- **실행 환경 재현 및 잠금 파일**: [`docs/environment_repro.md`](docs/environment_repro.md), `envs/*.lock.txt`

---

## 1. 빠른 시작 (로컬 GPU 서비스 실행)

단일 RTX 5090 (32 GiB) + WSL2 환경에서 웹 서버(모델 비로딩)와 별도 단일-GPU 워커를 원클릭으로 기동·종료할 수 있습니다.

```bash
cd <PROJECT_ROOT>

# 1) 사전 환경·포트·잠금 점검 (기동 없이 확인)
./scripts/run_mvp.sh --check-only

# 2) 웹 서버 + 별도 GPU 워커 함께 기동 (브라우저 접속: http://127.0.0.1:8765)
./scripts/run_mvp.sh

# 3) 안전 종료 (실행 터미널에서 Ctrl+C 또는 별도 터미널에서 실행)
./scripts/stop_mvp.sh
```

> **파인튜닝 v2 가중치 미포함 안내**: 용량 및 저장소 관리 정책상 학습된 가중치(`runs/yolo_finetune/train_v2_50ep_seed42/weights/best.pt`, `*.pt`)는 Git 저장소에 포함되지 않습니다. v2 가중치 파일이 없거나 SHA-256이 일치하지 않는 환경에서는 로컬 서비스가 다른 모델로 조용히 대체하지 않고 **‘주행 특화 v2 — 실험’ 모델에 사용 불가 사유(`WEIGHTS_MISSING` / `WEIGHTS_HASH_MISMATCH`)를 표시**하며, 기본 모델(`yolo11n.pt`)만 실행할 수 있습니다.

---

## 2. 주요 기능 및 공개 정적 데모 vs 로컬 GPU 서비스 구분

### 핵심 기능
- **MP4 업로드·디코딩 검증·SQLite 영속 작업 큐**: XHR 실측 업로드 진행률, `--probe-only` 디코딩 사전 검증, `idempotency_key` 중복 방지 및 중단 복구(`web/job_store.py`, `web/job_worker.py`).
- **로컬 YOLO 모델 선택 및 무결성 검증**: `기본 모델 (YOLO11n COCO)`을 기본값으로 유지하면서 로컬 실험 선택지로 `주행 특화 v2 — 실험 (BDD100K 5k)` 제공(`tools/yolo_model_registry.py`, `GET /api/models`). 등록된 `model_id`만 허용(임의 경로·URL 차단), SHA-256 사전·실행 직전 검증, COCO 80클래스(`bus=5, truck=7`) ↔ BDD100K 6클래스(`bus=4, truck=5`) 이름 기반 매핑 및 과거 실행 결과 호환.
- **Inkling 2 Mini 단일 로드 멀티모달 분석 및 출력 안정화**: 프로세스당 vLLM(NVFP4+MXFP8) 1회 로드, 간결한 단일 JSON 프롬프트·`max_new_tokens=768`·잘림/검증 실패 프레임에 한한 최대 1회 재시도(`896` 토큰, 잘린 JSON 임의 보정 금지), 일부 설명 최종 실패 시 `partial` 상태 일관 전파(`tools/inkling_frames_describe.py`, `tools/drive_review.py`).
- **원본/검수 비교·Canvas BBox 강조·사람 검수 기록**: 대표 프레임 5장, `<video>` 시점 이동, 원본+Canvas vs 검수 이미지 대조, 프레임별 사람 검수 상태 4종(`미검수`/`검수 완료`/`수정 필요`/`보류`) 및 메모 분리 저장(`runs/user_reviews/<run_id>.json`).
- **공개 정적 웹 데모 (GitHub Pages)**: 원본 `runs/`를 수정하지 않고 검증된 실제 GPU 산출물만 정제 내보내기(`tools/export_public_demo.py`)하여, 서버·GPU 없이 **기본 모델 결과**와 **주행 특화 v2 결과**를 동일 프레임 시점에서 전환·비교 체험.

### 공개 정적 웹 데모 vs 로컬 GPU 서비스 차이

| 구분 | 공개 정적 웹 데모 (GitHub Pages) | 로컬 GPU 웹 서비스 (`./scripts/run_mvp.sh`) |
| --- | --- | --- |
| **접속 주소** | https://cocopo11.github.io/cctv-intrusion-detection/ | `http://127.0.0.1:8765` |
| **제공 데이터** | 사전 분석된 공개 샘플(`driving_01.mp4`, `comma2k19` MIT)의 **기본 모델 vs 주행 특화 v2** 2종 결과 | 사용자가 업로드한 MP4 영상의 실시간 분석 결과 |
| **새 영상 업로드·실시간 GPU 실행** | **미제공** (정적 HTML/JS/JSON, 서버·작업 큐·로컬 API 호출 없음) | **제공** (MP4 디코딩 검증, 모델 선택, SQLite 큐, 단일 GPU 직렬 워커) |
| **모델 결과 전환·비교·BBox 강조·AI 의견** | **제공** (동일 `frame_index`·시점 유지 전환, Canvas BBox 강조, Inkling 참고 의견, 출처·한계 표시) | **제공** |
| **사람 검수 상태·메모 저장** | 방문자 브라우저 `localStorage`에 **결과·모델별 분리 저장**·복원·초기화 (서버 미전송) | 서버 로컬 파일(`runs/user_reviews/<run_id>.json`) 영속 저장 |

### 미구현 (범위 외 / 향후 과제)
- 바운딩박스(BBox) 좌표 직접 편집 및 웹 UI 프레임 단위 모델 재추론 트리거
- 다중 사용자·로그인·권한 인증 및 외부 공개 GPU 추론 서버 운영
- 실시간 RTSP 차량/CCTV 스트림 연동
- 대규모 프로덕션 데이터셋 학습 (현재 v2 실험 모델은 BDD100K 2018 6클래스 5,000장 연구용 부분집합 기반)

---

## 3. YOLO11n 주행 도메인 파인튜닝 실험 요약 (`test_v2` 1,000장 기준)

> **평가 범위 한정**: 아래 수치는 **BDD100K 2018 통합 라벨 기반 6클래스(`person, bicycle, car, motorcycle, bus, truck`) 층화 부분집합**(`train 5,000 / val 1,000 / test_v2 1,000`, GT `12,264`박스)에서의 단일 프레임 2D 객체 탐지 평가입니다. **공식 BDD100K Detection 2020 벤치마크와 동일하지 않으며, 다중 객체 추적(ByteTrack) 정확도나 Inkling VLM 장면 설명 정확도 개선으로 확대 해석하지 않습니다.**

학습 및 체크포인트 선택에 전혀 사용하지 않은 `test_v2` 1,000장에서 원본 사전학습 `yolo11n.pt`, v1(1,000장 학습, Epoch 38), v2(5,000장 학습, `AdamW lr0=0.001`, Epoch 49 `best.pt`)를 동일한 고정 평가 코드(`tools/eval_yolo_drive.py`)로 비교했습니다.

| 미사용 `test_v2` 1,000장 (GT 12,264) | `mAP50` | `mAP50-95` | `conf=0.4` Micro `P / R / F1` | `conf=0.4` Micro `TP / FP / FN` | `conf=0.4` Macro `P / R / F1` |
| --- | ---: | ---: | --- | --- | --- |
| 원본 `yolo11n.pt` (COCO 기본값) | `0.2937` | `0.1689` | `0.8721 / 0.2931 / 0.4388` | `3,595 / 527 / 8,669` | `0.7353 / 0.1962 / 0.2971` |
| 파인튜닝 v1 `best.pt` (`1,000`장) | `0.3262` | `0.1755` | `0.8375 / 0.4515 / 0.5867` | `5,537 / 1,074 / 6,727` | `0.6715 / 0.2476 / 0.3496` |
| **주행 특화 v2 `best.pt` (`5,000`장)** | **`0.4259`** | **`0.2396`** | **`0.8755 / 0.4938 / 0.6315`** | **`6,056 / 861 / 6,208`** | **`0.7718 / 0.3230 / 0.4483`** |

- **개선 수치 (`v2` vs 원본)**: `mAP50-95` **`0.1689 → 0.2396` (`+0.0707`)**, `mAP50` **`0.2937 → 0.4259` (`+0.1322`)**, `conf=0.4` Micro Recall **`0.2931 → 0.4938` (`+0.2007`)**, Micro F1 **`0.4388 → 0.6315` (`+0.1927`)**.
- **확인된 트레이드오프 및 잔여 한계**:
  - **오탐(FP) 절대량 증가**: `conf=0.4` 기준 전체 FP가 `527건 → 861건 (+334건)`, `car` FP가 `263건 → 631건 (+368건)`으로 증가했습니다(TP `+2,461건` 증가와의 트레이드오프).
  - **일부 클래스 Precision 하락**: `car` Precision `0.9205 → 0.8926 (-0.0279)`, `bicycle` Precision `0.9091 → 0.7164 (-0.1927)`로 원본 대비 낮아졌습니다.
  - **소형 이륜차 미탐지 한계**: `motorcycle`은 Recall `0.2543`으로 개선되었으나 여전히 `173`개 중 **`129`개(`74.6%`)를 미탐지**하며, `bicycle`도 `251`개 중 `203`개(`80.9%`)를 미탐지합니다.
  - **운영 정책**: 기본 서비스 모델은 `yolo11n.pt`로 유지하고, `v2`는 로컬 선택형 실험 모델(`yolo11n_drive_v2_exp`)로 제공합니다. *(상세 분석: [`docs/yolo_finetune_v2_final_eval.md`](docs/yolo_finetune_v2_final_eval.md))*

---

## 4. Inkling 2 Mini 출력 안정화 및 검증 범위 구분

초기 통합 검증에서 `v2` 실행의 `kf_04`(`frame=540`)가 장문 개별 나열 출력과 `max_new_tokens=512` 한도가 겹치며 `finish_reason="length"`로 잘리고 JSON 파싱에 실패하는 문제를 확인했습니다. 이를 해결하기 위해 간결한 단일 JSON 프롬프트, `max_new_tokens=768`, 잘림·검증 실패 프레임에 한한 최대 1회 재시도(`896` 토큰, 동일 로드 모델 재사용, 잘린 JSON 임의 보정 금지), 일부 설명 최종 실패 시 `partial` 상태 일관 전파를 적용했습니다.

- **실제 GPU 검증 (저장된 10개 대표 프레임 표본, 기본 5장 + v2 5장, YOLO 재실행 0회)**:
  - **최초 성공률 `10/10 (100%)`**, 재시도 발생 `0`건, 최종 실패 `0`건, 생성 토큰 합계 `2,679`토큰(프레임당 최대 `301`토큰).
  - 기존에 `512`토큰에서 잘렸던 `v2 kf_04`는 `266`토큰(`finish_reason="stop"`)으로 1차 시도에서 유효 JSON을 완결했습니다.
  - *한계*: 10개 표본의 100% 성공이 모든 영상·장면에서 출력 잘림이 완전히 없음을 보장하지는 않습니다.
- **의도적 오류 주입 검증 (실제 GPU 결과와 분리)**:
  - 잘린 원문을 주입한 단위 테스트(`tests/test_inkling_retry_and_status.py`) 및 별도 브라우저 UI 검증에서 **재시도 복구(`retry_recovered` + 1차 실패 이력 노출)**, **최종 실패(`failed_after_retry` + `partial` 작업·실행 상태 전파)**, **실패 프레임에서의 YOLO 조회 및 사람 검수 저장**을 별도 확인했습니다.
- **남은 내용 대조 오류 한계**:
  - 프롬프트에 `bbox_xyxy` 좌표 선대조 원칙을 추가한 이후에도, 실제 GPU 출력의 `kf_00`에서 이미 `#2`로 탐지된 좌측 빨간 차량을 `"목록에 대응하는 bbox가 없어 미탐지 의심"`으로 서술하는 **시각-좌표 내용 대조 오류가 기본·v2 모두에서 남아 있습니다**.
  - 즉, JSON 형식·길이 안정화는 파싱 성공률에 대한 개선이며 내용 정확도를 보장하지 않습니다. Inkling 출력은 항상 사람 검수용 참고 의견으로만 취급해야 합니다. *(상세: [`docs/inkling_output_stabilization.md`](docs/inkling_output_stabilization.md))*

---

## 5. 시스템 구조 및 구성 요소

```mermaid
flowchart LR
    Browser["브라우저 UI<br/>(review.html / review.js)"] -->|"GET 조회 / PUT 검수 /<br/>POST 업로드·작업"| Web["웹 서버 (web/review_server.py)<br/>~/.venvs/cctv-web · Flask · 모델 비로딩"]
    Web -->|"업로드 MP4 저장"| Uploads["runs/uploads/"]
    Web -->|"상태·메모 저장"| Reviews["runs/user_reviews/&lt;run_id&gt;.json"]
    Web -->|"작업 등록·조회"| DB[("SQLite 큐<br/>runs/jobs/jobs.sqlite3")]
    Worker["별도 GPU 워커 (web/job_worker.py)<br/>worker.lock · 직렬 1건 실행"] -->|"폴링·SHA-256 검증"| DB
    Worker -->|"서브프로세스 실행"| Pipeline["통합 파이프라인<br/>tools/drive_review.py"]
    Pipeline -->|"1) 탐지·추적 (기본 / v2 선택)"| YOLO["YOLO11n + ByteTrack<br/>~/.venvs/cctv-yolo"]
    Pipeline -->|"2) GPU 해제 후 멀티모달 분석"| Inkling["Inkling 2 Mini (vLLM NVFP4+MXFP8)<br/>~/.venvs/cctv-inkling"]
    YOLO --> RunDir["runs/drive_review/&lt;run_id&gt;/"]
    Inkling --> RunDir
    Web -->|"읽기 전용 조회·미디어 서빙"| RunDir
```

| 구성 요소 | 파일 / 환경 | 핵심 역할 |
| --- | --- | --- |
| **웹 서버** | `web/review_server.py`, `~/.venvs/cctv-web` | Flask 조회·검수·업로드·작업 큐·모델 목록 API. ML/GPU 패키지 미설치(`model_loaded: false`). |
| **모델 레지스트리** | `tools/yolo_model_registry.py` | 등록된 `model_id` 허용 목록, SHA-256 검증, COCO↔BDD6 이름 기반 클래스 매핑(stdlib 전용). |
| **SQLite 영속 작업 큐** | `web/job_store.py`, `runs/jobs/jobs.sqlite3` | WSL DrvFS 호환 `journal_mode=DELETE` SQLite 큐, `idempotency_key` 중복 방지, 실측 단계·중단 복구. |
| **별도 분석 워커** | `web/job_worker.py`, `worker.lock` | `fcntl.flock` 기반 단일 GPU 직렬 실행, 실행 직전 가중치 SHA-256 재검증. |
| **YOLO11n 탐지·추적** | `tools/yolo_video_detect.py`, `~/.venvs/cctv-yolo` | 선택된 YOLO11n 가중치 + ByteTrack 탐지·추적 및 대표 프레임 5장 추출. |
| **Inkling 2 Mini 분석** | `tools/inkling_frames_describe.py`, `~/.venvs/cctv-inkling` | 로컬 vLLM 1회 로드, 간결 JSON 생성, 실패 프레임 최대 1회 재시도, 시도별 이력 기록. |

---

## 6. 데이터 준비·학습·평가·실행 재현 명령

가상환경(`~/.venvs/cctv-web`, `~/.venvs/cctv-yolo`, `~/.venvs/cctv-inkling`) 설치 및 잠금 파일은 [`docs/environment_repro.md`](docs/environment_repro.md)와 `envs/*.lock.txt`를 참고하세요.

```bash
cd <PROJECT_ROOT>

# 1) 공개 주행영상 샘플 준비 (commaai/comma2k19 MIT -> samples/driving_01.mp4)
~/.venvs/cctv-yolo/bin/python tools/prepare_driving_sample.py

# 2) BDD100K 2018 6클래스 부분집합 준비 (v1 1k -> v2 5k/1k/1k, ~/datasets/에 생성)
~/.venvs/cctv-yolo/bin/python tools/prepare_bdd100k_yolo.py
~/.venvs/cctv-yolo/bin/python tools/prepare_bdd100k_yolo_v2.py

# 3) YOLO11n 주행 파인튜닝 v2 학습 (5,000장, 50에포크, AdamW lr0=0.001, seed=42)
~/.venvs/cctv-yolo/bin/python tools/train_yolo_drive.py \
  --data configs/yolo_finetune/bdd100k_6cls_v2.yaml \
  --weights yolo11n.pt --name train_v2_50ep_seed42 \
  --epochs 50 --batch 16 --imgsz 640 --seed 42 \
  --optimizer AdamW --lr0 0.001

# 4) 고정 기준 최종 평가 (원본 / v1 / v2 -> test_v2 1,000장 비교)
~/.venvs/cctv-yolo/bin/python tools/compare_yolo_v2_final.py --freeze-only
~/.venvs/cctv-yolo/bin/python tools/eval_yolo_drive.py --weights yolo11n.pt --dataset-root ~/datasets/bdd100k_yolo_v2_test_view --split test --allow-final-test --manifest runs/yolo_finetune/eval_final_test_v2/manifest_test_v2_alias.json --out runs/yolo_finetune/eval_final_test_v2/test_v2_1000_pretrained.json
~/.venvs/cctv-yolo/bin/python tools/eval_yolo_drive.py --weights runs/yolo_finetune/train_v2_50ep_seed42/weights/best.pt --dataset-root ~/datasets/bdd100k_yolo_v2_test_view --split test --allow-final-test --manifest runs/yolo_finetune/eval_final_test_v2/manifest_test_v2_alias.json --out runs/yolo_finetune/eval_final_test_v2/test_v2_1000_v2_best.json
~/.venvs/cctv-yolo/bin/python tools/compare_yolo_v2_final.py

# 5) 로컬 웹 서비스 실행 또는 CLI 단독 파이프라인 실행
./scripts/run_mvp.sh
python3 tools/drive_review.py --video samples/driving_01.mp4

# 6) 자동화 테스트 실행
~/.venvs/cctv-web/bin/python -m unittest discover -s tests -p 'test_*.py' -v
~/.venvs/cctv-yolo/bin/python -m unittest tests/test_yolo_eval.py -v
```

---

## 7. 업로드 제한, 분석 설정 및 저장 위치

| 구분 | 기본값 / 제한 | 비고 |
| --- | --- | --- |
| **업로드 형식·크기·길이** | `.mp4` 전용 · 최대 `200 MB` · 최대 `180초` | 크기 초과 시 `413` 즉시 중단, `--probe-only` 디코딩 실패 시 `400` 거부 |
| **YOLO 모델 선택** | 기본값 `yolo11n_coco_default`, 실험 선택 `yolo11n_drive_v2_exp` | 등록된 `model_id`만 허용, SHA-256 누락·불일치 시 사용 불가 표시(대체 금지) |
| **YOLO 기본 설정** | `classes=person,bicycle,car,motorcycle,bus,truck`, `conf=0.4`, `iou=0.5`, `imgsz=640`, `max_keyframes=5` | UI에서 모델·`classes`·`conf`·`max_keyframes`·`skip_inkling` 조정 가능 |
| **Inkling 기본 설정** | `thinkingmachines/Inkling-2-Mini`, `max_model_len=4096`, `gpu_memory_utilization=0.86`, `max_new_tokens=768` (재시도 최대 1회 `896`), `reasoning_effort=none`, `temperature=0.2` | NVFP4+MXFP8 네이티브 실행(vLLM), 일부 설명 최종 실패 시 `partial` 상태 집계 |

`runs/`, `datasets/`, `*.pt`는 `.gitignore`로 Git 추적에서 제외됩니다.
- `runs/uploads/`: 업로드 MP4 (`<upload_id>_<filename>`)
- `runs/jobs/jobs.sqlite3`: SQLite 영속 작업 큐 DB 및 작업 로그
- `runs/drive_review/<run_id>/`: 분석 원본 아티팩트 (`summary.json`, `detections.json`, `keyframes.json`, `keyframes/`, `inkling/`, `logs/`)
- `runs/user_reviews/<run_id>.json`: 프레임별 사람 검수 상태·메모(분석 원본과 분리 저장)

---

## 8. 모델·데이터 출처 및 알려진 한계

### 모델 및 데이터 출처
- **YOLO11n 기본 모델 (`yolo11n.pt`)**: Ultralytics YOLO11n 사전학습 가중치 (AGPL-3.0 / COCO 사전학습, 기본값)
- **주행 특화 v2 실험 모델 (`yolo11n_drive_v2_exp`)**: BDD100K 2018 통합 라벨 6클래스 5,000장 부분집합 파인튜닝 로컬 가중치(저장소 미포함)
- **Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`)**: Thinking Machines Lab 오픈 가중치 (Apache-2.0)
- **샘플 주행영상 (`samples/driving_01.mp4`)**: `commaai/comma2k19` 공개 데이터셋 (MIT 라이선스)

### 핵심 주의사항 및 한계
- **데이터 정합성 검증 ≠ 탐지·추적·설명 정확도 100%**: 파이프라인 정합성 통과는 시스템 무결성 검증일 뿐, 객체 탐지·분류·추적·설명이 100% 정확함을 뜻하지 않습니다.
- **추적 ID 통계 해석**: 기준 영상(`driving_01.mp4`)에는 정답 추적 ID(GT)가 없으며, 고유 추적 ID 수(기본 `122` / v2 `184`)는 트래커 출력 기준 관측치일 뿐 물리적 차량 대수나 IDF1/HOTA 정확도가 아닙니다.
- **Inkling 내용 대조 오류**: 파싱이 성공해도 이미지와 텍스트 bbox 좌표 대조 오류(예: `kf_00` 좌측 빨간 차량)가 발생할 수 있으므로 AI 참고 의견으로만 취급해야 하며, 사람 검수의 **`‘검수 완료’`는 사람이 직접 확인했다는 뜻이지 Inkling 제안 동의가 아닙니다**.
- **VRAM 여유 및 재현 환경 범위**: Inkling 2 Mini 구동 시 RTX 5090 피크가 `~30.3~31.2 / 32.6 GiB`에 달하므로 다른 GPU 작업과 병행할 수 없습니다. 클린 PC·컨테이너에서의 최초 재설치(특히 `vllm` nightly 빌드)는 별도 검증하지 않았습니다.

---

## 9. 레거시: 기존 CCTV ROI 침입 감지 (`intrusion.py`)

저장소에 포함된 기존 `intrusion.py`는 첫 프레임에서 마우스로 다각형 ROI를 지정(`zone.json`)하고, 사람의 바운딩 박스 중심점이 영역 내에 진입하면 `snapshots/` 저장, `alerts.json` 기록, 레거시 Flask 대시보드(`templates/index.html`, 포트 `5000`), Discord Webhook 알림을 수행하는 독립 데모 스크립트입니다.

```bash
python intrusion.py
```
