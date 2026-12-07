# 공개 정적 웹 데모 구성 및 배포 가이드 (`docs/public_demo.md`)

이 문서는 로컬 RTX 5090에서 사전 분석한 실제 GPU 산출물을 개인 경로·내부 로그·업로드 데이터·사용자 검수 메모 없이 정제해 정적 웹 데모(`demo/`)로 내보내고, GitHub Pages로 배포하는 구조와 검증 방법을 정리합니다.

---

## 1. 공개 정적 데모 vs 로컬 GPU 서비스 구분

| 구분 | 공개 정적 웹 데모 (GitHub Pages) | 로컬 GPU 웹 서비스 (`./scripts/run_mvp.sh`) |
| --- | --- | --- |
| **실행 환경** | 정적 HTML/CSS/JS + JSON/이미지/MP4 (서버·GPU 불필요) | Windows 11 + WSL2 + RTX 5090 + Flask + 별도 GPU 워커 |
| **제공 결과** | 공개 샘플(`driving_01.mp4`, `comma2k19` MIT)의 **기본 모델(YOLO11n COCO)** vs **주행 특화 v2(BDD100K 5k)** 2종 비교 | 사용자가 업로드한 MP4 영상 실시간 큐 등록 및 GPU 직렬 추론 |
| **새 영상 업로드·GPU 실행** | **미제공** (업로드 UI·작업 큐·로컬 API 호출 없음) | **제공** (`POST /api/uploads`, `POST /api/jobs`, SQLite 큐 + 단일 GPU 워커) |
| **모델 전환·원본/검수 비교·BBox 강조·AI 의견** | **제공** (동일 `frame_index`·시점 유지 전환, Canvas BBox 강조, Inkling 관찰·참고 의견) | **제공** |
| **사람 검수 상태·메모 저장** | 방문자 브라우저 `localStorage`에 **결과·모델별 분리 저장**·복원·초기화 (서버 미전송) | 서버 로컬 파일(`runs/user_reviews/<run_id>.json`) 영속 저장 |

---

## 2. 정제 내보내기 도구 (`tools/export_public_demo.py`)

원본 `runs/`와 `samples/`를 수정하지 않고, 검증된 실제 GPU 실행 산출물만 정제하여 `demo/` 아래로 내보냅니다. 오류 주입 데이터(`synthetic_fault_injection=true`), 사용자 검수 기록(`runs/user_reviews/`), 업로드 영상(`runs/uploads/`), 로그 파일은 내보내기 단계에서 차단됩니다.

```bash
# 기본 2모델 비교 공개 데모 내보내기 (기본 모델 + 주행 특화 v2)
python3 tools/export_public_demo.py

# 단일 실행 내보내기 (하위 호환)
python3 tools/export_public_demo.py \
  --run-dir runs/drive_review/20261201_230426_driving_01 \
  --video samples/driving_01.mp4 \
  --out demo
```

### 2모델 비교 데모 데이터 구조 (`demo_format_version: "2.0"`)
- **공유 미디어 (중복 최소화)**:
  - `demo/media/driving_01.mp4` (`commaai/comma2k19` MIT 30초 샘플, `.gitignore`의 `!demo/media/driving_01.mp4`로 단일 경로만 예외 추적)
  - `demo/media/keyframes/raw/kf_00_f000060.jpg` ~ `kf_04_f000540.jpg` (두 모델 실행의 원본 프레임 SHA-256 일치를 검증한 뒤 5장 1회 공유)
- **모델별 분리 미디어 및 JSON**:
  - `demo/data/manifest.json`: 2개 모델 항목(`demo_default_coco`, `demo_drive_v2_exp`), 출처·결합 이력(`provenance`), 파인튜닝 연구용 부분집합 요약(`finetune_benchmark_summary`) 및 알려진 한계.
  - `demo/data/runs/<demo_run_id>/run_detail.json`: 모델 메타·설정·단계별 실측치·추적 ID 통계·결합 출처(`provenance`).
  - `demo/data/runs/<demo_run_id>/keyframes.json`: 대표 프레임 5장(동일 `frame_index` `60, 180, 300, 420, 540`)의 탐지 목록과 Inkling 관찰·검수 참고 의견.
  - `demo/data/runs/<demo_run_id>/tracks.json`: 모델별 트랙 구간 및 다중 클래스 변동 ID 요약.
  - `demo/media/keyframes/<demo_run_id>/review/kf_*.jpg`: 각 모델의 BBox가 렌더링된 검수 이미지 5장씩.

### 결합 산출물 출처 표기 및 정합성 검증 원칙
- 공개 데모의 각 모델 결과는 **실제 GPU YOLO 탐지·추적 산출물**과 **동일 입력 이미지·탐지 목록으로 출력 안정화 설정(`max_new_tokens=768`, 최대 1회 재시도)에서 재생성한 실제 GPU Inkling 설명 산출물**을 정합성 검증 후 결합했습니다.
- 내보내기 시 `keyframes.json`·`detections.json`·원본 키프레임 JPEG의 SHA-256 일치와 프레임별 탐지 건수 일치를 자동 검증합니다.
- 서로 다른 실행의 산출물을 결합했으므로 **전체 파이프라인을 1회 연속 실행한 합산 소요 시간(`total_s`)을 임의로 만들어 넣지 않고 `null`로 두며**, 각 단계(`yolo`, `inkling`)의 출처 실행 ID와 개별 실측치만 기록합니다.
- 내보내기 완료 직전 정규식 검사(`FORBIDDEN_EXPORT_RE`)로 개인 절대 경로(`/mnt/...`, `/home/...`, `C:\...`, `D:\...`), 사용자명, 로그, SQLite DB, 사용자 검수 경로, `localhost`/`127.0.0.1` 문자열이 1건이라도 발견되면 즉시 중단합니다.

---

## 3. 브라우저 `localStorage` 체험 기록 규칙

- **저장 키 형식**: `cctv_public_demo_review:v<데이터버전>:<demo_run_id>:frame:<frame_index>`
  - 기본 모델 예: `cctv_public_demo_review:v2.0:demo_default_coco:frame:60`
  - 주행 특화 v2 예: `cctv_public_demo_review:v2.0:demo_drive_v2_exp:frame:60`
- **모델별 분리 및 기존 기록 보존**: `체험 기록 초기화` 버튼은 현재 선택된 모델(`demo_run_id`)의 접두사 키만 삭제하며, 다른 모델의 검수 기록이나 기존 `v1.0`·무관한 `localStorage` 키는 삭제하지 않습니다.
- **저장 실패 처리**: `localStorage` 비활성화 또는 용량 초과 시 완료로 표시하지 않고 `data-save-state="error"` 오류를 표시하며 입력창의 메모 내용을 보존합니다.

---

## 4. GitHub Pages 배포 (`.github/workflows/deploy-pages.yml`)

- `main` 브랜치 푸시 또는 수동 실행(`workflow_dispatch`) 시 `demo/` 디렉터리만 정적 아티팩트로 업로드해 GitHub Pages에 배포합니다.
- 모든 리소스는 `./data/...`, `./media/...` 상대 경로만 사용하므로 GitHub Pages 저장소 하위 경로(`/cctv-intrusion-detection/`)에서도 영상·이미지·JSON이 정상 로드되며, `localhost`나 로컬 API 요청을 발생시키지 않습니다.
