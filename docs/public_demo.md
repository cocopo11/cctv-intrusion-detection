# 공개 정적 웹 데모 구성 및 배포 가이드 (`docs/public_demo.md`)

이 문서는 로컬 RTX 5090에서 사전 분석한 실제 결과(`runs/drive_review/20261201_230426_driving_01/`)를 개인 경로·내부 로그·업로드 데이터 없이 정제해 정적 웹 데모(`demo/`)로 내보내고, GitHub Pages로 배포하는 구조와 검증 방법을 정리합니다.

---

## 1. 공개 정적 데모 vs 로컬 GPU 서비스 구분

| 구분 | 공개 정적 웹 데모 (GitHub Pages) | 로컬 GPU 웹 서비스 (`./scripts/run_mvp.sh`) |
| --- | --- | --- |
| **실행 환경** | 정적 HTML/CSS/JS + JSON/이미지/MP4 (서버·GPU 불필요) | Windows 11 + WSL2 + RTX 5090 + Flask + 별도 GPU 워커 |
| **분석 결과** | 사전 분석된 공개 샘플 1건(`20261201_230426_driving_01`, `comma2k19` MIT) | 사용자가 업로드한 MP4 영상 실시간 큐 등록 및 GPU 직렬 추론 |
| **새 영상 업로드·GPU 실행** | **미제공** (업로드 UI·작업 큐 없음) | **제공** (`POST /api/uploads`, `POST /api/jobs`, SQLite 큐 + 단일 GPU 워커) |
| **원본/검수 비교·BBox 강조·AI 의견** | **제공** (대표 프레임 5장, Canvas BBox 강조, Inkling 관찰·참고 의견) | **제공** |
| **사람 검수 상태·메모 저장** | 방문자 브라우저 `localStorage` 전용 저장·복원·초기화 (서버 미전송) | 서버 로컬 파일(`runs/user_reviews/<run_id>.json`) 영속 저장 |

---

## 2. 정제 내보내기 도구 (`tools/export_public_demo.py`)

원본 `runs/`와 `samples/`를 수정하지 않고 공개용 정적 파일만 `demo/` 아래로 내보냅니다.

```bash
python3 tools/export_public_demo.py \
  --run-dir runs/drive_review/20261201_230426_driving_01 \
  --video samples/driving_01.mp4 \
  --out demo
```

### 내보내기 선별 및 비공개 정보 차단 원칙
- **포함 항목**:
  - `demo/data/manifest.json`: 출처 실행 ID(`20261201_230426_driving_01`), 데모 데이터 형식 버전(`1.0`), 파이프라인 스키마 버전(`1.0`), `commaai/comma2k19` MIT 라이선스 정보.
  - `demo/data/run_detail.json`: 정제된 입력 메타·YOLO/Inkling 설정·5단계 실행 요약·처리 시간·GPU 실측값·추적 ID 통계(`122` vs `129`, `car↔truck` 변동 ID 7개, 짧은 트랙 36개).
  - `demo/data/keyframes.json`: 대표 프레임 5장의 탐지 목록과 Inkling 관찰/검수 참고 의견(상대 경로 `./media/keyframes/...`).
  - `demo/data/tracks.json`: 탐지 표의 변동 ID 배지 및 트랙 구간 표시용 요약(122개 트랙).
  - `demo/media/driving_01.mp4` (`commaai/comma2k19` MIT 30초 샘플, `.gitignore`의 `!demo/media/driving_01.mp4`로 단일 경로만 예외 추적) 및 대표 프레임 `raw`/`review` JPEG 10장.
- **차단·제외 항목**:
  - 사용자 업로드 영상(`runs/uploads/`), 개인 검수 메모(`runs/user_reviews/`), SQLite 작업 DB(`runs/jobs/`), 내부 실행 로그(`logs/*.log`), 전체 600프레임 `detections.json`, 로컬/사용자 절대 경로(`/mnt/...`, `/home/...`, `C:\...`, `D:\...`).
  - 내보내기 완료 직전 정규식 검사(`FORBIDDEN_EXPORT_RE`)로 금지 문자열이 1건이라도 발견되면 내보내기를 중단합니다.

---

## 3. 브라우저 `localStorage` 체험 기록 규칙

- **저장 키 형식**: `cctv_public_demo_review:v<데이터버전>:<run_id>:frame:<frame_index>`
  - 예: `cctv_public_demo_review:v1.0:20261201_230426_driving_01:frame:60`
- **저장 실패 처리**: `localStorage`가 비활성화되었거나 용량 초과(`QuotaExceededError`)로 쓰기에 실패하면 완료로 표시하지 않고 `data-save-state="error"` 오류를 표시하며, 입력창의 메모 내용을 보존합니다.
- **초기화 범위**: `체험 기록 초기화` 버튼은 현재 데모의 접두사(`cctv_public_demo_review:v<버전>:<run_id>:`)에 해당하는 키만 삭제하며 동일 도메인의 다른 키는 건드리지 않습니다.

---

## 4. GitHub Pages 배포 (`.github/workflows/deploy-pages.yml`)

- `main` 브랜치 푸시 또는 수동 실행(`workflow_dispatch`) 시 `demo/` 디렉터리만 정적 아티팩트로 업로드해 GitHub Pages에 배포합니다.
- CI 환경에 `runs/`, CUDA, 모델 가중치가 없어도 배포가 완료되도록 설계되었으며, 모든 리소스는 `./data/...`, `./media/...` 상대 경로를 사용해 저장소 하위 경로(`/cctv-intrusion-detection/`)에서 정상 동작합니다.

---

## 5. 로컬 정적 하위 경로 검증 방법

```bash
# 단위 테스트 (내보내기 정제·비허용 업로드 차단·원본 불변)
~/.venvs/cctv-web/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```
