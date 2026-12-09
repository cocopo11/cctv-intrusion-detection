# 공개 정적 데모 사용법

같은 30초 주행 영상에서 기본 모델과 주행 특화 v2·v3의 탐지 결과를 비교합니다. 서버나 GPU 없이 브라우저에서 사용할 수 있습니다. [GitHub Pages 데모 열기](https://cocopo11.github.io/cctv-intrusion-detection/)

1. 대표 프레임을 선택하고 원본 이미지의 탐지 박스와 검수 이미지를 대조합니다. 영상과 원본 JPEG는 세 모델이 공유합니다.
2. 모델을 전환하면 선택한 프레임 번호와 영상 재생 시점이 유지됩니다. 탐지 목록, 추적 ID, 박스 이미지와 Inkling 설명은 선택한 모델의 결과입니다.
3. 60번 프레임에서 왼쪽 빨간 승용차의 박스를 확인해 보세요. 세 모델 모두 박스를 그렸지만 Inkling은 대응하는 박스가 없다고 서술했습니다. 설명 원문은 그대로 표시되며 사람 검수 시 참고할 수 있습니다. 첫 파싱 성공, 재시도 복구, 재시도 후 실패는 각각 출력 처리 상태입니다.

## 모델과 실행 시간

| 선택 | 공개 실행 ID | 출처 및 시간 |
| --- | --- | --- |
| 기본 모델 (YOLO11n COCO) | `demo_default_coco` | 탐지 결과와 같은 입력으로 재생성한 설명을 결합. `combined_verified`, `total_s=null` |
| 주행 특화 v2 — 실험 | `demo_drive_v2_exp` | 기본 모델과 같은 방식으로 결합. `combined_verified`, `total_s=null` |
| 주행 특화 v3 — 실험 | `demo_drive_v3_exp` | 단일 실행. YOLO 시작부터 Inkling 종료까지 61.227초 (각 프로세스 11.540초, 48.969초) |

상세 화면에는 모델 ID·버전·전체 가중치 SHA-256과 단계별 실측치가 표시됩니다. 성능 표는 BDD100K 2018 6클래스 정지 이미지 `test_v3` 2,000장(GT 24,813개)에서 얻은 결과입니다. v3는 v2보다 전체 FP가 261개 줄었고 motorcycle FN은 9개 늘었습니다. [평가 조건 및 한계](yolo_finetune_v3_final_eval.md)

## 브라우저 검수 기록

상태와 메모는 현재 브라우저의 `localStorage`에만 저장됩니다. 키 형식은 `cctv_public_demo_review:v2.0:<run_id>:frame:<frame_index>`입니다. 현재 모델 기록 초기화는 해당 모델의 대표 프레임 키만 지웁니다. 다른 모델이나 예전 버전의 기록은 계속 사용할 수 있습니다.

## 번들 재생성 및 확인

검증된 실행이 있는 로컬 환경에서 다음 명령을 실행합니다.

```bash
~/.venvs/cctv-web/bin/python tools/export_public_demo.py
python3 -m http.server 8000 --directory demo
```

입력은 MIT 라이선스의 `samples/driving_01.mp4` 한 개입니다. 영상 SHA-256, 프레임 60·180·300·420·540의 원본 JPEG, 모델별 검수 JPEG와 JSON을 검증합니다. 임시 디렉터리에서 공개 데이터를 구성한 뒤 기존 결과를 `runs/web/demo_export_backups/`에 보관하고 교체합니다. BDD100K 영상·이미지, 가중치, 사용자 메모는 배포 대상에서 제외합니다. [샘플 출처와 라이선스](driving_sample.md)

`demo/data/manifest.json`에서 세 결과의 상대 경로를 확인할 수 있습니다. 모델별 JSON은 `data/runs/<run_id>/`, 검수 이미지는 `media/keyframes/<run_id>/review/`에 있습니다. Pages 워크플로는 세 결과와 미디어를 확인하고 `demo/`만 배포합니다. 저장소 하위 경로에서도 모든 데이터와 미디어를 상대 경로로 읽습니다.
