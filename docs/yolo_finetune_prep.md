# YOLO11n 주행영상 파인튜닝 준비 가이드 (`docs/yolo_finetune_prep.md`)

이 문서는 기존 서비스 환경(`~/.venvs/cctv-yolo`, `yolo11n.pt`)을 보존한 채, **BDD100K 공식 주행영상 객체 탐지 데이터셋**을 확보·검증하고, COCO 사전학습 모델과 파인튜닝 모델을 공정하게 비교하는 평가 도구 및 RTX 5090 짧은 2에포크 학습 스모크 테스트 결과를 정리합니다.

---

## 1. 검증된 실행 환경 (기존 YOLO 전용 venv 보존)

기존 서비스 환경의 패키지를 업그레이드하거나 수정하지 않고 `~/.venvs/cctv-yolo/bin/python`을 그대로 사용했습니다.

| 항목 | 실측 값 |
| --- | --- |
| **Python** | `3.13.13` (`~/.venvs/cctv-yolo/bin/python`) |
| **PyTorch / CUDA / cuDNN** | `2.14.1+cu130` / CUDA `13.0` / cuDNN `92400` (`9.24.0.43`) |
| **Ultralytics / OpenCV** | `ultralytics==8.4.224` / `opencv-python-headless==5.1.0.95` |
| **GPU / 디스크 여유** | `NVIDIA GeForce RTX 5090` (`32,607 MiB`) · 로컬 WSL 스토리지 `847 GiB` 여유 · 작업 드라이브 `2.4 TiB` 여유 |

---

## 2. 데이터셋 확보·이용조건·용량 및 대안

### 2-1. BDD100K 공식 출처 및 이용 조건
- **공식 서버**: `http://bdd1.ist.berkeley.edu/bdd100k/` (UC Berkeley IST 공식 호스트 `128.32.162.150`; 기존 `bdd-data.berkeley.edu` SSL 불일치 및 `dl.cv.ethz.ch`·`doc.bdd100k.com` DNS 종료 확인)
- **이용 조건 (`LICENSE.txt`, The Regents of the University of California / BAIR Open Research Commons)**:
  - 교육·연구·비영리 목적에 한해 **로그인·별도 서명 계약·수수료 없이 사용·복제·수정·배포 허용**(저작권 및 면책 고지 유지 조건).
  - 상업적 이용은 BDD/BAIR Commons 회원 자격 또는 UC Berkeley OTL(`otl@berkeley.edu`) 별도 라이선스가 필요합니다.
- **실제 다운로드 용량 및 HTTP Range 최적화**:
  - `bdd100k_labels.zip`: **`180.85 MiB`** (`189,638,612` bytes, `SHA-256: 7f1f9043c70a6ff0788a323cfb914aeced109a37b7150740d670a347c881394a`, `MD5: 2d0165fd89b11025206e21a25ae1089d`, 내부 경로 `100k/train/<stem>.json` 70,000 + `100k/val/<stem>.json` 10,000 + `100k/test/<stem>.json` 20,000)
  - **릴리스 버전 판별 (BDD100K 2018 통합 라벨 릴리스)**: ZIP 내부 항목 타임스탬프(`2018-03-12` 79,871건, `2018-03-13` `test` 20,000건, `2018-04-04` 129건) 및 이미지별 통합 스키마(`frames[0].objects` 내 `box2d` + `poly2d` `area/*`·`lane/*`, 2018 10클래스 체계)를 근거로 **2018 통합 라벨 릴리스**로 확인했습니다. *(HTTP 인덱스 표기 `06-Feb-2025`는 서버 재호스팅·복사 mtime으로 추정됩니다.)* 따라서 본 프로젝트의 모든 정량 결과는 **BDD100K 2018 통합 라벨 릴리스 기반 6클래스 소규모 층화 부분집합 평가**로 명시하며, 공식 Detection 2020(`det_20`) 벤치마크와 동일하다고 표현하지 않습니다.
  - `bdd100k_images_100k.zip`: 전체 아카이브 **`5,406.45 MiB` (`5.28 GiB`)** (`bdd100k_images_10k.zip`은 `1,052.66 MiB`)
  - 서버가 `Accept-Ranges: bytes`를 지원하므로, 5.28 GiB 전체를 내려받지 않고 ZIP Central Directory(`9.97 MiB`)와 선정된 1,500장의 JPEG(`83.86 MiB`)만 정밀 추출하여 **실제 총 다운로드 `274.68 MiB`**(`~/datasets/bdd100k/` 저장소 외부 캐시)로 준비했습니다.
  - *(서버 주의점: `bdd100k_det_20_labels.zip` `220.49 MiB`는 서버에 test JPG 2,000장으로 잘못 패키징되어 있어 사용하지 않았고, `10k/train`은 `100k/val`과 454장이 겹치므로 공식 `100k` 3분할만 사용했습니다.)*
- **검증 가능한 공식 대안(접근 장애 시)**:
  - **Argoverse-HD** (`CC BY-NC-SA 4.0`, 54,446 프레임, `person/bicycle/car/motorcycle/bus/truck` 6종 포함)
  - **KITTI 2D Object Detection** (`CC BY-NC-SA 3.0`, 7,481장, 다만 클래스 체계가 `Car/Van/Truck/Pedestrian/Cyclist`로 일부 상이)

---

## 3. 데이터 분할·중복 차단·클래스 대응 및 라벨 검증

### 3-1. 분할 조정 사유 (`1,000 / 200 / 200` → `1,000 / 250 / 250`, `seed=42`)
- **공식 3분할 엄수**: `train` ⊂ `100k/train`, `val` ⊂ `100k/val`, `test`(최종 평가 전용) ⊂ `100k/test`.
- **조정 사유**: BDD100K의 희소 클래스(`motor` 약 3.5%, `bike` 약 6%, `bus` 약 12%)는 단순 무작위 200장 추출 시 `motorcycle`이 5~6건에 불과해 클래스별 mAP 및 `conf=0.4` Precision/Recall 분산이 지나치게 큽니다. 따라서 검증·최종 평가를 각각 250장으로 늘리고 고정 시드(`seed=42`)로 희소 클래스 최소 포함 할당량(`val`/`test` 각 `motor≥30`, `bike≥35`, `bus≥35`, `truck≥40`, `person≥50` 이미지)과 실제 배경 도로 프레임 4%(`train` 40장, `val` 10장, `test` 10장)를 포함했습니다.
- **시퀀스·중복 차단 결과**:
  - 공식 분할 간 겹치는 `<prefix8>` 1개(`fe189115`)를 원천 제외하고, 전체 1,500장에서 `<prefix8>`당 최대 1장만 선택해 **동일 영상·주행 구간 교차 오염 0건**을 보장했습니다.
  - 전체 1,500장 기준 고유 stem `1,500` / 고유 `prefix8` `1,500` / 고유 `SHA-256` `1,500` / 고유 `dHash64` `1,500` (**중복 0건**).
  - 기존 `comma2k19` 샘플(`samples/driving_01.mp4`)의 YOLO 추론 결과는 정답 라벨로 절대 사용하지 않습니다.

### 3-2. 클래스 대응 및 `rider` 처리 기준

| 서비스 대상 클래스 (`id`) | COCO ID (`yolo11n.pt`) | BDD100K 카테고리 | 처리 기준 |
| --- | ---: | --- | --- |
| `person` (`0`) | `0` | `person` | 1:1 매핑 (보행자) |
| `bicycle` (`1`) | `1` | `bike` | 1:1 매핑 (자전거 객체) |
| `car` (`2`) | `2` | `car` | 1:1 매핑 |
| `motorcycle` (`3`) | `3` | `motor` | 1:1 매핑 (오토바이 객체) |
| `bus` (`4`) | `5` | `bus` | 1:1 매핑 |
| `truck` (`5`) | `7` | `truck` | 1:1 매핑 |
| *(제외·진단 보존)* | - | `rider` | **임의 병합 금지**(`person`·이륜차에 합치지 않고 YOLO 학습 라벨에서 제외). COCO `person`과의 정의 차이를 정량 확인하도록 `manifest_seed42.json`에 원본 좌표를 별도 보존 |
| *(제외)* | - | `train`, `traffic light`, `traffic sign`, `poly2d` | 기존 서비스 6종 대상 외 카테고리이므로 제외 |

### 3-3. 분할별 클래스 분포 및 라벨 전수 검증 결과 (`runs/yolo_finetune/data_prep/validation_report.json`)

| 분할 | 이미지(배경) | 총 박스 | `person` | `bicycle` | `car` | `motorcycle` | `bus` | `truck` | 제외 `rider` | 손상/누락/범위오류 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | `1,000` (`40`) | `12,471` | `1,566` | `215` | `9,941` | `136` | `176` | `437` | `168` | `0 / 0 / 0` |
| `val` | `250` (`10`) | `3,173` | `376` | `50` | `2,543` | `41` | `41` | `122` | `39` | `0 / 0 / 0` |
| `test` | `250` (`10`) | `3,071` | `391` | `57` | `2,444` | `43` | `40` | `96` | `48` | `0 / 0 / 0` |

- 전수 검사: 해상도 전체 `1280×720`, 손상 이미지 `0`건, 누락/고아 라벨 `0`건, 잘못된 클래스 번호 `0`건, 정규화 범위 이탈 `0`건, 1px 미만 퇴화 박스 제거(`train 3`, `val 1`, `test 1`건).
- 변환된 YOLO `.txt` 좌표를 역변환해 그린 시각 확인 시트: `runs/yolo_finetune/data_prep/label_preview/{train,val,test}_grid.jpg` 및 분할별 6장.
- 재현용 고정 파일 목록: `configs/yolo_finetune/splits/seed42_{train,val,test}.txt`, `configs/yolo_finetune/bdd100k_6cls_s15.yaml`.

---

## 4. 공정 평가 도구 (`tools/eval_yolo_drive.py`) 및 단위 테스트

- **이름 기반 클래스 ID 자동 매핑**: `model.names`를 읽어 80클래스 COCO `yolo11n.pt`(`bus=5→4`, `truck=7→5`)와 6클래스 파인튜닝 체크포인트(`0..5→0..5`)를 동일한 6개 대상 클래스(`0..5`)로 자동 대응하고, 추론 시 `classes` 필터로 비대상 클래스를 제외합니다.
- **표준 mAP vs 운영 설정(`conf=0.4`) 분리**:
  - `standard_map`: `conf=0.001`, NMS `iou=0.6`, `max_det=300`, `IoU=0.50:0.95:0.05` 10단계 기준 `mAP50`, `mAP50-95` 산출. AP 적분은 COCO / Ultralytics 공식 `compute_ap`와 동일한 **101-point 스텝 포락선(`mpre[1 + np.searchsorted(recall, x)].mean()`)**을 사용합니다.
  - `operational_conf_0_4`: 운영 기본값 `conf=0.4`, NMS `iou=0.5`, 매칭 `IoU=0.5` 기준 전체(micro/macro) 및 클래스별 `TP/FP/FN/Precision/Recall/F1` 산출 + `person` FP 중 미매핑 `rider`와 겹치는 건수(`person_fp_matching_unmapped_rider`) 진단 기록(FP 차감 금지).
- **최종 평가 분할 보호**: `--split test`는 `--allow-final-test` 플래그 없이 실행을 차단해 학습 설정·체크포인트 선택에 최종 평가 데이터가 쓰이지 않게 강제합니다.
- **단위 테스트 (`tests/test_yolo_eval.py`)**: 5/5 통과 — COCO 80클래스 vs 6클래스 vs 셔플된 클래스 ID 불변성, `--split test` 가드레일, 그리고 중복 예측·미탐지(`max_recall < 1.0`)·부분 IoU(~0.68)·다중 클래스 시나리오에서 Ultralytics 공식 `_match_iou` 및 `ap_per_class`와 `1e-6` 이내 일치를 교차 검증합니다.

---

## 5. RTX 5090 2에포크 학습 스모크 테스트 및 `val` 평가 검증

> **주의**: 아래 2에포크 결과는 학습 파이프라인·손실·검증·체크포인트 저장·재로드 추론·평가 도구 연동을 확인하기 위한 **짧은 스모크 테스트**이며, **최종 정확도나 성능 개선을 의미하지 않습니다**(Ultralytics 기본 `warmup_epochs=3.0` 구간).

- **학습 설정**: `yolo11n.pt` 시드(원본 SHA-256 불변 확인), `epochs=2`, `imgsz=640`, `batch=16`, `workers=4`, `seed=42`, `device=0`, 출력 `runs/yolo_finetune/smoke_2ep_seed42/`
- **에포크별 손실 추이**:
  - Epoch 1: `train_box=1.71121`, `train_cls=1.39023`, `train_dfl=1.17079` / `val_box=1.7855`, `val_cls=1.60334` (`time=13.29 s`)
  - Epoch 2: `train_box=1.66013`, `train_cls=1.18852`, `train_dfl=1.12512` / `val_box=1.5644`, `val_cls=1.20509` (`누적 time=17.28 s`, 순수 에포크 2 구간 `~3.98 s`)
- **체크포인트 및 재로드 추론**: `weights/best.pt`, `weights/last.pt` (`5,478,298` bytes) 저장 완료, `best.pt` 재로드 후 `val` 3장 추론(`0.179 s`) 정상 확인.
- **소요 시간 및 GPU 메모리 (RTX 5090)**:
  - 총 소요 시간(AMP 체크·캐시·플롯·검증 포함): **`41.791 s`**
  - `nvidia-smi` VRAM: 기준선 **`2,379 MiB`** → 피크 **`5,474 MiB`** (`+3,095 MiB`, `32,607 MiB` 중 여유 >27 GiB), PyTorch max allocated `2,186.65 MiB` / reserved `2,532.00 MiB`.

### `val` 분할(250장) 평가 도구 실전 검증 결과 (`test` 250장은 미사용 보존)

> 참고: 아래 사전학습 `yolo11n.pt` 기준선은 COCO / Ultralytics 101-point 스텝 포락선으로 보정된 최종 수치입니다(`runs/yolo_finetune/eval/val_v2_pretrained_yolo11n.json`). 50에포크 본 학습 및 비교 결과는 [docs/yolo_finetune_v1_report.md](yolo_finetune_v1_report.md)에 정리되어 있습니다.

| 모델 (`--split val`, 250장) | `mAP50` | `mAP50-95` | `conf=0.4` Micro `P / R / F1` | `conf=0.4` Macro `P / R / F1` | `person` FP 중 `rider` 겹침 | 시간 / 피크 VRAM |
| --- | ---: | ---: | --- | --- | ---: | --- |
| 사전학습 `yolo11n.pt` (80클래스, 보정 AP) | `0.2818` | `0.1670` | `0.8761 / 0.3032 / 0.4505` | `0.6516 / 0.2003 / 0.2882` | `12`건 | `5.907 s` / `3,750 MiB` |
| 2에포크 스모크 `best.pt` (6클래스, 초기 확인용) | `0.2215` | `0.1186` | `0.9374 / 0.2597 / 0.4067` | `0.5974 / 0.0955 / 0.1505` | `2`건 | `4.664 s` / `3,477 MiB` |

---

## 6. 재현 명령 및 50에포크 본 학습 예상 시간

### 데이터 준비·단위 테스트·평가 재현 명령 (WSL)
```bash
cd <PROJECT_ROOT>

# 1) BDD100K 데이터 준비·검증·시각화 (기존 폴더 존재 시 비파괴 보존)
~/.venvs/cctv-yolo/bin/python tools/prepare_bdd100k_yolo.py --seed 42

# 2) 평가 도구 단위 테스트
~/.venvs/cctv-yolo/bin/python -m unittest tests/test_yolo_eval.py -v

# 3) val 분할 공정 평가 (기존 yolo11n.pt)
~/.venvs/cctv-yolo/bin/python tools/eval_yolo_drive.py \
  --weights yolo11n.pt \
  --dataset-root ~/datasets/bdd100k_yolo_s15 \
  --split val \
  --manifest runs/yolo_finetune/data_prep/manifest_seed42.json \
  --out runs/yolo_finetune/eval/val_pretrained_yolo11n.json
```

### 본 학습 실행 명령 예시
```bash
cd <PROJECT_ROOT>
~/.venvs/cctv-yolo/bin/yolo detect train \
  model=yolo11n.pt \
  data=configs/yolo_finetune/bdd100k_6cls_s15.yaml \
  epochs=50 imgsz=640 batch=16 workers=4 device=0 seed=42 deterministic=True \
  project=runs/yolo_finetune name=train_50ep_seed42
```

- **본 학습 예상 소요 시간 *(짧은 2에포크 테스트에서 추정한 값)***:
  - 2에포크 테스트의 정상 상태 에포크당 소요 시간(`~4.0 s/epoch`, 초기 AMP/캐시 오버헤드 ~25 s 별도) 기준으로 추정하면, **동일 1,000장 · 50에포크** 본 학습은 약 **3.5~4.5분**(초기 오버헤드 포함 보수 상한 ~10분 미만)이 예상됩니다.
  - 향후 학습 데이터를 **5,000장**으로 확장해 50에포크 학습할 경우 동일 비율 외삽 기준 약 **17~22분**이 예상되며, 실제 소요 시간은 `close_mosaic`, 데이터 증강, 디스크 캐시 및 검증 빈도에 따라 달라질 수 있습니다.
