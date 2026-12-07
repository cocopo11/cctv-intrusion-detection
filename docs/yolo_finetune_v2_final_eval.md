# YOLO11n 파인튜닝 v2 최종 평가 보고서 (`docs/yolo_finetune_v2_final_eval.md`)

이 문서는 학습·체크포인트 선택에 일절 사용하지 않고 보존한 **`test_v2` 1,000장**(GT 12,264박스)을 주된 판단 근거로 삼아, 원본 사전학습 `yolo11n.pt`, v1 `best.pt`(1,000장 학습), v2 `best.pt`(5,000장 학습) 3개 모델을 고정된 동일 기준으로 최종 비교한 결과와 서비스 적용 방안을 정리합니다. 기존 v1 평가 집합 `test 250`장 결과는 미사용 최종 평가가 아닌 **회귀 비교 참고 자료**로 별도 표기하며 `test_v2` 점수와 합산하지 않았습니다.

> **평가 범위 및 해석 주의**
> - 모든 수치는 **BDD100K 2018 통합 라벨 기반 6클래스 소규모 층화 부분집합**(`train 5,000 / val 1,000 / test_v2 1,000`)에서의 결과입니다.
> - 공식 BDD100K Detection 2020 벤치마크, 모든 주행 환경·국내 도로 일반 성능, 다중 객체 추적(Tracking) 정확도, Inkling VLM 장면 설명 정확도로 확대 해석하지 않습니다.
> - 추가 학습, 체크포인트 재선택, confidence·NMS 최적화는 수행하지 않았습니다.

---

## 1. 모델·데이터·평가 기준 고정 (`frozen_eval_spec_v2.json`)

### 1-1. 평가 대상 3개 모델 식별 정보

| 모델 | 경로 | 크기 / SHA-256 | 클래스·헤드 | 체크포인트 검증 |
| --- | --- | --- | --- | --- |
| **원본 `yolo11n.pt`** | `yolo11n.pt` | `5,613,764` B · `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | `nc=80`, `cv3=[80,80,80]` (이름 매핑 6클래스) | 원본 해시 불변 |
| **v1 `best.pt`** | `runs/yolo_finetune/train_50ep_seed42/weights/best.pt` | `5,484,442` B · `aefb784088adb1fff67e97c41726934a1b1af6fb3e7b4ceba8ff8e48f98b37bf` | `nc=6`, `cv3=[6,6,6]` (`0:person..5:truck`) | `val 250` 기준 **Epoch 38** 선정 |
| **v2 `best.pt`** | `runs/yolo_finetune/train_v2_50ep_seed42/weights/best.pt` | `5,484,442` B · `96e4b3b1d622394d6661c6415b7bafe1b3c06299a52a958567f3b54f8c595e2c` | `nc=6`, `cv3=[6,6,6]` (`0:person..5:truck`) | `val 1,000` 기준 **Epoch 49** 선정 (`train_metrics.fitness=0.26191`, `date=2026-12-05T15:56:58+09:00`, `results.csv` 49행 완전 일치) |

### 1-2. `test_v2 1,000` 미사용 확인 및 평가 코드 식별 정보
- **미사용 확인**: v1(`bdd100k_6cls_s15.yaml`) 및 v2(`bdd100k_6cls_v2.yaml`) 학습 설정 모두 `train`·`val` 키만 정의하며 `test` 키가 없습니다. 기존 데이터 비겹침(`stem/prefix8/SHA-256/dHash64` 겹침 0건) 및 라벨 검증을 재사용하고, `configs/yolo_finetune/splits/v2_seed42_test_v2.txt` (`SHA-256 edbccdddf2d8a6b4fa6080e1f71f44fc79c52b7b550de61d01e336d8d35a4162`)와 디스크 `images/test_v2`(1,000장)·`labels/test_v2`(1,000개)의 1:1 일치를 확인했습니다.
- **고정 평가 코드**: `tools/eval_yolo_drive.py` (`SHA-256 c39195355bda49009d4f3c602c60ae46d86ee7dfc1b47e502dcadba75251d023`, Git `HEAD ea04033`, 수정 없음). `test_v2` 평가 시 읽기 전용 심볼릭 뷰(`~/datasets/bdd100k_yolo_v2_test_view`)와 매니페스트 별칭(`manifest_test_v2_alias.json`)을 사용해 평가 코드 해시를 그대로 유지했습니다.
- **고정 평가 설정**: 동일 클래스 1:1 탐욕 매칭, `imgsz=640`, `batch=16`, `max_det=300`, AP(`conf=0.001, NMS iou=0.6, IoU 0.50:0.95:0.05` 101-point 스텝), 운영(`conf=0.4, NMS iou=0.5, match IoU=0.5`), `rider` 제외 및 겹침 진단만 기록(FP 미차감).

### 1-3. 학습 중 `val mAP50-95=0.26191` vs 별도 평가 `0.2464` 차이 설명 (실제 코드 확인)
Ultralytics `8.4.224`의 학습 내 검증기(`DetectionValidator`)와 `tools/eval_yolo_drive.py`(`model.predict` / `DetectionPredictor`)의 실제 구현을 대조해 다음 3가지 설정·구현 차이를 확인했습니다 *(각 요인별 개별 기여 비율은 별도 분해 실험을 수행하지 않았으므로 미확인)*:
1. **NMS `multi_label` 여부**: `DetectionValidator.postprocess`는 `nms.non_max_suppression(..., multi_label=True)`를 적용해 단일 박스가 `conf=0.001` 이상인 복수 클래스를 동시에 출력할 수 있는 반면, `DetectionPredictor.postprocess`(`eval_yolo_drive.py`)는 `multi_label=False`(박스당 단일 최댓값 클래스만 출력, 실제 추론 경로와 동일)를 사용합니다.
2. **NMS IoU 임계값**: `BaseValidator.__init__` 기본값은 `iou=0.7`인 반면, `eval_yolo_drive.py`는 `--map-nms-iou 0.6`을 사용합니다.
3. **전처리 패딩·정밀도**: `build_yolo_dataset(..., mode="val")`은 `pad=0.5` 직사각형 배치 패딩과 학습 중 AMP(`half`) EMA 가중치 검증을 적용하는 반면, `eval_yolo_drive.py`는 `pad=0.5` 없는 일반 `model.predict` 경로를 사용합니다.

세 모델(`yolo11n.pt`, v1, v2)의 공정 비교에는 **모두 동일한 `tools/eval_yolo_drive.py` 경로**만 사용했습니다.

---

## 2. 주된 최종 평가: 미사용 `test_v2 1,000`장 (GT 12,264박스)

원본 JSON·CSV: `runs/yolo_finetune/eval_final_test_v2/final_v2_comparison.json`, `test_v2_1000_{overall,per_class}_3models.csv`.

### 2-1. `test_v2 1,000` 전체 지표

| 지표 (`test_v2 1,000`, GT 12,264) | 원본 `yolo11n.pt` | v1 `best.pt` (`1k`) | **v2 `best.pt` (`5k`)** | `v2 - 원본` | `v2 - v1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **표준 `mAP50`** | `0.2937` | `0.3262` | **`0.4259`** | **`+0.1322`** | **`+0.0997`** |
| **표준 `mAP50-95`** | `0.1689` | `0.1755` | **`0.2396`** | **`+0.0707`** | **`+0.0641`** |
| **`conf=0.4` Micro `TP / FP / FN`** | `3,595 / 527 / 8,669` | `5,537 / 1,074 / 6,727` | **`6,056 / 861 / 6,208`** | `+2,461 / +334 / -2,461` | **`+519 / -213 / -519`** |
| **`conf=0.4` Micro `P / R / F1`** | `0.8721 / 0.2931 / 0.4388` | `0.8375 / 0.4515 / 0.5867` | **`0.8755 / 0.4938 / 0.6315`** | **`+0.0034 / +0.2007 / +0.1927`** | **`+0.0380 / +0.0423 / +0.0448`** |
| **`conf=0.4` Macro `P / R / F1`** | `0.7353 / 0.1962 / 0.2971` | `0.6715 / 0.2476 / 0.3496` | **`0.7718 / 0.3230 / 0.4483`** | **`+0.0365 / +0.1268 / +0.1512`** | **`+0.1003 / +0.0754 / +0.0987`** |
| *(진단, FP 미차감)* `rider` 겹침 | `43`건 | `13`건 | `12`건 | `-31`건 | `-1`건 |

### 2-2. `test_v2 1,000` 클래스별 상세 비교

| 클래스 | GT | `AP50` (원본 / v1 / **v2**) | `AP50-95` (원본 / v1 / **v2**) | `conf=0.4 P` (원본 / v1 / **v2**) | `conf=0.4 R` (원본 / v1 / **v2**) | `conf=0.4 F1` (원본 / v1 / **v2**) | v2 `TP / FP / FN` |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `person` | `1,645` | `0.3519 / 0.3913 / 0.4575` | `0.1634 / 0.1661 / 0.2068` | `0.7767 / 0.8091 / 0.8177` | `0.2030 / 0.2602 / 0.2863` | `0.3219 / 0.3937 / 0.4241` | `471 / 105 / 1,174` |
| `bicycle` | `251` | `0.1821 / 0.2065 / 0.3004` | `0.0830 / 0.0786 / 0.1300` | `0.9091 / 0.6346 / 0.7164` | `0.0797 / 0.1315 / 0.1912` | `0.1465 / 0.2178 / 0.3019` | `48 / 19 / 203` |
| `car` | `9,430` | `0.5138 / 0.6451 / 0.6975` | `0.2999 / 0.3753 / 0.4165` | `0.9205 / 0.8589 / 0.8926` | `0.3229 / 0.5181 / 0.5559` | `0.4781 / 0.6463 / 0.6851` | `5,242 / 631 / 4,188` |
| `motorcycle` | `173` | `0.1944 / 0.2014 / 0.3329` | `0.0891 / 0.0843 / 0.1431` | `0.7308 / 0.6286 / 0.7458` | `0.1098 / 0.1272 / 0.2543` | `0.1910 / 0.2115 / 0.3793` | `44 / 15 / 129` |
| `bus` | `284` | `0.2541 / 0.2450 / 0.3528` | `0.1991 / 0.1708 / 0.2634` | `0.5702 / 0.4510 / 0.7120` | `0.2289 / 0.2430 / 0.3134` | `0.3266 / 0.3158 / 0.4352` | `89 / 36 / 195` |
| `truck` | `481` | `0.2658 / 0.2681 / 0.4142` | `0.1792 / 0.1781 / 0.2779` | `0.5045 / 0.6471 / 0.7465` | `0.2328 / 0.2058 / 0.3368` | `0.3186 / 0.3123 / 0.4642` | `162 / 55 / 319` |

---

## 3. 별도 참고: 기존 `test 250`장 회귀 비교 (`v1 평가 집합 회귀 비교` — `test_v2`와 미합산)

기존 `test 250`장은 v1 평가 결과를 확인하고 개선 방향을 설계할 때 이미 참고했으므로 미사용 최종 평가가 아닌 **회귀 비교 자료**로만 별도 보고합니다. 원본·v1 결과는 모델·데이터·평가 코드·설정이 완전히 동일함을 확인해 기존 v1 최종 평가 결과를 재사용하고 v2만 추가 평가했습니다(`test_v1_250_regression_{overall,per_class}_3models.csv`).

| 지표 (`v1 test 250` 회귀 비교, GT 3,071) | 원본 `yolo11n.pt` (재사용) | v1 `best.pt` (재사용) | **v2 `best.pt`** | `v2 - 원본` | `v2 - v1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **표준 `mAP50` / `mAP50-95`** | `0.3383` / `0.1994` | `0.3571` / `0.1928` | **`0.4737` / `0.2644`** | `+0.1354` / `+0.0650` | `+0.1166` / `+0.0716` |
| **`conf=0.4` Micro `P / R / F1`** | `0.8875 / 0.2979 / 0.4461` | `0.8332 / 0.4588 / 0.5918` | **`0.8796 / 0.4950 / 0.6335`** | `-0.0079 / +0.1971 / +0.1874` | `+0.0464 / +0.0362 / +0.0417` |
| **`conf=0.4` Macro `P / R / F1`** | `0.7996 / 0.2090 / 0.3063` | `0.6967 / 0.2677 / 0.3701` | **`0.7755 / 0.3290 / 0.4546`** | `-0.0241 / +0.1200 / +0.1483` | `+0.0788 / +0.0613 / +0.0845` |
| *(진단, FP 미차감)* `rider` 겹침 | `12`건 | `4`건 | `2`건 | `-10`건 | `-2`건 |

- `v1 test 250` 클래스별 `AP50-95` / `conf=0.4 F1` (`원본 → v1 → v2`): `truck` `0.2463→0.1757→0.2995` / `F1 0.3889→0.3459→0.4539`, `bus` `0.2273→0.1974→0.2788` / `F1 0.3226→0.3235→0.3667`, `motorcycle` `0.1199→0.1077→0.1949` / `F1 0.1702→0.2642→0.4068`, `car` `0.2971→0.3620→0.3973` / `F1 0.4706→0.6363→0.6751`, `person` `0.1952→0.1918→0.2250` / `F1 0.3858→0.4386→0.4642`, `bicycle` `0.1104→0.1219→0.1907` / `F1 0.1000→0.2121→0.3611`.

---

## 4. 결과 해석 및 시각 사례 (`test_v2 1,000` 중심)

### 4-1. 개선 항목 vs 악화·잔여 한계 (`test_v2 1,000` 실측)
- **개선 항목**:
  - BDD100K 2018 6클래스 `test_v2`(1,000장) 부분집합 내에서 6개 클래스 **전원**이 `AP50`, `AP50-95`, `conf=0.4 Recall`, `conf=0.4 F1`에서 원본과 v1을 모두 상회했습니다(`val 1,000` `mAP50-95 0.2464` 대비 `test_v2 1,000` `0.2396`으로 유사한 수준의 지표가 유지되었으나, 타 도메인·실제 주행영상 전반으로의 일반화는 별도 검증 영역입니다).
  - **`truck`·`bus` 지표 개선**: `truck`은 `AP50 +0.1484 / AP50-95 +0.0987 / R 0.2328→0.3368 / P 0.5045→0.7465 / F1 0.3186→0.4642`, `bus`는 `AP50 +0.0987 / AP50-95 +0.0643 / R 0.2289→0.3134 / P 0.5702→0.7120 / F1 0.3266→0.4352`로 해당 부분집합에서 v1 대비 크게 개선되었습니다 *(다만 `truck` Recall `0.3368`, `bus` Recall `0.3134`로 미탐지는 여전히 남아 있습니다)*.
  - **전체 Precision 회복**: `conf=0.4` Micro FP가 v1 `1,074` → v2 `861 (-213건)`으로 감소하면서 Micro Precision(`0.8755`)과 Macro Precision(`0.7718`) 모두 원본(`0.8721 / 0.7353`)과 v1(`0.8375 / 0.6715`)을 상회했습니다.
- **악화·잔여 한계 항목**:
  - **`car` Precision 및 오탐 절대량 증가(원본 대비)**: `car` Precision은 v1(`0.8589`, FP `803`) 대비 `0.8926`(FP `631`)로 크게 회복됐으나, 원본(`0.9205`, FP `263`) 대비로는 `-0.0279` 낮고 FP 절대량이 `+368`건 많습니다(`car` TP `+2,197`건 증가와의 트레이드오프).
  - **`bicycle` Precision(원본 대비)**: v1(`0.6346`) 대비 `0.7164`로 개선됐으나 원본(`0.9091`, TP 20 / FP 2)보다 낮습니다(`TP 48 / FP 19`).
  - **`motorcycle` 미탐지 잔존**: Recall이 원본 `0.1098` → v1 `0.1272` → v2 `0.2543`으로 2배 이상 늘었지만 여전히 `173`개 중 **`129`개(`74.6%`)를 미탐지**합니다.
  - *(참고: AP 변화만으로 원인을 박스 위치 오차나 과적합으로 단정하지 않으며, v2 성능에는 5배 데이터와 5배 업데이트 횟수가 함께 작용했습니다.)*

### 4-2. `test_v2` 4열 시각 비교 사례 (`runs/yolo_finetune/eval_final_test_v2/test_v2_examples/`)
- **선정 기준**(`conf=0.4, NMS=0.5, match IoU=0.5`, 사전 고정): `net_box_gain = (v2_tp - v1_tp) - (v2_fp - v1_fp)` 기준 개선 상위 3장(`gt>=3, net_box_gain>0, f1_delta>0` 내림차순)과 악화 상위 3장(`gt>=2, net_box_gain<0 or f1_delta<0` 오름차순). 전체 1,000장 이미지 F1은 v2 vs 원본 **798 개선 / 68 악화 / 134 동일**, v2 vs v1 **518 개선 / 201 악화 / 281 동일**.
- **개선 사례 3장 (`v2_improved_01..03`)**:
  - `v2_improved_01_e19e4982-84f71d79.jpg` (야간 도심, GT 16): `원본 F1 0.476 → v1 0.500 (FP 5, 좌측 차량 truck 오분류) → v2 0.857 (TP 12, FP 0, vs v1 +0.357)`.
  - `v2_improved_02_f939f991-c8f02314.jpg` (GT 17): `원본 F1 0.348 → v1 0.400 (FP 7) → v2 0.733 (TP 11, FP 2, vs v1 +0.333)`.
  - `v2_improved_03_fcb00b30-e7e14fee.jpg` (GT 29): `원본 F1 0.378 → v1 0.465 (FP 4) → v2 0.723 (TP 17, FP 1, vs v1 +0.258)`.
- **악화 사례 3장 (`v2_degraded_01..03`)**:
  - `v2_degraded_01_e60c373f-b48c0587.jpg` (도심 도로, GT 22): `원본 F1 0.387 → v1 0.789 (TP 15, FP 1) → v2 0.595 (TP 11, FP 4, vs v1 -0.195)`. 밀집 주차열 원거리 차량 4건 미탐지 및 우측 `bicycle` GT 위치에 `person(0.51)` FP 발생.
  - `v2_degraded_02_d9d84335-444d9aa8.jpg` (GT 20): `v1 F1 0.667 → v2 0.516 (-0.151)` (원본 `0.095` 대비는 개선).
  - `v2_degraded_03_e9bb9710-49ba6c2c.jpg` (GT 17): `원본 F1 0.190 → v1 0.286 → v2 0.167 (FP 5, vs v1 -0.119)`.

---

## 5. 재현 명령 및 산출물 목록

```bash
cd <PROJECT_ROOT>

# 1) 평가 대상·기준 사전 고정 및 test_v2 읽기 전용 뷰 생성
~/.venvs/cctv-yolo/bin/python tools/compare_yolo_v2_final.py --freeze-only

# 2) 미사용 test_v2 1,000장 3모델 직렬 평가 (원본 / v1 / v2)
~/.venvs/cctv-yolo/bin/python tools/eval_yolo_drive.py --weights yolo11n.pt --dataset-root ~/datasets/bdd100k_yolo_v2_test_view --split test --allow-final-test --manifest runs/yolo_finetune/eval_final_test_v2/manifest_test_v2_alias.json --out runs/yolo_finetune/eval_final_test_v2/test_v2_1000_pretrained.json
~/.venvs/cctv-yolo/bin/python tools/eval_yolo_drive.py --weights runs/yolo_finetune/train_50ep_seed42/weights/best.pt --dataset-root ~/datasets/bdd100k_yolo_v2_test_view --split test --allow-final-test --manifest runs/yolo_finetune/eval_final_test_v2/manifest_test_v2_alias.json --out runs/yolo_finetune/eval_final_test_v2/test_v2_1000_v1_best.json
~/.venvs/cctv-yolo/bin/python tools/eval_yolo_drive.py --weights runs/yolo_finetune/train_v2_50ep_seed42/weights/best.pt --dataset-root ~/datasets/bdd100k_yolo_v2_test_view --split test --allow-final-test --manifest runs/yolo_finetune/eval_final_test_v2/manifest_test_v2_alias.json --out runs/yolo_finetune/eval_final_test_v2/test_v2_1000_v2_best.json

# 3) 기존 v1 test 250장 회귀 비교 (v2만 추가 평가, 원본·v1은 기존 v1 최종 평가 결과 재사용)
~/.venvs/cctv-yolo/bin/python tools/eval_yolo_drive.py --weights runs/yolo_finetune/train_v2_50ep_seed42/weights/best.pt --dataset-root ~/datasets/bdd100k_yolo_s15 --split test --allow-final-test --manifest runs/yolo_finetune/data_prep/manifest_seed42.json --out runs/yolo_finetune/eval_final_test_v2/test_v1_250_v2_best.json

# 4) JSON·CSV 및 test_v2 4열 시각 비교 6장 생성
~/.venvs/cctv-yolo/bin/python tools/compare_yolo_v2_final.py
```

- 산출물(`runs/`는 `.gitignore`로 Git 추적 제외): `runs/yolo_finetune/eval_final_test_v2/{frozen_eval_spec_stage19.json, final_v2_comparison.json, test_v2_1000_{overall,per_class}_3models.csv, test_v1_250_regression_{overall,per_class}_3models.csv, test_v2_examples/*.jpg}`.

---

## 6. 서비스 적용 방안 제안 (`test_v2 1,000` 결과 근거)

| 선택지 | 판정 | 근거 |
| --- | --- | --- |
| **1) 기존 `yolo11n.pt`만 유지** | 보류(과소 활용) | `test_v2 1,000`에서 v2가 6클래스 전원 `mAP50(+0.1322)`, `mAP50-95(+0.0707)`, Micro/Macro `P·R·F1`을 모두 큰 폭으로 개선해 실사용 가치가 충분함. |
| **2) 기존 `yolo11n.pt`를 기본값으로 두고 v2를 실험/주행 특화 선택 옵션으로 추가** | **권장 (즉시 추진 적합)** | 정량 개선이 크면서도 `car` FP 절대량 증가(`263→631`), `bicycle` Precision 하락(`0.909→0.716`), `rider` 제외 6클래스 정책, 미국 주행 도메인 편향 리스크를 안전하게 격리할 수 있음. |
| **3) 기본값 교체 후보** | **조건부 후보 (추가 검증 선행 필수)** | 현재 평가는 단일 프레임 2D 탐지 지표에 한정됨. 기본값 교체 전에는 반드시 실제 주행영상(`samples/driving_01.mp4` 등)에서 **다중 객체 추적(ID 유지·단절·FP 트랙 수)과 Inkling VLM 장면 설명·검수 연동 품질**을 별도로 검증해야 함. |
