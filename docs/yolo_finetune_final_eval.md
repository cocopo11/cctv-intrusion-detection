# YOLO11n 사전학습 vs 주행 파인튜닝(v1) 최종 평가 보고서 (`docs/yolo_finetune_final_eval.md`)

이 문서는 학습 및 체크포인트 선택에 일절 사용하지 않고 보존해 둔 **`test` 분할(250장, GT 3,071박스)**에서 기존 COCO 사전학습 `yolo11n.pt`와 50에포크 주행 파인튜닝 체크포인트(`runs/yolo_finetune/train_50ep_seed42/weights/best.pt`)를 고정된 동일 기준으로 최종 비교한 결과를 정리합니다.

> **평가 범위 및 확대 해석 금지 고지**
> - 모든 수치는 **BDD100K 2018 통합 라벨 기반 6클래스 소규모 층화 부분집합**(`train=1,000 / val=250 / test=250`, `seed=42`)에서의 평가 결과입니다.
> - 본 결과는 **공식 BDD100K Detection 2020(`det_20`) 벤치마크**, **모든 주행 환경(국내 도로·기상·카메라 화각)의 일반 성능**, **다중 객체 추적(Tracking) 정확도**, **Inkling VLM 장면 설명 정확도**를 의미하지 않습니다.

---

## 1. 평가 대상 고정 및 데이터·도구 검증

최종 `test` 평가 실행 전에 모델·데이터·평가 기준을 먼저 고정해 `runs/yolo_finetune/eval_final_test/frozen_eval_spec_stage17.json`에 기록했으며, 결과를 확인한 뒤 추가 학습·체크포인트 재선택·confidence 최적화를 수행하지 않았습니다.

### 1-1. 고정된 평가 대상 모델

| 항목 | 기존 사전학습 `yolo11n.pt` | 파인튜닝 `train_50ep_seed42/weights/best.pt` |
| --- | --- | --- |
| **경로** | `yolo11n.pt` | `runs/yolo_finetune/train_50ep_seed42/weights/best.pt` |
| **크기 / SHA-256** | `5,613,764` bytes · `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | `5,484,442` bytes · `aefb784088adb1fff67e97c41726934a1b1af6fb3e7b4ceba8ff8e48f98b37bf` |
| **모델 클래스 / 헤드** | `nc=80`, `Detect.cv3=[80, 80, 80]` (이름 매핑: `0:person→0, 1:bicycle→1, 2:car→2, 3:motorcycle→3, 5:bus→4, 7:truck→5`) | `nc=6`, `Detect.cv3=[6, 6, 6]` (`0:person, 1:bicycle, 2:car, 3:motorcycle, 4:bus, 5:truck`) |
| **학습·선정 검증** | COCO 사전학습 원본(해시 불변) | `val` 기준 **Epoch 38** 선정 확인: `best.pt["train_metrics"]`가 `fitness=0.19684, mAP50=0.34778, mAP50-95=0.19684` (`date=2026-12-05T15:12:18+09:00`)로 `results.csv` 38행과 완전 일치 *(내부 `epoch=-1`은 Ultralytics `strip_optimizer` 최종화 규약)* |

### 1-2. `test` 250장 미사용 확인 및 평가 도구 식별 정보
- **`test` 250장 학습·선정 미사용 근거**:
  - 학습 설정 `configs/yolo_finetune/bdd100k_6cls_s15.yaml` (`SHA-256: b9c45026...67d2`)에는 `train`과 `val` 경로만 정의되어 있으며 `test` 키가 존재하지 않습니다.
  - 최종 평가 직전까지 `runs/yolo_finetune/` 전체 로그 및 평가 디렉터리에서 `--allow-final-test`, `--split test`, `images/test` 실행 이력이 **0건**임을 확인했습니다.
  - 기존 출처(`bdd100k_labels.zip` 2018 통합 릴리스, `SHA-256: 7f1f9043...1394a`) 및 `test` 250장 1:1 GT 대응(`doc["name"]==stem` 불일치 0건, 손상/누락/범위 오류 0건) 검증을 재사용하고, `configs/yolo_finetune/splits/seed42_test.txt` (`SHA-256: 86cb367f...9f8c8`)와 디스크의 `images/test/*.jpg`(250장)·`labels/test/*.txt`(250개) 1:1 일치를 재확인했습니다.
- **평가 코드 및 기준 고정**:
  - 평가 코드: `tools/eval_yolo_drive.py` (`SHA-256: c39195355bda49009d4f3c602c60ae46d86ee7dfc1b47e502dcadba75251d023`, Git `HEAD ea04033`, `tests/test_yolo_eval.py` 5/5 통과 및 Ultralytics 공식 `_match_iou`·`ap_per_class`와 `1e-6` 이내 일치 검증 완료).
  - 매칭·추론 설정: **동일 클래스 1:1 탐욕 매칭**(confidence 내림차순 정렬 후 미매칭 GT 중 최대 IoU 할당), `imgsz=640`, `device=0`, `batch=16`, `max_det=300`.
  - 표준 AP: `conf=0.001`, NMS `iou=0.6`, `IoU=0.50:0.95:0.05`(10단계), COCO/Ultralytics 101-point 스텝 포락선.
  - 운영 지표: `conf=0.4`, NMS `iou=0.5`, 매칭 `IoU=0.5` 기준 Micro/Macro `Precision·Recall·F1` 및 클래스별 `TP·FP·FN`.
  - **`rider` 정책**: BDD100K `rider`는 6클래스 GT에서 제외하고 `manifest_seed42.json` (`SHA-256: c6f2d65d...36f1`)에 보존했으며, 두 모델 모두 `person` FP 중 미매핑 `rider`와 `IoU >= 0.5`로 겹친 건수를 **진단용으로만 기록하고 FP에서 임의 차감하지 않았습니다**.

---

## 2. 최종 비교 결과 (`val` 250장 vs `test` 250장 분리 정리)

원본 JSON·CSV 산출물: `runs/yolo_finetune/eval_final_test/final_comparison_val_and_test.json`, `final_overall_val_vs_test.csv`, `final_per_class_val_vs_test.csv`.

### 2-1. 전체 지표 요약 (`val` vs `test`)

| 분할 (이미지 / GT 박스) | 지표 | 사전학습 `yolo11n.pt` | 50에포크 `best.pt` | 변화량 (Δ) |
| --- | --- | ---: | ---: | ---: |
| **`val` (250장 / 3,173)** | 표준 `mAP50` | `0.2818` | `0.3548` | `+0.0730` |
| | 표준 `mAP50-95` | `0.1670` | `0.2011` | `+0.0341` |
| | `conf=0.4` Micro `TP / FP / FN` | `962 / 136 / 2,211` | `1,492 / 228 / 1,681` | `+530 / +92 / -530` |
| | `conf=0.4` Micro `P / R / F1` | `0.8761 / 0.3032 / 0.4505` | `0.8674 / 0.4702 / 0.6099` | `-0.0087 / +0.1670 / +0.1594` |
| | `conf=0.4` Macro `P / R / F1` | `0.6516 / 0.2003 / 0.2882` | `0.6727 / 0.2631 / 0.3558` | `+0.0211 / +0.0628 / +0.0676` |
| | *(진단, FP 미차감)* `person` FP 중 `rider` 겹침 | `12`건 | `4`건 | `-8`건 |
| **`test` (250장 / 3,071)** | **표준 `mAP50`** | `0.3383` | **`0.3571`** | **`+0.0188`** |
| | **표준 `mAP50-95`** | **`0.1994`** | `0.1928` | **`-0.0066` (하락)** |
| | **`conf=0.4` Micro `TP / FP / FN`** | `915 / 116 / 2,156` | `1,409 / 282 / 1,662` | `+494 / +166 / -494` |
| | **`conf=0.4` Micro `P / R / F1`** | `0.8875 / 0.2979 / 0.4461` | `0.8332 / 0.4588 / 0.5918` | **`-0.0543` / `+0.1609` / `+0.1457`** |
| | **`conf=0.4` Macro `P / R / F1`** | `0.7996 / 0.2090 / 0.3063` | `0.6967 / 0.2677 / 0.3701` | **`-0.1029` / `+0.0587` / `+0.0638`** |
| | *(진단, FP 미차감)* `person` FP 중 `rider` 겹침 | `12`건 | `4`건 | `-8`건 |

### 2-2. 클래스별 상세 비교 — `val` (250장)

| 클래스 | GT | `AP50` (사전→50ep, Δ) | `AP50-95` (사전→50ep, Δ) | `conf=0.4` `P` (사전→50ep) | `conf=0.4` `R` (사전→50ep) | `conf=0.4` `F1` (사전→50ep, Δ) | `TP / FP / FN` (사전 → 50ep) |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `person` | `376` | `0.3041→0.3650` (`+0.0609`) | `0.1390→0.1474` (`+0.0084`) | `0.7812→0.7895` | `0.1995→0.2394` | `0.3178→0.3673` (`+0.0495`) | `75/21/301 → 90/24/286` |
| `bicycle` | `50` | `0.1625→0.2595` (`+0.0970`) | `0.0927→0.1260` (`+0.0333`) | `0.7500→0.7778` | `0.0600→0.1400` | `0.1111→0.2373` (`+0.1262`) | `3/1/47 → 7/2/43` |
| `car` | `2,543` | `0.5319→0.6693` (`+0.1374`) | `0.3111→0.3904` (`+0.0793`) | `0.9283→0.8916` | `0.3307→0.5305` | `0.4877→0.6652` (`+0.1775`) | `841/65/1702 → 1349/164/1194` |
| `motorcycle` | `41` | `0.1407→0.1902` (`+0.0495`) | `0.0690→0.0892` (`+0.0202`) | `0.5000→0.5000` | `0.0732→0.0732` | `0.1277→0.1277` (`+0.0000`) | `3/3/38 → 3/3/38` |
| `bus` | `41` | `0.2777→0.3101` (`+0.0324`) | `0.2054→0.2320` (`+0.0266`) | `0.5000→0.4412` | `0.3171→0.3659` | `0.3881→0.4000` (`+0.0119`) | `13/13/28 → 15/19/26` |
| `truck` | `122` | `0.2741→0.3351` (`+0.0610`) | `0.1850→0.2218` (`+0.0368`) | `0.4500→0.6364` | `0.2213→0.2295` | `0.2967→0.3373` (`+0.0406`) | `27/33/95 → 28/16/94` |

### 2-3. 클래스별 상세 비교 — 최종 보존 `test` (250장)

| 클래스 | GT | `AP50` (사전→50ep, Δ) | `AP50-95` (사전→50ep, Δ) | `conf=0.4` `P` (사전→50ep) | `conf=0.4` `R` (사전→50ep) | `conf=0.4` `F1` (사전→50ep, Δ) | `TP / FP / FN` (사전 → 50ep) |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| `person` | `391` | `0.4035→0.4494` (`+0.0459`) | `0.1952→0.1918` (`-0.0034`) | `0.8376→0.8406` | `0.2506→0.2967` | `0.3858→0.4386` (`+0.0528`) | `98/19/293 → 116/22/275` |
| `bicycle` | `57` | `0.2169→0.2489` (`+0.0320`) | `0.1104→0.1219` (`+0.0115`) | `1.0000→0.7778` | `0.0526→0.1228` | `0.1000→0.2121` (`+0.1121`) | `3/0/54 → 7/2/50` |
| `car` | `2,444` | `0.5096→0.6382` (`+0.1286`) | `0.2971→0.3620` (`+0.0649`) | `0.9223→0.8475` | `0.3159→0.5094` | `0.4706→0.6363` (`+0.1657`) | `772/65/1672 → 1245/224/1199` |
| `motorcycle` | `43` | `0.2976→0.2648` (`-0.0328`) | `0.1199→0.1077` (`-0.0122`) | `1.0000→0.7000` | `0.0930→0.1628` | `0.1702→0.2642` (`+0.0940`) | `4/0/39 → 7/3/36` |
| `bus` | `40` | `0.2649→0.2727` (`+0.0078`) | `0.2273→0.1974` (`-0.0299`) | `0.4545→0.3929` | `0.2500→0.2750` | `0.3226→0.3235` (`+0.0009`) | `10/12/30 → 11/17/29` |
| `truck` | `96` | `0.3375→0.2686` (`-0.0689`) | `0.2463→0.1757` (`-0.0706`) | `0.5833→0.6216` | `0.2917→0.2396` | `0.3889→0.3459` (`-0.0430`) | `28/20/68 → 23/14/73` |

### 2-4. 개선 항목 vs 악화 항목 분석 (`test` 250장 기준)
- **개선 항목**:
  - `car`는 `val`과 동일하게 `test`에서도 가장 큰 폭으로 개선되었습니다(`AP50 +0.1286`, `AP50-95 +0.0649`, `conf=0.4 Recall 0.3159 → 0.5094`, `F1 0.4706 → 0.6363`, TP `+473`).
  - `bicycle`은 `AP50 (+0.0320)`, `AP50-95 (+0.0115)`, `conf=0.4 Recall (0.0526 → 0.1228)`·`F1 (+0.1121)`이 모두 개선되었습니다.
  - `person`은 `AP50 (+0.0459)` 및 `conf=0.4 Precision (+0.0030)·Recall (+0.0461)·F1 (+0.0528)`이 상승했습니다.
  - `conf=0.4` 전체 이미지 단위 F1은 250장 중 **개선 181장 / 악화 29장 / 동일 40장**으로, `val`의 Micro F1 개선(`+0.1594`)이 `test`에서도 유사한 폭(`+0.1457`)으로 유지되었습니다.
- **악화 및 주의 항목 (`val`에서 드러나지 않았던 일반화 한계 포함)**:
  - **전체 `mAP50-95` 소폭 하락 (`0.1994 → 0.1928`, `-0.0066`)**:
    - *확인된 수치*: `val`에서는 6개 클래스 모두 `AP50-95`가 올랐으나, `test`에서는 전체 `mAP50`이 `+0.0188` 오른 반면 `person(-0.0034)`, `motorcycle(-0.0122)`, `bus(-0.0299)`, `truck(-0.0706)` 등 4개 클래스의 `AP50-95`가 하락했습니다.
    - *원인 가설(미검증)*: 높은 IoU 구간(0.55~0.95)의 박스 위치 정밀도 저하, confidence 점수 정렬·보정(calibration) 변화, 대형 차량(`car`/`bus`/`truck`) 간 분류 혼동, 또는 희소 클래스 소표본 분산 등이 복합 작용했을 가능성이 있으며, 별도의 오류 분해(TIDE 등) 없이는 단일 원인으로 단정하지 않습니다.
  - **`truck` 주요 지표 하락 (단, `conf=0.4` Precision은 상승)**:
    - *확인된 수치*: `conf=0.4`에서 FP가 `20 → 14`로 줄어 **Precision은 `0.5833 → 0.6216 (+0.0383)` 상승**했으나, `AP50 (-0.0689)`, `AP50-95 (-0.0706)`, `conf=0.4 Recall (-0.0521, TP 28→23)`, `F1 0.3889 → 0.3459 (-0.0430)`는 하락했습니다.
    - *원인 가설(미검증)*: 학습 1,000장 내 `truck` 437박스·테스트 96박스의 소표본 변동 및 밴/SUV·대형 차량 경계 분류 변화 영향으로 추정됩니다.
  - **`motorcycle` 낮은 Recall 및 AP 하락**: `conf=0.4` Recall은 `0.0930 → 0.1628`(`TP 4 → 7`)로 소폭 올랐으나 여전히 43개 중 36개를 놓치며(`FN=36`), 전체 곡선 `AP50 (-0.0328)`·`AP50-95 (-0.0122)`와 `conf=0.4 Precision (1.000 → 0.700)`은 하락했습니다.
  - **`car`·`bus` Precision 하락 및 전체 FP 증가**: `conf=0.4` 기준 전체 FP가 `116 → 282 (+166)`로 증가하며 Micro Precision `-0.0543` (`0.8875 → 0.8332`), Macro Precision `-0.1029` (`0.7996 → 0.6967`)로 하락했습니다. 특히 `car` Precision은 `0.9223 → 0.8475 (-0.0748)`, `bus` Precision은 `0.4545 → 0.3929 (-0.0616)`으로 낮아졌습니다.

---

## 3. `test` 시각 비교 사례 (`runs/yolo_finetune/eval_final_test/test_examples/`)

- **사전 고정 선정 기준**(`conf=0.4, NMS iou=0.5, match IoU=0.5`, 이미지별 `net_box_gain = (ft_tp - pre_tp) - (ft_fp - pre_fp)`):
  - 개선 상위 3장: `gt_boxes >= 3`, `net_box_gain > 0`, `f1_delta > 0` 조건 중 `(net_box_gain, f1_delta, tp_delta, stem)` 내림차순 상위 3장.
  - 악화 상위 3장: 잔여 이미지 중 `gt_boxes >= 2`이고 `(net_box_gain < 0 or f1_delta < 0)` 조건에서 `(net_box_gain, f1_delta, -fp_delta, stem)` 오름차순 상위 3장.
- **개선 사례 3장**:
  - `improved_01_e5f8e1ee-733f2de9.jpg` (도심 도로, GT 28): `TP 3→9`, `FP 3→0`, `F1 0.176 → 0.486 (+0.310)`. 사전학습 모델이 좌측 흰색 밴을 `truck(0.69)`으로 오분류하고 중앙 원거리 차량들을 놓친 반면, 파인튜닝 모델은 밴을 `car(0.78)`로 교정하고 원거리 차량을 0 FP로 추가 탐지함.
  - `improved_02_e5769da7-e90e71a2.jpg` (GT 24): `TP 6→15`, `FP 1→2`, `F1 0.387 → 0.732 (+0.345)`.
  - `improved_03_cb27de55-d8c84ee3.jpg` (GT 23): `TP 7→14`, `FP 2→1`, `F1 0.438 → 0.737 (+0.299)`.
- **악화 사례 3장**:
  - `degraded_01_f5d633bb-259eb67f.jpg` (눈 쌓인 주차장, GT 5): `TP 2→2`, `FP 1→5`, `F1 0.500 → 0.333 (-0.167)`. 전방 SUV를 `car(0.92)`로 교정했으나, 배경의 **눈더미에 `car` 오탐(FP) 4~5건**을 생성해 Precision이 `0.667 → 0.286`으로 급락함.
  - `degraded_02_e13ffec9-0f52f6a3.jpg` (야간 교차로, GT 12): `TP 6→6`, `FP 0→4`, `F1 0.667 → 0.545 (-0.121)`. 사전학습 모델이 잘 잡던 전방 보행자(`person 0.80`)를 놓치고 어두운 차량에 **중복 `car` 박스**(`0.41/0.64`, `0.50/0.66`)를 생성함.
  - `degraded_03_d2ef2f00-c2ace70c.jpg` (GT 19): `TP 10→11`, `FP 0→5`, `F1 0.690 → 0.629 (-0.061)`.

---

## 4. 한계 및 통계적 유의사항

1. **1회 학습·소규모 데이터 한계**: 단일 시드(`seed=42`) 1회 학습(`train=1,000`장)과 250장 소규모 `test` 평가이므로, 하이퍼파라미터·시드 변화에 따른 분산 및 대규모 데이터(5,000~70,000장) 확장 시의 성능 상한을 대표하지 못합니다.
2. **희소 클래스 표본 부족**: `test` 분할의 `bus(40)`, `motorcycle(43)`, `bicycle(57)`, `truck(96)`는 객체 수가 적어 몇 건의 TP/FP 변동만으로도 클래스별 Precision·Recall·AP가 크게 흔들립니다.
3. **도메인 및 라벨 체계 제약**: BDD100K 2018 통합 라벨(미국 주행 영상 중심)에서 `rider`를 제외해 학습했으므로, 국내 도로 환경·이륜차 탑승자 정책·CCTV 고정 화각 등에서는 별도 검증이 필요합니다.

---

## 5. 재현 명령 및 산출물 목록

```bash
cd <PROJECT_ROOT>

# 1) 평가 대상·기준 고정 명세 생성 및 무결성 검증
~/.venvs/cctv-yolo/bin/python tools/compare_yolo_final_test.py \
  --freeze-only --dataset-root ~/datasets/bdd100k_yolo_s15

# 2) 보존한 test 250장 최종 평가 (직렬 실행)
~/.venvs/cctv-yolo/bin/python tools/eval_yolo_drive.py \
  --weights yolo11n.pt --dataset-root ~/datasets/bdd100k_yolo_s15 \
  --split test --allow-final-test \
  --manifest runs/yolo_finetune/data_prep/manifest_seed42.json \
  --out runs/yolo_finetune/eval_final_test/test_pretrained_yolo11n.json

~/.venvs/cctv-yolo/bin/python tools/eval_yolo_drive.py \
  --weights runs/yolo_finetune/train_50ep_seed42/weights/best.pt \
  --dataset-root ~/datasets/bdd100k_yolo_s15 \
  --split test --allow-final-test \
  --manifest runs/yolo_finetune/data_prep/manifest_seed42.json \
  --out runs/yolo_finetune/eval_final_test/test_finetuned_50ep_best.json

# 3) val/test 분리 비교 JSON·CSV 및 test 시각 사례 6장 생성
~/.venvs/cctv-yolo/bin/python tools/compare_yolo_final_test.py \
  --dataset-root ~/datasets/bdd100k_yolo_s15
```

- 산출물(`runs/`는 `.gitignore`로 Git 추적 제외):
  - `runs/yolo_finetune/eval_final_test/frozen_eval_spec_stage17.json`
  - `runs/yolo_finetune/eval_final_test/test_pretrained_yolo11n.json`, `test_finetuned_50ep_best.json`
  - `runs/yolo_finetune/eval_final_test/final_comparison_val_and_test.json`
  - `runs/yolo_finetune/eval_final_test/final_overall_val_vs_test.csv`, `final_per_class_val_vs_test.csv`
  - `runs/yolo_finetune/eval_final_test/test_examples/{improved,degraded}_01..03_*.jpg`

---

## 6. README 삽입용 짧은 결과 요약 초안 *(참고용 — 현재 `README.md` 미수정)*

```markdown
### YOLO11n 주행 도메인 파인튜닝(v1) 실험 결과 요약

BDD100K 2018 통합 라벨 기반 6클래스(`person, bicycle, car, motorcycle, bus, truck`) 소규모 층화 부분집합(`train 1,000 / val 250 / test 250`)에서 루트 `yolo11n.pt`를 50에포크 파인튜닝(`Epoch 38 best.pt`, RTX 5090 `3.42분`)하고, 학습·선택에 미사용한 `test` 250장에서 기존 `yolo11n.pt`와 동일 기준으로 비교했습니다.

| `test` 250장 (GT 3,071) | `mAP50` | `mAP50-95` | `conf=0.4` Micro `P / R / F1` | `conf=0.4` Macro `P / R / F1` |
| --- | ---: | ---: | --- | --- |
| 사전학습 `yolo11n.pt` | `0.3383` | `0.1994` | `0.8875 / 0.2979 / 0.4461` | `0.7996 / 0.2090 / 0.3063` |
| 50에포크 파인튜닝 `best.pt` | `0.3571` | `0.1928` | `0.8332 / 0.4588 / 0.5918` | `0.6967 / 0.2677 / 0.3701` |

- **개선**: `conf=0.4` 기준 차량(`car`) 중심의 미탐지가 크게 줄어 Micro Recall `+0.1609`, Micro F1 `+0.1457`(250장 중 181장 F1 개선)을 기록했습니다.
- **한계**: `mAP50-95`가 소폭 하락(`-0.0066`)했고 `truck` 성능 저하·배경 오탐 증가(Micro Precision `-0.0543`)·`motorcycle` 낮은 Recall(`0.1628`)이 남아 있어, 기본 서비스 모델은 기존 `yolo11n.pt`를 유지합니다. *(공식 Detection 2020 벤치마크가 아닌 소규모 2018 부분집합 결과입니다. 상세: [docs/yolo_finetune_final_eval.md](docs/yolo_finetune_final_eval.md))*
```

---

## 7. 모델 운영 방안 제안 (`test` 결과 근거)

- **권장안: 기존 `yolo11n.pt` 기본 모델 유지 (현 v1 모델의 기본 교체 및 즉각적 UI 선택 기능 추가 보류)**
- **근거 (`test` 250장 실측)**:
  1. `conf=0.4`에서 `car` 중심의 Recall(`+0.1609`)과 Micro F1(`+0.1457`)이 크게 개선됐고 250장 중 181장의 이미지 F1이 올랐지만, **보존된 `test`의 표준 `mAP50-95`는 오히려 `-0.0066` 하락**(`0.1994 → 0.1928`)해 전체 구간(IoU 0.50:0.95) 성능 개선이 일반화되지 않았습니다.
  2. `truck`은 `conf=0.4` Precision이 소폭 상승(`0.5833 → 0.6216`)했으나 `AP50 (-0.0689)`, `AP50-95 (-0.0706)`, `Recall (-0.0521)`, `F1 (-0.0430)`이 하락했고, 전체 `conf=0.4` FP가 `116 → 282`로 2.4배 증가해 눈더미 오탐·야간 중복 박스 등 **Precision 하락(`Micro -0.0543`, `Macro -0.1029`)**이 뚜렷합니다.
  3. `motorcycle`은 여전히 Recall `0.1628`로 미탐지가 많으며, 1,000장 1회 학습(2018 라벨·`rider` 제외)만으로는 서비스 기본값이나 정식 UI 옵션으로 제공하기에 안정성이 부족합니다.
- **향후 선택 기능 추가 조건**:
  - 학습 데이터를 확장(예: 5,000~10,000장, 희소 클래스 보강)한 후속 버전에서 **`test` `mAP50-95` 개선과 `truck`·`Precision` 악화 해소**가 확인되면, 그때 기존 `yolo11n.pt`(기본값)를 유지한 채 **'주행 특화 모델(선택 옵션)'**으로 UI/CLI 선택 기능을 추가하는 방향이 적절합니다.
