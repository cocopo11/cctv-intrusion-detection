# 테스트용 주행영상 샘플 (`samples/driving_01.mp4`)

## 1. 출처 및 이용조건

- **데이터셋**: [commaai/comma2k19](https://github.com/commaai/comma2k19)
- **커밋 SHA**: `4c7f1a6e1957745beadc1def0e7225f559b09a2a`
- **이용조건(라이선스)**: `MIT License`
- **세그먼트**: `Example_1/b0c9d2329ad1606b|2018-08-02--08-34-47/40`
- **원본 URL**:
  - `video.hevc`: https://raw.githubusercontent.com/commaai/comma2k19/master/Example_1/b0c9d2329ad1606b%7C2018-08-02--08-34-47/40/video.hevc (37,491,754 bytes)
  - `frame_times`: https://raw.githubusercontent.com/commaai/comma2k19/master/Example_1/b0c9d2329ad1606b%7C2018-08-02--08-34-47/40/global_pose/frame_times (9,728 bytes)
- **원본 캐시 위치 (저장소 밖)**: `~/datasets/comma2k19/Example_1_seg40/`

## 2. 원본 시간 정보 및 변환 방법

- `frame_times` (NumPy 배열) 분석 결과: 총 `1,200` 프레임, 전체 길이 `59.9492 s`, 프레임 간격 중앙값 `0.049999 s` (표준편차 `0.000056 s`) → 추정 프레임레이트 **`20.0004 fps`**
- Raw HEVC 스트림에는 타임스탬프가 없으므로 `ffmpeg` 입력 앞에 `-r 20.000400`을 명시하고 `imageio-ffmpeg` 내장 `ffmpeg`로 앞 30초를 H.264 MP4로 변환:

```bash
ffmpeg -hide_banner -y -r 20.000400 -i ~/datasets/comma2k19/Example_1_seg40/video.hevc \
  -t 30.000 -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p -movflags +faststart -an \
  samples/driving_01.mp4
```

## 3. 변환 결과 및 디코딩 검증 (`samples/driving_01.json`)

| 항목 | 값 |
| --- | --- |
| 파일 경로 | `samples/driving_01.mp4` (`*.mp4` gitignore 대상) |
| 파일 크기 | 11,743,096 bytes (~11.20 MiB) |
| 해상도 | `1164 × 874` |
| FPS | `20.0004 fps` |
| 디코딩 프레임 수 | `600 / 600` (전체 프레임 디코딩 성공) |
| 영상 길이 | `29.9994 s` |

## 4. 재현 명령 (WSL)

```bash
cd /mnt/d/Programming/cctv_project
~/.venvs/cctv-yolo/bin/python tools/prepare_driving_sample.py
```
