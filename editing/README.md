# 비교 영상 편집

이 자료는 24쪽 보고서와 함께 만든 이전 버전을 기준으로 합니다. 실제 제출 파일은 [최종 제출 ZIP](../final/README.md)에 있습니다.


[제출 영상](../submission/202655251_video.mp4)은 1920 × 1080, 초당 25프레임, 총 5,000프레임의 H.264 영상입니다. 소리는 48 kHz AAC 스테레오입니다. 하나의 영상에 왼쪽 실패와 오른쪽 성공을 담았습니다. 잔량과 상태 문구는 영상에 이미 그려져 있습니다.

## 편집 자료

| 파일 | 활용 |
|---|---|
| [sections.csv](sections.csv) | 다섯 구간의 순서, 원 시연 번호, 구간별 실험 시점 |
| [frames.csv](frames.csv) | 5,000개 프레임 각각의 영상 시각과 실험 시각, 양쪽의 커피 추출량, 유출량, 잔량과 화면 표시값 |
| [captions.csv](captions.csv) | 제목이나 좌우 상태 문구가 바뀌는 112개 구간의 시작과 종료 시각 |
| [sounds.csv](sounds.csv) | 합성 단계별 음향 시작 시각, 소리 종류, 레벨과 좌우 위치 |
| [chapters.vtt](chapters.vtt) | 탐색용 장면 8개를 WebVTT로 정리한 파일 |

프레임 번호는 0부터 시작합니다. `first_frame`은 포함하고 `end_exclusive`는 포함하지 않습니다. `movie_s`는 편집된 영상의 시각입니다. `sim_step`은 50 Hz로 계산한 원 시연의 시점입니다. 같은 구간에서는 영상이 한 프레임 진행할 때 원 시연이 두 시점 진행합니다. 구간을 바꿀 때는 원 시연의 시각이 달라집니다. 2구간은 머신 조작부터 끝까지 기록했고 3구간에는 같은 성공 시연의 일부가 다시 나옵니다. 두 구간의 왼쪽 비교 정책은 서로 다릅니다.

`left_ml`와 `right_ml`은 해당 시점까지 추출한 커피에서 누적 유출량을 뺀 값입니다. 세척수는 제외합니다. `left_label`과 `right_label`에는 반올림과 0.1 mL 미만 표기를 반영했습니다. 3분 11.86초에 왼쪽, 3분 13.46초에 오른쪽 컵이 책상에 닿습니다.

## 기존 영상을 분리하거나 소리 바꾸기

Python 3.11 이상과 FFmpeg를 사용합니다. FFmpeg가 기본 경로에 없으면 `FFMPEG` 환경 변수에 실행 파일의 경로를 지정하세요. 명령은 저장소 최상위 폴더에서 실행하며 출력은 `build` 폴더에 저장합니다.

```sh
python tools/edit_media.py audio
python tools/edit_media.py preview
python tools/edit_media.py panels
python tools/edit_media.py remix --sound replacement.wav
```

- `audio`는 비디오와 스테레오 음향 트랙을 재인코딩 없이 각각 `silent.mp4`와 `mix.m4a`로 꺼냅니다.
- `preview`는 3분 3.48초의 양쪽 화면을 PNG로 확인합니다. `panels`는 같은 범위를 왼쪽과 오른쪽 영상으로 각각 출력합니다. 원본의 색상 표본 정렬을 유지하도록 상단 경계 한 줄을 포함합니다. 원래 프레임에서 잘라 낸 두 화면은 928 × 650 크기의 FFV1 영상이므로 충분한 디스크 여유가 필요합니다.
- `remix`는 새 오디오를 넣은 `new-mix.mp4`를 만듭니다. 영상은 복사하고 소리는 200초보다 짧으면 뒤에 무음을 채우고 길면 자릅니다.

## 음향의 출처와 해석

커피머신 녹음은 실제 연구실의 시연에서 가져왔습니다. 로봇과 주변 동작에는 합성한 모터음과 외부 효과음을 사용했습니다. 4,208개 행은 겹쳐 재생한 소리 층을 포함합니다. 물리적 사건 수를 의미하지 않습니다. `pan`이 음수이면 왼쪽, 양수이면 오른쪽이며 가운데 소리도 섞입니다. `gain_db`는 개별 소리를 배치할 때의 값입니다. 방의 반사음과 최종 음량 조절을 거친 실제 출력 음량과는 다릅니다.

공개 효과음의 출처는 [보고서 24쪽](../report/manuscript.ko.md#ref25)에 기록했습니다. [Kenney](https://kenney.nl/assets/impact-sounds)와 [Joseph Sardin](https://bigsoundbank.com/footsteps-shoe-on-concrete-s0514.html)의 CC0 음원입니다. 개인 촬영 녹음 전체와 편집 전의 개별 음원 트랙은 포함하지 않았습니다.
