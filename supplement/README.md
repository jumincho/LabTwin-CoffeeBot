# 복원과 실험에 사용한 추가 자료

최종 제출본은 [final](../final/README.md)에 있습니다. 이 폴더에서는 앞선 실험의 설계와 구현을 살펴볼 수 있습니다. 보존한 소스 간 상대 경로를 유지했습니다. 개인 촬영 파일 이름과 실행 위치를 드러내는 경로 표기 일부는 정리했습니다.

| 살펴볼 내용 | 자료 |
|---|---|
| 개발 환경 | [설치 당시 패키지 버전](environment/versions.txt), [실행 확인 코드](environment/checks) |
| 초기 모델과 실험 | [연구실 구성](studio), [커피머신 동작](coffee), [휴머노이드 시연](g1) |
| 공간 복원과 편집 | [복원 실험](research), [Blender 장면 작성](EditableBlender/build.py), [USD 내보내기](EditableBlender/export_usd.py) |
| 여러 시점 정합과 렌더링 | [좌표 정렬](V3/src/align_native.py), [관측 자료 처리](V3/src/fielddata.py), [실험 장면](V3/src/blender_take.py) |
| 종이컵과 이동 | [조건 할당](Paper/V3/src/paper_holdout.py), [제어 흐름](Paper/V3/src/flight.py), [훈련과 판정 자료](../experiments/README.md) |
| 추가 검증 | [액체 계산](V3/src/particlecheck.py), [독립 계산 결과](V3/records/analysis/h2_particles.json), [시점 변경 시험](V3/records/analysis/h2_time.json), [책상 조건](V3/records/analysis/worktop.json) |
| 비교 영상과 음향 | [비교 화면 구성](V3/src/course_film.py), [음향 합성](V3/src/score_polished.py), [음량과 동기화 확인](V3/src/master_sound.py) |

## 해석과 실행 범위

- [본시험 집계](V3/records/analysis/paper_complete.json)에는 정책별 결과와 짝지은 차이가 있습니다. 이전 컵과 종이컵, 주 시험과 별도 시험은 표본과 설정이 다릅니다. 전체 기록을 합산하면 중복이 생깁니다. 보고서의 기준은 [1,024개 조건의 분석](../experiments/analyze.py)에서 확인할 수 있습니다.
- 실험 당시의 실행 스크립트에는 입력 준비, 파일 생성 및 결과 기록 작업이 포함돼 있습니다. 실행 경로, 의존성과 출력 위치를 먼저 확인하세요. 서로 다른 시점에 사용한 파일은 같은 이름이라도 내용이 다를 수 있습니다.
- 원본 영상과 녹음, 스캔과 정밀 3D 장면, 타사 모델, 학습 재개용 전체 체크포인트 및 임시 상태는 포함하지 않습니다. 해당 입력을 요구하는 복원과 훈련, 원본 렌더링을 이 저장소만으로 그대로 다시 실행할 수는 없습니다.
- 공개 자료 자체의 검증은 최상위 폴더에서 `python tools/verify.py`로 실행합니다. 정책 세 개의 추론 예시는 [methods](../methods/README.md)에 있습니다.
