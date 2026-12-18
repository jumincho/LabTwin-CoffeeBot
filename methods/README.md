# 제어 정책과 훈련 코드

## 지금 실행할 수 있는 범위

저장소 루트에서 Python 3.11 이상과 NumPy로 `python methods/check.py`를 실행합니다. 평가용 1,024개 조건을 34개 열까지 다시 만들고, 직접 학습한 세 정책의 출력과 PyTorch에서 저장한 기준값을 비교합니다.

| 동작 | 가중치 | 입력 수 | 은닉층 너비 | 출력 수 | 선택한 갱신 회차 |
|---|---|---:|---:|---:|---:|
| 버튼과 원두통 조작 | [operate.npz](actors/operate.npz) | 12 | 64 | 4 | 42 |
| 운반 중 이동 | [navigate.npz](actors/navigate.npz) | 188 | 192 | 3 | 2,400 |
| 책상에 놓기 | [place.npz](actors/place.npz) | 21 | 96 | 7 | 40 |

각 파일은 학습 시점의 행동 평균을 내는 선형층 세 개와 검사용 입력 6개, 출력 6개를 담습니다. 숨은 두 층에 tanh를 적용합니다. `test_x`는 고정된 합성 입력이고 `test_y`는 원래 PyTorch 모델의 출력입니다. 출력은 실제 관절 명령으로 변환하기 전 값입니다. [추론 함수](check.py)는 NumPy로 구현했고 pickle을 읽지 않습니다. 가치함수와 최적화 상태는 포함하지 않아 이 가중치만으로 중단한 훈련을 그대로 재개할 수는 없습니다.

## 알고리즘을 살펴보는 순서

| 질문 | 코드 |
|---|---|
| 무엇을 무작위로 바꾸었나 | [조건 생성](src/scenario_draws.py), [행인과 가구의 이동](src/scenes.py), [복합 훈련의 대조군](src/compound_data.py) |
| 원두가 모자라면 어떻게 판단했나 | [거리 센서와 판독](src/paper_sensor.py), [기계 동작](src/dispenser.py) |
| 손 조작은 어떻게 배웠나 | [관측과 행동](src/skill.py), [접촉 훈련](src/touch_train.py), [검증 정책 선택](src/paper_select.py) |
| 이동과 정착은 어떻게 제어했나 | [이동 훈련](src/compound_train.py), [책상 접근과 내려놓기](src/place.py), [전 과정 제어](src/flight.py) |
| 보상과 정책을 어떻게 갱신했나 | [PPO](src/rl.py), [보상 귀속](src/credit.py), [전 과정 추가 훈련](src/delivery_train.py) |
| 유출량은 어떻게 계산했나 | [실시간 모형](src/wavecup.py), [독립 입자 검증](src/particlecheck.py), [CUDA 계산](src/particles.cu) |
| 성공 조건은 무엇인가 | [시험 할당](src/paper_holdout.py), [판정](src/benchmark.py), [짝지은 비교](src/audit_runs.py) |

## 재현할 때 필요한 환경

`src`는 실제 실험의 계산 방식과 제어 흐름을 추적할 수 있게 선별한 소스입니다. 조건을 만드는 함수는 GPU 의존성 없이 검사할 수 있도록 별도 모듈로 옮겼습니다. [기초 예제](../paper_cup/README.md)는 NumPy와 PyTorch가 있는 CPU에서 액면과 보상, PPO 갱신을 확인하는 용도입니다.

전체 실험에서는 Linux, Isaac Sim 6.2.0, Isaac Lab 3.0, PyTorch, CUDA와 NVIDIA의 G1 보행 정책을 사용했습니다. 실험 스크립트는 당시 상대 경로의 정밀 충돌 장면, 사전 생성한 상태와 거리장, 학습 단계별 체크포인트 및 원본 실행 기록을 참조합니다. 이 파일과 타사 로봇 자산은 배포하지 않습니다. 따라서 이 폴더의 전체 시뮬레이터를 새로 실행하려면 별도 준비가 필요합니다. 상위 폴더의 `bootstrap.py`는 초기 시연용입니다.
