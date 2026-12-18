# LabTwin CoffeeBot

## 커피 한 잔을 옮기는 법

**[최종 제출 ZIP 다운로드](https://raw.githubusercontent.com/jumincho/LabTwin-CoffeeBot/main/final/202655251_hw2.zip)**

[최종 제출본](final/README.md)은 10쪽 보고서와 3분 20초 비교 영상입니다. [이전 버전](submission)은 편집 전의 24쪽 보고서와 영상입니다. [추가 연구 자료](supplement/README.md)에는 공간 복원과 시뮬레이션, 분석 및 음향 제작에 사용한 코드와 결과를 보관했습니다.

Unitree G1이 커피머신에서 세척수를 받고, 원두통을 열어 잔량을 확인한 뒤 에스프레소를 뽑습니다. 두 손가락으로 종이컵을 잡고 사람, 문, 의자와 젖은 바닥을 지나 책상에 내려놓는 과정을 시뮬레이션했습니다.

**[다른 AI와 편집을 시작하는 방법](HANDOFF.ko.md)**

[이전 보고서 PDF](submission/202655251_report.pdf)　[이전 영상 MP4 내려받기](https://raw.githubusercontent.com/jumincho/LabTwin-CoffeeBot/main/submission/202655251_video.mp4)　[본문과 그래프 읽기](report/manuscript.ko.md)

[![커피를 들고 통로로 돌아서는 로봇](report/images/page-01-1.jpg)](submission/202655251_video.mp4)

| 작업 | 시작할 파일 |
|---|---|
| 글과 표 수정 | [한국어 원고](report/manuscript.ko.md), [인쇄용 HTML](report/index.html), [편집 안내](report/README.md) |
| 영상과 음향 편집 | [장면별 시간표](editing/sections.csv), [영상 편집 안내](editing/README.md) |
| 수치 검산 | [조건별 결과와 학습 기록](experiments/README.md), [재계산한 요약](experiments/summary.json) |
| 제어와 훈련 코드 검토 | [실험 코드와 정책 가중치](methods/README.md), [기초 계산 예제](paper_cup/README.md) |

### 같은 1,024개 장면에서 운반을 비교한 결과

| 비교 조건 | 성공 | 성공률 |
|---|---:|---:|
| 운반 학습 전 | 132 | 12.89% |
| 기본 경로 학습 | 882 | 86.13% |
| 기존 유형 반복 | 829 | 80.96% |
| 복합 상황 훈련 후 주변 관측 제한 | 987 | 96.39% |
| 복합 상황 훈련 | 993 | 96.97% |

손 조작까지 초기화한 여섯 번째 조건은 전원을 켜지 못해 성공이 없었습니다. 위 표는 같은 손 조작과 내려놓기 정책으로 커피를 든 뒤 이동하는 능력을 비교합니다. 복합 상황 훈련 후에도 31건은 실패했고 그중 22건은 문과 의자가 함께 움직이는 조건이었습니다. 이 숫자는 16가지 조건을 같은 수로 섞어 만든 시뮬레이션의 결과입니다.

### 빠른 검증

Python 3.11 이상에서 NumPy를 설치하면 시험 조건, 정책 출력, 집계와 영상 시간표를 CPU로 확인할 수 있습니다.

```sh
python -m pip install numpy
python tools/verify.py
python tools/package.py --zip
```

패키지 도구는 최종 제출 ZIP을 검증한 뒤 동일한 `build/202655251_hw2.zip`을 만듭니다.

## Paper cup experiment

The [editing guide](HANDOFF.ko.md) links the final archive, the earlier editable Korean paper, image and chart assets, frame measurements, sound cues, 1,024 matched scenes under six conditions and selected actor weights. The CPU checks run offline once NumPy is available. The [research code](methods/README.md) records the simulator and training logic. Rerunning the full experiment also requires the private 3D scene, licensed robot assets, simulator and training intermediates. A range check and the machine sequence use explicit rules. The cup remains a free rigid body through contact, walking and release. These are simulation results.

## Earlier demonstration

The rest of this guide describes the first demonstration. Its walking policy, hand controller, cup support and conflict decision table differ from the paper cup experiment. The numbers below belong to the earlier system.

- [한국어 실험 노트](RESULTS.ko.md)
- [Reduced-model results](results/bench.json)
- [Isaac Lab runs](results/experiments.json)

### What was tested

| Trial in the original scene | Outcome | Estimated loss |
|---|---|---:|
| Full machine sequence, walking and release | Cup remained upright for 2.2 s after release | 0 mL |
| Hand policy with wave feedback masked | Reached the desk, exceeded the spill limit | 31.39 mL |
| Late pedestrian, high-level decision disabled | Contact and fall termination | Outside model range |
| Same pedestrian timing with learned decisions, then chair moving back | Yielded twice and placed the cup | 0 mL |
| Opening door, runner, low-friction bypass and occupied chair | Placed the cup | 0 mL |
| Direct low-friction traversal in a separate test | Placed the cup | 0 mL |

Each row describes one episode. These are demonstration results in simulation. Loss is a first-mode estimate at 50 Hz. The large-amplitude regime has substantial uncertainty. The repository ships a compact proxy course. Source photos, the private room mesh, workstation contents, raw videos, NVIDIA assets and full trajectories are omitted. Rebuilding with the proxy may produce different outcomes.

## Reproduce the learning experiments

Python 3.12, PyTorch, NumPy and SciPy are required. Training the hand policy uses CUDA. The small inference weights and training curves are checked in. Work in a copy for retraining because generated artifacts replace previous files.

```bash
python g1/benchmark.py
python g1/risk.py
python g1/learn.py
python g1/benchmark.py
```

* The hand policy trains on a randomized planar tracking task with fluid state and actuator lag. A shared linear Gaussian actor with tanh outputs commands horizontal acceleration. PPO ran 401 updates of 2,048 parallel trajectories × 80 steps. A learned critic is only used in training.
* The tabular Q learner uses a simplified conflict model with randomized durations, friction, speed and clearance. It selects advance, wait or bypass. Hazard categorization, route geometry, timing thresholds and command ramps are manually specified. The policy sees simulator state. Its simplified training benchmark is separate from the physical scene.
* NVIDIA's frozen locomotion network handles the legs. The right arm uses an ideal Cartesian servo with constrained inverse kinematics. Each command acts before reading the hand back from Isaac Lab. The controller has no access to future body poses. No offline arm optimization is needed.

## Isaac Lab recipe

Tested with Isaac Sim 6.2, Isaac Lab 3.0, RSL-RL 5.5.1, CUDA and a single RTX 4080 SUPER on Linux. Use the Python environment of [Isaac Lab](https://github.com/isaac-sim/IsaacLab) with SciPy, NumPy, Pillow and imageio-ffmpeg installed. Review the [NVIDIA terms](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) before using NVIDIA content. The optional assets flag fetches two files directly from NVIDIA and verifies SHA-256.

```bash
python bootstrap.py --assets
python g1/task.py
python g1/live.py --tag run
python g1/verify.py run
python g1/live.py --short --no-wave --tag ablated
python g1/live.py --short --traffic --late --blind --tag blind
python g1/live.py --short --traffic --late --tag careful
python g1/live.py --short --traffic --tag social
python g1/live.py --short --wet --tag rush
python g1/live.py --short --wet --direct --tag slip
python g1/verify.py ablated careful social rush slip
python g1/measures.py
TAKE=run python g1/live_bake.py
TAKE=run python g1/live_render.py
```

The preparation script creates a joint reference for the first 42.28 s. The live runner replays the preparation targets or starts shortly before grasp with `--short`. The walking controller and the hand policy then run in the loop. The verifier checks logged actor commands, the measured palm offset, the slosh integral, desk support height, post-release stability and hand withdrawal. It expects a complete placement trajectory. Inspect failed runs separately. Rendering uses the recorded poses and camera keyframes.

## Scope

The machine stage uses fixed pelvis support, prescribed reaches and spring-loaded switches. While carrying, the upright grasp is virtual and the arm is kinematically commanded. Its torque limits, finger friction and liquid reaction forces are unverified. At release a 290 g free cylinder inherits the cup position and horizontal velocity. PhysX handles its subsequent contact and rest. The moving people and chair have scripted motion and kinematic collision volumes. The puddle uses a coplanar patch with static and dynamic coefficients of 0.16 and 0.11. These tests do not establish real-world safety or generalized performance.

## References

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and the NVIDIA-hosted Unitree G1 asset and flat-velocity policy specified in [bootstrap.py](bootstrap.py)
- [Mayer and Krechetnikov, Walking with coffee](https://www.math.ualberta.ca/~rkrechet/files/publications/pre2012.pdf) for the cylindrical vessel frequency. The damping and overflow coefficients are modeling assumptions.
