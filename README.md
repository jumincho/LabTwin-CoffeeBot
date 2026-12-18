# LabTwin CoffeeBot

A simulated Unitree G1 prepares espresso, carries a paper cup on foot and releases it on a lab desk. The study compares policies at matched start poses and goal positions. People, doors, chairs and floor conditions vary across trials.

## Paper cup experiment

The cup stays a free rigid body through grasp, transport and release. The robot uses a two-finger gripper, a public walking policy and learned corrections for contact, motion and placement. A range check and the machine sequence use explicit rules. The public [method examples](paper_cup/README.md) isolate the liquid calculation, bean-level decision, delayed reward and PPO update. They run on synthetic inputs. The full laboratory scene, training runs, personal recordings and third-party assets remain private.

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
