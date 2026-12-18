# Paper cup methods

This directory contains small, independently testable parts of the G1 experiment. All examples use synthetic data and run on a CPU.

## Run the checks

Use a Python environment with NumPy and PyTorch installed. Run this command from the repository root.

```sh
python paper_cup/check.py
```

The four checks test a level cup beside a tipping cup, a blocked or underfilled hopper, a batch containing an early collision and a failed preparation, and one optimizer update.

## How the components fit together

1. [Hopper decision](hopper.py) takes up to nine reconstructed surface heights per observation, expressed in metres above the bin floor. The sensor has to see the open bin for six consecutive readings. A shot needs 18 g plus a 2 g reserve. This rule assumes a flat bean surface.
2. [Tapered paper cup](surface.py) evaluates pose samples at 50 Hz. Supply positions in metres and unit quaternions in x, y, z, w order. Input shape is time by batch by seven. Output column 6 contains cumulative estimated loss in millilitres. Subtract it from the amount brewed so far to display the remaining amount. Large impacts can break the small-wave approximation.
3. [Task reward](rewards.py) computes progress and safety costs from a recorded trial. The placement result is assigned once to the last valid motion command. A preparation failure stays a failure even if no motion decision receives a gradient.
4. [PPO update](ppo.py) contains the actor, critic and clipped training step. The gradient check uses artificial observations and advantages. Training the complete controller requires the robot simulator, the underlying walking policy, the full observation pipeline and the private room.

## Sources

The [Isaac Lab project](https://github.com/isaac-sim/IsaacLab) supplied the simulation framework and the G1 walking baseline. The optimizer uses the clipped objective in [Schulman et al., Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). [Mayer and Krechetnikov, Walking with coffee](https://pubmed.ncbi.nlm.nih.gov/22680548/) motivated the free-surface approximation. The damping, cup dimensions, flow coefficients and mass threshold are simulation assumptions.
