"""Small CPU tests with fabricated values. These are not robot rollouts."""

import numpy as np
import torch
from hopper import estimate, permit
from ppo import Agent, seed_all, trainstep
from rewards import terms
from surface import height, replay, volume


def cup():
    amounts = torch.tensor([0.0, 45.0, 58.0, 82.0], dtype=torch.float64)
    assert torch.allclose(1e6 * volume(height(amounts * 1e-6)), amounts, atol=1e-6)
    pose = np.zeros((125, 2, 7))
    pose[:, :, 6] = 1
    a = np.linspace(0, np.pi, 75)
    pose[50:, 1, 3] = np.sin(a / 2)
    pose[50:, 1, 6] = np.cos(a / 2)
    loss = replay(pose, [60.0, 60.0])[:, :, 6]
    assert np.all(np.diff(loss, axis=0) >= -1e-8)
    assert (loss[:, 0] == 0).all() and 59 < loss[-1, 1] <= 60.000001


def beans():
    open_lid = np.full(10, 0.040)
    heights = np.full((10, 9), 0.008)
    assert permit(estimate(open_lid, heights))
    assert not permit(estimate(open_lid, heights / 2))
    assert not permit(estimate(open_lid * 0, heights))
    heights[4, :5] = np.nan
    assert estimate(open_lid, heights) is None
    assert permit(20) and not permit(19.99)


def delayed_reward():
    shape = (41, 3)
    y = {
        k: np.zeros(shape + (n,))
        for k, n in [
            ("base", 3),
            ("cup", 3),
            ("route", 2),
            ("pilot", 3),
            ("fluid", 8),
            ("actors", 6),
        ]
    }
    y["actors"][:] = 10
    out = {k: np.array([True, False, False]) for k in ("success", "placed")}
    for k in ("station", "dry"):
        out[k] = np.ones(3, dtype=bool)
    for k in ("invalid", "timed_out", "fall", "drop", "contact"):
        out[k] = np.zeros(3, dtype=bool)
    for k in ("first_hit", "first_spill", "first_fall", "first_rinse_loss", "first_drop"):
        out[k] = np.full(3, -1)
    out.update(lift=1, slip_mm=np.zeros(3), lat_mm=np.zeros(3))
    out["station"][2] = False
    out["contact"][1] = True
    out["first_hit"][1] = 17
    test = terms(y, out, np.array([[0.0, 0.0], [1.0, 0.0]]), start=0)
    assert test["mask"].sum(0).tolist() == [4, 2, 0]
    assert test["terminal_credit"].sum(0).tolist() == [1, 1, 0]
    assert test["reward"][1, 1] < -5 and test["reward"][-1, 0] > 8


def gradient():
    seed_all(123)
    model = Agent(188, 3, h=192)
    opt = torch.optim.Adam(model.parameters(), lr=1.4e-5)
    obs = torch.randn(64, 188)
    act, old, baseline = model.decide(obs, sample=True)
    start = model.policy[0].weight.detach().clone()
    adv = torch.linspace(-1, 1, 64)
    stats = trainstep(
        model, opt, obs, act, old, baseline, baseline + adv, adv, epochs=1, epsilon=0.16
    )
    assert np.isfinite(stats["policy"])
    assert not torch.equal(start, model.policy[0].weight)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for check in (cup, beans, delayed_reward, gradient):
        check()
        print(check.__name__, "passed")
