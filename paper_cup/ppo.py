"""Batched actor, critic and clipped PPO update used across the skill learners."""

import random

import numpy as np
import torch
from torch import nn


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False


def mlp(n, h, m, scale=0.02):
    a = nn.Sequential(nn.Linear(n, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, m))
    for k in [0, 2, 4]:
        nn.init.orthogonal_(a[k].weight, np.sqrt(2) if k != 4 else scale)
        nn.init.zeros_(a[k].bias)
    return a


class Agent(nn.Module):
    def __init__(self, obs, act, h=96, sigma=0.53):
        super().__init__()
        self.config = {"obs": obs, "act": act, "h": h, "sigma": sigma}
        self.policy = mlp(obs, h, act)
        self.value = mlp(obs, h, 1, 1.0)
        self.logstd = nn.Parameter(torch.full((act,), np.log(sigma), dtype=torch.float32))

    def forward(self, o):
        return torch.distributions.Normal(
            self.policy(o), self.logstd.clamp(-3.0, 0.25).exp(), validate_args=False
        ), self.value(o).squeeze(-1)

    @torch.no_grad()
    def decide(self, o, sample=False):
        d, v = self(o)
        u = d.sample() if sample else d.mean
        return u, d.log_prob(u).sum(-1), v


def trainstep(
    agent,
    opt,
    o,
    u,
    log,
    v,
    ret,
    adv,
    mask=None,
    epochs=5,
    batches=4,
    epsilon=0.20,
    kl_target=0.026,
    ent=0.003,
):
    # Tensors flattened over time and environment, terminal rows masked before normalization.
    if mask is not None:
        o, u, log, v, ret, adv = [x[mask] for x in (o, u, log, v, ret, adv)]
    adv = (adv - adv.mean()) / (adv.std() + 1.0e-6)
    n = len(o)
    total = []
    for k in range(epochs):
        for j in torch.randperm(n, device=o.device).chunk(batches):
            d, x = agent(o[j])
            lr = d.log_prob(u[j]).sum(-1) - log[j]
            r = lr.exp()
            pi = -(adv[j] * r).minimum(adv[j] * r.clamp(1.0 - epsilon, 1.0 + epsilon)).mean()
            vf = 0.5 * (x - ret[j]).square().mean()
            en = d.entropy().sum(-1).mean()
            loss = pi + 0.6 * vf - ent * en
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(agent.parameters(), 0.7)
            opt.step()
            with torch.no_grad():
                kl = ((r - 1) - lr).mean()
                total.append(
                    torch.stack([pi, vf, en, gn, kl, ((r - 1).abs() > epsilon).float().mean()])
                )
        if float(kl) > kl_target * 1.5:
            break
    stats = dict(
        zip(
            ["policy", "critic", "entropy", "grad", "kl", "clipped"],
            torch.stack(total).mean(0).tolist(),
        )
    )
    stats["epochs"] = k + 1
    stats["std"] = agent.logstd.exp().detach().tolist()
    return stats
