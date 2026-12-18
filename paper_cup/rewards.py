"""Delayed rewards computed solely from the simulated trial. The actor sees none of these arrays.
All failures are retained, including failures before the first navigation command.
"""

import numpy as np


def first(mask):
    return np.where(mask.any(0), mask.argmax(0), len(mask))


def norm(x):
    return np.linalg.norm(x, axis=-1)


def terms(y, out, route, start=320, interval=10):
    # Input is the packed episode log or a dictionary of its columns, indexed at 50 Hz.
    l = int(out["lift"])
    xy = y["base"][:, :, :2]
    hand = y["cup"][:, :, :2]
    r = y["route"][:, :, 0]
    frames, n = xy.shape[:2]
    offset = l + start
    assert (frames - offset) % interval == 0
    k = (frames - offset) // interval

    def windows(x, mode="last"):
        x = x[offset:]
        w = x.reshape(k, interval, n, *x.shape[2:])
        if mode == "first":
            return w[:, 0]
        if mode == "max":
            return np.max(w, axis=1)
        if mode == "min":
            return np.min(w, axis=1)
        return w[:, -1]

    # Recover the instant of failure instead of allowing a later uncommanded recovery.
    end = np.zeros(n, dtype=np.int64) + frames
    for s in ["first_hit", "first_fall", "first_drop", "first_spill", "first_rinse_loss"]:
        f = out[s]
        end = np.minimum(end, np.where(f < 0, frames, f))
    # A command first used before path node 14 stays in the buffer. Later docking
    # states use the fixed approach controller, but receive no policy gradient.
    avail = first(windows(r, "first") >= 14)
    terminal = np.minimum(avail, np.clip(1 + (end - offset) // interval, 0, k))
    valid = (np.arange(k)[:, None] < terminal[None, :]) & out["station"][None, :]
    valid &= ~out["invalid"][None, :]
    again = np.zeros_like(valid)
    again[:-1] = valid[1:]
    last = valid & ~again
    coords = xy[offset - 1 :: interval]
    node = np.nan_to_num(r[offset - 1 :: interval]).astype(int).clip(0, len(route) - 1)
    path = np.r_[0.0, np.cumsum(norm(np.diff(route, axis=0)))]
    progress = path[node] - norm(route[node] - coords)
    delta = np.diff(progress, axis=0)
    u = windows(y["pilot"])
    du = np.diff(u, axis=0, prepend=u[:1] * 0.0)
    crest = windows(norm(y["fluid"][:, :, :2]), "max")
    low = np.empty((k, n), "f")
    # Rewards may inspect present distances, never a future position supplied to the actor.
    people = y["actors"][:, :, :6].reshape(frames, n, 3, 2)
    for t in range(0, k, 18):
        s = slice(offset + t * interval, offset + min(k, t + 18) * interval)
        q = people[s]
        b = norm(q - xy[s, :, None]) - np.array([0.475, 0.461, 0.50])
        c = norm(q - hand[s, :, None]) - np.array([0.335, 0.325, 0.376])
        low[t : t + 18] = np.minimum(b, c).reshape(-1, interval, n, 3).min((1, 3))
    cost = (0.225 - low).clip(0.0, 0.42)
    walking = (
        2.05 * delta.clip(-0.16, 0.24)
        - 0.032
        - 1.45 * cost
        - 0.036 * np.minimum((crest / 0.014) ** 2, 5.0)
    )
    walking -= 0.060 * (du**2).sum(2) + 0.015 * (u**2).sum(2)
    pay = np.where(out["success"], 8.5, -3.25)
    pay -= (
        5.0 * out["contact"]
        + 3.1 * (out["fall"] | out["drop"])
        + 2.3 * (~out["dry"])
        + 2.0 * out["timed_out"]
    )
    pay -= 0.0018 * np.minimum(np.nan_to_num(out["slip_mm"]), 550.0)
    pay += 0.72 * np.exp(-np.nan_to_num(out["lat_mm"]) / 5.0) * out["placed"]
    reward = np.where(valid, walking + last * pay, 0.0).astype("f")
    assert np.isfinite(reward).all() and (last.sum(0) == valid.any(0)).all()
    return {
        "reward": reward,
        "mask": valid,
        "keep": again,
        "terminal": terminal,
        "credit": pay,
        "progress": delta.astype("f"),
        "min_clearance": low,
        "crest": crest,
        "terminal_credit": last,
    }
