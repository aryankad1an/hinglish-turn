"""Turn the model's probability into a waiting time instead of a yes/no answer.

A sure "finished" gets a reply straight away, a doubtful pause gets a longer wait, a sure "still thinking" gets the full timeout.
The waits for each call are chosen on the other calls only, then compared with the plain silence timer that interrupts equally often.
"""
from itertools import combinations_with_replacement
import numpy as np

WAITS, BINS = np.array([200, 400, 600, 800, 1000, 1250, 1500]), 5
SEQ = np.array([s[::-1] for s in combinations_with_replacement(range(len(WAITS)), BINS)])     # never wait longer when the model is surer


def interrupted(gap, wait):
    return (gap > wait) | (wait <= WAITS[0])


def fit(p, y, gap, timer):
    """Shortest average wait that interrupts no more often than a fixed timer of `timer` ms."""
    edges = np.quantile(p, np.arange(1, BINS) / BINS)
    b = np.searchsorted(edges, p, side="right")
    hold = y == 0
    cut = np.array([[(interrupted(gap, w) & hold & (b == k)).sum() for w in WAITS] for k in range(BINS)])
    cost = np.array([[w * ((b == k) & ~hold).sum() for w in WAITS] for k in range(BINS)])
    c, d = cut[np.arange(BINS), SEQ].sum(1), cost[np.arange(BINS), SEQ].sum(1)
    ok = np.flatnonzero(c <= (gap[hold] > timer).sum())
    return edges, WAITS[SEQ[ok[np.lexsort((c[ok], d[ok]))[0]]]]


def held_out_waits(p, y, gap, call, timer):
    out = np.zeros(len(p))
    for c in np.unique(call):
        te = call == c
        edges, waits = fit(p[~te], y[~te], gap[~te], timer)
        out[te] = waits[np.searchsorted(edges, p[te], side="right")]
    return out


def measure(wait, y, gap, latency, w=None):
    """Interruption rate, mean reply delay, and the fixed timer that interrupts equally often."""
    w = np.ones(len(y)) if w is None else w
    h, c = w * (y == 0), w * (y == 1)
    rate = (h * interrupted(gap, wait)).sum() / h.sum()
    delay = (c * np.where(wait <= WAITS[0], wait + latency, wait)).sum() / c.sum()
    o = np.argsort(gap); left = 1 - np.cumsum(h[o]) / h.sum()
    timer = max(200.0, gap[o][np.flatnonzero(left <= rate + 1e-12)[0]])
    return rate, delay, timer


def compare(p, y, gap, call, latency, timer, boot=1000):
    wait = held_out_waits(p, y, gap, call, timer)
    rate, delay, same = measure(wait, y, gap, latency)
    u, gi = np.unique(call, return_inverse=True)
    rng, diff = np.random.default_rng(0), []
    for _ in range(boot):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[gi].astype(float)
        if (w * y).sum() and (w * (1 - y)).sum():
            _, d, s = measure(wait, y, gap, latency, w); diff.append(s - d)
    return {"target_timer_ms": timer, "interruptions": float(rate), "delay_ms": float(delay), "same_interruptions_timer_ms": float(same),
            "saved_ms": float(same - delay), "saved_ms_ci": [float(q) for q in np.quantile(diff, [.025, .975])]}
