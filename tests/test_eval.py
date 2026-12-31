import sys; sys.path[:0] = ["eval", "train"]
import numpy as np
from sklearn.metrics import roc_auc_score, cohen_kappa_score
from evaluate import auc, thr_at, row
from kappa import kappa
r = np.random.default_rng(1)
for ties in (False, True):
    y = (r.random(700) < .4).astype(float); p = np.clip(y * .3 + r.random(700) * .8, 0, 1); p = p.round(1) if ties else p
    w = r.integers(0, 4, 700).astype(float); rep = np.repeat(np.arange(700), w.astype(int))
    assert abs(auc(y, p, w) - roc_auc_score(y[rep], p[rep])) < 1e-9
    for one in (np.ones(700), w):
        t = thr_at(y, p, one); h = y == 0
        assert (one[h] * (p[h] >= t)).sum() / one[h].sum() <= .05 + 1e-9
        lower = p[h][p[h] < t]                                            # the next lower score would break the limit
        assert (one[h] * (p[h] >= lower.max())).sum() / one[h].sum() > .05
y = np.array([1, 1, 0, 0, 0, 0.]); p = np.array([.9, .2, .8, .1, .1, .1]); gap = np.array([300, 300, 900, 1600, 400, 250.])
z = row(y, p, np.ones(6), .5, gap, 20)
assert z["catch"] == .5 and z["false_cutoff"] == .25 and z["cutoff_with_timeout"] == .5 and z["delay_ms"] == .5 * 220 + .5 * 1500 and z["same_cutoff_timer_ms"] == 400, z
a, b = r.integers(0, 2, 200), r.integers(0, 2, 200); assert abs(kappa(a, b) - cohen_kappa_score(a, b)) < 1e-9
print("evaluation maths tests pass")

# waiting policy: useless scores save nothing, perfect scores reply at once and never interrupt
import policy
n = 2200; call = np.arange(n) % 22; y = (r.random(n) < .4).astype(float); gap = np.where(y == 1, r.uniform(200, 1500, n), 200 + r.exponential(700, n).clip(0, 2800))
for t in (800, 1200):
    bad, best = policy.compare(np.full(n, .5), y, gap, call, 20, t, 50), policy.compare(y + r.random(n) * .1, y, gap, call, 20, t, 50)
    rnd = policy.compare(r.random(n), y, gap, call, 20, t, 200)
    mid = policy.compare(y * .8 + r.normal(0, .5, n), y, gap, call, 20, t, 200)
    print({k: round(v["saved_ms"]) for k, v in dict(constant=bad, random=rnd, medium=mid, perfect=best).items()}, best["delay_ms"], [round(q) for q in rnd["saved_ms_ci"]])
    assert bad["saved_ms"] <= 60 and best["delay_ms"] < 700 and best["saved_ms"] > mid["saved_ms"] > 100 and abs(rnd["saved_ms"]) < 100
print("waiting policy ok")
