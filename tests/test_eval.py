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
