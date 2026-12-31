import sys; sys.path.insert(0, "train")
import numpy as np
from common import trim_tail, threshold_at, N, TAIL
rng = np.random.default_rng(0)
for tail in (0, 500, 3200, 9000, 40000):
    for n in (30000 + tail, N):
        x = np.zeros(N, np.float32); x[N-n:] = rng.normal(0, .001, n); end = N - tail
        x[end-16000:end] += .3
        y = trim_tail(x, end, N - n)
        assert len(y) == N and np.abs(y[N-TAIL:]).max() < .02 and abs(y[N-TAIL-1]) > .2, (tail, n)
y = np.r_[np.zeros(1000), np.ones(50)]; p = rng.random(1050)
assert (p[y == 0] >= threshold_at(y, p)).mean() <= .05
print("trim and threshold tests pass")
