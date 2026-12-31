import subprocess, sys, io, tempfile, numpy as np, soundfile as sf, pandas as pd
sys.path.insert(0, "data")
from cut_calls import label
# hand-made timeline: A pauses 0.6 s and continues, then B takes over; B says a short "haan" which must not count
A = [(0, 2), (2.6, 4), (9, 11), (12.5, 14)]; B = [(4.4, 8.5), (11.2, 11.5)]
got = [(round(e, 1), y) for e, _, y, *_ in label(A, B)]
assert got == [(2, False), (4, True)], got
assert [(round(e, 1), y) for e, _, y, *_ in label(B, A)] == [(8.5, True)]
# context at a pause must not change when the future changes
from context import NAMES, context
c1 = context(A, B, 11, 9); c2 = context([s for s in A if s[0] < 11], [s for s in B if s[0] < 11], 11, 9)
assert c1 == c2 and len(c1) == len(NAMES), "context looks into the future"
v = dict(zip(NAMES, np.expm1(c1))); assert abs(v["turn_s"] - 2) < 1e-6 and abs(v["other_last_s"] - 4.1) < 1e-6 and abs(v["other_ago_s"] - 2.5) < 1e-6 and abs(v["my_pause_med"] - .6) < 1e-6, v
# real speech through the whole script
SR = 16000
def say(t, v):
    x, sr = sf.read(io.BytesIO(subprocess.run(["espeak-ng", "-v", v, "--stdout", t], capture_output=True, check=True).stdout), dtype="float32")
    x = np.interp(np.arange(0, len(x), sr / SR), np.arange(len(x)), x); k = np.flatnonzero(abs(x) > .01); return x[k[0]:k[-1]]
tr, t, want = [[], []], .5, []
for r in range(4):
    for who, v in ((0, "hi"), (1, "hi+f3")):
        a, b = say("मुझे कल की फ्लाइट बुक करनी है और", v), say("मेरा दोस्त भी साथ में जाएगा", v)
        tr[who] += [(t, a)]; t += len(a) / SR; want.append((who, t, False)); t += .7
        tr[who] += [(t, b)]; t += len(b) / SR; want.append((who, t, True)); t += .4
out = np.random.default_rng(0).normal(0, .001, (int((t + 1) * SR), 2)).astype(np.float32)
for c in (0, 1):
    for s, x in tr[c]: out[int(s * SR): int(s * SR) + len(x), c] += x
want = want[:-1]                                        # the call ends after the last turn: nobody takes over
with tempfile.TemporaryDirectory() as d:
    sf.write(f"{d}/call1.wav", out, SR)
    subprocess.run([sys.executable, "data/cut_calls.py", "--calls", d, "--out", f"{d}/o", "--check", "5"], check=True, capture_output=True)
    m = pd.read_parquet(f"{d}/o/meta_000.parquet")
    hit = sum(any((m.speaker == f"call1_{'LR'[w]}") & (abs(m.pause_s - e) < .2) & (m.endpoint_bool == y)) for w, e, y in want)
    x = np.load(f"{d}/o/audio_000.npy")
    print(f"{hit}/{len(want)} expected clips found, {len(m)} produced, wrong label:",
          sum(any((m.speaker.iloc[i] == f"call1_{'LR'[w]}") and abs(m.pause_s.iloc[i] - e) < .2 and m.endpoint_bool.iloc[i] != y for w, e, y in want) for i in range(len(m))))
    sys.path.insert(0, "train"); from common import Clips; c = Clips(f"{d}/o"); print("loads in trainer:", len(c), c[0][0].shape)
