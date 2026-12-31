"""Fake two-channel calls spoken by espeak-ng, for dry runs: python tests/make_calls.py OUT COUNT"""
import io, subprocess, sys, os
import numpy as np, soundfile as sf
SR, r = 16000, np.random.default_rng(3)
P = ["मुझे कल की फ्लाइट बुक करनी है", "मेरा ऑर्डर अभी तक नहीं आया", "हमें दो कमरे चाहिए", "मैं घर जा रहा हूँ", "उसने मुझे कुछ नहीं बताया", "बिल बहुत ज़्यादा आया है"]
def say(t, v, s, p):
    x, sr = sf.read(io.BytesIO(subprocess.run(["espeak-ng", "-v", v, "-s", str(s), "-p", str(p), "--stdout", t], capture_output=True, check=True).stdout), dtype="float32")
    x = np.interp(np.arange(0, len(x), sr / SR), np.arange(len(x)), x); k = np.flatnonzero(abs(x) > .01); return x[k[0]:k[-1]]
os.makedirs(sys.argv[1], exist_ok=True)
for n in range(int(sys.argv[2])):
    seg, t = [], .5
    pr = [(int(r.integers(140, 190)), int(r.integers(25, 75))) for _ in (0, 1)]
    for k in range(16):
        c = k % 2
        for j in range(int(r.integers(1, 4))):
            last = r.random() < .45
            x = say(str(r.choice(P)) + (" और," if not last else "."), ["hi", "hi+f3"][c], *pr[c]); seg.append((c, t, x)); t += len(x) / SR
            if last: break
            t += r.uniform(.25, 1.9)
        t += r.uniform(.1, .7)
    y = r.normal(0, .002, (int((t + 1) * SR), 2)).astype(np.float32)
    for c, s, x in seg: y[int(s * SR): int(s * SR) + len(x), c] += x
    sf.write(f"{sys.argv[1]}/hi_{n:06d}.wav", y, SR)
