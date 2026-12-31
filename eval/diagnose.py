"""Is a surprising result real, or our mistake?  python eval/diagnose.py --std D/test --calls D/calls

1. Smart Turn must reproduce its published accuracy (about 0.93 Hindi, 0.95 English) on its own test set through our code.
2. How readable are the call transcripts, and does another speech recogniser do better?
3. Does the result on calls depend on how the labels or clips were cut?
"""
import argparse, os, sys, unicodedata
import numpy as np, pandas as pd, torch
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), p) for p in ("../train", "../data", ".")]
from common import Clips, LogMel, quick_metrics
from baselines import smart_turn, session
from sklearn.metrics import roc_auc_score


def deva(t):
    a = [c for c in t if c.isalpha()]
    return np.mean([unicodedata.name(c, "").startswith("DEVANAGARI") for c in a]) if a else np.nan


def score(s, x):
    mel, out = LogMel(), []
    for k in range(0, len(x), 32):
        out.append(s.run(None, {"input_features": mel(torch.from_numpy(x[k:k + 32])).numpy()})[0].reshape(-1))
    return np.concatenate(out)


def main(A):
    from huggingface_hub import hf_hub_download
    s, rng = session(hf_hub_download("pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx")), np.random.default_rng(0)
    print("== 1. Smart Turn on its own test set")
    d = Clips(A.std)
    for trim in (False, True):
        d.trim = trim
        for lang in ("hin", "eng"):
            i = rng.permutation(np.flatnonzero(d.meta.language == lang))[: A.n]
            print("cut to 200 ms" if trim else "as published", lang, quick_metrics(d.meta.endpoint_bool.values[i], score(s, np.stack([d[j][0].numpy() for j in i]))), flush=True)

    c = Clips(A.calls); c.trim = True
    m, y = c.meta, c.meta.endpoint_bool.values.astype(int)
    X = np.stack([c[i][0].numpy() for i in range(len(c))])
    print("== 2. Call audio and transcripts")
    e = np.abs(np.fft.rfft(X[:, -64000:] * np.hanning(64000), axis=1)) ** 2; hz = np.fft.rfftfreq(64000, 1 / 16000)
    hi = e[:, hz > 4000].sum(1) / e.sum(1); rms = 20 * np.log10(np.sqrt((X[:, -64000:] ** 2).mean(1)) + 1e-9)
    m["high_band"], m["db"], m["deva"] = hi, rms, m.text.map(deva)
    print("share of energy above 4 kHz (median):", np.median(hi).round(4), "| level dB (10/50/90%):", np.percentile(rms, [10, 50, 90]).round(1), "| clipped:", (np.abs(X) > .99).any(1).mean().round(3))
    print("transcripts mostly not Devanagari:", (m.deva < .5).mean().round(3))
    print(m.groupby("call").agg(clips=("id", "size"), db=("db", "median"), bad_text=("deva", lambda v: (v < .5).mean())).round(2).to_string())
    if torch.cuda.is_available():
        from transcribe import load_asr
        pick = rng.permutation(len(c))[: A.asr_n]
        T = {"turbo (current)": m.text.values[pick]}
        for name in A.asr:
            try:
                f = load_asr(name, "cuda:0"); out = []
                for k in range(0, len(pick), 16):
                    out += f([X[i][128000 - min(128000, int(m.n[i])):] for i in pick[k:k + 16]], "hi")
                T[name] = np.array([t.strip() for t in out]); del f; torch.cuda.empty_cache()
            except Exception as err:
                print(name, "failed:", str(err)[:200])
        for n, t in T.items():
            print(n, "| not Devanagari", np.mean([not deva(x) >= .5 for x in t]).round(3), "| words per second", np.median([len(x.split()) / max(.5, m.n[i] / 16000 - .2) for x, i in zip(t, pick)]).round(2))
        for k in range(14):
            print("--", m.id[pick[k]], round(m.n[pick[k]] / 16000, 1), "s"); [print("   ", n[:28].ljust(28), t[k][:150]) for n, t in T.items()]
    print("== 3. Smart Turn on calls, cut in different ways")
    p, g = score(s, X), m.gap_ms.values
    f = lambda k: f"AUC {roc_auc_score(y[k], p[k]):.3f} on {k.sum()}" if 0 < y[k].sum() < k.sum() else ""
    print("all", f(np.ones(len(y), bool)))
    for lo in (400, 800, 1500): print(f"HOLD pauses over {lo} ms removed (clearer 'still talking')", f((y == 1) | (g < lo)))
    print("replies within 1 s only", f((y == 0) | (g < 1000)), "| within 500 ms", f((y == 0) | (g < 500)))
    print("readable transcript", f((m.deva >= .5).values), "| louder half", f(rms > np.median(rms)), "| over 3 s of speech", f((m.n > 3 * 16000).values))
    a = m.assign(p=p, y=y).groupby("call").apply(lambda q: roc_auc_score(q.y, q.p) if 0 < q.y.sum() < len(q) else np.nan)
    print("per call:", a.round(2).to_dict())
    for cut in (0, 100, 400):                                               # audio with less or more silence than the 200 ms we use
        k = (200 - cut) * 16
        Z = np.stack([np.pad(x, (k, 0))[: 128000] if k > 0 else np.concatenate([x[-k:], np.resize(x[-1600:], -k)]) for x in X]).astype(np.float32)
        print(f"{cut} ms of silence after speech: AUC {roc_auc_score(y, score(s, Z)):.3f}")


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--std", required=True); q.add_argument("--calls", required=True); q.add_argument("--n", type=int, default=600)
    q.add_argument("--asr_n", type=int, default=160)
    q.add_argument("--asr", nargs="*", default=["openai/whisper-large-v3", "vasista22/whisper-hindi-large-v2", "ARTPARK-IISc/whisper-medium-vaani-hindi"])
    main(q.parse_args())
