"""Turn two-channel phone calls into labelled end-of-turn clips, using who speaks next.

Each speaker is on their own channel, so the label comes from timing, not from a guess about the words:
  COMPLETE  the speaker stops and the other person takes over with at least 1 s of speech
  HOLD      the speaker stops for 200 ms to 3 s, then carries on while the other person stays silent
  dropped   overlap, short acknowledgements ("haan", "hmm"), long silences, anything unclear
Output has the same layout as prepare.py, so train.py can use it directly.
"""
import argparse, glob, json, math, os, sys
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from context import NAMES, context

SR, N, TAIL = 16000, 8 * 16000, 3200
MAX_HOLD, MAX_REPLY, MIN_TAKEOVER, MIN_TURN = 3.0, 2.0, 1.0, 1.0


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    assert x.shape[1] == 2, f"{path}: need two channels"
    g = math.gcd(sr, SR)
    return [resample_poly(x[:, c], SR // g, sr // g).astype(np.float32) for c in (0, 1)]


def segments(x, vad):
    import torch
    from silero_vad import get_speech_timestamps
    ts = get_speech_timestamps(torch.from_numpy(x), vad, sampling_rate=SR, min_silence_duration_ms=200,
                               min_speech_duration_ms=150, speech_pad_ms=0)
    return [(t["start"] / SR, t["end"] / SR) for t in ts]


def label(a, b):
    """a, b: speech segments of the speaker and the other person. Yields (pause start, turn start, label, gap, seconds the other person
    then spoke, seconds until this speaker spoke again)."""
    big = [s for s in b if s[1] - s[0] >= MIN_TAKEOVER]
    for i, (s, e) in enumerate(a):
        if any(bs < e + 0.05 and be > e - 0.3 for bs, be in b):            # other person is talking over the ending
            continue
        prev = max([be for bs, be in big if be <= e], default=0.0)         # the turn began after their last real turn
        turn = [x for x in a[: i + 1] if x[0] >= prev - 0.5]
        if not turn or sum(q - p for p, q in turn) < MIN_TURN:
            continue
        na = a[i + 1][0] if i + 1 < len(a) else math.inf
        nxt = next((x for x in b if x[0] >= e), (math.inf, math.inf))
        if na < nxt[0] and 0.2 <= na - e <= MAX_HOLD:
            yield e, turn[0][0], False, na - e, 0.0, na - e
        elif nxt[0] < na and nxt[0] - e <= MAX_REPLY:
            spoken = sum(max(0.0, min(be, na) - bs) for bs, be in b if e <= bs < na)
            if spoken >= MIN_TAKEOVER:
                yield e, turn[0][0], True, nxt[0] - e, spoken, na - e


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calls", required=True, help="folder with two-channel audio files")
    p.add_argument("--out")
    p.add_argument("--all_out", help="also save every clip here, without the per-speaker cap")
    p.add_argument("--per_speaker", type=int, default=30, help="max clips per speaker per label, so nobody dominates")
    p.add_argument("--dataset", default="datahive"); p.add_argument("--lang", default="hin"); p.add_argument("--prefix", default="")
    p.add_argument("--part", type=int, default=0, help="number of the output file, so several languages can share a folder")
    p.add_argument("--context_only", help="write only this file: the state of the conversation at every pause, for clips cut earlier")
    p.add_argument("--skip", default="", help="countries to leave out, from metadata.jsonl, for example IN,PK")
    p.add_argument("--check", type=int, default=0, help="optional: clips to export for checking by ear")
    a = p.parse_args()
    from silero_vad import load_silero_vad
    vad, rng, audio, rows = load_silero_vad(onnx=True), np.random.default_rng(0), [], []
    meta = [json.loads(q) for q in open(f"{a.calls}/metadata.jsonl")] if a.skip else []
    skip = {q["file_name"] for q in meta if {q["country_from"], q["country_to"]} & set(a.skip.split(","))}
    print("leaving out", len(skip), "calls") if a.skip else None
    for f in sorted(q for q in glob.glob(f"{a.calls}/*") if q.lower().endswith((".mp3", ".wav", ".flac", ".ogg")) and os.path.basename(q) not in skip):
        ch = load(f)
        seg = [segments(x, vad) for x in ch]
        name = os.path.splitext(os.path.basename(f))[0]
        for c in (0, 1):
            ev = list(label(seg[c], seg[1 - c]))
            for y in (False, True):
                e = [v for v in ev if v[2] == y]
                keep = set(rng.permutation(len(e))[: a.per_speaker])
                for k in range(len(e)):
                    end, start, _, gap, spoken, back = e[k]
                    ctx = dict(zip([f"ctx_{n}" for n in NAMES], context(seg[c], seg[1 - c], end, start)))
                    if a.context_only:
                        rows.append(dict(id=f"{a.prefix}{name}_{'LR'[c]}_{end:.2f}", **ctx)); continue
                    j = int(end * SR) + TAIL
                    x = ch[c][max(0, int(start * SR), j - N): j]
                    audio.append((np.pad(x, (N - len(x), 0)).clip(-1, 1) * 32767).astype(np.int16))
                    rows.append(dict(id=f"{a.prefix}{name}_{'LR'[c]}_{end:.2f}", language=a.lang, endpoint_bool=y, midfiller=None, endfiller=None,
                                     synthetic=False, dataset=a.dataset, n=len(x), speech_end=N - TAIL, call=a.prefix + name,
                                     speaker=f"{a.prefix}{name}_{'LR'[c]}", pause_s=round(end, 2), gap_ms=round(gap * 1000), in_test=k in keep,
                                     reply_s=round(spoken, 2), back_s=round(min(back, 999), 2), **ctx))
        print(name, "clips so far", len(rows), flush=True)
    if a.context_only:
        pd.DataFrame(rows).to_parquet(a.context_only); print(a.lang, "context for", len(rows), "pauses"); return
    os.makedirs(f"{a.out}/check" if a.check else a.out, exist_ok=True)
    d, audio = pd.DataFrame(rows), np.stack(audio)
    if a.all_out:                                                        # every clip, for adapting to the calls outside the test fold
        os.makedirs(a.all_out, exist_ok=True)
        np.save(f"{a.all_out}/audio_000.npy", audio); d.to_parquet(f"{a.all_out}/meta_000.parquet"); print("all clips", len(d))
    audio, d = audio[d.in_test.values], d[d.in_test].reset_index(drop=True)
    np.save(f"{a.out}/audio_{a.part:03d}.npy", audio); d.to_parquet(f"{a.out}/meta_{a.part:03d}.parquet")
    if not a.check:
        print(a.lang, len(d), d.endpoint_bool.value_counts().to_dict()); return
    pick = rng.permutation(len(d))[: a.check]
    for i in pick:
        sf.write(f"{a.out}/check/{d.id[i]}.wav", audio[i][N - d.n[i]:], SR)
    d.iloc[pick][["id", "call", "pause_s"]].assign(your_label="").to_csv(f"{a.out}/check/labels.csv", index=False)   # blind
    page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check.html")).read()
    open(f"{a.out}/check/index.html", "w").write(page.replace("[/*ids*/]", json.dumps([d.id[i] for i in pick])))
    print(d.groupby("endpoint_bool").agg(clips=("id", "size"), speakers=("speaker", "nunique"), gap_ms=("gap_ms", "median")))


if __name__ == "__main__":
    main()
