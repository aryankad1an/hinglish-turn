"""Synthetic shards in the real schema, spoken by espeak-ng. COMPLETE = full sentence, HOLD = cut before its end.
Raw trailing silence is longer for COMPLETE on purpose, so the silence probe has a leak to find."""
import io, subprocess, sys
import numpy as np, soundfile as sf, pyarrow as pa, pyarrow.parquet as pq
S = {"hin": ["मुझे कल की फ्लाइट बुक करनी है", "मेरा ऑर्डर अभी तक नहीं आया और मुझे रिफंड चाहिए", "क्या आप मेरा नंबर बदल सकते हैं",
             "मैं घर जा रहा हूँ लेकिन रास्ता बंद है", "हमें दो कमरे चाहिए क्योंकि हम छह लोग हैं"],
     "eng": ["I want to book a flight for tomorrow", "My order has not arrived and I want a refund", "Can you change my phone number please",
             "I tried it twice but the page did not load", "We need two rooms because there are six of us"]}
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
for s in range(int(sys.argv[2])):
    rows = []
    for i in range(80):
        y, lang = bool(rng.integers(2)), str(rng.choice(["hin", "eng"]))
        w = str(rng.choice(S[lang])).split()
        text = " ".join(w) + "." if y else " ".join(w[: rng.integers(2, len(w))]) + ","
        wav = subprocess.run(["espeak-ng", "-v", {"hin": "hi", "eng": "en"}[lang], "-s", str(rng.integers(130, 190)),
                              "-p", str(rng.integers(20, 80)), "--stdout", text], capture_output=True, check=True).stdout
        x, sr = sf.read(io.BytesIO(wav), dtype="float64")
        k = np.flatnonzero(np.abs(x) > .01)
        x = x[: k[-1]]
        x = np.r_[x, np.zeros(int(sr * (rng.uniform(.3, .9) if y else rng.uniform(.05, .4))))] + 0
        x = x + rng.normal(0, .002, len(x))
        b = io.BytesIO(); sf.write(b, x, sr, format="FLAC")
        rows.append(dict(audio=dict(bytes=b.getvalue(), path=None), id=f"{s}-{i}", language=lang, endpoint_bool=y, midfiller=None,
                         endfiller=False, synthetic=bool(rng.integers(2)), spoken_text=None, dataset="fake"))
    pq.write_table(pa.Table.from_pylist(rows), f"{sys.argv[1]}_{s}.parquet", row_group_size=64)
