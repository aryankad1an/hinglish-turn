"""Transcribe every clip once and save text.parquet next to it.

Hindi uses a Whisper tuned on spontaneous Indian speech: on real phone calls, large-v3-turbo produced gibberish and even
Icelandic (eval/diagnose.py prints them side by side). English uses large-v3-turbo.

The audio is cut to 200 ms after speech first, so the transcript never sees anything the live system would not have.
Runs one process per GPU: --shard 0/2 on the first and --shard 1/2 on the second.
"""
import argparse, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../train")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Clips, SR


def load_asr(name, dev):
    from transformers import WhisperProcessor, WhisperForConditionalGeneration, logging
    logging.set_verbosity_error()
    pr = WhisperProcessor.from_pretrained(name)
    m = WhisperForConditionalGeneration.from_pretrained(name).to(dev, torch.float16 if dev != "cpu" else torch.float32).eval()

    def run(xs, lang):
        f = pr(xs, sampling_rate=SR, return_tensors="pt").input_features.to(dev, m.dtype)
        with torch.no_grad():
            g = m.generate(f, language=lang, task="transcribe", num_beams=1, do_sample=False, max_new_tokens=96)
        return pr.batch_decode(g, skip_special_tokens=True)
    return run


def transcribe(folder, asr, bs, shard=(0, 1)):
    """asr: {language: function(list of audio, code) -> list of text}"""
    ds = Clips(folder, with_text=False); ds.trim = True       # the other GPU may have written its half already
    todo, out = np.arange(len(ds))[shard[0]::shard[1]], {}
    for lang, code in (("hin", "hi"), ("eng", "en")):
        idx = [i for i in todo if ds.meta.language[i] == lang and ds.meta.speech_end[i] >= 0]      # no speech found: leave empty
        for k in range(0, len(idx), bs):
            b = idx[k: k + bs]
            xs = [ds[i][0].numpy()[128000 - min(128000, int(ds.meta.n[i]) + 3200):] for i in b]
            out.update(zip(b, asr[lang](xs, code)))
            if k // bs % 50 == 0:
                print(folder, lang, k, "/", len(idx), out[b[0]][:80], flush=True)
    d = pd.DataFrame({"id": ds.meta.id[todo], "text": [out.get(i, "").strip() for i in todo], "language": ds.meta.language.values[todo]})
    d = d[d.language.isin(["hin", "eng"])].drop(columns="language")
    d.to_parquet(f"{folder}/text{shard[0]}.parquet" if shard[1] > 1 else f"{folder}/text.parquet")
    print(folder, len(d), "clips, empty:", round((d.text == "").mean(), 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folders", nargs="+", required=True)
    p.add_argument("--hin", default="ARTPARK-IISc/whisper-medium-vaani-hindi"); p.add_argument("--eng", default="openai/whisper-large-v3-turbo")
    p.add_argument("--bs", type=int, default=16); p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    i, n = map(int, a.shard.split("/"))
    dev = f"cuda:{i % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu"
    cache = {}

    def lazy(name):                                                      # load a model only if its language turns up
        def run(xs, code):
            if name not in cache:
                cache.clear(); torch.cuda.empty_cache(); cache[name] = load_asr(name, dev)
            return cache[name](xs, code)
        return run
    for f in a.folders:
        transcribe(f, {"hin": lazy(a.hin), "eng": lazy(a.eng)}, a.bs, (i, n))
