"""Score published models, or our exported ONNX files, on the same clips. Output matches train.py."""
import argparse, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../train"))
from common import Clips, LogMel, clean_text, encode, get_tokenizer, quick_metrics
from train import save_scores


def session(path):
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def batches(ds, bs=32):
    mel = LogMel()
    for k in range(0, len(ds), bs):
        yield mel(torch.stack([ds[i][0] for i in range(k, min(k + bs, len(ds)))])).numpy(), slice(k, min(k + bs, len(ds)))


def smart_turn(ds, path=None):
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx")
    s = session(path)
    return np.concatenate([s.run(None, {"input_features": m})[0].reshape(-1) for m, _ in batches(ds)])     # already a probability


def namo(ds, clean, repo="videosdk-live/Namo-Turn-Detector-v1-Hindi", sess=None, tok=None):
    """P(end of turn) from the transcript alone. Class 1 is 'End of Turn' in the published model card."""
    if sess is None:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer
        sess, tok = session(hf_hub_download(repo, "model_quant.onnx")), AutoTokenizer.from_pretrained(repo)
    out = []
    for t in ds.meta.text:
        e = tok(clean_text(t) if clean else t, truncation=True, max_length=512, return_tensors="np")
        z = sess.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})[0][0]
        out.append(1 / (1 + np.exp(z[0] - z[1])))
    return np.array(out)


def ours(ds, path, random_init=False):
    s = session(path)
    names = {i.name for i in s.get_inputs()}
    if "ids" in names:
        ids, mask = encode(get_tokenizer(random_init), ds.meta.text.tolist())
        has = (ds.meta.text.str.strip() != "").values.astype(np.float32)
    out = []
    for i, (m, k) in enumerate(m for m in batches(ds, 1)):
        f = {"mel": m}
        if "ids" in names:
            f |= {"ids": ids[k], "mask": mask[k], "has_text": has[k]}
        out.append(1 / (1 + np.exp(-s.run(None, {n: f[n] for n in names})[0].reshape(-1))))
    return np.concatenate(out)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--tests", nargs="+", required=True); q.add_argument("--out", default="runs")
    q.add_argument("--smart_turn_file"); q.add_argument("--skip", nargs="*", default=[])
    q.add_argument("--onnx", nargs="*", default=[], help="name=file.onnx for our exported models")
    q.add_argument("--random_init", action="store_true")
    A = q.parse_args()
    for test, folder in (t.split("=") for t in A.tests):
        ds = Clips(folder)
        for view, trim in (("raw", False), ("equal", True)):
            if view == "raw" and "call" in ds.meta:
                continue
            ds.trim = trim
            y = ds.meta.endpoint_bool.values.astype(np.float32)
            jobs = {}
            if "smart_turn" not in A.skip:
                jobs["smart-turn-v3.2"] = lambda: smart_turn(ds, A.smart_turn_file)
            if "namo" not in A.skip and ds.has_text:
                jobs["namo-v1-hindi"] = lambda: namo(ds, True)
                jobs["namo-v1-hindi-punct"] = lambda: namo(ds, False)
            for o in A.onnx:
                n, f = o.split("=")
                jobs[n] = lambda f=f: ours(ds, f, A.random_init)
            for n, fn in jobs.items():
                p = fn()
                save_scores(A.out, n, test, view, ds, y, p)
                print(n, test, view, quick_metrics(y, p), flush=True)
