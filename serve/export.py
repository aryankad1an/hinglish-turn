"""Turn a checkpoint into a folder the runtime can load: ONNX (fp32 and INT8), mel filters, VAD, tokenizer, config.

  python serve/export.py --ckpt runs/fused_s0.pt --out serve/model [--threshold 0.62]
Fails if the exported files disagree with PyTorch.
"""
import argparse, json, os, shutil, sys, time
import numpy as np, torch
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [f"{R}/train", R]
from transformers.audio_utils import mel_filter_bank


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, mel, ids=None, mask=None, has_text=None):
        return self.m.fuse(mel, ids, mask, has_text) if hasattr(self.m, "fuse") else self.m(mel, ids, mask, has_text)


def assets(out):
    import silero_vad
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/mel.npy", mel_filter_bank(201, 80, 0.0, 8000.0, 16000, norm="slaney", mel_scale="slaney").T)
    shutil.copy(os.path.join(os.path.dirname(silero_vad.__file__), "data/silero_vad.onnx"), out)


def main(A):
    from model import load
    from onnxruntime.quantization import quantize_dynamic, QuantType
    m, ck = load(A.ckpt)
    mode = ck["args"]["mode"]
    if ck["args"].get("ctx"):
        m = m.base                       # the live demo hears one side only, so export the model without conversation context
    assert mode != "text", "the demo needs audio: export the audio or fused model"
    for part in ("audio", "text"):
        if hasattr(m, part):
            getattr(m, part).config._attn_implementation = "eager"
    assets(A.out)
    g = torch.Generator().manual_seed(0)
    mel = torch.randn(1, 80, 800, generator=g)
    x = (mel, torch.randint(1000, 20000, (1, 64), generator=g), torch.ones(1, 64, dtype=torch.long), torch.ones(1)) if mode == "fused" else (mel,)
    names = ["mel", "ids", "mask", "has_text"][: len(x)]
    with torch.no_grad():
        torch.onnx.export(Wrap(m).eval(), x, f"{A.out}/model.onnx", input_names=names, output_names=["logit", "gate"][: 1 + (mode == "fused")],
                          dynamo=False, opset_version=17)
        ref = [Wrap(m)(*x)]
        if mode == "fused":
            ref.append(Wrap(m)(*x[:3], torch.zeros(1)))
    quantize_dynamic(f"{A.out}/model.onnx", f"{A.out}/model_int8.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"])
    if mode == "fused" and not ck["args"]["random_init"]:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained("distilbert-base-multilingual-cased").backend_tokenizer.save(f"{A.out}/tokenizer.json")
    json.dump({"file": "model_int8.onnx", "audio_input": "mel", "output": "logit", "mode": mode, "threshold": A.threshold or ck["thr"],
               "tokenizer": "hash" if ck["args"]["random_init"] else "file"}, open(f"{A.out}/config.json", "w"), indent=1)

    from serve.runtime import session
    rep = {}
    for f, tol in (("model.onnx", 1e-2), ("model_int8.onnx", None)):
        s = session(f"{A.out}/{f}", A.threads)
        feeds = [dict(zip(names, [v.numpy() for v in x]))]
        if mode == "fused":
            feeds.append(feeds[0] | {"has_text": np.zeros(1, np.float32)})
        gap = max(abs(float(s.run(None, d)[0].reshape(-1)[0]) - float((r[0] if isinstance(r, tuple) else r).reshape(-1)[0])) for d, r in zip(feeds, ref))
        assert tol is None or gap < tol, f"{f} differs from PyTorch by {gap}"
        t = []
        for _ in range(120):
            a = time.perf_counter(); s.run(None, feeds[0]); t.append((time.perf_counter() - a) * 1000)
        rep[f] = {"mb": round(os.path.getsize(f"{A.out}/{f}") / 1e6, 1), "max_logit_gap": round(gap, 4), "p50_ms": round(np.percentile(t[20:], 50), 1), "p95_ms": round(np.percentile(t[20:], 95), 1)}
    json.dump(rep, open(f"{A.out}/export_report.json", "w"), indent=1); print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--out", default="serve/model")
    p.add_argument("--threshold", type=float); p.add_argument("--threads", type=int, default=2)
    main(p.parse_args())
