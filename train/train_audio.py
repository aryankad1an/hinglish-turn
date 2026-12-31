"""Run 2 and 3 of the plan: audio-only model, plus the Smart Turn v3.2 baseline on the same clips."""
import argparse, json, math, os, time
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from common import Clips, LogMel, metrics, threshold_at
from model import AudioTurn


def scores(fn, ds, idx, bs, workers):
    ps, ys = [], []
    for x, y, _ in DataLoader(Subset(ds, idx), bs, num_workers=workers):
        ps.append(fn(x)); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def report(name, ds, fn, thr, bs, workers, boot):
    out = {}
    for mode, trim in (("standard", False), ("equal_silence", True)):
        ds.trim, ds.augment = trim, False
        y, p = scores(fn, ds, np.arange(len(ds)), bs, workers)
        m = ds.meta
        groups = {"all": np.ones(len(m), bool), "hin": (m.language == "hin").values, "eng": (m.language == "eng").values,
                  "human": (~m.synthetic.fillna(True).astype(bool)).values,
                  "hin_human": ((m.language == "hin") & ~m.synthetic.fillna(True).astype(bool)).values}
        out[mode] = {g: metrics(y[k], p[k], thr, boot) for g, k in groups.items()
                     if k.sum() >= 40 and 0 < y[k].sum() < k.sum()}
        np.savez(f"{A.out}/scores_{name}_{mode}.npz", y=y, p=p, id=m.id.values.astype(str))
    return out


def silence_probe(ds):
    """AUC from trailing silence length alone. Far from 0.5 means the raw clips leak the label."""
    from sklearn.metrics import roc_auc_score
    m = ds.meta[ds.meta.speech_end >= 0]
    return round(float(roc_auc_score(m.endpoint_bool.astype(int), 128000 - m.speech_end)), 4)


def main():
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    os.makedirs(A.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import WhisperModel, WhisperConfig
    if A.random_init:
        from transformers.models.whisper.modeling_whisper import WhisperEncoder
        enc = WhisperEncoder(WhisperConfig(d_model=384, encoder_layers=4, encoder_attention_heads=6, encoder_ffn_dim=1536))
    else:
        enc = WhisperModel.from_pretrained("openai/whisper-tiny").encoder
    model, mel = AudioTurn(enc).to(dev).float(), LogMel().to(dev)

    ds, test = Clips(A.train), Clips(A.test)
    # The dataset has no speaker ids, so validation is a random 5%. Speakers may overlap; the test set is separate.
    # The seed is fixed so that every run, whatever its --seed, uses the same validation clips.
    r = np.random.default_rng(0).permutation(len(ds))
    k = max(1, int(len(ds) * 0.05))
    va, tr = r[:k], r[k:]
    if A.overfit:
        tr = va = r[: A.overfit]
    print("train", len(tr), "val", len(va), "test", len(test), "| silence probe AUC: train", silence_probe(ds),
          "test", silence_probe(test), flush=True)
    print(ds.meta.groupby(["language", "endpoint_bool", "synthetic"], dropna=False).size(), flush=True)

    key = ds.meta.iloc[tr].language.astype(str) + ds.meta.iloc[tr].endpoint_bool.astype(str)
    w = 1 / key.map(key.value_counts()).values                      # balance language x label
    dl = DataLoader(Subset(ds, tr), A.bs, sampler=WeightedRandomSampler(w, len(tr)), num_workers=A.workers,
                    drop_last=len(tr) > A.bs, pin_memory=dev == "cuda",
                    worker_init_fn=lambda i: np.random.seed(torch.initial_seed() % 2**32))
    new = [p for n, p in model.named_parameters() if not n.startswith("audio.") and p.requires_grad]
    old = [p for n, p in model.named_parameters() if n.startswith("audio.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": old, "lr": A.lr}, {"params": new, "lr": 1e-3}], weight_decay=0.01)
    steps = max(1, len(dl) * A.epochs); warm = max(1, steps // 10)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) if s < warm
                                            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler, lossf = torch.amp.GradScaler(dev, enabled=dev == "cuda"), torch.nn.BCEWithLogitsLoss()

    @torch.no_grad()
    def fn(x):
        model.eval()
        with torch.autocast(dev, enabled=dev == "cuda"):
            return torch.sigmoid(model(mel(x.to(dev))).float()).cpu().numpy()

    best, bad = -1, 0
    for ep in range(A.epochs):
        ds.trim, ds.augment = True, not A.overfit
        model.train(); t, tot = time.time(), 0.0
        for i, (x, y, _) in enumerate(dl):
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = lossf(model(mel(x.to(dev))).float(), y.to(dev))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
            if i % 100 == 0:
                print(f"ep {ep} step {i}/{len(dl)} loss {loss.item():.4f}", flush=True)
        ds.augment = False
        y, p = scores(fn, ds, va, A.bs * 2, A.workers)
        m = metrics(y, p, 0.5, boot=0)
        print(f"== epoch {ep} loss {tot/len(dl):.4f} {time.time()-t:.0f}s val {m}", flush=True)
        if m["auc"] > best:
            best, bad = m["auc"], 0
            torch.save({"model": model.state_dict(), "thr": threshold_at(y, p), "epoch": ep, "val": m, "args": vars(A)},
                       f"{A.out}/audio_best.pt")
        else:
            bad += 1
            if bad >= 2 and not A.overfit:
                break
    if A.overfit:
        return
    ck = torch.load(f"{A.out}/audio_best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    res = {"seed": A.seed, "silence_probe_auc": {"train": silence_probe(ds), "test": silence_probe(test)},
           "ours_audio": {"thr": ck["thr"], "val": ck["val"], **report("ours", test, fn, ck["thr"], A.bs * 2, A.workers, A.boot)}}

    if not A.random_init:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        s = ort.InferenceSession(hf_hub_download("pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx"),
                                 providers=["CPUExecutionProvider"])
        base = lambda x: s.run(None, {"input_features": mel(x.to(dev)).cpu().numpy()})[0].reshape(-1)
        res["smart_turn_v3.2"] = {"thr": 0.5, **report("smartturn", test, base, 0.5, A.bs * 2, A.workers, A.boot)}
    json.dump(res, open(f"{A.out}/results.json", "w"), indent=1)
    for n in ("ours_audio", "smart_turn_v3.2"):
        for mode in ("standard", "equal_silence"):
            if n in res:
                print("\n", n, mode); print(pd.DataFrame(res[n][mode]).T.filter(regex="^(?!.*_ci)").to_string())


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--train", required=True); q.add_argument("--test", required=True); q.add_argument("--out", default="out")
    q.add_argument("--epochs", type=int, default=4); q.add_argument("--bs", type=int, default=32)
    q.add_argument("--lr", type=float, default=2e-5); q.add_argument("--workers", type=int, default=os.cpu_count())
    q.add_argument("--seed", type=int, default=0); q.add_argument("--boot", type=int, default=1000)
    q.add_argument("--overfit", type=int, default=0); q.add_argument("--random_init", action="store_true")
    A = q.parse_args()
    main()
