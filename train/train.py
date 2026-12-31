"""Train one model and score it on the test sets.

  python train.py --mode audio --train D/train --tests std=D/test calls=D/calls --out runs
  python train.py --mode text  ...
  python train.py --mode fused --init runs/audio_s0.pt runs/text_s0.pt ...

Writes runs/<mode>_s<seed>.pt and runs/scores/<mode>_s<seed>.<test>.<view>.npz for eval/evaluate.py.
"""
import argparse, json, math, os, time
import numpy as np, torch
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
from common import Clips, LogMel, encode, get_tokenizer, quick_metrics, threshold_at
import zlib
from model import build


class Scorer:
    """Runs a model over clips; tokens are prepared once per dataset."""
    def __init__(self, model, tok, dev, bs, workers):
        self.model, self.tok, self.dev, self.bs, self.workers = model, tok, dev, bs, workers
        self.mel, self.cache = LogMel().to(dev), {}

    def inputs(self, ds, i, drop_text=False, drop_ctx=False):
        """Everything the model takes besides the sound."""
        ids, mask, has = self.tokens(ds, i)
        x = [ids, mask, torch.zeros_like(has) if drop_text and has is not None else has]
        if hasattr(self.model, "set_scale"):
            if ("ctx", id(ds)) not in self.cache:
                self.cache["ctx", id(ds)] = torch.from_numpy(ds.ctx())
            c = self.cache["ctx", id(ds)][i].to(self.dev)
            x.append(torch.full_like(c, float("nan")) if drop_ctx else c)
        return x

    def tokens(self, ds, i):
        if self.tok is None:
            return None, None, None
        if id(ds) not in self.cache:
            ids, mask = encode(self.tok, ds.meta.text.tolist())
            self.cache[id(ds)] = (torch.from_numpy(ids), torch.from_numpy(mask), torch.tensor((ds.meta.text.str.strip() != "").values, dtype=torch.float32))
        return [t[i].to(self.dev) for t in self.cache[id(ds)]]

    @torch.no_grad()
    def __call__(self, ds, idx=None, drop_text=False, drop_ctx=False):
        self.model.eval()
        idx, ys, ps, gs = np.arange(len(ds)) if idx is None else idx, [], [], []
        for x, y, i in DataLoader(Subset(ds, idx), self.bs, num_workers=self.workers):
            z = self.inputs(ds, i, drop_text, drop_ctx)
            with torch.autocast(self.dev, enabled=self.dev == "cuda"):
                m = self.mel(x.to(self.dev))
                out, g = self.model.fuse(m, *z) if hasattr(self.model, "fuse") else (self.model(m, *z), torch.zeros(len(x)))
            ps.append(torch.sigmoid(out.float()).cpu().numpy()); gs.append(g.float().cpu().numpy()); ys.append(y.numpy())
        return np.concatenate(ys), np.concatenate(ps), np.concatenate(gs)


def save_scores(out, name, test, view, ds, y, p, g=None):
    os.makedirs(f"{out}/scores", exist_ok=True)
    np.savez(f"{out}/scores/{name}.{test}.{view}.npz", y=y, p=p, g=np.zeros(0) if g is None else g, id=np.array(ds.meta.id.tolist(), dtype="U"))


def silence_probe(ds):
    """AUC from trailing silence length alone. Far from 0.5 means the raw clips leak the label."""
    from sklearn.metrics import roc_auc_score
    m = ds.meta[ds.meta.speech_end >= 0]
    return round(float(roc_auc_score(m.endpoint_bool.astype(int), 128000 - m.speech_end)), 4)


def main(A):
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    os.makedirs(A.out, exist_ok=True)
    dev, name = "cuda" if torch.cuda.is_available() else "cpu", f"{A.mode}{A.tag}_s{A.seed}"
    model = build(A.mode, A.random_init, A.encoder, A.ctx).to(dev)
    core = model.base if A.ctx else model
    for f in A.init or []:                                       # fused: start from the two single-branch models
        sd = {k.removeprefix("base."): v for k, v in torch.load(f, map_location=dev, weights_only=False)["model"].items()}
        sd = {k: v for k, v in sd.items() if not k.startswith(("head.", "net.", "mean", "std"))}
        r = core.load_state_dict(sd, strict=False)
        assert not r.unexpected_keys, r.unexpected_keys
        print("loaded", len(sd), "tensors from", f)
    tok = None if A.mode == "audio" else get_tokenizer(A.random_init)
    ds = Clips(*[A.train] + ([A.real] if A.real else []))
    tests = {k: Clips(v) for k, v in (t.split("=") for t in A.tests)}
    if A.mode != "audio":
        assert ds.has_text and all(t.has_text for t in tests.values()), "run data/transcribe.py first"

    # No speaker ids in the source data, so validation is a random 5% and speakers may overlap. Fixed across seeds and modes.
    r = np.random.default_rng(0).permutation(len(ds))
    k = max(1, int(len(ds) * 0.05))
    va, tr = r[:k], r[k:]
    real = ds.meta.call.notna().values if A.real else np.zeros(len(ds), bool)
    if A.real:                                                    # judge checkpoints on real calls the model has not heard
        ok = real & (ds.meta.text.str.strip() != "").values if A.mode == "text" else real
        names = sorted(set(ds.meta.call[ok]), key=lambda c: zlib.crc32(c.encode()))
        held = ds.meta.call.isin(names[: max(1, len(names) // 8)]).values
        va, tr = np.flatnonzero(held), np.array([i for i in tr if not held[i]] + [i for i in va if not real[i]])
    if A.mode == "text":                                          # no transcripts for languages outside Hindi and English
        ok = (ds.meta.text.str.strip() != "").values; va, tr = va[ok[va]], tr[ok[tr]]
    if A.overfit:
        tr = va = tr[: A.overfit]
    print(name, "train", len(tr), "val", len(va), {k: len(v) for k, v in tests.items()}, "| silence probe AUC train", silence_probe(ds), flush=True)

    key = ds.meta.iloc[tr].language.astype(str) + ds.meta.iloc[tr].endpoint_bool.astype(str) + real[tr].astype(str)
    w = 1 / key.map(key.value_counts()).values                    # balance language x label x real or not
    if real[tr].any():                                            # half of every batch is real conversation
        share = np.where(real[tr], A.real_share, 1 - A.real_share)
        for part in (real[tr], ~real[tr]):
            w[part] /= w[part].sum()
        w = w * share
    dl = DataLoader(Subset(ds, tr), A.bs, sampler=WeightedRandomSampler(w, len(tr)), num_workers=A.workers, drop_last=len(tr) > A.bs,
                    pin_memory=dev == "cuda", worker_init_fn=lambda i: np.random.seed(torch.initial_seed() % 2**32))
    warmed = tuple(("base." if A.ctx else "") + k for k in ("audio.", "text.") + (("attn.", "proj.") if A.init else ()))
    if A.ctx:
        model.set_scale(torch.from_numpy(ds.ctx()[tr]).to(dev))
    old = [p for n, p in model.named_parameters() if n.startswith(warmed) and p.requires_grad]
    new = [p for n, p in model.named_parameters() if not n.startswith(warmed) and p.requires_grad]
    opt = torch.optim.AdamW([{"params": old, "lr": A.lr}, {"params": new, "lr": A.lr_new}], weight_decay=0.01)
    steps = max(1, len(dl) * A.epochs); warm = max(1, steps // 10)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) if s < warm
                                            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler, lossf = torch.amp.GradScaler(dev, enabled=dev == "cuda"), torch.nn.BCEWithLogitsLoss()
    score = Scorer(model, tok, dev, A.bs * 2, A.workers)

    best, bad, log, every = -1, 0, [], max(1, len(dl) // A.checks)

    def check(ep, loss, sec):
        nonlocal best, bad
        ds.augment = False
        y, p, _ = score(ds, va)
        m = quick_metrics(y, p)
        log.append({"epoch": ep, "train_loss": round(loss, 4), "seconds": round(sec), **m})
        print("==", log[-1], flush=True)
        if m["auc"] > best:
            best, bad = m["auc"], 0
            torch.save({"model": model.state_dict(), "thr": threshold_at(y, p), "log": log, "args": vars(A)}, f"{A.out}/{name}.pt")
        else:
            bad += 1
        ds.trim, ds.augment = True, not A.overfit
        model.train()

    for ep in range(A.epochs):
        ds.trim, ds.augment = True, not A.overfit
        model.train(); t, tot = time.time(), 0.0
        for i, (x, y, j) in enumerate(dl):
            z = score.inputs(ds, j)
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = lossf(model(score.mel(x.to(dev)), *z).float(), y.to(dev))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
            assert math.isfinite(loss.item()), "loss is not finite"
            if i % 100 == 0:
                print(f"ep {ep} step {i}/{len(dl)} loss {loss.item():.4f}", flush=True)
            if (i + 1) % every == 0 and len(dl) - i - 1 >= every:           # part-way checks: real calls are learned quickly
                check(round(ep + (i + 1) / len(dl), 2), tot / (i + 1), time.time() - t)
        check(ep + 1, tot / len(dl), time.time() - t)
        if bad >= 2 * A.checks and not A.overfit:
            break
    json.dump(log, open(f"{A.out}/{name}.log.json", "w"), indent=1)
    if A.overfit:
        best_auc = max(e["auc"] for e in log)
        assert best_auc > (0.9 if A.mode == "text" else 0.95), f"AUC {best_auc} on clips it was trained on: something is broken, do not start the full run"
        print("smoke test passed"); return
    model.load_state_dict(torch.load(f"{A.out}/{name}.pt", map_location=dev, weights_only=False)["model"])
    for test, d in tests.items():
        for view, trim in (("raw", False), ("equal", True)):      # raw = as published, equal = same 200 ms silence for all
            if view == "raw" and "call" in d.meta:
                continue                                          # call clips are already cut to 200 ms
            d.trim = trim
            y, p, g = score(d)
            save_scores(A.out, name, test, view, d, y, p, g)
            print(name, test, view, quick_metrics(y, p), flush=True)
            if A.mode == "fused":                                 # what happens when the transcript is late
                y, p, g = score(d, drop_text=True)
                save_scores(A.out, f"fused{A.tag}-no-text_s{A.seed}", test, view, d, y, p, g)
            if A.ctx and "call" in d.meta:                        # what happens when only the speaker can be heard
                y, p, g = score(d, drop_ctx=True)
                save_scores(A.out, f"{A.mode}{A.tag}-no-ctx_s{A.seed}", test, view, d, y, p, g)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--mode", choices=["audio", "text", "fused"], required=True)
    q.add_argument("--train", required=True); q.add_argument("--tests", nargs="+", required=True, help="name=folder")
    q.add_argument("--real", help="folder of clips cut from real calls (not the test calls)"); q.add_argument("--real_share", type=float, default=0.5)
    q.add_argument("--encoder", default="openai/whisper-tiny"); q.add_argument("--tag", default="", help="added to the output name")
    q.add_argument("--ctx", action="store_true", help="use the state of the conversation (ctx*.parquet)")
    q.add_argument("--checks", type=int, default=1, help="validations per epoch"); q.add_argument("--init", nargs="*"); q.add_argument("--out", default="runs")
    q.add_argument("--epochs", type=int, default=4); q.add_argument("--bs", type=int, default=32)
    q.add_argument("--lr", type=float, default=2e-5); q.add_argument("--lr_new", type=float, default=1e-3)
    q.add_argument("--workers", type=int, default=os.cpu_count()); q.add_argument("--seed", type=int, default=0)
    q.add_argument("--overfit", type=int, default=0); q.add_argument("--random_init", action="store_true")
    main(q.parse_args())
