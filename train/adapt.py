"""Adapt a trained model to real calls and test it only on calls it has not heard.

The Hindi clips in the public training data appear to be synthetic, so this measures what real speech adds.
Calls are split into folds; for each fold a fresh copy is tuned on the other calls (mixed half and half with the original
training data, so it does not forget) and scored on the held-out ones. The joined scores cover every call once.
Limit: the calls carry no speaker ids and a person may appear in two calls, so a little speaker overlap is possible.
"""
import argparse, gc, os, zlib
import numpy as np, torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from common import Clips, get_tokenizer, quick_metrics
from model import load
from train import Scorer, save_scores


def main(A):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base, calls, more = Clips(*[A.train] + ([A.real] if A.real else [])), Clips(A.calls), Clips(A.calls_all or A.calls)       # learn from `more`, score on `calls`
    ck_name = os.path.basename(A.ckpt).rsplit("_s", 1)[0]
    names = sorted(set(calls.meta.call), key=lambda c: zlib.crc32(str(c).encode()))
    of = {c: i % A.folds for i, c in enumerate(names)}
    fold, mfold, my = calls.meta.call.map(of).values, more.meta.call.map(of).values, more.meta.endpoint_bool.values.astype(int)
    assert not np.isnan(mfold.astype(float)).any(), "a call in --calls_all is missing from --calls"
    y, P, G = calls.meta.endpoint_bool.values.astype(np.float32), np.full(len(calls), np.nan), np.full(len(calls), np.nan)
    both = ConcatDataset([more, base])
    for f in range(A.folds):
        torch.manual_seed(A.seed * 100 + f); np.random.seed(A.seed * 100 + f)
        m, ck = load(A.ckpt, dev)
        tok = None if ck["args"]["mode"] == "audio" else get_tokenizer(ck["args"]["random_init"])
        w = np.zeros(len(both)); tr = np.flatnonzero(mfold != f)
        for k in (0, 1):
            j = tr[my[tr] == k]; w[j] = .25 / len(j)
            j = len(more) + np.flatnonzero(base.meta.endpoint_bool.values == bool(k)); w[j] = .25 / len(j)
        n = 2 * len(tr)
        dl = DataLoader(both, A.bs, sampler=WeightedRandomSampler(w, n * A.epochs), num_workers=A.workers, drop_last=True)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=A.lr, weight_decay=.01)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, total_steps=max(2, len(dl)), pct_start=.1)
        scaler, sc = torch.amp.GradScaler(dev, enabled=dev == "cuda"), Scorer(m, tok, dev, A.bs * 2, A.workers)
        more.augment = base.augment = True; base.offset = len(more); m.train(); tot = 0
        a, b = sc.inputs(more, slice(None)), sc.inputs(base, slice(None))
        rest = [None if p is None else torch.cat([p, q]) for p, q in zip(a, b)]
        for x, t, i in dl:
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(m(sc.mel(x.to(dev)), *[None if r is None else r[i.to(r.device)] for r in rest]).float(), t.to(dev))
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
        more.augment = base.augment = False
        te = np.flatnonzero(fold == f)
        _, P[te], G[te] = sc(calls, te)
        print(f"fold {f}: tuned on {len(tr)} clips, held out {len(te)}, loss {tot / len(dl):.3f}", quick_metrics(y[te], P[te]), flush=True)
        del m, opt, sch, scaler, sc, dl, ck, a, b, rest                              # free this fold before loading the next
        gc.collect(); torch.cuda.empty_cache() if dev == "cuda" else None
    assert not np.isnan(P).any()
    save_scores(A.out, f"{ck_name}-adapted_s{A.seed}", A.name, "equal", calls, y, P, G)
    print("all held-out calls", quick_metrics(y, P))


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("--ckpt", required=True); q.add_argument("--train", required=True); q.add_argument("--calls", required=True); q.add_argument("--calls_all"); q.add_argument("--real")
    q.add_argument("--name", default="calls"); q.add_argument("--out", default="runs"); q.add_argument("--folds", type=int, default=5)
    q.add_argument("--epochs", type=int, default=3); q.add_argument("--bs", type=int, default=32); q.add_argument("--lr", type=float, default=1e-5)
    q.add_argument("--workers", type=int, default=os.cpu_count()); q.add_argument("--seed", type=int, default=0)
    main(q.parse_args())
