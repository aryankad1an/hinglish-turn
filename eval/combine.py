"""Combine sound with conversation timing in a two-weight formula, learned on calls the parts have not heard.

  python eval/combine.py --ckpt runs/audio-base_s0.pt --real D/real --calls D/calls --runs runs
combined-zero-hindi  weights learned on the validation calls in other languages; no Hindi call is used anywhere
combined-adapted     sound model tuned on Hindi calls; weights for each Hindi call are learned on the other Hindi calls
"""
import argparse, os, sys, zlib
import numpy as np, torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "../train")]
from common import Clips
from context_baseline import MODEL, load as with_context
from model import load
from train import Scorer, save_scores

logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
stack = lambda: LogisticRegression(class_weight="balanced", C=1.0)


def held_out(calls):
    """The validation calls of train.py for a sound model: an eighth of all calls, never trained on."""
    names = sorted(set(calls), key=lambda c: zlib.crc32(c.encode()))
    return np.isin(calls, names[: max(1, len(names) // 8)])


def read(runs, name, ids):
    z = np.load(f"{runs}/scores/{name}.calls.equal.npz")
    p = dict(zip(z["id"], z["p"]))
    return np.array([p[i] for i in ids])


def main(A):
    (mr, X, y, _), (mc, Xc, yc, _) = with_context(A.real), with_context(A.calls)
    time_r = cross_val_predict(HistGradientBoostingClassifier(**MODEL), X, y, groups=mr.call, cv=GroupKFold(min(5, mr.call.nunique())), method="predict_proba")[:, 1]
    time_c = HistGradientBoostingClassifier(**MODEL).fit(X, y).predict_proba(Xc)[:, 1]
    m, ck = load(A.ckpt); assert ck["args"]["mode"] == "audio" and not ck["args"].get("ctx") and ck["args"]["real"], "needs a sound-only model trained with --real"
    ds, va = Clips(A.real), np.flatnonzero(held_out(mr.call.values))
    assert (ds.meta.id.values == mr.id.values).all()
    _, snd, _ = Scorer(m, None, "cpu", 16, A.workers)(ds, va)
    f = lambda s, t: np.c_[logit(s), logit(t)]
    w = stack().fit(f(snd, time_r[va]), y[va])
    print(f"other languages, {len(va)} validation clips: sound {roc_auc_score(y[va], snd):.4f}, timing {roc_auc_score(y[va], time_r[va]):.4f}, weights {w.coef_[0].round(3).tolist()}")
    g = mr.call.values[va]; n = min(5, len(set(g)))
    if n > 1:                            # the number to choose models by: same calls as the "==" lines of train.py
        cv = cross_val_predict(stack(), f(snd, time_r[va]), y[va], groups=g, cv=GroupKFold(n), method="predict_proba")[:, 1]
        print(f"other languages, combined, weights from the other calls: {roc_auc_score(y[va], cv):.4f}")
    out = {"combined-zero-hindi": w.predict_proba(f(read(A.runs, os.path.basename(A.ckpt)[:-3], mc.id), time_c))[:, 1]}
    try:
        s = read(A.runs, "audio-base-adapted_s0", mc.id)
    except FileNotFoundError:
        s = None
    if s is not None:
        Z, p = f(s, time_c), np.zeros(len(yc))
        for c in np.unique(mc.call):
            te = (mc.call == c).values
            p[te] = stack().fit(Z[~te], yc[~te]).predict_proba(Z[te])[:, 1]
        out["combined-adapted"] = p
    for k, p in out.items():
        print(k, "Hindi calls AUC", round(roc_auc_score(yc, p), 4))
        save_scores(A.runs, k, "calls", "equal", Clips(A.calls), yc.astype(np.float32), p)


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--ckpt", required=True); q.add_argument("--real", required=True); q.add_argument("--calls", required=True)
    q.add_argument("--runs", default="runs"); q.add_argument("--workers", type=int, default=os.cpu_count()); torch.manual_seed(0)
    main(q.parse_args())
