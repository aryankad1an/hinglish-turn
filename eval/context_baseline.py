"""How far does timing alone go? No sound and no words, only the state of the conversation (data/context.py).

  python eval/context_baseline.py --real D/real --calls D/calls --out runs
Trained on calls in other languages, then scored once on the Hindi calls.
"""
import argparse, glob, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

MODEL = dict(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, class_weight="balanced", random_state=0)


def load(folder):
    m = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{folder}/meta_*.parquet"))), ignore_index=True)
    c = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{folder}/ctx*.parquet")))).set_index("id")
    m = m.drop(columns=[k for k in c if k in m]).join(c, on="id")
    assert m[list(c)].notna().all().all(), f"{folder}: context missing"
    return m, m[list(c)].values, m.endpoint_bool.values.astype(int), list(c)


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--real", required=True); q.add_argument("--calls", required=True); q.add_argument("--out", default="runs")
    A = q.parse_args()
    (mr, X, y, names), (mc, Xc, yc, _) = load(A.real), load(A.calls)
    m = HistGradientBoostingClassifier(**MODEL)
    p = cross_val_predict(m, X, y, groups=mr.call, cv=GroupKFold(5), method="predict_proba")[:, 1]
    print("other languages, held-out calls: AUC", round(roc_auc_score(y, p), 4))
    for n, v in sorted(((n, roc_auc_score(y, X[:, i])) for i, n in enumerate(names)), key=lambda z: -abs(z[1] - .5)):
        print(f"  {n:22s} alone {v:.3f}")
    p = m.fit(X, y).predict_proba(Xc)[:, 1]
    print("Hindi calls: AUC", round(roc_auc_score(yc, p), 4))
    os.makedirs(f"{A.out}/scores", exist_ok=True)
    np.savez(f"{A.out}/scores/context-only.calls.equal.npz", y=yc, p=p, g=np.zeros(0), id=np.array(mc.id.tolist(), dtype="U"))
