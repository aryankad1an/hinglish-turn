"""Agreement between your ears and the timing-based labels.  python eval/kappa.py D/calls labels.csv"""
import glob, sys
import numpy as np, pandas as pd


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po, pe = (a == b).mean(), sum((a == k).mean() * (b == k).mean() for k in (0, 1))
    return (po - pe) / (1 - pe)


if __name__ == "__main__":
    m = pd.concat(map(pd.read_parquet, glob.glob(f"{sys.argv[1]}/meta_*.parquet"))).set_index("id")
    d = pd.read_csv(sys.argv[2]); d["your_label"] = d.your_label.fillna("").str.strip().str.upper()
    u = d[d.your_label.isin(["C", "H"])]
    a, b = (u.your_label == "C").astype(int), m.loc[u.id].endpoint_bool.astype(int).values
    r = np.random.default_rng(0); bs = [kappa(a.values[i], b[i]) for i in (r.integers(0, len(u), len(u)) for _ in range(1000)) if len(set(b[i])) == 2]
    print(f"{len(u)} clips judged, {(d.your_label == 'X').sum()} unclear\nagreement {np.mean(a.values == b):.1%}\nkappa {kappa(a, b):.2f} [{np.nanquantile(bs, .025):.2f}, {np.nanquantile(bs, .975):.2f}]")
    print("Below 0.7: tighten the rules in cut_calls.py or label by hand." if kappa(a, b) < .7 else "Good enough to report.")
    for i, k in u[a.values != b][["id", "your_label"]].itertuples(index=False):
        print("differs:", i, "you said", k)
