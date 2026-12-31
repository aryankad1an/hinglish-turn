"""Compare every scored system on one test set and write the results table, chart and error list.

  python eval/evaluate.py --runs runs --test calls --folder D/calls --latency 25
Thresholds are picked on a tuning part (whole calls, or 20% of clips) and applied to the rest. Nothing is tuned on the test part.
Intervals resample whole calls, because clips from one call are not independent.
"""
import argparse, glob, json, os, re, sys, zlib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policy
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../train"))

PAUSE, TIMEOUT, FCR = 200, 1500, 0.05
JOINERS = set("और लेकिन क्योंकि कि तो मतलब जैसे अगर पर मगर या फिर जो जब and but because so or if that when the to".split())
FILLERS = set("अं अम उम हम्म आह मतलब वो um uh hmm like".split())
NAMES = {"smart-turn-v3.2": "Smart Turn v3.2 (audio)", "namo-v1-hindi": "Namo v1 Hindi (text)", "namo-v1-hindi-punct": "Namo v1 Hindi (text, punctuation kept)",
         "audio": "Ours, audio only", "text": "Ours, text only", "fused": "Ours, fused", "fused-no-text": "Ours, fused, transcript missing",
         "fused-adapted": "Ours, fused, adapted to calls", "fused-int8": "Ours, fused, INT8", "audio-base": "Ours, audio only, Whisper Base", "audio-synth": "Ours, audio only, no real calls in training",
         "text-synth": "Ours, text only, no real calls in training", "fused-synth": "Ours, fused, no real calls in training",
         "fused-synth-no-text": "Ours, fused, no real calls in training, transcript missing",
         "combined-adapted": "Ours, sound (tuned on Hindi calls) + timing", "combined-zero-hindi": "Ours, sound + timing, no Hindi calls used",
         "context-only": "Conversation timing only (no sound, no words)", "audio-base-adapted": "Ours, audio only, Whisper Base, adapted to calls",
         "audio-base-ctx": "Ours, audio + context, Whisper Base", "audio-base-ctx-no-ctx": "Ours, audio + context, context missing",
         "audio-base-ctx-adapted": "Ours, audio + context, adapted to calls", "fused-base-ctx": "Ours, audio + text + context, Whisper Base",
         "fused-base-ctx-no-text": "Ours, audio + text + context, transcript missing", "fused-base-ctx-no-ctx": "Ours, audio + text + context, context missing",
         "fused-base-ctx-adapted": "Ours, audio + text + context, adapted to calls"}


def auc(y, p, w):
    """ROC AUC with weights; ties count half."""
    _, k = np.unique(p, return_inverse=True)
    pos, neg = np.bincount(k, w * y), np.bincount(k, w * (1 - y))
    return float((pos * (np.cumsum(neg) - neg / 2)).sum() / (pos.sum() * neg.sum()))


def thr_at(y, p, w, fcr=FCR):
    """Lowest threshold whose weighted false-cutoff rate is at most fcr."""
    h, hw = p[y == 0], w[y == 0]
    o = np.argsort(-h); h, hw = h[o], hw[o]
    c = np.cumsum(hw) / hw.sum()
    u, first = np.unique(-h, return_index=True)                          # distinct scores, highest first
    last = np.r_[first[1:], len(h)] - 1                                  # share cut off if we include that score
    bad = np.flatnonzero(c[last] > fcr + 1e-12)
    return float(np.nextafter(-u[bad[0]], np.inf)) if len(bad) else float(-u[-1])


def row(y, p, w, thr, gap, lat):
    hit = p >= thr
    P, H = w * y, w * (1 - y)
    tp, fp = (P * hit).sum(), (H * hit).sum()
    catch, cut = tp / P.sum(), fp / H.sum()
    r = {"f1": 2 * tp / (2 * tp + fp + P.sum() - tp), "acc": (tp + H.sum() - fp) / w.sum(), "auc": auc(y, p, w), "catch": catch, "false_cutoff": cut,
         "catch@5%": (P * (p >= thr_at(y, p, w))).sum() / P.sum(), "delay_ms": catch * (PAUSE + lat) + (1 - catch) * TIMEOUT}
    if gap is not None:
        r["cutoff_with_timeout"] = (H * (hit | (gap > TIMEOUT))).sum() / H.sum()      # the 1.5 s fallback interrupts too
        g, gw = gap[y == 0], w[y == 0]                                    # shortest plain timer that interrupts no more often
        o = np.argsort(g); s = 1 - np.cumsum(gw[o]) / gw.sum()
        r["same_cutoff_timer_ms"] = float(g[o][np.flatnonzero(s <= r["cutoff_with_timeout"] + 1e-12)[0]])
    return r


def load(A):
    import glob as G
    m = pd.concat(map(pd.read_parquet, sorted(G.glob(f"{A.folder}/meta_*.parquet"))), ignore_index=True)
    t = sorted(G.glob(f"{A.folder}/text*.parquet"))
    m["text"] = m.id.map(pd.concat(map(pd.read_parquet, t)).drop_duplicates("id").set_index("id").text).fillna("") if t else ""
    S = {}
    for f in sorted(glob.glob(f"{A.runs}/scores/*.{A.test}.{A.view}.npz")):
        z = np.load(f)
        s = pd.Series(z["p"].astype(float), index=z["id"]); s = s[~s.index.duplicated()]
        S[os.path.basename(f)[: -len(f".{A.test}.{A.view}.npz")]] = s.reindex(m.id).values
    assert S, "no score files found"
    bad = [k for k, v in S.items() if np.isnan(v).any()]
    assert not bad, f"scores missing for some clips: {bad}"
    return m, S


def more_tables(m, y, gap, call, S, A):
    """Waiting time by confidence, and whether the ranking survives stricter labels. First seed of each system."""
    one = {re.sub(r"_s\d+$", "", k): S[k] for k in sorted(S, reverse=True)}
    one = {k: one[k] for k in NAMES if k in one and k != "namo-v1-hindi-punct" and not k.endswith(("no-text", "no-ctx"))}
    wait = {k: {t: policy.compare(p, y, gap, call, A.latency, t, A.boot) for t in (800, 1200)} for k, p in one.items()}
    L = ["", "## Waiting longer when unsure", "", "The probability sets how long to wait. Waits for each call were chosen on the other calls. "
         "Each row is compared with the plain silence timer that interrupts equally often on the same clips.", "",
         "| System | Pauses interrupted | Mean reply delay | Timer with the same interruptions | Time saved per reply |", "| --- | --- | --- | --- | --- |"]
    for k, v in wait.items():
        for r in v.values():
            L.append(f"| {NAMES[k]} | {100 * r['interruptions']:.1f}% | {r['delay_ms']:.0f} ms | {r['same_interruptions_timer_ms']:.0f} ms | {r['saved_ms']:.0f} ms [{r['saved_ms_ci'][0]:.0f}, {r['saved_ms_ci'][1]:.0f}] |")
    labels = {}
    if "reply_s" in m:
        strict = np.where(y == 1, m.reply_s >= 2.0, gap <= 1000)           # they took over properly, or the speaker resumed quickly
        if min((strict & (y == k)).sum() for k in (0, 1)) >= 10:
            w = np.ones(len(y))
            labels = {k: [auc(y, p, w), auc(y[strict], p[strict], w[strict])] for k, p in one.items()}
            L += ["", "## Do doubtful labels change the result?", "", "Labels come from timing and nobody checked them by ear. This repeats the comparison on the clearest "
                  f"{int(strict.sum())} of {len(y)} clips: the other person spoke for at least 2 s, or the speaker resumed within 1 s.", "",
                  "| System | AUC, all clips | AUC, clearest clips |", "| --- | --- | --- |"]
            L += [f"| {NAMES[k]} | {a:.3f} | {b:.3f} |" for k, (a, b) in labels.items()]
    return {"waiting": wait, "labels": labels, "lines": L}


def main(A):
    m, S = load(A)
    if A.facts:
        f = pd.concat(map(pd.read_parquet, glob.glob(f"{A.facts}/meta_*.parquet"))).set_index("id")
        assert m.id.isin(f.index).all(), "--facts must come from the same calls"
        m["reply_s"] = f.reply_s.reindex(m.id).values
    y = m.endpoint_bool.values.astype(float)
    calls = "call" in m
    grp = m.call.values if calls else m.id.values
    if calls:
        names = sorted(set(grp), key=lambda c: zlib.crc32(str(c).encode()))
        tune = np.isin(grp, names[: max(1, round(len(names) * 4 / 22))])
    else:
        tune = np.array([zlib.crc32(str(i).encode()) % 5 == 0 for i in grp])
    te = ~tune
    gap = m.gap_ms.values.astype(float) if calls else None
    one = np.ones(len(m))
    thr = {k: thr_at(y[tune], p[tune], one[tune]) for k, p in S.items()}
    pts = {k: row(y[te], p[te], one[te], thr[k], None if gap is None else gap[te], A.latency) for k, p in S.items()}

    u, gi = np.unique(grp[te], return_inverse=True)
    rng, boots = np.random.default_rng(0), {k: [] for k in S}
    for _ in range(A.boot):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[gi].astype(float)
        if (w * y[te]).sum() == 0 or (w * (1 - y[te])).sum() == 0:
            continue
        for k, p in S.items():
            boots[k].append(row(y[te], p[te], w, thr[k], None, A.latency))
    boots = {k: pd.DataFrame(v) for k, v in boots.items()}

    out, ref = [], A.compare if A.compare in S else None
    for base in sorted({re.sub(r"_s\d+$", "", k) for k in S}, key=lambda b: list(NAMES).index(b) if b in NAMES else 99):
        ks = [k for k in S if re.sub(r"_s\d+$", "", k) == base]          # several seeds of the same model
        r = {"system": NAMES.get(base, base), "key": base, "seeds": len(ks)}
        for c in pts[ks[0]]:
            r[c] = float(np.mean([pts[k][c] for k in ks]))
            if len(ks) > 1:
                r[c + "_sd"] = float(np.std([pts[k][c] for k in ks], ddof=1))
            if c in boots[ks[0]]:
                b = np.mean([boots[k][c].values for k in ks], 0)
                r[c + "_ci"] = [float(q) for q in np.quantile(b, [.025, .975])]
                if ref and base != ref and c in ("auc", "catch@5%"):
                    d = b - boots[ref][c].values
                    r[f"{c}_vs_ref"] = [float(r[c] - pts[ref][c]), *map(float, np.quantile(d, [.025, .975]))]
        out.append(r)
    timer = None
    if calls:
        h = te & (y == 0)
        timer = {"system": "800 ms silence timer", "false_cutoff": float((gap[h] > 800).mean()), "delay_ms": 800.0}

    d = f"{A.runs}/report_{A.test}_{A.view}"; os.makedirs(d, exist_ok=True)
    info = {"test": A.test, "view": A.view, "clips_test": int(te.sum()), "clips_tuning": int(tune.sum()), "hold_tuning": int((1 - y[tune]).sum()), "complete": int(y[te].sum()), "hold": int((1 - y[te]).sum()),
            "groups": len(u), "resampled_by": "call" if calls else "clip", "latency_ms": A.latency, "compared_with": ref}
    json.dump({"info": info, "timer": timer, "systems": out}, open(f"{d}/results.json", "w"), indent=1)
    pc = lambda v: f"{100 * v:.1f}%"
    L = [f"# Results: {A.test} ({A.view})", "", f"{info['clips_test']} test clips ({info['complete']} COMPLETE, {info['hold']} HOLD) from {info['groups']} {info['resampled_by']}s; "
         f"thresholds chosen on {info['clips_tuning']} separate clips. Brackets are 95% intervals.", "",
         "| System | F1 | AUC | Turns caught at 5% false cutoffs | False cutoffs at the chosen threshold | Mean reply delay |", "| --- | --- | --- | --- | --- | --- |"]
    if timer:
        L.append(f"| {timer['system']} | | | | {pc(timer['false_cutoff'])} | 800 ms |")
    for r in out:
        ci = lambda c: f" [{100 * r[c + '_ci'][0]:.1f}, {100 * r[c + '_ci'][1]:.1f}]"
        L.append(f"| {r['system']}{' (mean of ' + str(r['seeds']) + ' seeds)' if r['seeds'] > 1 else ''} | {r['f1']:.3f} | {r['auc']:.3f} [{r['auc_ci'][0]:.3f}, {r['auc_ci'][1]:.3f}] | "
                 f"{pc(r['catch@5%'])}{ci('catch@5%')} | {pc(r['false_cutoff'])}{ci('false_cutoff')} | {r['delay_ms']:.0f} ms |")
    if info["hold_tuning"] < 100:
        L += ["", f"Warning: only {info['hold_tuning']} HOLD clips were available to choose thresholds, so the two right-hand columns are unstable. Rely on AUC."]
    if ref:
        L += ["", f"Difference from {NAMES.get(ref, ref)}:", ""]
        for r in out:
            if "auc_vs_ref" in r:
                a, c = r["auc_vs_ref"], r["catch@5%_vs_ref"]
                L.append(f"- {r['system']}: AUC {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}], turns caught {100 * c[0]:+.1f} points [{100 * c[1]:+.1f}, {100 * c[2]:+.1f}]"
                         + ("" if a[1] * a[2] > 0 else " (AUC difference could be noise)"))

    if calls:
        extra = more_tables(m, y, gap, grp, S, A)
        json.dump(extra, open(f"{d}/waiting_and_labels.json", "w"), indent=1)
        L += extra["lines"]

    main_k = next((k for k in S if k.startswith(A.focus)), None)
    if main_k:
        p, t = S[main_k], thr[main_k]
        words = m.text.str.replace(r"[^\w\s]", "", regex=True).str.split()
        lastw = words.apply(lambda w: w[-1].lower() if w else "")
        cut = {"ends on a joining word": lastw.isin(JOINERS), "ends on a filler": lastw.isin(FILLERS), "no transcript": m.text.str.strip() == "",
               "under 2 s of speech": m.n < 2 * 16000 + 3200, "2 to 6 s": (m.n >= 2 * 16000 + 3200) & (m.n < 6 * 16000), "over 6 s": m.n >= 6 * 16000}
        if calls:
            cut |= {f"HOLD pause {a} to {b} ms": (y == 0) & (gap >= a) & (gap < b) for a, b in ((200, 400), (400, 800), (800, 1500), (1500, 3001))}
        else:
            cut |= {"Hindi": m.language == "hin", "English": m.language == "eng", "human speech": ~m.synthetic.fillna(True).astype(bool)}
        L += ["", f"## Where '{NAMES.get(re.sub(r'_s[0-9]+$', '', main_k), main_k)}' succeeds and fails", "", "| Clips | Count | False cutoffs | Turns caught |", "| --- | --- | --- | --- |"]
        for k, v in cut.items():
            v = np.asarray(v) & te
            h, c = v & (y == 0), v & (y == 1)
            if v.sum() >= 10:
                L.append(f"| {k} | {v.sum()} | {pc((p[h] >= t).mean()) if h.sum() else ''} | {pc((p[c] >= t).mean()) if c.sum() else ''} |")
        e = m.assign(p=p, error=np.where((y == 0) & (p >= t), "cut off a speaker", np.where((y == 1) & (p < t), "waited too long", "")), margin=np.abs(p - t))[te]
        cols = [c for c in ("id", "error", "p", "gap_ms", "text", "dataset") if c in e]
        e[e.error != ""].sort_values("margin", ascending=False)[cols].head(50).to_csv(f"{d}/errors.csv", index=False)
        L += ["", "The 50 most confident mistakes are in errors.csv."]
    open(f"{d}/results.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
    if calls:
        chart(d, y[te], gap[te], {k: S[k][te] for k in S}, A)


def chart(d, y, gap, S, A):
    """Reply delay against interruptions, with the plain silence timer as the reference line."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid = "#191919", "#666666", "#e1e0d9"
    pick = [(k, n, c) for pre, n, c in ((A.focus, NAMES.get(A.focus, "Ours, fused"), "#257de0"), ("smart-turn", "Smart Turn v3.2", "#f47230"), ("namo-v1-hindi", "Namo v1 Hindi", "#00b894")) for k in [next((k for k in S if k.startswith(pre)), None)] if k]
    f, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200); f.patch.set_facecolor("#ffffff"); ax.set_facecolor("#ffffff")
    hold = y == 0
    T = np.arange(200, 1501, 20)
    x = np.array([(gap[hold] > t).mean() for t in T]); k = x <= .4
    ax.plot(100 * x[k], T[k], color=soft, lw=1.5, ls=(0, (4, 3)), label="Silence timer, any length")
    for key, n, c in pick:
        p = S[key]; t = np.unique(np.quantile(p, np.linspace(0, 1, 300)))
        fx = np.array([(((p >= q) | (gap > TIMEOUT))[hold]).mean() for q in t]); ca = np.array([(p[y == 1] >= q).mean() for q in t])
        dl = ca * (PAUSE + A.latency) + (1 - ca) * TIMEOUT; j = fx <= .4
        ax.plot(100 * fx[j], dl[j], color=c, lw=2, label=n)
    ax.set_xlim(0, 40); ax.set_ylim(0, 1550); ax.grid(color=grid, lw=.8); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(colors=soft, length=0, labelsize=9)
    ax.set_xlabel("Mid-turn pauses where the bot interrupts (%)", color=soft, fontsize=9.5); ax.set_ylabel("Mean reply delay (ms)", color=soft, fontsize=9.5)
    ax.set_title(f"Reply delay against interruptions, {A.test} test set", loc="left", color=ink, fontsize=11.5, fontweight="bold", pad=44)
    ax.text(0, 1.085, f"{len(y)} pauses. Lower and further left is better.", transform=ax.transAxes, color=soft, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=ink, loc="lower left", bbox_to_anchor=(-.01, 1.0), ncols=4, columnspacing=1.4, handlelength=1.8, borderaxespad=0.2); f.tight_layout(); f.savefig(f"{d}/delay_vs_interruptions.png"); plt.close(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs"); p.add_argument("--test", required=True); p.add_argument("--view", default="equal")
    p.add_argument("--folder", required=True); p.add_argument("--latency", type=float, required=True, help="measured p50 inference ms, from export_report.json")
    p.add_argument("--facts", help="folder from a newer run of data/cut_calls.py on the same calls, for the length of the reply")
    p.add_argument("--boot", type=int, default=1000); p.add_argument("--compare", default="smart-turn-v3.2"); p.add_argument("--focus", default="fused_")
    main(p.parse_args())
