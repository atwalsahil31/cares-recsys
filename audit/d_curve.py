#!/usr/bin/env python
"""Matched-data learning curve. The information-matched GBT is trained on exactly the fine-tuned LLM's examples (same
deterministic sampling as llm_ft.build: 4,000 positives + 4,000 negatives from [t50, t80), shuffled; first n = nested
subset) with the same 10-video histories. Fine-tuned LLM curve points are read from audit_out/ftcurve_*/ (llm_ft_curve.py)
plus the original 8,000-example adapter. Both are Platt-recalibrated on 100 dev users x the same 200 videos (natural
rate) for level metrics. Reported: AUC, within-duration-bin AUC, full-menu regret, practitioner regret, ECE before/after."""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c_analysis import load_sims, c2, c4, duration, ROOT, KR  # noqa: E402

SIZES = [500, 1000, 2000, 4000, 8000]
lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))


def ece(p, y, b=10):
    q = np.quantile(p, np.linspace(0, 1, b + 1)); idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, b - 1)
    return float(sum(abs(p[idx == k].mean() - y[idx == k].mean()) * (idx == k).mean() for k in range(b) if (idx == k).any()))


def platt(Pd, Yd, P):
    o = ~np.isnan(Yd)
    m = LogisticRegression(C=1e6).fit(lg(Pd[o]).reshape(-1, 1), Yd[o].astype(int))
    return m.predict_proba(lg(P.ravel()).reshape(-1, 1))[:, 1].reshape(P.shape)


def gbt_curve():
    import audit, llm_sim
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sentence_transformers import SentenceTransformer
    a = argparse.Namespace(data_dir=os.path.join(HERE, "kr_local"), quick=False, dataset="kuairec", label="wr2", max_gt_users=4000)
    d = audit.load(a)
    P = audit.locate(a.data_dir)
    cap = pd.read_csv(P["kuairec_caption_category.csv"], lineterminator="\n", on_bad_lines="skip")
    cap = cap[pd.to_numeric(cap.video_id, errors="coerce").notna()].copy(); cap["video_id"] = cap.video_id.astype(int)
    daily = pd.read_csv(P["item_daily_features.csv"], usecols=["video_id", "video_duration"])
    dur = daily.groupby("video_id").video_duration.median() / 1000.0
    txt = llm_sim.describe(cap, dur.to_dict())
    st = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
    E = st.encode([txt.get(int(v), "") for v in range(d.nI)], batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    logdur = np.log1p(dur.reindex(np.arange(d.nI)).fillna(dur.median()).values)
    cat = d.cat
    tr = d.tr.sort_values("timestamp")
    liked = {u: (g.timestamp.values, g.video_id.values) for u, g in tr[tr.y > 0].groupby("user_id")}

    def feats(v, h):
        h = np.asarray(h[-10:], int)
        if len(h) == 0:
            return [logdur[v], 0, 0, 0, 0, 0, cat[v]]
        s = E[h] @ E[v]
        return [logdur[v], float(np.mean(logdur[h])), float(logdur[v] - np.mean(logdur[h])), float(np.mean(cat[h] == cat[v])),
                float(s.mean()), float(s.max()), cat[v]]
    late = tr[tr.timestamp >= tr.timestamp.quantile(0.5)]
    pos, neg = late[late.y > 0], late[late.y == 0]
    ex = pd.concat([pos.sample(4000, random_state=0), neg.sample(4000, random_state=1)]).sample(frac=1, random_state=2)
    X, y = [], []
    for u, v, ts, yy in zip(ex.user_id.values, ex.video_id.values, ex.timestamp.values, ex.y.values):
        t_, it = liked.get(u, (np.array([]), np.array([])))
        X.append(feats(v, it[t_ < ts])); y.append(yy)
    X, y = np.array(X), np.array(y)
    items = d.si[d.llm_i]
    dev_u = np.sort(np.random.default_rng(9).choice(d.dev_idx, 100, replace=False))
    def grid(us):
        out = []
        for u in us:
            _, it = liked.get(int(u), (np.array([]), np.array([])))
            out += [feats(int(v), it) for v in items]
        return np.array(out)
    Xt, Xd = grid(d.su[d.llm_u]), grid(d.su[dev_u])
    Yd = d.Y[np.ix_(dev_u, d.llm_i)]
    res = {}
    for n in SIZES:
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, categorical_features=[6], random_state=0,
                                             min_samples_leaf=max(5, n // 400)).fit(X[:n], y[:n])
        res[n] = (clf.predict_proba(Xt)[:, 1].reshape(300, 200), clf.predict_proba(Xd)[:, 1].reshape(100, 200))
    return res, Yd


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    Y, users, items, S, _ = load_sims()
    dur = duration(items)
    big = pd.read_csv(os.path.join(KR, "big_matrix.csv"), usecols=["video_id"])
    pop = big.video_id.value_counts().reindex(items).fillna(0).values.astype(float)
    G, Yd = gbt_curve()
    F = {}
    for n in SIZES:
        t = glob.glob(os.path.join(ROOT, "ftcurve_*", "**", f"curve_n{n}_test.npz"), recursive=True)
        dv = glob.glob(os.path.join(ROOT, "ftcurve_*", "**", f"curve_n{n}_dev.npz"), recursive=True)
        if n == 8000:
            t = [os.path.join(ROOT, "b4_3b", "llm_ft_out", "ft_finetuned.npz")]
            dv = glob.glob(os.path.join(ROOT, "ftcurve_*", "**", "curve_n8000ref_dev.npz"), recursive=True)
        if t and dv:
            F[n] = (np.load(t[0])["P"].astype(float), np.load(dv[0])["P"].astype(float))
    base = {k: v for k, v in S.items() if k.startswith("Trained") or k in ("Qwen2.5-7B", "InternLM2.5-7B")}
    out = {}
    o = ~np.isnan(Y)
    for model, curve in [("info-matched GBT", G), ("fine-tuned Qwen2.5-3B", F)]:
        for n, (Pt, Pd) in sorted(curve.items()):
            C = platt(Pd, Yd, Pt)
            r = c4(Y, {**base, "X": Pt}, pop=pop, B=300)["simulators"]["X"]["full_set"]
            out[f"{model} n={n}"] = {"AUC": float(roc_auc_score(Y[o], Pt[o])),
                                     "bins": c2(Y, {"X": Pt}, dur)["X"]["within_duration_bins_AUC"],
                                     "tau": r["tau"], "regret": r["regret"], "mean_raw": float(Pt[o].mean()),
                                     "ece_raw": ece(Pt[o], Y[o]), "mean_cal": float(C[o].mean()), "ece_cal": ece(C[o], Y[o])}
            v = out[f"{model} n={n}"]
            print(f"{model:24s} n={n:5d} AUC {v['AUC']:.3f} bins {v['bins']:.3f} tau {v['tau']:+.2f} regret {v['regret']:.3f} "
                  f"| mean {v['mean_raw']:.3f}->{v['mean_cal']:.3f} ECE {v['ece_raw']:.3f}->{v['ece_cal']:.3f}")
    json.dump(out, open(os.path.join(ROOT, "D_curve.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
