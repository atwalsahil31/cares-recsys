#!/usr/bin/env python
"""Addendum C analyses on the KuaiRec 300 users x 200 videos subset (exploratory, requested by reviewers).

C2  duration-only baseline; AUC of every simulator within duration quintiles (pooled pairs) and its average.
C3  information-matched trained baseline: gradient-boosted trees with NO user/item IDs, using only what the LLM prompt
    contains (the user's 20 most recent rewatched videos and the candidate's caption, category and duration), trained on
    logged interactions from the training window with histories strictly before each interaction.
C4  policy values with user-bootstrap CIs, regret of each simulator's chosen policy, bootstrap winner frequencies, under
    (a) the full common policy set and (b) leaving the simulator's own greedy policy out; 100-user subset with all models.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "audit_out")
KR = os.path.join(HERE, "kr_local", "KuaiRec 2.0", "data")
sys.path.insert(0, HERE)


def load_sims():
    T = np.load(os.path.join(ROOT, "var7", "llm_var_out", "truth.npz"))
    Y, users, items = T["Y"].astype(float), T["users"], T["items"]
    L = [np.load(f) for f in sorted(glob.glob(os.path.join(ROOT, "v2", "results", "llm_subset_seed*.npz")))]
    S = {f"Trained {f}": np.mean([z[f"P_{f}"][:-1].astype(float).mean(0) for z in L], 0) for f in ["MF", "DeepFM", "TwoTower"]}
    nice = {"Qwen2.5-3B-Instruct": "Qwen2.5-3B", "Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Yi-1.5-9B-Chat": "Yi-1.5-9B",
            "internlm2_5-7b-chat": "InternLM2.5-7B"}
    for f in sorted(glob.glob(os.path.join(ROOT, "llm", "llm_out", "llm_*.npz"))):
        S[nice[os.path.basename(f)[4:-4]]] = np.load(f)["P"]
    for f in sorted(glob.glob(os.path.join(ROOT, "var7", "llm_var_out", "var_*.npz"))):
        v = os.path.basename(f)[4:-8].split("_")[-1]
        S[f"Qwen2.5-7B {dict(enjoy='enjoy', fewshot='few-shot', prob='0-100')[v]}"] = np.load(f)["P"]
    S["Qwen2.5-7B agent"] = np.load(os.path.join(ROOT, "b5", "llm_b_out", "agent_Qwen2.5-7B-Instruct.npz"))["P"]
    S["Qwen2.5-32B agent"] = np.load(os.path.join(ROOT, "b5_32", "llm_b_out", "agent_Qwen2.5-32B-Instruct-AWQ.npz"))["P"]
    S["Qwen2.5-3B zero-shot (10-hist)"] = np.load(os.path.join(ROOT, "b4_3b", "llm_ft_out", "ft_zeroshot_10hist.npz"))["P"]
    S["Qwen2.5-3B fine-tuned"] = np.load(os.path.join(ROOT, "b4_3b", "llm_ft_out", "ft_finetuned.npz"))["P"]
    S100 = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "var32", "llm_var_out", "var_*.npz"))):
        v = os.path.basename(f)[4:-8].split("_")[-1]
        S100[f"Qwen2.5-32B {dict(base='', fewshot='few-shot', prob='0-100')[v]}".strip()] = np.load(f)["P"]
    for f in glob.glob(os.path.join(ROOT, "c1_*", "llm_var_out", "var_*stats*.npz")):
        P = np.load(f)["P"]
        (S if P.shape[0] == 300 else S100)["Qwen2.5-%s + platform stats" % ("7B" if "7B" in f else "32B")] = P
    return Y, users, items, S, S100


def duration(items):
    daily = pd.read_csv(os.path.join(KR, "item_daily_features.csv"), usecols=["video_id", "video_duration"])
    return daily.groupby("video_id").video_duration.median().reindex(items).values / 1000.0


def c2(Y, S, dur, nbins=5):
    o = ~np.isnan(Y)
    D = np.broadcast_to(dur[None, :], Y.shape)
    ok = o & ~np.isnan(D)
    S = dict(S, **{"Duration only (shorter = higher)": -D})
    edges = np.nanquantile(dur, np.linspace(0, 1, nbins + 1))
    b = np.clip(np.searchsorted(edges, D, side="right") - 1, 0, nbins - 1)
    out = {}
    for k, P in S.items():
        per = []
        for j in range(nbins):
            m = ok & (b == j)
            if 0 < Y[m].sum() < m.sum():
                per.append((m.sum(), roc_auc_score(Y[m], P[m])))
        w = np.array([n for n, _ in per]); a = np.array([x for _, x in per])
        out[k] = {"AUC": float(roc_auc_score(Y[ok], P[ok])), "within_duration_bins_AUC": float((w * a).sum() / w.sum()),
                  "per_bin": [round(x, 3) for x in a]}
    return out


def c3(Y, users, items, cold_items=0):
    """Information-matched trained baseline (no IDs). cold_items > 0: cold-start variant (see audit.load)."""
    import audit, llm_sim
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sentence_transformers import SentenceTransformer
    import argparse
    a = argparse.Namespace(data_dir=os.path.join(HERE, "kr_local"), quick=False, dataset="kuairec", label="wr2", max_gt_users=4000,
                           cold_items=cold_items)
    d = audit.load(a)
    P = audit.locate(a.data_dir)
    cap = pd.read_csv(P["kuairec_caption_category.csv"], lineterminator="\n", on_bad_lines="skip")
    cap = cap[pd.to_numeric(cap.video_id, errors="coerce").notna()].copy()
    cap["video_id"] = cap.video_id.astype(int)
    daily = pd.read_csv(P["item_daily_features.csv"], usecols=["video_id", "video_duration"])
    dur = (daily.groupby("video_id").video_duration.median() / 1000.0)
    txt = llm_sim.describe(cap, dur.to_dict())
    vids = np.arange(d.nI)
    st = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
    E = st.encode([txt.get(int(v), "") for v in vids], batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    cat = d.cat
    logdur = np.log1p(dur.reindex(vids).fillna(dur.median()).values)
    tr = d.tr.sort_values("timestamp")
    liked = {u: (g.timestamp.values, g.video_id.values) for u, g in tr[tr.y > 0].groupby("user_id")}

    def feats(u, v, hist):
        h = np.asarray(hist[-20:], int)
        if len(h) == 0:
            return [logdur[v], 0, 0, 0, 0, 0, cat[v]]
        sims = E[h] @ E[v]
        return [logdur[v], float(np.mean(logdur[h])), float(logdur[v] - np.mean(logdur[h])), float(np.mean(cat[h] == cat[v])),
                float(sims.mean()), float(sims.max()), cat[v]]
    late = tr[tr.timestamp >= tr.timestamp.quantile(0.5)].sample(80000, random_state=0)
    X, y = [], []
    for u, v, ts, yy in zip(late.user_id.values, late.video_id.values, late.timestamp.values, late.y.values):
        t_, it = liked.get(u, (np.array([]), np.array([])))
        X.append(feats(u, v, it[t_ < ts])); y.append(yy)
    X, y = np.array(X), np.array(y)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, categorical_features=[6], random_state=0).fit(X, y)
    Xe = []
    for u in users:
        _, it = liked.get(int(u), (np.array([]), np.array([])))
        Xe += [feats(int(u), int(v), it) for v in items]
    return clf.predict_proba(np.array(Xe))[:, 1].reshape(Y.shape)


def load_recs(variant="warm", seed=0):
    """Named recommenders (addendum F, recsys_baselines.py): top-10 by their own score; recommenders only, never simulators."""
    f = os.path.join(ROOT, "recsys", f"recsys_{variant}_seed{seed}.npz")
    if not os.path.exists(f):
        return {}
    z = np.load(f)
    R = {nm: z[f"S_{k}"].astype(float) for k, nm in [("BPR", "BPR-MF"), ("LightGCN", "LightGCN"), ("SASRec", "SASRec")]
         if f"S_{k}" in z}
    mp = os.path.join(ROOT, "recsys", f"mostpop_{variant}.npy")
    if os.path.exists(mp) and R:
        c = np.load(mp)
        n = next(iter(R.values())).shape[0]
        R["MostPop (likes)"] = np.broadcast_to(c[None, :] + 1e-6 * np.arange(len(c))[None, :], (n, len(c))).copy()
    return R


def c4(Y, S, nov=None, pop=None, n=None, B=1000, seed=0, policy_from=None, recs=None, topk=10):
    n = n or Y.shape[0]
    Yn = Y[:n]
    rng = np.random.default_rng(seed)
    top10 = lambda M, _k=topk: np.argsort(-M, 1)[:, :_k]
    pols = {f"greedy[{k}]": top10(v[:n]) for k, v in S.items() if policy_from is None or k in policy_from}
    for k, v in (recs or {}).items():
        pols[k] = top10(v[:n])
    if pop is not None:
        P_ = pop[:n] if np.ndim(pop) == 2 else np.broadcast_to(pop[None, :], Yn.shape)
        pols["popularity"] = top10(P_.astype(float))
    pols["random"] = np.stack([rng.permutation(Yn.shape[1])[:topk] for _ in range(n)])
    names = list(pols)
    R = np.stack([np.nanmean(np.take_along_axis(Yn, pols[p], 1), 1) for p in names])   # [P, n] real per-user values
    res = {"policies": {}, "simulators": {}}
    boot_idx = rng.integers(0, n, (B, n))
    Rb = R[:, boot_idx].mean(2)                                                       # [P, B]
    for i, p in enumerate(names):
        res["policies"][p] = {"real_value": float(R[i].mean()), "CI": [float(np.quantile(Rb[i], .025)), float(np.quantile(Rb[i], .975))],
                              "real_best_freq": float(np.mean(Rb.argmax(0) == i))}
    real_best = int(R.mean(1).argmax())
    for k, v in S.items():
        V = np.stack([np.nanmean(np.take_along_axis(v[:n], pols[p], 1), 1) for p in names])
        Vb = V[:, boot_idx].mean(2)
        for mode, keep in [("full_set", list(range(len(names)))), ("leave_own_out", [i for i, p in enumerate(names) if p != f"greedy[{k}]"])]:
            kk = np.array(keep)
            taus = [kendalltau(Rb[kk, b], Vb[kk, b]).correlation for b in range(B)]
            choice = kk[Vb[kk].argmax(0)]
            regret = Rb[kk].max(0) - Rb[choice, np.arange(B)]
            ch0 = kk[int(V[kk].mean(1).argmax())]
            res["simulators"].setdefault(k, {})[mode] = {
                "tau": float(kendalltau(R[kk].mean(1), V[kk].mean(1)).correlation),
                "tau_CI": [float(np.nanquantile(taus, .025)), float(np.nanquantile(taus, .975))],
                "chosen": names[ch0], "regret": float(R[kk].mean(1).max() - R[ch0].mean()),
                "regret_CI": [float(np.quantile(regret, .025)), float(np.quantile(regret, .975))],
                "picks_real_best_freq": float(np.mean(choice == kk[Rb[kk].argmax(0)]))}
    res["real_best"] = names[real_best]
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    Y, users, items, S, S100 = load_sims()
    dur = duration(items)
    out = {}
    if "--skip-c3" not in sys.argv:
        S["Trained info-matched (no IDs, GBT)"] = c3(Y, users, items)
        np.save(os.path.join(ROOT, "c3_info_matched.npy"), S["Trained info-matched (no IDs, GBT)"])
    elif os.path.exists(os.path.join(ROOT, "c3_info_matched.npy")):
        S["Trained info-matched (no IDs, GBT)"] = np.load(os.path.join(ROOT, "c3_info_matched.npy"))
    out["C2_300"] = c2(Y, S, dur)
    out["C2_100"] = c2(Y[:100], {**{k: v[:100] for k, v in S.items()}, **S100}, dur)
    big = pd.read_csv(os.path.join(KR, "big_matrix.csv"), usecols=["video_id"])
    pop = big.video_id.value_counts().reindex(items).fillna(0).values
    R = load_recs("warm", 0)
    out["C4_300"] = c4(Y, S, pop=pop, recs=R)
    out["C4_100"] = c4(Y, {**{k: v[:100] for k, v in S.items()}, **S100}, pop=pop, n=100, recs=R)
    neutral = [k for k in S if k.startswith("Trained")]          # policies built only from trained simulators
    out["C4_300_neutral"] = c4(Y, S, pop=pop, policy_from=neutral, recs=R)
    out["C4_100_neutral"] = c4(Y, {**{k: v[:100] for k, v in S.items()}, **S100}, pop=pop, n=100, policy_from=neutral, recs=R)
    # addendum F sensitivity: the same menus with the named recommenders re-trained from other seeds, and without them
    out["F_recseeds"] = {}
    for s_ in (1, 2):
        Rs = load_recs("warm", s_)
        if Rs:
            for menu, pf in [("full", None), ("neutral", neutral)]:
                r = c4(Y, S, pop=pop, policy_from=pf, recs=Rs, B=200)
                out["F_recseeds"][f"seed{s_}_{menu}"] = {"real_best": r["real_best"], "policies": {p: v["real_value"] for p, v in r["policies"].items()},
                                                         "simulators": {k: {m: {"tau": v[m]["tau"], "regret": v[m]["regret"]} for m in v}
                                                                        for k, v in r["simulators"].items()}}
    for menu, pf in [("full", None), ("neutral", neutral)]:
        r = c4(Y, S, pop=pop, policy_from=pf, B=200)
        out["F_recseeds"][f"no_named_{menu}"] = {"real_best": r["real_best"],
                                                 "simulators": {k: {m: {"tau": v[m]["tau"], "regret": v[m]["regret"]} for m in v}
                                                                for k, v in r["simulators"].items()}}
    json.dump(out, open(os.path.join(ROOT, "C_analysis.json"), "w"), indent=1)
    print("C2 (300 users): AUC | within-duration-bin AUC")
    for k, v in out["C2_300"].items():
        print(f"  {k:40s} {v['AUC']:.3f} | {v['within_duration_bins_AUC']:.3f}  bins {v['per_bin']}")
    for tag in ["C4_300", "C4_100", "C4_300_neutral", "C4_100_neutral"]:
        r = out[tag]
        print(f"\n{tag}: real best = {r['real_best']}")
        for k, v in r["simulators"].items():
            f, l = v["full_set"], v["leave_own_out"]
            print(f"  {k:40s} full tau {f['tau']:+.2f} [{f['tau_CI'][0]:+.2f},{f['tau_CI'][1]:+.2f}] regret {f['regret']:.3f} | "
                  f"own-out tau {l['tau']:+.2f} regret {l['regret']:.3f} [{l['regret_CI'][0]:.3f},{l['regret_CI'][1]:.3f}] best-freq {l['picks_real_best_freq']:.2f}")


if __name__ == "__main__":
    main()
