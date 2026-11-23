#!/usr/bin/env python
"""Cold-start analysis (addendum E). 100 of the 200 candidate videos (seed 11) were removed from all logs before training
trained simulators, the fine-tuned LLM and the information-matched model ("new uploads"; metadata kept). Zero-shot LLM
scores are unchanged (test users' histories never contain small-matrix videos). Evaluated separately on cold and warm
candidates: AUC (with paired CIs), within-duration-bin AUC, and policy choice among the 100 cold (or warm) candidates."""
import glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c_analysis import load_sims, load_recs, c4, duration, ROOT, KR  # noqa: E402
from e_analysis import paired_auc  # noqa: E402


def within_bins(Y, P, dur, nb=5):
    o = ~np.isnan(Y)
    D = np.broadcast_to(dur[None, :], Y.shape)
    edges = np.nanquantile(dur, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(edges, D, side="right") - 1, 0, nb - 1)
    w, a = [], []
    for j in range(nb):
        m = o & (b == j) & ~np.isnan(D)
        if 0 < Y[m].sum() < m.sum():
            w.append(m.sum()); a.append(roc_auc_score(Y[m], P[m]))
    return float(np.dot(w, a) / np.sum(w))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    Y, users, items, S, S100 = load_sims()
    cold = np.sort(np.random.default_rng(11).choice(items, 100, replace=False))
    C = np.isin(items, cold)
    L = sorted(glob.glob(os.path.join(ROOT, "cold_learned", "**", "llm_subset_seed*.npz"), recursive=True))
    assert L, "cold trained-simulator outputs missing"
    z0 = np.load(L[0])
    assert np.array_equal(np.sort(z0["cold"]), cold), "cold set mismatch"
    Sc = {}
    for f in ["MF", "DeepFM", "TwoTower"]:
        Sc[f"Trained {f} (cold-trained)"] = np.mean([np.load(x)[f"P_{f}"][:-1].astype(float).mean(0) for x in L], 0)
    if os.path.exists(os.path.join(ROOT, "cold_gbt.npy")):
        Sc["Info-matched trained (cold-trained)"] = np.load(os.path.join(ROOT, "cold_gbt.npy"))
    ft = glob.glob(os.path.join(ROOT, "cold_ft", "**", "ft_finetuned.npz"), recursive=True)
    if ft:
        Sc["Fine-tuned Qwen2.5-3B (cold-trained)"] = np.load(ft[0])["P"].astype(float)
    for k in ["Qwen2.5-3B", "Qwen2.5-7B", "Yi-1.5-9B", "InternLM2.5-7B", "Qwen2.5-7B agent", "Qwen2.5-32B agent",
              "Qwen2.5-3B zero-shot (10-hist)"]:
        Sc[k] = S[k]
    ref = {"Trained DeepFM (all data)": S["Trained DeepFM"], "Fine-tuned Qwen2.5-3B (all data)": S["Qwen2.5-3B fine-tuned"]}
    dur = duration(items)
    big = pd.read_csv(os.path.join(KR, "big_matrix.csv"), usecols=["video_id"])
    pop = big.video_id.value_counts().reindex(items).fillna(0).values.astype(float)
    out = {"n_cold": int(C.sum()), "cold_videos": cold.tolist()}
    for part, M in [("cold", C), ("warm", ~C)]:
        Yp = Y[:, M]
        r = {}
        for k, P in {**Sc, **ref}.items():
            Pp = P[:, M]
            o = ~np.isnan(Yp)
            pu = [roc_auc_score(Yp[u][o[u]], Pp[u][o[u]]) for u in range(Yp.shape[0]) if 0 < np.nansum(Yp[u]) < o[u].sum()]
            r[k] = {"AUC": float(roc_auc_score(Yp[o], Pp[o])), "per_user_AUC": float(np.mean(pu)),
                    "within_duration_bins": within_bins(Yp, Pp, dur[M])}
        out[f"{part}_prediction"] = r
        # policy choice among this part's candidates; popularity on cold videos = 0 for all (no logs): use warm-trained
        # all-data counts only for warm; for cold, popularity is undefined -> omit by passing None
        popp = pop[M] if part == "warm" else None
        sims = {k: v[:, M] for k, v in Sc.items()}
        recs = {k: v[:, M] for k, v in load_recs("cold", 0).items()}     # named recommenders trained without the cold videos
        out[f"{part}_policy_full"] = c4(Yp, sims, pop=popp, B=500, recs=recs)
        out[f"{part}_policy_neutral"] = c4(Yp, sims, pop=popp, B=500, policy_from=[k for k in sims if k.startswith("Trained")], recs=recs)
        out[f"{part}_menu_values"] = {p: v["real_value"] for p, v in out[f"{part}_policy_full"]["policies"].items()}
        if "Fine-tuned Qwen2.5-3B (cold-trained)" in Sc:
            out[f"{part}_paired"] = {
                "FT_minus_infomatched": paired_auc(Yp, Sc["Fine-tuned Qwen2.5-3B (cold-trained)"][:, M], Sc["Info-matched trained (cold-trained)"][:, M]),
                "FT_minus_DeepFM": paired_auc(Yp, Sc["Fine-tuned Qwen2.5-3B (cold-trained)"][:, M], Sc["Trained DeepFM (cold-trained)"][:, M]),
                "infomatched_minus_DeepFM": paired_auc(Yp, Sc["Info-matched trained (cold-trained)"][:, M], Sc["Trained DeepFM (cold-trained)"][:, M])}
    json.dump(out, open(os.path.join(ROOT, "E_cold.json"), "w"), indent=1)
    for part in ["cold", "warm"]:
        print(f"\n{part.upper()} candidates (positive rate {np.nanmean(Y[:, C if part == 'cold' else ~C]):.4f})")
        for k, v in out[f"{part}_prediction"].items():
            pf = out[f"{part}_policy_full"]["simulators"].get(k, {}).get("full_set")
            pn = out[f"{part}_policy_neutral"]["simulators"].get(k, {}).get("full_set")
            print(f"  {k:40s} AUC {v['AUC']:.3f} per-user {v['per_user_AUC']:.3f} bins {v['within_duration_bins']:.3f}"
                  + (f" | full tau {pf['tau']:+.2f} regret {pf['regret']:.3f}" if pf else "")
                  + (f" | neutral tau {pn['tau']:+.2f} regret {pn['regret']:.3f}" if pn else ""))
        if f"{part}_paired" in out:
            print("  paired:", {k: (round(v['diff'], 3), [round(x, 3) for x in v['CI']]) for k, v in out[f"{part}_paired"].items()})


if __name__ == "__main__":
    main()
