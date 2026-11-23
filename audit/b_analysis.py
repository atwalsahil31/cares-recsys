#!/usr/bin/env python
"""Addendum B1 (policy-ranking fidelity) and B2 (population fidelity) on the 300 test users x 200 videos subset.

Inputs: learned-simulator predictions on the subset (audit_out/v2/results/llm_subset_seed*.npz), zero-shot LLM
predictions (audit_out/llm/llm_out, audit_out/var7, audit_out/var32), ground truth (truth.npz).
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr, wasserstein_distance
from sklearn.linear_model import LogisticRegression

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "audit_out")
KR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kr_local", "KuaiRec 2.0", "data")


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p) - np.log1p(-p)


def platt_cf(P, Y, folds=2, seed=0):
    out = np.zeros_like(P, dtype=float)
    f = np.random.default_rng(seed).integers(0, folds, P.shape[0])
    for k in range(folds):
        tr, te = f != k, f == k
        x, y = logit(P[tr]).ravel(), Y[tr].ravel()
        o = ~np.isnan(y)
        lr = LogisticRegression(max_iter=1000).fit(x[o, None], y[o])
        out[te] = lr.predict_proba(logit(P[te]).ravel()[:, None])[:, 1].reshape(P[te].shape)
    return out


def main():
    T = np.load(os.path.join(ROOT, "var7", "llm_var_out", "truth.npz"))
    Y, items = T["Y"].astype(float), T["items"]
    L = [np.load(f) for f in sorted(glob.glob(os.path.join(ROOT, "v2", "results", "llm_subset_seed*.npz")))]
    assert np.array_equal(L[0]["items"], items)
    nov = L[0]["NOV"]
    sims = {f"Learned:{f}": np.mean([z[f"P_{f}"][:-1].astype(float).mean(0) for z in L], 0)
            for f in ["MF", "DeepFM", "TwoTower"]}
    for f in sorted(glob.glob(os.path.join(ROOT, "llm", "llm_out", "llm_*.npz"))):
        sims["LLM:" + os.path.basename(f)[4:-4]] = np.load(f)["P"]
    for f in sorted(glob.glob(os.path.join(ROOT, "var7", "llm_var_out", "var_*.npz"))):
        sims["LLM:" + os.path.basename(f)[4:-8]] = np.load(f)["P"]
    for tag in ["zeroshot_10hist", "finetuned"]:
        f = os.path.join(ROOT, "b4_3b", "llm_ft_out", f"ft_{tag}.npz")
        if os.path.exists(f):
            sims[f"LLM:Qwen2.5-3B_{tag}"] = np.load(f)["P"]
    sims32 = {"LLM:" + os.path.basename(f)[4:-8]: np.load(f)["P"]
              for f in sorted(glob.glob(os.path.join(ROOT, "var32", "llm_var_out", "var_*.npz")))}
    # categories and popularity for the subset videos
    cap = pd.read_csv(os.path.join(KR, "kuairec_caption_category.csv"), lineterminator="\n", on_bad_lines="skip")
    cap = cap[pd.to_numeric(cap.video_id, errors="coerce").notna()]
    cat = pd.Series(pd.to_numeric(cap.first_level_category_id, errors="coerce").values,
                    index=cap.video_id.astype(int)).reindex(items).fillna(-1).values
    big = pd.read_csv(os.path.join(KR, "big_matrix.csv"), usecols=["video_id"])
    pop = big.video_id.value_counts().reindex(items).fillna(0).values

    R = {}
    for tag, S_all, n in [("300users", sims, 300), ("100users_with_32B", {**{k: v[:100] for k, v in sims.items()}, **sims32}, 100)]:
        Yn = Y[:n]
        cal = {k: platt_cf(v[:n].astype(float), Yn) for k, v in S_all.items()}
        rng = np.random.default_rng(0)
        # --- policies: top-10 of 200 per user
        def top10(score):
            return np.argsort(-score, 1)[:, :10]
        pols = {f"greedy[{k}]": top10(v[:n]) for k, v in S_all.items()}
        pols["popularity"] = top10(np.broadcast_to(pop[None, :], Yn.shape).astype(float))
        pols["random"] = np.stack([rng.permutation(Yn.shape[1])[:10] for _ in range(n)])
        sd = sims["Learned:DeepFM"][:n]
        pols["diverse[DeepFM]"] = top10(logit(sd) + logit(sd).std() * nov[:n])
        names = list(pols)
        # per-user slate values: real and under each simulator
        def vals(M, pk):
            return np.nanmean(np.take_along_axis(M, pk, 1), 1)
        real_u = np.stack([vals(Yn, pols[p]) for p in names])            # [P, n]
        sim_u = {k: np.stack([vals(cal[k], pols[p]) for p in names]) for k in cal}
        res = {"policies": names, "real_value": dict(zip(names, real_u.mean(1).round(4).tolist())), "by_simulator": {}}
        B = 1000
        for k, su in sim_u.items():
            rv, sv = real_u.mean(1), su.mean(1)
            boot_tau, boot_win = [], []
            for _ in range(B):
                idx = rng.integers(0, n, n)
                r_, s_ = real_u[:, idx].mean(1), su[:, idx].mean(1)
                boot_tau.append(kendalltau(r_, s_).correlation)
                boot_win.append(int(np.argmax(s_) == np.argmax(r_)))
            res["by_simulator"][k] = {
                "kendall_tau": float(kendalltau(rv, sv).correlation),
                "kendall_CI": [float(np.nanquantile(boot_tau, .025)), float(np.nanquantile(boot_tau, .975))],
                "spearman": float(spearmanr(rv, sv).correlation),
                "picks_real_winner": bool(np.argmax(sv) == np.argmax(rv)),
                "winner_agreement_boot": float(np.mean(boot_win)),
                "its_winner": names[int(np.argmax(sv))]}
            keep = [i for i, p_ in enumerate(names) if p_ != f"greedy[{k}]"]      # leave the simulator's own policy out
            rk, sk = rv[keep], sv[keep]
            res["by_simulator"][k]["leave_own_out"] = {"kendall_tau": float(kendalltau(rk, sk).correlation),
                                                       "picks_real_winner": bool(np.argmax(sk) == np.argmax(rk)),
                                                       "its_winner": [names[i] for i in keep][int(np.argmax(sk))]}
        res["real_winner"] = names[int(np.argmax(real_u.mean(1)))]
        # --- B2 population fidelity (raw, uncalibrated probabilities: what a practitioner would read off)
        pop_res = {}
        o = ~np.isnan(Yn)
        real_user = np.nanmean(Yn, 1)
        cats = np.unique(cat)
        real_cat = np.array([np.nanmean(Yn[:, cat == c]) for c in cats])
        for k, v in S_all.items():
            v = v[:n].astype(float)
            pu = np.where(o, v, np.nan)
            pred_user = np.nanmean(pu, 1)
            pred_cat = np.array([np.nanmean(pu[:, cat == c]) for c in cats])
            pop_res[k] = {"mean_pred": float(np.nanmean(pu)), "real_rate": float(np.nanmean(Yn)),
                          "user_rate_wasserstein": float(wasserstein_distance(pred_user, real_user)),
                          "user_rate_spearman": float(spearmanr(pred_user, real_user).correlation),
                          "between_user_std_pred": float(np.std(pred_user)), "between_user_std_real": float(np.std(real_user)),
                          "category_pref_spearman": float(spearmanr(pred_cat, real_cat).correlation)}
        res["population"] = pop_res
        R[tag] = res
    out = os.path.join(ROOT, "B12_policy_population.json")
    json.dump(R, open(out, "w"), indent=1)
    for tag, res in R.items():
        print(f"\n=== {tag}: real winner = {res['real_winner']}")
        print("real values:", res["real_value"])
        print(f"{'simulator':42s} tau  [95% CI]       winner?  agree%  | own-out tau winner? | mean_pred real  W(user)  rho(user) sd_pred/sd_real rho(cat)")
        for k, v in res["by_simulator"].items():
            p = res["population"][k]
            lo = v["leave_own_out"]
            print(f"{k:42s} {v['kendall_tau']:+.2f} [{v['kendall_CI'][0]:+.2f},{v['kendall_CI'][1]:+.2f}]  {str(v['picks_real_winner']):5s}  {v['winner_agreement_boot']:.2f}  | {lo['kendall_tau']:+.2f} {str(lo['picks_real_winner']):5s} | "
                  f"{p['mean_pred']:.3f} {p['real_rate']:.3f}  {p['user_rate_wasserstein']:.3f}  {p['user_rate_spearman']:+.2f}  "
                  f"{p['between_user_std_pred']:.3f}/{p['between_user_std_real']:.3f}  {p['category_pref_spearman']:+.2f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
