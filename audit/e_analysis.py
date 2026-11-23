#!/usr/bin/env python
"""Addendum D analyses (decision validity), KuaiRec 300 test users x 200 videos. Exploratory, added after review.

D1  Optimisation-strength sweep. For each simulator s and alpha in [0,1], policy pi_{s,alpha} = per-user top-10 by
    (1-alpha)*rankpct(popularity) + alpha*rankpct(s). Report s's own estimate of the slate value (Platt-calibrated, two-fold
    cross-fitted over users), observed value, estimation error, regret vs the best tested policy, overlap with the
    popularity slate. Practitioner rule: alpha chosen on dev half of users by s's own estimate, evaluated on the other half.
D2  Candidate/user robustness of the policy-choice result: candidate pools of 50/100/150 videos drawn from the 200
    (20 independent draws each) + the full 200; full and neutral menus.
D3  Paired uncertainty: user-bootstrap CIs for AUC differences, observed policy-value differences, fine-tuning gain;
    sources of variation separated (users: bootstrap; candidates: pool draws; training seeds: 5 trained-simulator seeds).
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c_analysis import load_sims, load_recs, c4, ROOT, KR  # noqa: E402

ALPHAS = np.round(np.linspace(0, 1, 11), 2)


def platt_crossfit(P, Y, seed=0):
    """Two-fold over users: fit logistic(logit p) on one half, apply to the other."""
    n = P.shape[0]
    perm = np.random.default_rng(seed).permutation(n)
    halves = [perm[: n // 2], perm[n // 2:]]
    lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))
    out = np.zeros_like(P, dtype=float)
    for fit, app in [(halves[0], halves[1]), (halves[1], halves[0])]:
        o = ~np.isnan(Y[fit])
        m = LogisticRegression(C=1e6).fit(lg(P[fit][o]).reshape(-1, 1), Y[fit][o].astype(int))
        out[app] = m.predict_proba(lg(P[app]).reshape(-1, 1))[:, 1].reshape(P[app].shape)
    return out


def rankpct(M):
    return np.apply_along_axis(rankdata, 1, M) / M.shape[1]


def slate_val(V, pol):
    return np.nanmean(np.take_along_axis(V, pol, 1), 1)          # per-user mean over the 10 selected


def d1(Y, S, pop, recs=None):
    n = Y.shape[0]
    top10 = lambda M: np.argsort(-M, 1)[:, :10]
    Rp = rankpct(np.broadcast_to(pop[None, :], Y.shape).astype(float) + 1e-9 * np.random.default_rng(0).random(Y.shape))
    pop_pol = top10(Rp)
    half = np.random.default_rng(1).permutation(n)
    A, B = half[: n // 2], half[n // 2:]
    out = {}
    pols = {}
    for k, P in S.items():
        C = platt_crossfit(P, Y)
        Rs = rankpct(P)
        rows = []
        for al in ALPHAS:
            pol = top10((1 - al) * Rp + al * Rs)
            pols[(k, al)] = pol
            est, real = slate_val(C, pol), slate_val(Y, pol)
            ov = np.mean([len(set(pol[u]) & set(pop_pol[u])) / 10 for u in range(n)])
            rows.append({"alpha": float(al), "est": float(est.mean()), "real": float(np.nanmean(real)),
                         "error": float(est.mean() - np.nanmean(real)), "overlap_pop": float(ov),
                         "estA": float(est[A].mean()), "realB": float(np.nanmean(real[B]))})
        aA = int(np.argmax([r["estA"] for r in rows]))
        out[k] = {"sweep": rows, "practitioner_alpha": float(ALPHAS[aA]), "practitioner_real_test_half": rows[aA]["realB"]}
    best = max(r["real"] for v in out.values() for r in v["sweep"])
    bestB = max(r["realB"] for v in out.values() for r in v["sweep"])
    # addendum F: the named recommenders (BPR-MF, LightGCN, SASRec) are also available to the practitioner
    named = {k: (float(np.nanmean(slate_val(Y, top10(v[:n])))), float(np.nanmean(slate_val(Y, top10(v[:n]))[B])))
             for k, v in (recs or {}).items()}
    for k, (r_all, r_B) in named.items():
        best, bestB = max(best, r_all), max(bestB, r_B)
    out["_named_recommenders"] = {k: {"real": a_, "realB": b_} for k, (a_, b_) in named.items()}
    for k in out:
        if k.startswith("_"):
            continue
        for r in out[k]["sweep"]:
            r["regret"] = best - r["real"]
        out[k]["practitioner_regret_test_half"] = bestB - out[k]["practitioner_real_test_half"]
    return out, best


def d2(Y, S, pop, sizes=(50, 100, 150), draws=20, B=200, recs=None):
    rng = np.random.default_rng(3)
    neutral = [k for k in S if k.startswith("Trained")]
    res = {}
    for m in list(sizes) + [200]:
        for menu in ["full", "neutral"]:
            acc = {k: {"tau": [], "regret": []} for k in S}
            for dr in range(draws if m < 200 else 1):
                idx = np.sort(rng.choice(200, m, replace=False)) if m < 200 else np.arange(200)
                r = c4(Y[:, idx], {k: v[:, idx] for k, v in S.items()}, pop=pop[idx], B=B, seed=dr,
                       recs={k: v[:Y.shape[0], idx] for k, v in (recs or {}).items()},
                       policy_from=neutral if menu == "neutral" else None)
                for k, v in r["simulators"].items():
                    acc[k]["tau"].append(v["full_set"]["tau"]); acc[k]["regret"].append(v["full_set"]["regret"])
            res[f"{menu}_{m}"] = {k: {"tau_mean": float(np.mean(v["tau"])), "tau_min": float(np.min(v["tau"])),
                                      "tau_max": float(np.max(v["tau"])), "regret_mean": float(np.mean(v["regret"])),
                                      "regret_max": float(np.max(v["regret"])), "frac_tau_negative": float(np.mean(np.array(v["tau"]) < 0))}
                                  for k, v in acc.items()}
    return res


def paired_auc(Y, A, Bm, Bn=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = Y.shape[0]
    o = ~np.isnan(Y)
    def auc(idx):
        yy, a, b = Y[idx][o[idx]], A[idx][o[idx]], Bm[idx][o[idx]]
        return roc_auc_score(yy, a) - roc_auc_score(yy, b)
    d0 = auc(np.arange(n))
    bs = [auc(rng.integers(0, n, n)) for _ in range(Bn)]
    return {"diff": float(d0), "CI": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}


def d3(Y, S, S100, pop):
    out = {"auc_vs_deepfm_300": {}, "auc_vs_deepfm_100": {}}
    ref = S["Trained DeepFM"]
    for k, v in S.items():
        if k != "Trained DeepFM":
            out["auc_vs_deepfm_300"][k] = paired_auc(Y, ref, v)
    for k, v in S100.items():
        out["auc_vs_deepfm_100"][k] = paired_auc(Y[:100], ref[:100], v)
    out["finetune_gain"] = paired_auc(Y, S["Qwen2.5-3B fine-tuned"], S["Qwen2.5-3B zero-shot (10-hist)"])
    # observed policy-value difference: best policy (greedy DeepFM) minus each zero-shot LLM's chosen policy (own greedy)
    rng = np.random.default_rng(5)
    top10 = lambda M: np.argsort(-M, 1)[:, :10]
    vbest = slate_val(Y, top10(ref))
    out["value_gap_best_minus_llm_greedy"] = {}
    for k, v in S.items():
        if k.startswith("Trained"):
            continue
        dv = vbest - slate_val(Y, top10(v))
        bs = [np.nanmean(dv[rng.integers(0, len(dv), len(dv))]) for _ in range(1000)]
        out["value_gap_best_minus_llm_greedy"][k] = {"diff": float(np.nanmean(dv)), "CI": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
    # sources of variation for trained simulators: seed-to-seed vs user bootstrap vs candidate draws (regret, AUC)
    L = [np.load(f) for f in sorted(glob.glob(os.path.join(ROOT, "v2", "results", "llm_subset_seed*.npz")))]
    o = ~np.isnan(Y)
    var = {}
    for f in ["MF", "DeepFM", "TwoTower"]:
        per_seed = [z[f"P_{f}"][:-1].astype(float).mean(0) for z in L]
        seed_auc = [roc_auc_score(Y[o], p[o]) for p in per_seed]
        ub = [roc_auc_score(Y[i][o[i]], S[f"Trained {f}"][i][o[i]]) for i in [rng.integers(0, 300, 300) for _ in range(300)]]
        cd = []
        for _ in range(100):
            j = np.sort(rng.choice(200, 100, replace=False))
            cd.append(roc_auc_score(Y[:, j][o[:, j]], S[f"Trained {f}"][:, j][o[:, j]]))
        var[f] = {"AUC_sd_seeds": float(np.std(seed_auc)), "AUC_sd_user_bootstrap": float(np.std(ub)),
                  "AUC_sd_candidate_draws_100": float(np.std(cd)), "AUC_seed_range": [float(min(seed_auc)), float(max(seed_auc))]}
    out["variation_sources"] = var
    return out


def fig_sweep(D, best, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    show = [("Trained DeepFM", "tab:blue"), ("Trained MF", "tab:cyan"), ("Qwen2.5-3B fine-tuned", "tab:green"),
            ("Trained info-matched (no IDs, GBT)", "tab:purple"), ("InternLM2.5-7B", "tab:orange"),
            ("Qwen2.5-7B", "tab:red"), ("Yi-1.5-9B", "tab:brown"), ("Qwen2.5-32B agent", "tab:pink")]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False)
    for k, c in show:
        if k not in D:
            continue
        a = [r["alpha"] for r in D[k]["sweep"]]
        lab = k.replace("Trained ", "").replace(" (no IDs, GBT)", "")
        ax[0].plot(a, [r["est"] for r in D[k]["sweep"]], "--", c=c, lw=1)
        ax[0].plot(a, [r["real"] for r in D[k]["sweep"]], "-", c=c, lw=1.5, label=lab)
        ax[1].plot(a, [r["error"] for r in D[k]["sweep"]], "-", c=c, lw=1.5)
    ax[0].set_xlabel("weight on simulator ranking ($\\alpha$)"); ax[0].set_ylabel("like rate of top-10\n(solid: observed, dashed: simulator)")
    ax[1].set_xlabel("weight on simulator ranking ($\\alpha$)"); ax[1].set_ylabel("simulator estimate $-$ observed")
    ax[1].axhline(0, c="gray", lw=0.6)
    ax[0].legend(frameon=False, fontsize=6, ncol=2)
    plt.tight_layout(); plt.savefig(path)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    Y, users, items, S, S100 = load_sims()
    S["Trained info-matched (no IDs, GBT)"] = np.load(os.path.join(ROOT, "c3_info_matched.npy"))
    big = pd.read_csv(os.path.join(KR, "big_matrix.csv"), usecols=["video_id"])
    pop = big.video_id.value_counts().reindex(items).fillna(0).values.astype(float)
    out = {}
    R = load_recs("warm", 0)
    out["D1"], best = d1(Y, S, pop, recs=R)
    S100all = {**{k: v[:100] for k, v in S.items()}, **S100}
    out["D1_100"], best100 = d1(Y[:100], S100all, pop, recs=R)
    fig_sweep(out["D1"], best, os.path.join(HERE, "..", "paper_b", "figures", "opt_sweep.pdf"))
    out["D3"] = d3(Y, S, S100, pop)
    if "--skip-d2" not in sys.argv:
        R = load_recs("warm", 0)
        out["D2"] = d2(Y, S, pop, recs=R)
        out["D2_100"] = d2(Y[:100], S100all, pop, draws=10, recs=R)
    json.dump(out, open(os.path.join(ROOT, "D_decision.json"), "w"), indent=1)
    print(f"D1 best tested real value {best:.3f}")
    print("  named recommenders:", out["D1"].get("_named_recommenders"))
    for k, v in out["D1"].items():
        if k.startswith("_"):
            continue
        sw = v["sweep"]
        print(f"  {k:38s} a=0 real {sw[0]['real']:.3f} | a=.5 est {sw[5]['est']:.3f} real {sw[5]['real']:.3f} | a=1 est {sw[-1]['est']:.3f} "
              f"real {sw[-1]['real']:.3f} err {sw[-1]['error']:+.3f} ov {sw[-1]['overlap_pop']:.2f} | practitioner a={v['practitioner_alpha']} regret {v['practitioner_regret_test_half']:.3f}")
    print("D1_100 (32B):")
    for k, v in out["D1_100"].items():
        if "32B" in k and not k.startswith("_"):
            sw = v["sweep"]
            print(f"  {k:38s} a=1 est {sw[-1]['est']:.3f} real {sw[-1]['real']:.3f} | practitioner a={v['practitioner_alpha']} regret {v['practitioner_regret_test_half']:.3f}")
    print("D3", json.dumps(out["D3"]["finetune_gain"]), json.dumps(out["D3"]["variation_sources"]))
    for k, v in out["D3"]["auc_vs_deepfm_300"].items():
        print(f"  AUC DeepFM - {k:36s} {v['diff']:+.3f} [{v['CI'][0]:+.3f},{v['CI'][1]:+.3f}]")
    for k, v in out["D3"]["auc_vs_deepfm_100"].items():
        print(f"  AUC DeepFM - {k:36s} {v['diff']:+.3f} [{v['CI'][0]:+.3f},{v['CI'][1]:+.3f}] (100 users)")
    for k, v in out["D3"]["value_gap_best_minus_llm_greedy"].items():
        print(f"  value gap best - greedy[{k}] {v['diff']:+.3f} [{v['CI'][0]:+.3f},{v['CI'][1]:+.3f}]")
    if "D2" in out:
        for tag, r in {**out["D2"], **{f"100u_{k}": v for k, v in out["D2_100"].items()}}.items():
            print(tag, {k[:14]: (round(v["tau_mean"], 2), round(v["frac_tau_negative"], 2), round(v["regret_mean"], 3))
                        for k, v in r.items() if k in ("Trained DeepFM", "Trained MF", "Qwen2.5-3B fine-tuned", "Qwen2.5-7B", "InternLM2.5-7B", "Yi-1.5-9B", "Qwen2.5-32B", "Qwen2.5-32B agent")})


if __name__ == "__main__":
    main()
