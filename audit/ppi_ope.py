#!/usr/bin/env python
"""Prototype: simulator-assisted policy evaluation with a small random-exposure label budget (DR / PPI++ estimator),
checked against KuaiRec's fully observed responses (300 test users x 200 videos).

Random-exposure budget: each observed (user, video) pair is labelled independently with probability rho = n / N
(Poisson sampling, as in a uniform random-exposure log). Target: V(pi) = mean_u mean_{i in S_u} y_ui for top-10 policies.
  real-only (IPS):  V_ips = 1/(10|U|) sum_{(u,i) in S} I_ui y_ui / rho
  simulator-only:   V_dm  = 1/(10|U|) sum_{(u,i) in S} f_ui                (f = simulator score calibrated as below)
  DR / PPI++:       V_dr  = lam * V_dm + 1/(10|U|) sum_{(u,i) in S} I_ui (y_ui - lam f_ui) / rho
  Var(V_dr) estimated by (1/(10|U|))^2 sum_{sampled selected} (y - lam f)^2 (1 - rho) / rho^2; lam (power tuning) by
  minimising that estimate on the sample. Calibration of f (Platt on logit score) is cross-fitted over two halves of users:
  fitted on the labelled sample of one half, applied to the other, so f is independent of the labels it is combined with.
Reported over R replications: bias, 95% CI coverage of the true value, CI width, and regret of choosing the policy with
the highest estimate (15-policy menu of the audit).
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c_analysis import load_sims, ROOT, KR  # noqa: E402

lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))


def calibrate_crossfit(P, Y, lab, halves):
    out = np.zeros_like(P, dtype=float)
    for fit, app in [(halves[0], halves[1]), (halves[1], halves[0])]:
        m = lab[fit] & ~np.isnan(Y[fit])
        yy = Y[fit][m]
        if yy.sum() < 2 or yy.sum() > len(yy) - 2:
            out[app] = yy.mean() if len(yy) else 0.05
            continue
        c = LogisticRegression(C=1e4).fit(lg(P[fit][m]).reshape(-1, 1), yy.astype(int))
        out[app] = c.predict_proba(lg(P[app]).reshape(-1, 1))[:, 1].reshape(P[app].shape)
    return out


def estimate(Y, F, lab, rho, pol, lam_mode="tuned"):
    """Returns estimate and s.e. of V(pol) for one policy."""
    n = Y.shape[0]
    y = np.take_along_axis(Y, pol, 1)
    f = np.take_along_axis(F, pol, 1) if F is not None else np.zeros_like(y)
    I = np.take_along_axis(lab, pol, 1) & ~np.isnan(y)
    w = 1.0 / (10 * n)
    yz, fz = np.nan_to_num(y), f
    dm = w * np.nansum(np.where(np.isnan(y), np.nan, f))
    if F is None:
        lam = 0.0
    elif lam_mode == "one":
        lam = 1.0
    else:                                        # minimise sum_I (y - lam f)^2  -> lam = sum y f / sum f^2
        lam = float(np.clip((yz[I] * fz[I]).sum() / max((fz[I] ** 2).sum(), 1e-12), 0, 1)) if I.sum() else 1.0
    r = (yz - lam * fz)
    est = lam * dm + w * (r[I]).sum() / rho
    var = w ** 2 * ((r[I] ** 2).sum()) * (1 - rho) / rho ** 2
    return est, np.sqrt(var)


def run(Y, S, pop, budgets=(500, 1000, 3000, 10000), R=200, seed=0):
    n, m = Y.shape
    top10 = lambda M: np.argsort(-M, 1)[:, :10]
    rng0 = np.random.default_rng(99)
    pols = {f"greedy[{k}]": top10(v) for k, v in S.items()}
    pols["popularity"] = top10(np.broadcast_to(pop[None, :], Y.shape).astype(float) + 1e-9 * rng0.random(Y.shape))
    pols["random"] = np.stack([rng0.permutation(m)[:10] for _ in range(n)])
    names = list(pols)
    truth = np.array([np.nanmean(np.nanmean(np.take_along_axis(Y, pols[p], 1), 1)) for p in names])
    best = truth.max()
    N = int((~np.isnan(Y)).sum())
    halves = (np.arange(0, n, 2), np.arange(1, n, 2))
    sims = ["(none: real labels only)"] + list(S)
    res = {"truth": dict(zip(names, truth.tolist())), "budgets": {}}
    rng = np.random.default_rng(seed)
    for B in budgets:
        rho = B / N
        acc = {s: {"err": [], "cover": [], "width": [], "regret": [], "dm_regret": []} for s in sims}
        for _ in range(R):
            lab = rng.random(Y.shape) < rho
            for s in sims:
                F = None if s.startswith("(none") else calibrate_crossfit(S[s], Y, lab, halves)
                ests = []
                for j, p in enumerate(names):
                    e, se = estimate(Y, F, lab, rho, pols[p])
                    ests.append(e)
                    acc[s]["err"].append(e - truth[j]); acc[s]["cover"].append(abs(e - truth[j]) <= 1.96 * se)
                    acc[s]["width"].append(2 * 1.96 * se)
                acc[s]["regret"].append(best - truth[int(np.argmax(ests))])
                if F is not None:
                    dm = [np.nanmean(np.where(np.isnan(np.take_along_axis(Y, pols[p], 1)), np.nan, np.take_along_axis(F, pols[p], 1))) for p in names]
                    acc[s]["dm_regret"].append(best - truth[int(np.argmax(dm))])
        res["budgets"][B] = {s: {"bias": float(np.mean(v["err"])), "rmse": float(np.sqrt(np.mean(np.square(v["err"])))),
                                 "coverage": float(np.mean(v["cover"])), "mean_width": float(np.mean(v["width"])),
                                 "regret": float(np.mean(v["regret"])),
                                 "regret_sim_only": float(np.mean(v["dm_regret"])) if v["dm_regret"] else None}
                             for s, v in acc.items()}
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    Y, users, items, S, S100 = load_sims()
    S["Trained info-matched (no IDs, GBT)"] = np.load(os.path.join(ROOT, "c3_info_matched.npy"))
    keep = ["Trained DeepFM", "Trained MF", "Qwen2.5-3B fine-tuned", "Trained info-matched (no IDs, GBT)",
            "InternLM2.5-7B", "Qwen2.5-7B", "Yi-1.5-9B", "Qwen2.5-32B agent"]
    pol_S = S                                      # menu: all 15 policies as in the audit
    big = pd.read_csv(os.path.join(KR, "big_matrix.csv"), usecols=["video_id"])
    pop = big.video_id.value_counts().reindex(items).fillna(0).values.astype(float)
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    # policies from all simulators, estimators assisted by the selected simulators
    res = run_full(Y, pol_S, keep, pop, R)
    json.dump(res, open(os.path.join(ROOT, "ppi_ope.json"), "w"), indent=1)
    for B, r in res["budgets"].items():
        print(f"\nbudget {B} random labels (of {int((~np.isnan(Y)).sum())}):")
        for s, v in r.items():
            print(f"  {s:38s} bias {v['bias']:+.4f} rmse {v['rmse']:.4f} cover {v['coverage']:.3f} width {v['mean_width']:.3f} "
                  f"regret {v['regret']:.3f}" + (f" | sim-only regret {v['regret_sim_only']:.3f}" if v['regret_sim_only'] is not None else ""))


def run_full(Y, S_pol, assist, pop, R):
    """Menu built from all simulators (as in the audit); estimators use one assisting simulator each."""
    n, m = Y.shape
    top10 = lambda M: np.argsort(-M, 1)[:, :10]
    rng0 = np.random.default_rng(99)
    pols = {f"greedy[{k}]": top10(v) for k, v in S_pol.items()}
    pols["popularity"] = top10(np.broadcast_to(pop[None, :], Y.shape).astype(float) + 1e-9 * rng0.random(Y.shape))
    pols["random"] = np.stack([rng0.permutation(m)[:10] for _ in range(n)])
    names = list(pols)
    truth = np.array([np.nanmean(np.nanmean(np.take_along_axis(Y, pols[p], 1), 1)) for p in names])
    best = truth.max()
    N = int((~np.isnan(Y)).sum())
    halves = (np.arange(0, n, 2), np.arange(1, n, 2))
    sims = ["(none: real labels only)"] + assist
    res = {"truth": dict(zip(names, truth.tolist())), "budgets": {}}
    rng = np.random.default_rng(0)
    for B in (500, 1000, 3000, 10000):
        rho = B / N
        acc = {s: {"err": [], "cover": [], "width": [], "regret": [], "dm_regret": []} for s in sims}
        for _ in range(R):
            lab = rng.random(Y.shape) < rho
            for s in sims:
                F = None if s.startswith("(none") else calibrate_crossfit(S_pol[s], Y, lab, halves)
                ests = []
                for j, p in enumerate(names):
                    e, se = estimate(Y, F, lab, rho, pols[p])
                    ests.append(e)
                    acc[s]["err"].append(e - truth[j]); acc[s]["cover"].append(abs(e - truth[j]) <= 1.96 * se)
                    acc[s]["width"].append(2 * 1.96 * se)
                acc[s]["regret"].append(best - truth[int(np.argmax(ests))])
                if F is not None:
                    dm = [np.nanmean(np.where(np.isnan(np.take_along_axis(Y, pols[p], 1)), np.nan,
                                              np.take_along_axis(F, pols[p], 1))) for p in names]
                    acc[s]["dm_regret"].append(best - truth[int(np.argmax(dm))])
        res["budgets"][B] = {s: {"bias": float(np.mean(v["err"])), "rmse": float(np.sqrt(np.mean(np.square(v["err"])))),
                                 "coverage": float(np.mean(v["cover"])), "mean_width": float(np.mean(v["width"])),
                                 "regret": float(np.mean(v["regret"])),
                                 "regret_sim_only": float(np.mean(v["dm_regret"])) if v["dm_regret"] else None}
                             for s, v in acc.items()}
    return res


if __name__ == "__main__":
    main()
