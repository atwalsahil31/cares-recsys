#!/usr/bin/env python
"""Trained-simulator evidence for the revision: shared-error estimator sensitivity (C5), Figure 2 with seed error bars
and a KuaiRand panel, and the uncertainty-penalty table.

Shared-error estimator (per cell c = an item over test users, or a user over items; n_c observed binary labels):
  ybar_c = mean label, pbar_jc = member j's mean prediction (j = 1..M), b_c = mean_j pbar_jc - ybar_c (shared bias),
  D_c = var_j pbar_jc (member disagreement), N_c = ybar_c (1 - ybar_c) / (n_c - 1) (sampling variance of ybar_c).
  Shared systematic error S = max(mean_c b_c^2 - mean_c N_c, 0); disagreement D = mean_c D_c; fraction = S / (S + D).
  N_c uses a common rate within the cell; with heterogeneous probabilities the true sampling variance is smaller, so the
  correction is conservative (it can only lower the shared fraction).
"""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "audit_out")


def shared_fraction(Pm, Y, axis, n_sub=None, rng=None):
    """Pm [M, U, I] member predictions, Y [U, I] with NaN; axis=0 -> item cells over users, axis=1 -> user cells."""
    o = ~np.isnan(Y)
    if n_sub is not None:                                   # subsample users (item cells) or items (user cells)
        keep = rng.choice(Y.shape[axis], min(n_sub, Y.shape[axis]), replace=False)
        Y, o, Pm = np.take(Y, keep, axis), np.take(o, keep, axis), np.take(Pm, keep, axis + 1)
    n = o.sum(axis)
    ok = n >= 5
    yb = np.where(o, Y, 0).sum(axis)[ok] / n[ok]
    pb = np.stack([np.where(o, P, 0).sum(axis)[ok] / n[ok] for P in Pm])
    b = pb.mean(0) - yb
    N = yb * (1 - yb) / np.maximum(n[ok] - 1, 1)
    D = pb.var(0).mean()
    Sraw = (b ** 2).mean()
    S = max(Sraw - N.mean(), 0.0)
    return {"raw": Sraw / (Sraw + D), "corrected": S / (S + D) if S + D > 0 else float("nan"),
            "negative_correction": bool(Sraw - N.mean() < 0), "cells": int(ok.sum()), "noise_share_of_b2": float(N.mean() / Sraw)}


def c5():
    rng = np.random.default_rng(0)
    out = {}
    files = sorted(glob.glob(os.path.join(ROOT, "v2", "results", "llm_subset_seed*.npz")))
    for fam in ["MF", "DeepFM", "TwoTower"]:
        rows = {}
        for axis, lab, subs in [(0, "item", [50, 100, 300]), (1, "user", [50, 100, 200])]:
            for ns in subs:
                vals = []
                for f in files:
                    z = np.load(f)
                    vals.append(shared_fraction(z[f"P_{fam}"][:-1].astype(float), z["Y"].astype(float), axis, ns, rng))
                c = np.array([v["corrected"] for v in vals])
                rows[f"{lab}_n{ns}"] = {"corrected_mean": float(np.nanmean(c)), "corrected_min": float(np.nanmin(c)),
                                        "corrected_max": float(np.nanmax(c)), "raw_mean": float(np.mean([v["raw"] for v in vals])),
                                        "negative_corrections": int(sum(v["negative_correction"] for v in vals)),
                                        "noise_share_of_b2": float(np.mean([v["noise_share_of_b2"] for v in vals]))}
        out[fam] = rows
    return out


def fig2():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex="col")
    for col, (name, d, xs) in enumerate([("KuaiRec (watch ratio $\\geq$ 2)", "v3_wr2", [16, 40, 200, 3327]),
                                          ("KuaiRand (long view)", "v3_kuairand", [16, 40, 200, 7517])]):
        R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(ROOT, d, "results", "seed*.json")))]
        sizes = ["16", "40", "200", "all"]
        for fam, m in zip(["MF", "DeepFM", "TwoTower"], ["o", "s", "^"]):
            for row, key in [(0, "coverage"), (1, "optimism")]:
                v = np.array([[r["detectors"][fam]["pool_size"][s][key] for s in sizes] for r in R])
                ax[row, col].errorbar(xs, v.mean(0), yerr=v.std(0), marker=m, capsize=2, label=fam)
        ax[0, col].set_title(name)
        ax[0, col].axhline(0.9, ls="--", c="gray", lw=0.8)
        ax[1, col].axhline(0, ls="--", c="gray", lw=0.8)
        ax[1, col].set_xscale("log"); ax[1, col].set_xlabel("candidate pool size (log)")
    ax[0, 0].set_ylabel("conformal coverage\n(target 0.9)")
    ax[1, 0].set_ylabel("predicted $-$ real like\nrate of top-10")
    ax[0, 0].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "..", "paper_b", "figures", "selection_strength.pdf"))


def penalty_table():
    out = {}
    for lab, d in [("KuaiRec", "v3_wr2"), ("KuaiRand", "v3_kuairand"), ("Coat", "coat_v3")]:
        S = json.load(open(os.path.join(ROOT, d, "summary.json")))
        out[lab] = {f: {g: {"liked": v["mean_liked_minus_ens"], "lift": v.get("mean_lift_minus_ens")}
                        for g, v in S["H5"][f].items() if isinstance(v, dict) and "mean_liked_minus_ens" in v
                        and g in ("none", "mc_dropout", "cross_family", "knn_dist", "neg_item_cov", "neg_ucat_cov")}
                    for f in S["H5"]}
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    R = {"C5_shared_error_sensitivity": c5(), "penalty": penalty_table()}
    fig2()
    json.dump(R, open(os.path.join(ROOT, "D_analysis.json"), "w"), indent=1)
    for fam, rows in R["C5_shared_error_sensitivity"].items():
        print(fam, {k: (round(v["corrected_mean"], 2), round(v["corrected_min"], 2), v["negative_corrections"]) for k, v in rows.items()})
    for ds, t in R["penalty"].items():
        print(ds, {f: {g: (round(v["liked"][0], 4), round(v["lift"][0], 4) if v["lift"] else None) for g, v in gv.items()} for f, gv in t.items()})
