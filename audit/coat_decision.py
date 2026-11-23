#!/usr/bin/env python
"""Addendum F2 (exploratory): decision validity on Coat (randomly assigned items), second dataset for Q2/Q3.

Each user's 16 randomly assigned jackets are the candidate pool; a recommender selects the top 3 (top 5 as sensitivity;
top 10 of 16 would be almost no selection). Ground truth = rating >= 4 on those random items.
Simulators: trained MF / DeepFM / two-tower (5-seed mean, audit_out/coat/results/pred_means_seed*.npz) and the five
zero-shot LLMs of addendum B3 (audit_out/b3). Recommenders: greedy by each simulator, popularity, random, and the named
recommenders BPR-MF and LightGCN trained here on the self-selected training ratings (rating >= 4 as positives; early stopping
on a random 10% holdout of training positives). SASRec is not applicable (Coat has no timestamps).
Output: audit_out/F_coat_decision.json. CPU only.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import glob, json, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from c_analysis import c4, ROOT  # noqa: E402
from recsys_baselines import BPRMF, LightGCN, bpr_epoch  # noqa: E402

COAT = os.path.join(HERE, "coat_local", "coat")


def train_named(tr, seed):
    nU, nI = tr.shape
    u_all, i_all = np.nonzero(tr >= 4)
    rng = np.random.default_rng(100 + seed)
    hold = rng.random(len(u_all)) < 0.10
    pu, pi = u_all[~hold], i_all[~hold]
    hu, hi = u_all[hold], i_all[hold]
    seen = np.zeros((nU, nI), bool); seen[pu, pi] = True
    r = np.concatenate([pu, pi + nU]); c = np.concatenate([pi + nU, pu])
    deg = np.bincount(r, minlength=nU + nI).astype(np.float64).clip(min=1)
    A = torch.sparse_coo_tensor(np.vstack([r, c]), (1.0 / np.sqrt(deg[r] * deg[c])).astype(np.float32), (nU + nI, nU + nI)).coalesce()
    out = {}
    for name in ["BPR-MF", "LightGCN"]:
        torch.manual_seed(seed); g = np.random.default_rng(seed)
        m = BPRMF(nU, nI, 32) if name == "BPR-MF" else LightGCN(nU, nI, A, 32, 2)
        opt = torch.optim.Adam(m.parameters(), lr=5e-3)
        best, state, bad = -1, None, 0
        for ep in range(300):
            bpr_epoch(m, opt, pu, pi, nI, 1e-3, 1024, g)
            with torch.no_grad():
                Ue, Ie = m.embs()
                S = (Ue @ Ie.T).numpy()
            S[seen] = -1e9
            rank = (S[hu] > S[hu, hi][:, None]).sum(1)          # rank of each held-out positive among unseen items
            hr = float(np.mean(rank < 10))
            if hr > best + 1e-4:
                best, bad, state = hr, 0, {k: v.clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 10:
                    break
        m.load_state_dict(state)
        with torch.no_grad():
            Ue, Ie = m.embs()
            out[name] = (Ue @ Ie.T).numpy()
        print(f"  seed {seed} {name}: holdout HR@10 {best:.3f} after {ep + 1} epochs", flush=True)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tr, te = np.loadtxt(os.path.join(COAT, "train.ascii")), np.loadtxt(os.path.join(COAT, "test.ascii"))
    tr[(tr > 0) & (te > 0)] = 0                                        # same overlap removal as the audit
    nU = te.shape[0]
    cand = np.stack([np.nonzero(te[u])[0] for u in range(nU)])           # [290, 16]
    assert cand.shape[1] == 16
    Y = (np.take_along_axis(te, cand, 1) >= 4).astype(float)
    take = lambda M: np.take_along_axis(M, cand, 1)
    S = {}
    PM = [np.load(f) for f in sorted(glob.glob(os.path.join(ROOT, "coat", "results", "pred_means_seed*.npz")))]
    for f, nm in [("MF", "Trained MF"), ("DeepFM", "Trained DeepFM"), ("TwoTower", "Trained TwoTower")]:
        S[nm] = take(np.mean([z[f] for z in PM], 0))
    nice = {"Qwen2.5-3B-Instruct": "Qwen2.5-3B", "Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Qwen2.5-32B-Instruct-AWQ": "Qwen2.5-32B",
            "Yi-1.5-9B-Chat": "Yi-1.5-9B", "internlm2_5-7b-chat": "InternLM2.5-7B"}
    for f in sorted(glob.glob(os.path.join(ROOT, "b3", "llm_b_out", "coat_*.npz"))):
        z = np.load(f)
        M = np.full(te.shape, np.nan)
        pr = z["pairs"].astype(int)
        M[pr[:, 0], pr[:, 1]] = z["P"]
        assert np.array_equal(te[pr[:, 0], pr[:, 1]], z["pairs"][:, 2]), "pair ratings mismatch"
        S[nice[os.path.basename(f)[5:-4]]] = take(M)
    assert all(not np.isnan(v).any() for v in S.values())
    pop = take(np.broadcast_to((tr >= 4).sum(0)[None, :].astype(float), te.shape) + 1e-6 * np.arange(te.shape[1])[None, :])
    print(f"Coat: {nU} users x 16 random candidates, liked rate {Y.mean():.3f}; simulators {list(S)}")
    named = {s: {k: take(v) for k, v in train_named(tr, s).items()} for s in (0, 1, 2)}
    neutral = [k for k in S if k.startswith("Trained")]
    out = {"n_users": int(nU), "liked_rate": float(Y.mean())}
    for topk in (3, 5):
        for menu, pf in [("full", None), ("neutral", neutral)]:
            r = c4(Y, S, pop=pop, recs=named[0], policy_from=pf, topk=topk)
            out[f"top{topk}_{menu}"] = r
            for s in (1, 2):
                rs = c4(Y, S, pop=pop, recs=named[s], policy_from=pf, topk=topk, B=200)
                out[f"top{topk}_{menu}_recseed{s}"] = {k: {"tau": v["full_set"]["tau"], "regret": v["full_set"]["regret"]}
                                                      for k, v in rs["simulators"].items()}
    json.dump(out, open(os.path.join(ROOT, "F_coat_decision.json"), "w"), indent=1)
    for tag in ["top3_full", "top3_neutral", "top5_full", "top5_neutral"]:
        r = out[tag]
        print(f"\n{tag}: best = {r['real_best']}; values", {p: round(v["real_value"], 3) for p, v in r["policies"].items()})
        for k, v in r["simulators"].items():
            f = v["full_set"]
            s1, s2 = out[f"{tag}_recseed1"][k], out[f"{tag}_recseed2"][k]
            print(f"  {k:18s} tau {f['tau']:+.2f} [{f['tau_CI'][0]:+.2f},{f['tau_CI'][1]:+.2f}] regret {f['regret']:.3f} "
                  f"[{f['regret_CI'][0]:.3f},{f['regret_CI'][1]:.3f}] chosen {f['chosen']} | rec-seed1/2 regret {s1['regret']:.3f}/{s2['regret']:.3f}")


if __name__ == "__main__":
    main()
