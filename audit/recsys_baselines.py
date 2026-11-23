#!/usr/bin/env python
"""Addendum F: named, established recommenders (BPR-MF, LightGCN, SASRec) added to the recommender menus.

They are trained on exactly the audit's logged training split (KuaiRec big matrix, timestamp < t80, implicit positives =
watch_ratio >= 2; audit.load) and act ONLY as recommenders (top-10 by their own score), never as simulators. Quality
selection: early stopping on a random 5% holdout of each user's training positives (standard for BPR/LightGCN; the logged
validation period is dominated by videos new in that period, 18% unseen in training, so it is a poor stopping signal).
Quality reported (i) on the logged validation period (Recall/NDCG@{10,50}, 1,000 users) and (ii) on ground truth of the DEV
users only (like rate of the top 10 among the 3,327 small-matrix videos), against popularity and random. Test users are
never used for training or selection.

Outputs audit_out/recsys/recsys_<variant>_seed<s>.npz with S_<model> [300 users x 200 videos] on the LLM subset and
audit_out/recsys/quality_<variant>.json. variant = warm (all logs) or cold (100 cold videos removed, as in addendum E).
CPU only (CUDA hidden).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse, json, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit  # noqa: E402

ROOT = os.path.join(HERE, "..", "audit_out", "recsys")
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------------------- models
class BPRMF(nn.Module):
    def __init__(s, nU, nI, dim=64):
        super().__init__()
        s.U, s.I = nn.Embedding(nU, dim), nn.Embedding(nI, dim)
        nn.init.normal_(s.U.weight, std=0.01); nn.init.normal_(s.I.weight, std=0.01)

    def embs(s):
        return s.U.weight, s.I.weight


class LightGCN(nn.Module):
    def __init__(s, nU, nI, A, dim=64, layers=3):
        super().__init__()
        s.nU, s.nI, s.A, s.L = nU, nI, A, layers
        s.E = nn.Embedding(nU + nI, dim)
        nn.init.normal_(s.E.weight, std=0.1)

    def embs(s):
        x = s.E.weight
        out = [x]
        for _ in range(s.L):
            x = torch.sparse.mm(s.A, x)
            out.append(x)
        x = torch.stack(out).mean(0)
        return x[:s.nU], x[s.nU:]


class SASRec(nn.Module):
    def __init__(s, nI, dim=64, maxlen=50, blocks=2, heads=2, drop=0.2):
        super().__init__()
        s.maxlen = maxlen
        s.item = nn.Embedding(nI + 1, dim, padding_idx=0)
        s.pos = nn.Embedding(maxlen, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, drop, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, blocks)
        s.norm = nn.LayerNorm(dim)
        s.drop = nn.Dropout(drop)
        nn.init.normal_(s.item.weight, std=0.02); nn.init.normal_(s.pos.weight, std=0.02)
        with torch.no_grad():
            s.item.weight[0].zero_()

    def forward(s, seq):  # seq [B, L] item ids + 1 (0 = pad) -> hidden [B, L, dim]
        L = seq.shape[1]
        x = s.item(seq) * (s.item.embedding_dim ** 0.5) + s.pos(torch.arange(L))[None]
        x = s.drop(x) * (seq > 0).unsqueeze(-1)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)
        h = s.enc(x, mask=causal, src_key_padding_mask=(seq == 0))
        return s.norm(torch.nan_to_num(h))

    def item_w(s):
        return s.item.weight[1:]


# ----------------------------------------------------------------------------------------------------------- training
def bpr_epoch(m, opt, pos_u, pos_i, nI, l2, bs, rng):
    perm = rng.permutation(len(pos_u))
    tot = 0.0
    for k in range(0, len(perm), bs):
        b = perm[k:k + bs]
        u, i = torch.as_tensor(pos_u[b]), torch.as_tensor(pos_i[b])
        j = torch.as_tensor(rng.integers(0, nI, len(b)))
        Ue, Ie = m.embs()
        eu, ei, ej = Ue[u], Ie[i], Ie[j]
        loss = -F.logsigmoid((eu * ei).sum(-1) - (eu * ej).sum(-1)).mean()
        reg = l2 * (eu.pow(2).sum() + ei.pow(2).sum() + ej.pow(2).sum()) / len(b)
        opt.zero_grad(); (loss + reg).backward(); opt.step()
        tot += float(loss) * len(b)
    return tot / len(perm)


def sas_windows(seqs, maxlen):
    W = []
    for s in seqs.values():
        s = np.asarray(s) + 1
        for end in range(len(s), 1, -maxlen):
            w = s[max(0, end - maxlen - 1):end]
            if len(w) >= 2:
                W.append(np.pad(w, (maxlen + 1 - len(w), 0)))
    return np.stack(W)


def sas_epoch(m, opt, W, bs, rng):
    perm = rng.permutation(len(W))
    tot, n = 0.0, 0
    for k in range(0, len(perm), bs):
        w = torch.as_tensor(W[perm[k:k + bs]])
        inp, tgt = w[:, :-1], w[:, 1:]
        h = m(inp)
        msk = tgt > 0
        logits = h[msk] @ m.item_w().T
        loss = F.cross_entropy(logits, tgt[msk] - 1)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        tot += float(loss) * int(msk.sum()); n += int(msk.sum())
    return tot / max(n, 1)


def sas_user_vec(m, seqs, users):
    m.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(users), 512):
            S = np.zeros((len(users[k:k + 512]), m.maxlen), np.int64)
            for r, u in enumerate(users[k:k + 512]):
                s = np.asarray(seqs.get(int(u), []))[-m.maxlen:] + 1
                if len(s):
                    S[r, -len(s):] = s
            h = m(torch.as_tensor(S))[:, -1]
            out.append(h)
    m.train()
    return torch.cat(out)


# ---------------------------------------------------------------------------------------------------------- evaluation
def rank_metrics(scores, train_pos, val_pos, ks=(10, 50)):
    """scores [n, nI] torch; masks each user's training positives; Recall@k and NDCG@k against val positives."""
    res = {f"{m}@{k}": [] for k in ks for m in ("Recall", "NDCG")}
    sc = scores.clone()
    for r, (tp, vp) in enumerate(zip(train_pos, val_pos)):
        sc[r, tp] = -1e9
    top = torch.topk(sc, max(ks), 1).indices.numpy()
    for r, vp in enumerate(val_pos):
        vs = set(vp.tolist())
        hit = np.array([t in vs for t in top[r]], float)
        for k in ks:
            res[f"Recall@{k}"].append(hit[:k].sum() / min(len(vs), k))
            dcg = (hit[:k] / np.log2(np.arange(2, k + 2))).sum()
            idcg = (1 / np.log2(np.arange(2, min(len(vs), k) + 2))).sum()
            res[f"NDCG@{k}"].append(dcg / idcg)
    return {k: float(np.mean(v)) for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["warm", "cold"], default="warm")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--models", default="BPR,LightGCN,SASRec")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    la = argparse.Namespace(data_dir=os.path.join(HERE, "kr_local"), quick=a.quick, dataset="kuairec", label="wr2",
                            max_gt_users=4000, cold_items=100 if a.variant == "cold" else 0)
    d = audit.load(la)
    nU, nI = d.nU, d.nI
    T = np.load(os.path.join(HERE, "..", "audit_out", "var7", "llm_var_out", "truth.npz"))
    users, items = T["users"], T["items"]
    if a.variant == "cold":
        assert set(d.cold) <= set(items.tolist())

    tr_all = d.tr[d.tr.y > 0].sort_values("timestamp")
    hold = np.random.default_rng(123).random(len(tr_all)) < 0.05          # random 5% holdout for early stopping
    tr, ho = tr_all[~hold], tr_all[hold]
    pos_u, pos_i = tr.user_id.values.astype(np.int64), tr.video_id.values.astype(np.int64)
    seqs = {u: g.values for u, g in tr.groupby("user_id").video_id}
    trpos = {u: np.unique(g.values) for u, g in tr.groupby("user_id").video_id}
    hopos = {u: np.setdiff1d(np.unique(g.values), trpos.get(u, [])) for u, g in ho.groupby("user_id").video_id}
    hopos = {u: v for u, v in hopos.items() if len(v) and u in trpos}
    stop_u = np.sort(np.random.default_rng(0).choice(sorted(hopos), min(1000, len(hopos)), replace=False))
    va = d.va[d.va.y > 0]
    vapos = {u: np.setdiff1d(np.unique(g.values), trpos.get(u, [])) for u, g in va.groupby("user_id").video_id}
    vapos = {u: v for u, v in vapos.items() if len(v) and u in trpos}
    rep_u = np.sort(np.random.default_rng(1).choice(sorted(vapos), min(1000, len(vapos)), replace=False))
    dev_users = d.su[d.dev_idx]
    Ydev = d.Y[d.dev_idx]                                                 # dev users x small videos (ground truth)
    log(f"variant={a.variant} positives={len(pos_u):,} (holdout {len(ho):,}) users={len(seqs)} stop/report/dev users="
        f"{len(stop_u)}/{len(rep_u)}/{len(dev_users)}")

    # normalised bipartite adjacency for LightGCN
    r = np.concatenate([pos_u, pos_i + nU]); c = np.concatenate([pos_i + nU, pos_u])
    deg = np.bincount(r, minlength=nU + nI).astype(np.float64)
    val = 1.0 / np.sqrt(deg[r] * deg[c])
    A = torch.sparse_coo_tensor(np.vstack([r, c]), val.astype(np.float32), (nU + nI, nU + nI)).coalesce()

    pop = np.bincount(pos_i, minlength=nI).astype(np.float32)
    qual = {}

    def full_scores(name, m, us):
        with torch.no_grad():
            if name == "SASRec":
                return sas_user_vec(m, seqs, us) @ m.item_w().T
            if name == "Popularity":
                return torch.as_tensor(pop)[None].repeat(len(us), 1)
            Ue, Ie = m.embs()
            return Ue[torch.as_tensor(us)] @ Ie.T

    def evaluate(name, m, us, target=None):
        target = vapos if target is None else target
        return rank_metrics(full_scores(name, m, us), [trpos[u] for u in us], [target[u] for u in us])

    def dev_gt(name, m):
        S = full_scores(name, m, dev_users).numpy()[:, d.si] if name != "Random" else             np.random.default_rng(0).random((len(dev_users), len(d.si)))
        top = np.argsort(-S, 1)[:, :10]
        return float(np.nanmean(np.nanmean(np.take_along_axis(Ydev, top, 1), 1)))

    qual["Popularity"] = {**evaluate("Popularity", None, rep_u), "dev_GT_like_rate_top10": dev_gt("Popularity", None)}
    qual["Random"] = {"dev_GT_like_rate_top10": dev_gt("Random", None), "dev_GT_base_rate": float(np.nanmean(Ydev))}
    log("Popularity", qual["Popularity"])
    for seed in [int(s) for s in a.seeds.split(",")]:
        out = {"users": users, "items": items}
        for name in a.models.split(","):
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            if name == "BPR":
                m = BPRMF(nU, nI); opt = torch.optim.Adam(m.parameters(), lr=1e-3); step = lambda: bpr_epoch(m, opt, pos_u, pos_i, nI, 1e-4, 4096, rng)
            elif name == "LightGCN":
                m = LightGCN(nU, nI, A); opt = torch.optim.Adam(m.parameters(), lr=5e-3); step = lambda: bpr_epoch(m, opt, pos_u, pos_i, nI, 1e-4, 32768, rng)
            else:
                W = sas_windows(seqs, 50)
                m = SASRec(nI); opt = torch.optim.Adam(m.parameters(), lr=1e-3); step = lambda: sas_epoch(m, opt, W, 128, rng)
            best, best_state, bad, t0 = -1.0, None, 0, time.time()
            for ep in range(1 if a.quick else a.epochs):
                loss = step()
                m.eval(); q = evaluate(name, m, stop_u, hopos); m.train()
                log(f"seed {seed} {name} ep {ep} loss {loss:.4f} stop-R@50 {q['Recall@50']:.4f} ({time.time() - t0:.0f}s)")
                if q["Recall@50"] > best + 1e-4:
                    best, bad = q["Recall@50"], 0
                    best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
                else:
                    bad += 1
                    if bad >= a.patience:
                        break
            m.load_state_dict(best_state); m.eval()
            qual[f"{name}_seed{seed}"] = {**evaluate(name, m, rep_u), "dev_GT_like_rate_top10": dev_gt(name, m), "epochs": ep + 1,
                                          "best_epoch": int(ep + 1 - bad), "holdout_R@50": best}
            log(name, seed, qual[f"{name}_seed{seed}"])
            S = full_scores(name, m, users).numpy()[:, items]
            out[f"S_{name}"] = S.astype(np.float32)
        np.savez_compressed(os.path.join(ROOT, f"recsys_{a.variant}_seed{seed}.npz"), **out)
        with open(os.path.join(ROOT, f"quality_{a.variant}.json"), "w") as f:
            json.dump(qual, f, indent=1)
    log("done")


if __name__ == "__main__":
    main()
