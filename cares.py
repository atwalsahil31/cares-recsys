#!/usr/bin/env python3
"""
CARES experiment pipeline (single file).

Runs everything the paper needs, end to end:
  * data preparation (Amazon Beauty, MovieLens-1M, or a synthetic smoke-test set)
  * baselines: Pop, BPR-MF, LightGCN, SASRec, SASRec+MMR, RL-Engage (DRN-style)
  * the causal user world model, PARL, Pareto selection, sandbox audit
  * ablations
  * evaluation: accuracy (full ranking), world-model sandbox, an independent external simulator
  * CCPE validation against simulator ground truth
  * analysis: LaTeX tables, figures, significance tests, and numbers.tex macros for the paper

Usage (Kaggle: enable GPU, and Internet if you are not attaching the datasets):
  python cares.py all --dataset beauty --out /kaggle/working/cares_out
  python cares.py all --dataset ml-1m  --out /kaggle/working/cares_out
  python cares.py analyze --out /kaggle/working/cares_out        # after both datasets
  python cares.py all --dataset synthetic --quick                # 5-minute smoke test

Re-running with the same --out resumes: finished models and results are skipped.
"""
import argparse, copy, glob, json, math, os, random, time, urllib.request, zipfile
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.signal import lfilter
from scipy.sparse.linalg import svds
from scipy import stats
from sklearn.cluster import KMeans
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class Cfg:
    dataset: str = "beauty"
    data_dir: str = "./data"
    out: str = "./cares_out"
    seeds: str = "0,1,2,3,4"
    quick: bool = False
    # preprocessing
    kcore: int = 5
    n_cat: int = 20            # K latent interest factors (item clusters)
    svd_dim: int = 64
    ext_dim: int = 32          # item space of the external simulator
    pop_split: str = "0.6,0.2,0.2"  # train/val/test simulated-user populations
    # SASRec
    maxlen: int = 50
    hidden: int = 64
    blocks: int = 2
    heads: int = 1
    dropout: float = 0.5
    sas_epochs: int = 400
    sas_loss: str = "ce"        # ce = full-softmax cross-entropy (Klenitskiy & Vasilev 2023); bce = original SASRec
    sas_lr: float = 1e-3
    sas_batch: int = 128
    # BPR-MF / LightGCN
    mf_dim: int = 64
    mf_epochs: int = 200
    gcn_layers: int = 3
    bpr_batch: int = 4096
    bpr_lr: float = 1e-3
    l2: float = 1e-4
    eval_every: int = 10
    patience: int = 5
    # world model
    eta: float = 0.3
    wm_epochs: int = 10
    wm_l1: float = 1e-3
    n_neg_eng: int = 4
    # simulators
    slate: int = 10
    horizon: int = 100
    n_sim_users: int = 1000
    no_click_w: float = 2.0
    fatigue_decay: float = 0.9
    susc_low: float = 0.05
    susc_high: float = 0.4
    ext_scale: float = 5.0
    ext_u0: float = 2.0
    ext_drift: float = 0.05
    # PARL
    n_cand: int = 100
    parl_iters: int = 300
    parl_batch: int = 256
    parl_horizon: int = 20
    parl_lr: float = 1e-3
    disc: float = 0.95
    ent_coef: float = 0.01
    default_w: str = "0.5,0.5,0.5,0.5"   # alpha(div), beta(lt), delta(res), gamma(aversion)
    n_pareto: int = 12
    acc_tol: float = 0.90           # Pareto guardrail: val Recall@10 >= acc_tol x SASRec val Recall@10
    audit_rounds: int = 2
    mmr_lambda: float = 0.7
    # CCPE
    ccpe_eps: float = 0.1
    ccpe_tau: float = 1.0
    ccpe_rounds: int = 5

    def apply_quick(self):
        self.quick = True
        self.sas_epochs, self.mf_epochs, self.eval_every = 20, 20, 5
        self.wm_epochs, self.parl_iters, self.n_pareto = 3, 30, 3
        self.horizon, self.n_sim_users, self.parl_batch = 30, 200, 64
        self.seeds = "0,1"

    def seed_list(self):
        return [int(s) for s in self.seeds.split(",")]

    def wvec(self):
        return [float(x) for x in self.default_w.split(",")]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def jload(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


# =============================================================================
# Data
# =============================================================================
URLS = {
    "ml-1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "beauty": "http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/ratings_Beauty.csv",
}


def find_file(name, roots):
    for r in roots:
        hits = glob.glob(os.path.join(r, "**", name), recursive=True)
        if hits:
            return hits[0]
    return None


def load_raw(cfg):
    roots = [cfg.data_dir, "/kaggle/input"]
    os.makedirs(cfg.data_dir, exist_ok=True)
    if cfg.dataset == "ml-1m":
        p = find_file("ratings.dat", roots)
        if p is None:
            log("downloading MovieLens-1M ...")
            z = os.path.join(cfg.data_dir, "ml-1m.zip")
            urllib.request.urlretrieve(URLS["ml-1m"], z)
            zipfile.ZipFile(z).extractall(cfg.data_dir)
            p = find_file("ratings.dat", [cfg.data_dir])
        return pd.read_csv(p, sep="::", engine="python", names=["user", "item", "rating", "ts"])
    if cfg.dataset == "beauty":
        p = find_file("ratings_Beauty.csv", roots)
        if p is None:
            log("downloading Amazon Beauty ratings ...")
            p = os.path.join(cfg.data_dir, "ratings_Beauty.csv")
            urllib.request.urlretrieve(URLS["beauty"], p)
        return pd.read_csv(p, names=["user", "item", "rating", "ts"])
    if cfg.dataset == "synthetic":
        return synthetic(cfg)
    raise ValueError(cfg.dataset)


def synthetic(cfg, U=800, I=600, K=8):
    rng = np.random.default_rng(0)
    icat = rng.integers(0, K, I)
    qual = rng.zipf(1.6, I).clip(1, 50).astype(float)
    rows, ts = [], 0
    for u in range(U):
        pref = rng.choice(K, 2, replace=False)
        n = rng.integers(8, 40)
        for _ in range(n):
            cats = pref if rng.random() < 0.8 else np.arange(K)
            mask = np.isin(icat, cats)
            p = qual * mask; p /= p.sum()
            rows.append((u, int(rng.choice(I, p=p)), 5, ts)); ts += 1
    return pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])


def kcore(df, k):
    while True:
        uc, ic = df.user.value_counts(), df.item.value_counts()
        bad_u, bad_i = uc[uc < k].index, ic[ic < k].index
        if len(bad_u) == 0 and len(bad_i) == 0:
            return df
        df = df[~df.user.isin(bad_u) & ~df.item.isin(bad_i)]


def ema_states(cats, K, eta):
    """Interest proxy after each consumption: u_t = (1-eta) u_{t-1} + eta * onehot(c_t), u_0 uniform."""
    n = len(cats)
    X = np.zeros((n, K)); X[np.arange(n), cats] = 1.0
    S = lfilter([eta], [1.0, -(1.0 - eta)], X, axis=0)
    decay = (1.0 - eta) ** np.arange(1, n + 1)
    return S + decay[:, None] / K


def prepare(cfg):
    path = os.path.join(cfg.out, cfg.dataset, "prepared.npz")
    if os.path.exists(path):
        return load_prepared(path)
    df = load_raw(cfg)
    df = df.drop_duplicates(["user", "item"], keep="first")
    df = kcore(df, cfg.kcore)
    df["uid"] = df.user.astype("category").cat.codes
    df["iid"] = df.item.astype("category").cat.codes + 1   # 0 = padding
    df = df.sort_values(["uid", "ts"], kind="stable")
    U, I = df.uid.max() + 1, df.iid.max()
    seqs = [g.values for _, g in df.groupby("uid").iid]
    log(f"{cfg.dataset}: {U} users, {I} items, {len(df)} interactions")

    train = [s[:-2] for s in seqs]
    rows = np.concatenate([np.full(len(s), u) for u, s in enumerate(train)])
    cols = np.concatenate(train)
    X = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(U, I + 1))

    def item_space(dim, seed):
        k = min(dim, min(X.shape) - 2)
        _, s, vt = svds(X.astype(float), k=k, random_state=seed)
        V = (vt.T * np.sqrt(s)).astype(np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-8
        V[0] = 0
        return V

    V = item_space(cfg.svd_dim, 0)
    Vext = item_space(cfg.ext_dim, 1)
    km = KMeans(n_clusters=cfg.n_cat, n_init=4, random_state=0).fit(V[1:])
    cats = np.concatenate([[0], km.labels_]).astype(np.int64)
    pop = np.bincount(cols, minlength=I + 1).astype(np.float32)

    rng = np.random.default_rng(0)
    perm = rng.permutation(U)
    fr = [float(x) for x in cfg.pop_split.split(",")]
    a, b = int(fr[0] * U), int((fr[0] + fr[1]) * U)
    np.savez_compressed(path if path.endswith(".npz") else path,
                        seq_lens=np.array([len(s) for s in seqs]), seq_flat=np.concatenate(seqs),
                        V=V, Vext=Vext, cats=cats, pop=pop,
                        pop_train=perm[:a], pop_val=perm[a:b], pop_test=perm[b:])
    return load_prepared(path)


class Data:
    pass


def load_prepared(path):
    z = np.load(path)
    d = Data()
    lens, flat = z["seq_lens"], z["seq_flat"].astype(np.int64)
    d.seqs = np.split(flat, np.cumsum(lens)[:-1])
    d.train = [s[:-2] for s in d.seqs]
    d.val = np.array([s[-2] for s in d.seqs])
    d.test = np.array([s[-1] for s in d.seqs])
    d.U, d.I = len(d.seqs), int(flat.max())
    for k in ["V", "Vext", "cats", "pop", "pop_train", "pop_val", "pop_test"]:
        setattr(d, k, z[k])
    d.K = int(d.cats[1:].max()) + 1
    d.V_t = torch.tensor(d.V, device=DEV)
    d.Vext_t = torch.tensor(d.Vext, device=DEV)
    d.cats_t = torch.tensor(d.cats, device=DEV)
    d.logpop_t = torch.tensor(np.log1p(d.pop) / np.log1p(d.pop.max()), device=DEV)
    return d


def pad_left(seqs, maxlen):
    out = np.zeros((len(seqs), maxlen), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[-maxlen:]
        if len(s):
            out[i, -len(s):] = s
    return torch.tensor(out, device=DEV)


def seen_mask(seqs, I):
    m = torch.zeros(len(seqs), I + 1, dtype=torch.bool, device=DEV)
    for i, s in enumerate(seqs):
        m[i, torch.as_tensor(s, device=DEV)] = True
    m[:, 0] = True
    return m


# =============================================================================
# Baseline models
# =============================================================================
class SASRec(nn.Module):
    def __init__(self, n_items, cfg):
        super().__init__()
        h = cfg.hidden
        self.h, self.maxlen = h, cfg.maxlen
        self.item = nn.Embedding(n_items + 1, h, padding_idx=0)
        self.pos = nn.Embedding(cfg.maxlen, h)
        self.drop = nn.Dropout(cfg.dropout)
        layer = nn.TransformerEncoderLayer(h, cfg.heads, h, cfg.dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, cfg.blocks, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(h)
        self.register_buffer("causal", torch.triu(torch.ones(cfg.maxlen, cfg.maxlen, dtype=torch.bool), 1))

    def seq_repr(self, seqs):
        L = seqs.shape[1]
        mask = (seqs > 0).unsqueeze(-1).float()
        x = self.item(seqs) * math.sqrt(self.h) + self.pos.weight[:L]
        x = self.drop(x) * mask
        x = self.enc(x, mask=self.causal[:L, :L])
        return self.ln(x) * mask

    def last(self, seqs):
        return self.seq_repr(seqs)[:, -1]

    def score(self, seqs):
        return self.last(seqs) @ self.item.weight.T


class BPR(nn.Module):
    def __init__(self, U, I, cfg, graph=None):
        super().__init__()
        self.u = nn.Embedding(U, cfg.mf_dim); self.i = nn.Embedding(I + 1, cfg.mf_dim)
        nn.init.normal_(self.u.weight, std=0.1); nn.init.normal_(self.i.weight, std=0.1)
        self.graph, self.layers, self.U = graph, cfg.gcn_layers, U
        self._cache = None

    def embeddings(self):
        if self.graph is None:
            return self.u.weight, self.i.weight
        E = torch.cat([self.u.weight, self.i.weight])
        out = [E]
        for _ in range(self.layers):
            E = torch.sparse.mm(self.graph, E); out.append(E)
        E = torch.stack(out).mean(0)
        return E[: self.U], E[self.U:]

    def cache(self):
        with torch.no_grad():
            self._cache = self.embeddings()

    def score_users(self, uids):
        Ue, Ie = self._cache
        return Ue[uids] @ Ie.T


def norm_adj(d):
    rows = np.concatenate([np.full(len(s), u) for u, s in enumerate(d.train)])
    cols = np.concatenate(d.train) + d.U
    n = d.U + d.I + 1
    r, c = np.concatenate([rows, cols]), np.concatenate([cols, rows])
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel(); dinv = np.zeros_like(deg); np.power(deg, -0.5, out=dinv, where=deg > 0)
    A = sp.diags(dinv) @ A @ sp.diags(dinv)
    A = A.tocoo()
    idx = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(A.data, dtype=torch.float32), (n, n)).coalesce().to(DEV)


def eval_scores(score_fn, d, users, split="val", k=10, bs=512):
    hits, ndcgs = [], []
    for b in range(0, len(users), bs):
        uu = users[b:b + bs]
        hist = [np.concatenate([d.train[u], [d.val[u]]]) if split == "test" else d.train[u] for u in uu]
        tgt = torch.tensor((d.test if split == "test" else d.val)[uu], device=DEV)
        with torch.no_grad():
            s = score_fn(uu, hist)
        s = s.masked_fill(seen_mask(hist, d.I), -1e9)
        ts = s.gather(1, tgt[:, None])
        rank = (s > ts).sum(1).float()
        hit = (rank < k).float()
        hits.append(hit); ndcgs.append(hit / torch.log2(rank + 2))
    return torch.cat(hits).mean().item(), torch.cat(ndcgs).mean().item()


def train_sasrec(d, cfg, path):
    m = SASRec(d.I, cfg).to(DEV)
    if os.path.exists(path):
        m.load_state_dict(torch.load(path, map_location=DEV)); m.eval(); return m
    opt = torch.optim.Adam(m.parameters(), lr=cfg.sas_lr, betas=(0.9, 0.98))
    users = np.arange(d.U); eval_users = users[:: max(1, d.U // 3000)]
    sfn = lambda uu, hist: m.score(pad_left(hist, cfg.maxlen))
    best, bad, best_state = -1, 0, None
    for ep in range(1, cfg.sas_epochs + 1):
        m.train(); np.random.shuffle(users)
        for b in range(0, d.U, cfg.sas_batch):
            uu = users[b:b + cfg.sas_batch]
            seq = pad_left([d.train[u][:-1] for u in uu], cfg.maxlen)
            pos = pad_left([d.train[u][1:] for u in uu], cfg.maxlen)
            neg = torch.randint(1, d.I + 1, pos.shape, device=DEV)
            h = m.seq_repr(seq)
            msk = pos > 0
            if cfg.sas_loss == "ce":
                logits = h[msk] @ m.item.weight.T
                logits[:, 0] = -1e9                     # padding id is never a target
                loss = F.cross_entropy(logits, pos[msk])
            else:
                pl = (h * m.item(pos)).sum(-1); nl = (h * m.item(neg)).sum(-1)
                loss = (F.binary_cross_entropy_with_logits(pl[msk], torch.ones_like(pl[msk])) +
                        F.binary_cross_entropy_with_logits(nl[msk], torch.zeros_like(nl[msk])))
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % cfg.eval_every == 0:
            m.eval(); hr, nd = eval_scores(sfn, d, eval_users, "val")
            log(f"  SASRec ep{ep} loss={loss.item():.3f} val HR@10={hr:.4f} NDCG@10={nd:.4f}")
            if nd > best:
                best, bad, best_state = nd, 0, copy.deepcopy(m.state_dict())
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    if best_state is not None:
        m.load_state_dict(best_state)
    m.eval(); torch.save(m.state_dict(), path)
    return m


def train_bpr(d, cfg, path, graph=None, name="BPR-MF"):
    m = BPR(d.U, d.I, cfg, graph).to(DEV)
    if os.path.exists(path):
        m.load_state_dict(torch.load(path, map_location=DEV)); m.cache(); return m
    opt = torch.optim.Adam(m.parameters(), lr=cfg.bpr_lr)
    ru = torch.tensor(np.concatenate([np.full(len(s), u) for u, s in enumerate(d.train)]), device=DEV)
    ri = torch.tensor(np.concatenate(d.train), device=DEV)
    eval_users = np.arange(d.U)[:: max(1, d.U // 3000)]
    sfn = lambda uu, hist: m.score_users(torch.as_tensor(uu, device=DEV))
    best, bad, best_state = -1, 0, None
    for ep in range(1, cfg.mf_epochs + 1):
        perm = torch.randperm(len(ru), device=DEV)
        for b in range(0, len(ru), cfg.bpr_batch):
            idx = perm[b:b + cfg.bpr_batch]
            u, i = ru[idx], ri[idx]; j = torch.randint(1, d.I + 1, i.shape, device=DEV)
            Ue, Ie = m.embeddings()
            x = (Ue[u] * Ie[i]).sum(1) - (Ue[u] * Ie[j]).sum(1)
            reg = (m.u(u).pow(2).sum() + m.i(i).pow(2).sum() + m.i(j).pow(2).sum()) / len(u)
            loss = -F.logsigmoid(x).mean() + cfg.l2 * reg
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % cfg.eval_every == 0:
            m.cache(); hr, nd = eval_scores(sfn, d, eval_users, "val")
            log(f"  {name} ep{ep} loss={loss.item():.3f} val HR@10={hr:.4f} NDCG@10={nd:.4f}")
            if nd > best:
                best, bad, best_state = nd, 0, copy.deepcopy(m.state_dict())
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    if best_state is not None:
        m.load_state_dict(best_state)
    m.cache(); torch.save(m.state_dict(), path)
    return m


# =============================================================================
# Causal user world model
# =============================================================================
class WorldModel(nn.Module):
    """u_{t+1} = (1-eta) u_t + eta * softmax(log u_t + A[c_t] + MLP(u_t));  p(engage|u,i) = sigmoid(g(u, v_i, log u[c_i]))."""

    def __init__(self, d, cfg):
        super().__init__()
        K, dim = d.K, d.V.shape[1]
        self.K, self.eta = K, cfg.eta
        self.A = nn.Parameter(torch.zeros(K, K))         # category -> interest influence graph
        self.mlp = nn.Sequential(nn.Linear(K, 64), nn.ReLU(), nn.Linear(64, K))
        self.eng = nn.Sequential(nn.Linear(K + dim + 1, 128), nn.ReLU(), nn.Linear(128, 1))
        self.register_buffer("V", d.V_t); self.register_buffer("cats", d.cats_t)

    def trans_logits(self, u, c):
        # anchored on the current interest (log u) so users keep individual profiles;
        # A shifts interest according to what was consumed, the MLP adds state-dependent effects
        return torch.log(u.clamp(min=1e-6)) + self.A[c] + self.mlp(u)

    def step(self, u, c, static=False):
        if static:
            return u
        return (1 - self.eta) * u + self.eta * F.softmax(self.trans_logits(u, c), -1)

    def eng_logit(self, u, items):
        B, N = items.shape
        uc = u.gather(1, self.cats[items])
        x = torch.cat([u[:, None].expand(B, N, self.K), self.V[items], torch.log(uc + 1e-6)[..., None]], -1)
        return self.eng(x).squeeze(-1)


def train_world_model(d, cfg, path):
    wm = WorldModel(d, cfg).to(DEV)
    if os.path.exists(path):
        wm.load_state_dict(torch.load(path, map_location=DEV)); wm.eval(); return wm
    ub, ct, cn, ua, ip = [], [], [], [], []
    for s in d.train:
        if len(s) < 2:
            continue
        c = d.cats[s]
        S = ema_states(c, d.K, cfg.eta)
        before = np.vstack([np.full((1, d.K), 1.0 / d.K), S[:-1]])
        ub.append(before[:-1]); ct.append(c[:-1]); cn.append(c[1:])
        ua.append(S[:-1]); ip.append(s[1:])
    T = lambda a, dt=torch.float32: torch.tensor(np.concatenate(a), dtype=dt, device=DEV)
    ub, ct, cn, ua, ip = T(ub), T(ct, torch.long), T(cn, torch.long), T(ua), T(ip, torch.long)
    n = len(ct)
    opt = torch.optim.Adam(wm.parameters(), lr=1e-3)
    offdiag = 1 - torch.eye(d.K, device=DEV)
    for ep in range(cfg.wm_epochs):
        perm = torch.randperm(n, device=DEV); tot = [0, 0]
        for b in range(0, n, 4096):
            idx = perm[b:b + 4096]
            lt = F.cross_entropy(wm.trans_logits(ub[idx], ct[idx]), cn[idx]) + cfg.wm_l1 * (wm.A * offdiag).abs().sum()
            neg = torch.randint(1, d.I + 1, (len(idx), cfg.n_neg_eng), device=DEV)
            items = torch.cat([ip[idx, None], neg], 1)
            lab = torch.zeros_like(items, dtype=torch.float32); lab[:, 0] = 1
            le = F.binary_cross_entropy_with_logits(wm.eng_logit(ua[idx], items), lab)
            opt.zero_grad(); (lt + le).backward(); opt.step()
            tot[0] += lt.item(); tot[1] += le.item()
        nb = math.ceil(n / 4096)
        log(f"  world model ep{ep + 1}: transition CE={tot[0] / nb:.3f} engagement BCE={tot[1] / nb:.3f}")
    wm.eval(); torch.save(wm.state_dict(), path)
    return wm


# =============================================================================
# Simulators
# =============================================================================
class State:
    """What a policy observes: history, seen/shown items, interest proxy u_hat."""

    def __init__(self, d, cfg, users, hists):
        self.uids = torch.as_tensor(users, device=DEV)
        self.hist = pad_left(hists, cfg.maxlen)
        self.seen = seen_mask(hists, d.I)
        self.uhat = torch.tensor(np.vstack([ema_states(d.cats[h], d.K, cfg.eta)[-1] if len(h) else
                                            np.full(d.K, 1.0 / d.K) for h in hists]),
                                 dtype=torch.float32, device=DEV)
        self.eta, self.K = cfg.eta, d.K

    def update(self, slate, clicked, item, cats):
        B = len(item)
        self.seen[torch.arange(B, device=DEV)[:, None], slate] = True
        new = torch.cat([self.hist[:, 1:], item[:, None]], 1)
        self.hist = torch.where(clicked[:, None], new, self.hist)
        oh = F.one_hot(cats[item], self.K).float()
        self.uhat = torch.where(clicked[:, None], (1 - self.eta) * self.uhat + self.eta * oh, self.uhat)


class WMSim:
    """Sandbox user: hidden interest u (world-model dynamics), engagement from f_eng, category fatigue."""

    def __init__(self, d, cfg, wm, init_u, gen, static=False):
        self.d, self.cfg, self.wm, self.static, self.gen = d, cfg, wm, static, gen
        B = len(init_u)
        self.u = init_u.clone()
        self.fat = torch.zeros(B, d.K, device=DEV)
        self.susc = cfg.susc_low + (cfg.susc_high - cfg.susc_low) * torch.rand(B, device=DEV, generator=gen)

    def latent(self):
        return self.u

    @torch.no_grad()
    def respond(self, slate):
        c = self.d.cats_t[slate]
        q = torch.sigmoid(self.wm.eng_logit(self.u, slate)) * (1 - self.fat.gather(1, c))
        w = torch.cat([q, torch.full((len(q), 1), self.cfg.no_click_w, device=DEV)], 1)
        ch = torch.multinomial(w / w.sum(1, keepdim=True), 1, generator=self.gen).squeeze(1)
        clicked = ch < slate.shape[1]
        chc = ch.clamp(max=slate.shape[1] - 1)
        item = torch.where(clicked, slate.gather(1, chc[:, None]).squeeze(1), torch.zeros_like(ch))
        sat = torch.where(clicked, q.gather(1, chc[:, None]).squeeze(1), torch.zeros_like(q[:, 0]))
        ci = self.d.cats_t[item]
        oh = F.one_hot(ci, self.d.K).float() * clicked[:, None]
        self.fat = self.cfg.fatigue_decay * self.fat
        self.fat = self.fat + oh * self.susc[:, None] * (1 - self.fat)
        un = self.wm.step(self.u, ci, self.static)
        self.u = torch.where(clicked[:, None], un, self.u)
        return clicked, item, sat


class ExtSim:
    """Independent simulator (Chaney et al.-style): fixed choice model on a separate item space,
    preferences drift toward consumed items, no fatigue, no learned components."""

    def __init__(self, d, cfg, hists, gen):
        self.d, self.cfg, self.gen = d, cfg, gen
        th = np.vstack([d.Vext[h].mean(0) for h in hists])
        self.theta = F.normalize(torch.tensor(th, device=DEV), dim=1)

    def latent(self):
        return self.theta

    @torch.no_grad()
    def utility(self, items):
        return self.cfg.ext_scale * (self.theta[:, None] * self.d.Vext_t[items]).sum(-1)

    @torch.no_grad()
    def respond(self, slate):
        U = self.utility(slate)
        w = torch.cat([U, torch.full((len(U), 1), self.cfg.ext_u0, device=DEV)], 1)
        ch = torch.multinomial(F.softmax(w, 1), 1, generator=self.gen).squeeze(1)
        clicked = ch < slate.shape[1]
        chc = ch.clamp(max=slate.shape[1] - 1)
        item = torch.where(clicked, slate.gather(1, chc[:, None]).squeeze(1), torch.zeros_like(ch))
        sat = torch.where(clicked, torch.sigmoid(U.gather(1, chc[:, None]).squeeze(1) - self.cfg.ext_u0),
                          torch.zeros_like(U[:, 0]))
        v = self.d.Vext_t[item]
        nt = F.normalize((1 - self.cfg.ext_drift) * self.theta + self.cfg.ext_drift * v, dim=1)
        self.theta = torch.where(clicked[:, None], nt, self.theta)
        return clicked, item, sat


# =============================================================================
# Policies
# =============================================================================
class TopK:
    def __init__(self, score_fn, L):
        self.score_fn, self.L = score_fn, L

    @torch.no_grad()
    def act(self, st, sample=False):
        s = self.score_fn(st).masked_fill(st.seen, -1e9)
        return s.topk(self.L, 1).indices, None, None


class MMR:
    def __init__(self, sas, d, cfg):
        self.sas, self.d, self.cfg = sas, d, cfg

    @torch.no_grad()
    def act(self, st, sample=False):
        s = self.sas.score(st.hist).masked_fill(st.seen, -1e9)
        sc, cand = s.topk(self.cfg.n_cand, 1)
        rel = (sc - sc.mean(1, keepdim=True)) / (sc.std(1, keepdim=True) + 1e-6)
        V = self.d.V_t[cand]
        B, C = cand.shape
        taken = torch.zeros(B, C, dtype=torch.bool, device=DEV)
        maxsim = torch.full((B, C), -1.0, device=DEV)
        out, ar = [], torch.arange(B, device=DEV)
        lam = self.cfg.mmr_lambda
        for j in range(self.cfg.slate):
            obj = lam * rel - (1 - lam) * (maxsim if j else torch.zeros_like(maxsim))
            a = obj.masked_fill(taken, -1e9).argmax(1)
            taken[ar, a] = True; out.append(cand[ar, a])
            maxsim = torch.maximum(maxsim, (V * V[ar, a][:, None]).sum(-1))
        return torch.stack(out, 1), None, None


class PARLNet(nn.Module):
    """Plackett-Luce slate policy over SASRec candidates.  logit_i = g1(x_i) + g2(x_i) * share_of_slate_in_cat(i)."""
    NF = 6

    def __init__(self):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(self.NF, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))


class PARL:
    def __init__(self, net, sas, wm, d, cfg):
        self.net, self.sas, self.wm, self.d, self.cfg = net, sas, wm, d, cfg

    def features(self, st):
        with torch.no_grad():
            s = self.sas.score(st.hist).masked_fill(st.seen, -1e9)
            sc, cand = s.topk(self.cfg.n_cand, 1)
            C = cand.shape[1]
            z = (sc - sc.mean(1, keepdim=True)) / (sc.std(1, keepdim=True) + 1e-6)
            rank = torch.arange(C, device=DEV).float().expand_as(z) / C
            eng = self.wm.eng_logit(st.uhat, cand).clamp(-10, 10) / 5
            c = self.d.cats_t[cand]
            uc = st.uhat.gather(1, c)
            novel = (uc <= 1.0 / self.d.K).float()
            x = torch.stack([z, rank, eng, self.d.logpop_t[cand], uc * self.d.K, novel], -1)
        return cand, c, x

    def act(self, st, sample=False, return_first_idx=False):
        cand, c, x = self.features(st)
        g = self.net.g(x)
        base, sens = g[..., 0], g[..., 1]
        B, C = cand.shape
        taken = torch.zeros(B, C, dtype=torch.bool, device=DEV)
        cnt = torch.zeros(B, self.d.K, device=DEV)
        ar = torch.arange(B, device=DEV)
        out, logp, ent, first = [], 0, 0, None
        for j in range(self.cfg.slate):
            share = cnt.gather(1, c) / self.cfg.slate
            logits = (base + sens * share).masked_fill(taken, -1e9)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample() if sample else logits.argmax(1)
            if first is None:
                first = a
            logp = logp + dist.log_prob(a); ent = ent + dist.entropy()
            taken = taken | F.one_hot(a, C).bool()
            cnt = cnt + F.one_hot(c[ar, a], self.d.K).float()
            out.append(cand[ar, a])
        if return_first_idx:
            return torch.stack(out, 1), logp, ent, first, cand
        return torch.stack(out, 1), logp, ent


# =============================================================================
# Rollouts and metrics
# =============================================================================
def rollout(policy, sim, st, d, cfg, T, w=None, sample=False, train=False):
    """Run T steps. Returns metrics; if train=True also per-step reward/logp/entropy tensors."""
    B, K, L = len(st.uids), d.K, cfg.slate
    lat0 = sim.latent().clone()
    catcnt = torch.zeros(B, K, device=DEV)
    clicks = torch.zeros(B, device=DEV); sats = torch.zeros(B, device=DEV); apr = torch.zeros(B, device=DEV)
    rews, logps, ents, apr_t = [], [], [], []
    for t in range(T):
        if train:
            slate, lp, en = policy.act(st, sample=sample)
        else:
            with torch.no_grad():
                slate, lp, en = policy.act(st, sample=sample)
        sc = d.cats_t[slate]
        est = st.uhat > 1.0 / K
        nr = (~est.gather(1, sc)).float().mean(1)
        clicked, item, sat = sim.respond(slate)
        ic = d.cats_t[item]
        novel_click = clicked & ~est.gather(1, ic[:, None]).squeeze(1)
        r_res = nr * novel_click.float()
        div = torch.zeros(B, K, device=DEV).scatter_(1, sc, 1.0).sum(1) / L
        clicks += clicked.float(); sats += sat; apr += r_res
        catcnt += F.one_hot(ic, K).float() * clicked[:, None]
        apr_t.append(r_res.mean().item())
        if train:
            a, b, dl, g = w
            rews.append(clicked.float() + a * div + b * sat + dl * r_res - g * (~clicked).float())
            logps.append(lp); ents.append(en)
        st.update(slate, clicked, item, d.cats_t)
    p = catcnt / catcnt.sum(1, keepdim=True).clamp(min=1)
    entropy = -(p * torch.log(p.clamp(min=1e-12))).sum(1)
    v0, vT = lat0.var(0).mean(), sim.latent().var(0).mean()
    m = {"CTR": (clicks / T).mean().item(), "Entropy": entropy.mean().item(),
         "ECI": 1 - (vT / v0).item(), "LTS": sats.mean().item(), "APR": (apr / T).mean().item(),
         "_lts_per_user": sats.cpu().numpy(), "_apr_t": apr_t}
    if train:
        m["_r"], m["_logp"], m["_ent"] = torch.stack(rews), torch.stack(logps), torch.stack(ents)
    return m


def fairness_dev(lts, users, d):
    lens = np.array([len(d.train[u]) for u in users])
    q = np.quantile(lens, [0.25, 0.5, 0.75])
    g = np.digitize(lens, q)
    return float(np.var([lts[g == k].mean() for k in range(4) if (g == k).any()]))


def sim_eval(policy, kind, users, d, cfg, wm, seed, T=None, static=False):
    T = T or cfg.horizon
    gen = torch.Generator(device=DEV); gen.manual_seed(10_000 + seed)
    hists = [d.train[u] for u in users]
    st = State(d, cfg, users, hists)
    if kind == "wm":
        sim = WMSim(d, cfg, wm, st.uhat.clone(), gen, static=static)
    else:
        sim = ExtSim(d, cfg, hists, gen)
    m = rollout(policy, sim, st, d, cfg, T)
    m["FairDev"] = fairness_dev(m.pop("_lts_per_user"), users, d)
    return m


def slate_accuracy(policy, d, cfg, users, bs=512, split="test"):
    hits, ndcgs = [], []
    for b in range(0, len(users), bs):
        uu = users[b:b + bs]
        hist = [np.concatenate([d.train[u], [d.val[u]]]) if split == "test" else d.train[u] for u in uu]
        st = State(d, cfg, uu, hist)
        with torch.no_grad():
            slate, _, _ = policy.act(st, sample=False)
        tgt = torch.tensor((d.test if split == "test" else d.val)[uu], device=DEV)
        eq = slate == tgt[:, None]
        hit = eq.any(1).float()
        pos = eq.float().argmax(1).float()
        hits.append(hit); ndcgs.append(hit / torch.log2(pos + 2))
    return torch.cat(hits).mean().item(), torch.cat(ndcgs).mean().item()


# =============================================================================
# PARL training, Pareto selection, sandbox audit
# =============================================================================
def train_parl(sas, wm, d, cfg, w, path, static=False, iters=None, init=None):
    net = PARLNet().to(DEV)
    if init is not None:
        net.load_state_dict(init.state_dict())
    elif os.path.exists(path):
        net.load_state_dict(torch.load(path, map_location=DEV)); return net
    iters = iters or cfg.parl_iters
    pol = PARL(net, sas, wm, d, cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.parl_lr)
    disc = cfg.disc ** torch.arange(cfg.parl_horizon, device=DEV).float()
    for it in range(1, iters + 1):
        users = np.random.choice(d.pop_train, cfg.parl_batch, replace=len(d.pop_train) < cfg.parl_batch)
        hists = [d.train[u] for u in users]
        st = State(d, cfg, users, hists)
        gen = torch.Generator(device=DEV); gen.manual_seed(int(np.random.randint(1 << 30)))
        sim = WMSim(d, cfg, wm, st.uhat.clone(), gen, static=static)
        m = rollout(pol, sim, st, d, cfg, cfg.parl_horizon, w=w, sample=True, train=True)
        r = m["_r"]
        G = torch.flip(torch.cumsum(torch.flip(r * disc[:, None], [0]), 0), [0]) / disc[:, None]
        adv = (G - G.mean(1, keepdim=True)) / (G.std(1, keepdim=True) + 1e-6)
        loss = -(adv.detach() * m["_logp"]).mean() - cfg.ent_coef * m["_ent"].mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        if it % max(1, iters // 5) == 0:
            log(f"    PARL it{it}/{iters} w={w} return={r.sum(0).mean().item():.2f} CTR={m['CTR']:.3f} APR={m['APR']:.3f}")
    torch.save(net.state_dict(), path)
    return net


def pareto_mask(P):
    P = np.asarray(P); n = len(P); keep = np.ones(n, bool)
    for i in range(n):
        for j in range(n):
            if i != j and np.all(P[j] >= P[i]) and np.any(P[j] > P[i]):
                keep[i] = False; break
    return keep


def pareto_select(sas, wm, d, cfg, mdir, rdir):
    path = os.path.join(rdir, "pareto.json")
    res = jload(path)
    if res and "selected" in res:
        return res["selected"]
    rng = np.random.default_rng(1234)
    grid = [0.0, 0.25, 0.5, 1.0]
    ws = [cfg.wvec()]
    while len(ws) < cfg.n_pareto:
        w = [float(x) for x in rng.choice(grid, 4)]
        if w not in ws:
            ws.append(w)
    vpop = d.pop_val[: cfg.n_sim_users]
    vusers = np.arange(d.U)[:: max(1, d.U // 3000)]
    ref_vr, _ = eval_scores(lambda uu, hist: sas.score(pad_left(hist, cfg.maxlen)), d, vusers, "val")
    pts = (res or {}).get("points", [])
    done = {tuple(p["w"]) for p in pts}
    for k, w in enumerate(ws):
        if tuple(w) in done:
            continue
        log(f"  Pareto candidate {k + 1}/{len(ws)} w={w}")
        net = train_parl(sas, wm, d, cfg, w, os.path.join(mdir, f"parl_pareto_{k}.pt"))
        pol = PARL(net, sas, wm, d, cfg)
        m = sim_eval(pol, "wm", vpop, d, cfg, wm, seed=0)
        vr, _ = slate_accuracy(pol, d, cfg, vusers, split="val")
        pts.append({"w": w, "ValRecall": vr, **{k2: m[k2] for k2 in ["CTR", "Entropy", "LTS", "APR", "ECI"]}})
        jdump({"points": pts, "sasrec_val_recall": ref_vr}, path)
    # objectives: real held-out accuracy (logged validation item) + simulated long-term health.
    # Simulated CTR is not used as the accuracy guardrail: the learned engagement model is too flat to rank items.
    obj = np.array([[p["ValRecall"], p["Entropy"], p["LTS"], p["APR"]] for p in pts])
    front = pareto_mask(obj)
    fi = np.where(front)[0]
    ok = fi[obj[fi, 0] >= cfg.acc_tol * ref_vr]
    if len(ok) == 0:                       # nothing within tolerance: take the most accurate front point
        ok = fi[[int(obj[fi, 0].argmax())]]
    rest = obj[ok][:, 1:]
    norm = (rest - obj[fi][:, 1:].min(0)) / (np.ptp(obj[fi][:, 1:], axis=0) + 1e-9)
    sel = int(ok[norm.mean(1).argmax()])
    for i, p in enumerate(pts):
        p["pareto"] = bool(front[i])
    out = {"points": pts, "selected": pts[sel]["w"], "selected_index": sel,
           "sasrec_val_recall": ref_vr,
           "rule": f"Pareto points with val Recall@10 >= {cfg.acc_tol} x SASRec val Recall@10; maximize mean min-max-normalized (Entropy, LTS, APR)"}
    jdump(out, path)
    log(f"  Pareto selection: {out['selected']} ({front.sum()} non-dominated of {len(pts)})")
    return out["selected"]


def audited(sas, wm, d, cfg, w, path, ref, static=False, audit=True):
    """Train PARL with weights w; if audit, fine-tune with larger (alpha, delta) until it does not
    degrade Entropy, APR, or ECI relative to the reference policy on the validation population."""
    net = train_parl(sas, wm, d, cfg, w, path, static=static)
    info = {"weights": list(w), "audit_rounds": 0, "audit_passed": None}
    if not audit:
        return net, info
    vpop = d.pop_val[: cfg.n_sim_users]
    w = list(w)
    for r in range(cfg.audit_rounds + 1):
        m = sim_eval(PARL(net, sas, wm, d, cfg), "wm", vpop, d, cfg, wm, seed=0)
        ok = m["Entropy"] >= ref["Entropy"] and m["APR"] >= ref["APR"] and m["ECI"] <= ref["ECI"]
        info["audit_passed"] = bool(ok)
        if ok or r == cfg.audit_rounds:
            break
        w[0] *= 1.5; w[2] *= 1.5
        info["audit_rounds"] = r + 1; info["weights"] = list(w)
        log(f"    audit failed -> fine-tuning with w={w}")
        fpath = path.replace(".pt", f"_audit{r + 1}.pt")
        net = (train_parl(sas, wm, d, cfg, w, fpath) if os.path.exists(fpath) else
               train_parl(sas, wm, d, cfg, w, fpath, static=static, iters=max(1, cfg.parl_iters // 3), init=net))
    return net, info


# =============================================================================
# CCPE validation (ground truth available in the external simulator)
# =============================================================================
@torch.no_grad()
def ccpe_validation(d, cfg, sas, wm, target_first, seed):
    users = d.pop_test[: cfg.n_sim_users]
    hists = [d.train[u] for u in users]
    st = State(d, cfg, users, hists)
    gen = torch.Generator(device=DEV); gen.manual_seed(20_000 + seed)
    ext = ExtSim(d, cfg, hists, gen)
    s = sas.score(st.hist).masked_fill(st.seen, -1e9)
    sc, cand = s.topk(cfg.n_cand, 1)
    M, C = cand.shape
    z = (sc - sc.mean(1, keepdim=True)) / (sc.std(1, keepdim=True) + 1e-6)
    pi0 = (1 - cfg.ccpe_eps) * F.softmax(z / cfg.ccpe_tau, 1) + cfg.ccpe_eps / C
    Ut = ext.utility(cand)
    ptrue = torch.sigmoid(Ut - cfg.ext_u0)       # single-item slate click probability
    A, Y, P0, R = [], [], [], []
    for _ in range(cfg.ccpe_rounds):
        a = torch.multinomial(pi0, 1, generator=gen).squeeze(1)
        y = torch.bernoulli(ptrue.gather(1, a[:, None]).squeeze(1), generator=gen)
        A.append(a); Y.append(y); P0.append(pi0.gather(1, a[:, None]).squeeze(1)); R.append(torch.arange(M, device=DEV))
    A, Y, P0, R = map(torch.cat, (A, Y, P0, R))
    # outcome model: logistic regression on world-model engagement logit + candidate features, fit on the logs
    feats = torch.stack([wm.eng_logit(st.uhat, cand).clamp(-10, 10), z, d.logpop_t[cand]], -1)
    lr = nn.Linear(3, 1).to(DEV)
    with torch.enable_grad():
        opt = torch.optim.LBFGS(lr.parameters(), max_iter=100)
        X = feats[R, A]

        def closure():
            opt.zero_grad(); l = F.binary_cross_entropy_with_logits(lr(X).squeeze(1), Y); l.backward(); return l
        opt.step(closure)
    yhat = torch.sigmoid(lr(feats).squeeze(-1))
    targets = {}
    for name, idx in target_first.items():
        targets[name] = F.one_hot(idx, C).float()
    for tau in [0.25, 0.5, 1.0, 2.0, 4.0]:
        targets[f"softmax(tau={tau})"] = F.softmax(z / tau, 1)
    targets["uniform"] = torch.full((M, C), 1.0 / C, device=DEV)
    rows = []
    for name, pi in targets.items():
        true = (pi * ptrue).sum(1).mean().item()
        wgt = pi[R, A] / P0
        ips = (wgt * Y).mean().item()
        dm = (pi * yhat).sum(1).mean().item()
        dr = dm + (wgt * (Y - yhat[R, A])).mean().item()
        rows.append({"policy": name, "true": true, "IPS": ips, "DM": dm, "DR": dr})
    df = pd.DataFrame(rows)
    summ = {}
    for e in ["IPS", "DM", "DR"]:
        summ[e] = {"pearson": float(stats.pearsonr(df[e], df.true)[0]),
                   "spearman": float(stats.spearmanr(df[e], df.true)[0]),
                   "rmse": float(np.sqrt(((df[e] - df.true) ** 2).mean()))}
    return {"per_policy": rows, "summary": summ}


# =============================================================================
# One seed, end to end
# =============================================================================
def run_seed(cfg, d, seed):
    set_seed(seed)
    mdir = os.path.join(cfg.out, cfg.dataset, "models", f"seed{seed}")
    rdir = os.path.join(cfg.out, cfg.dataset, "results")
    os.makedirs(mdir, exist_ok=True); os.makedirs(rdir, exist_ok=True)
    rpath = os.path.join(rdir, f"seed{seed}.json")
    R = jload(rpath, {"seed": seed, "methods": {}})
    save = lambda: jdump(R, rpath)

    log(f"[seed {seed}] training baselines")
    sas = train_sasrec(d, cfg, os.path.join(mdir, "sasrec.pt"))
    mf = train_bpr(d, cfg, os.path.join(mdir, "bprmf.pt"))
    gcn = train_bpr(d, cfg, os.path.join(mdir, "lightgcn.pt"), graph=norm_adj(d), name="LightGCN")
    log(f"[seed {seed}] training world model")
    wm = train_world_model(d, cfg, os.path.join(mdir, "world_model.pt"))
    for p in list(sas.parameters()) + list(wm.parameters()):
        p.requires_grad_(False)

    poptensor = torch.tensor(d.pop, device=DEV)
    L = cfg.slate
    policies = {
        "Pop": TopK(lambda st: poptensor.expand(len(st.uids), -1).clone(), L),
        "BPR-MF": TopK(lambda st: mf.score_users(st.uids), L),
        "LightGCN": TopK(lambda st: gcn.score_users(st.uids), L),
        "SASRec": TopK(lambda st: sas.score(st.hist), L),
        "SASRec+MMR": MMR(sas, d, cfg),
    }
    vpop = d.pop_val[: cfg.n_sim_users]
    ref = R.get("_ref_val") or {k: v for k, v in sim_eval(policies["SASRec"], "wm", vpop, d, cfg, wm, 0).items()
                                if not k.startswith("_")}
    R["_ref_val"] = ref; save()

    # weights: Pareto sweep on seed 0 (validation users), reused for the other seeds
    if seed == cfg.seed_list()[0] or not os.path.exists(os.path.join(rdir, "pareto.json")):
        wsel = pareto_select(sas, wm, d, cfg, mdir, rdir)
    else:
        wsel = jload(os.path.join(rdir, "pareto.json"))["selected"]
    wdef = cfg.wvec()
    variants = {
        "RL-Engage": dict(w=[0, 0, 0, 0], audit=False),
        "CARES": dict(w=wsel),
        "w/o causal model": dict(w=wsel, static=True),
        "w/o diversity reward": dict(w=[0, wsel[1], wsel[2], wsel[3]]),
        "w/o resilience reward": dict(w=[wsel[0], wsel[1], 0, wsel[3]]),
        "w/o Pareto selection": dict(w=wdef),
        "w/o sandbox audit": dict(w=wsel, audit=False),
    }
    info = R.setdefault("_train_info", {})
    for name, v in variants.items():
        tag = name.replace("/", "").replace(" ", "_")
        log(f"[seed {seed}] training {name}")
        net, inf = audited(sas, wm, d, cfg, v["w"], os.path.join(mdir, f"parl_{tag}.pt"), ref,
                           static=v.get("static", False), audit=v.get("audit", True))
        info[name] = inf
        policies[name] = PARL(net, sas, wm, d, cfg)
    save()

    tpop = d.pop_test[: cfg.n_sim_users]
    all_users = np.arange(d.U)
    for name, pol in policies.items():
        if name in R["methods"]:
            continue
        log(f"[seed {seed}] evaluating {name}")
        hr, nd = slate_accuracy(pol, d, cfg, all_users)
        mw = sim_eval(pol, "wm", tpop, d, cfg, wm, seed)
        me = sim_eval(pol, "ext", tpop, d, cfg, wm, seed)
        R["methods"][name] = {"Recall@10": hr, "NDCG@10": nd,
                              "wm": {k: v for k, v in mw.items() if not k.startswith("_")},
                              "ext": {k: v for k, v in me.items() if not k.startswith("_")},
                              "apr_t": mw["_apr_t"]}
        log(f"   Recall@10={hr:.4f} NDCG@10={nd:.4f} | WM: " +
            " ".join(f"{k}={v:.3f}" for k, v in R["methods"][name]["wm"].items()))
        save()

    if "ccpe" not in R:
        log(f"[seed {seed}] CCPE validation")
        users = d.pop_test[: cfg.n_sim_users]
        st = State(d, cfg, users, [d.train[u] for u in users])
        firsts = {}
        with torch.no_grad():
            s = sas.score(st.hist).masked_fill(st.seen, -1e9)
            cand = s.topk(cfg.n_cand, 1).indices
            for name, pol in policies.items():
                if isinstance(pol, PARL):
                    st2 = State(d, cfg, users, [d.train[u] for u in users])
                    _, _, _, first, _ = pol.act(st2, sample=False, return_first_idx=True)
                    firsts[name] = first
                elif isinstance(pol, TopK) and name != "SASRec+MMR":
                    st2 = State(d, cfg, users, [d.train[u] for u in users])
                    sc = pol.score_fn(st2).masked_fill(st2.seen, -1e9).gather(1, cand)
                    firsts[name] = sc.argmax(1)
        R["ccpe"] = ccpe_validation(d, cfg, sas, wm, firsts, seed)
        log("   " + " | ".join(f"{e}: r={v['pearson']:.3f} rmse={v['rmse']:.4f}" for e, v in R["ccpe"]["summary"].items()))
        save()
    return R


# =============================================================================
# Analysis: tables, figures, significance, macros
# =============================================================================
MAIN = ["Pop", "BPR-MF", "LightGCN", "SASRec", "SASRec+MMR", "RL-Engage", "CARES"]
ABL = ["CARES", "w/o causal model", "w/o diversity reward", "w/o resilience reward",
       "w/o Pareto selection", "w/o sandbox audit"]
LT = [("CTR", 1), ("Entropy", 1), ("ECI", -1), ("LTS", 1), ("APR", 1)]
DSNAME = {"beauty": "Amazon Beauty", "ml-1m": "MovieLens-1M", "synthetic": "Synthetic"}
DSMAC = {"beauty": "Beauty", "ml-1m": "MovieLens", "synthetic": "Synthetic"}


def get(R, method, key):
    m = R["methods"].get(method, {})
    if "." in key:
        a, b = key.split(".")
        return m.get(a, {}).get(b, np.nan)
    return m.get(key, np.nan)


def agg(runs, method, key):
    v = np.array([get(R, method, key) for R in runs], float)
    return v[~np.isnan(v)]


def ttest(runs, a, b, key):
    x, y = agg(runs, a, key), agg(runs, b, key)
    if len(x) < 2 or len(x) != len(y) or np.allclose(x, y):
        return np.nan
    return float(stats.ttest_rel(x, y).pvalue)


def fmt(v, dec):
    return f"{v.mean():.{dec}f} $\\pm$ {v.std(ddof=1) if len(v) > 1 else 0:.{dec}f}" if len(v) else "--"


def latex_table(runs, methods, cols, caption, label, ref="CARES", wide=True):
    """cols: list of (key, header, better(+1/-1), decimals)."""
    best = {}
    for k, _, s, _ in cols:
        means = {m: agg(runs, m, k).mean() for m in methods if len(agg(runs, m, k))}
        best[k] = (max if s > 0 else min)(means, key=means.get) if means else None
    env = "table*" if wide else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\linewidth}{!}{%",
             "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Method & " + " & ".join(h + (" $\\uparrow$" if s > 0 else " $\\downarrow$") for _, h, s, _ in cols) + " \\\\",
             "\\midrule"]
    for m in methods:
        cells = []
        for k, _, s, dec in cols:
            v = agg(runs, m, k)
            c = fmt(v, dec)
            if m == best[k]:
                c = "\\textbf{" + c + "}"
            if m != ref:
                p = ttest(runs, ref, m, k)
                if not np.isnan(p) and p < 0.05:
                    c += "$^{\\dagger}$"
            cells.append(c)
        name = "\\cares{}" if m == "CARES" else m
        if m == ref and methods[0] != ref:
            lines.append("\\midrule")
        lines.append(name + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}", f"\\end{{{env}}}"]
    return "\n".join(lines)


def analyze(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gdir = os.path.join(cfg.out, "generated"); os.makedirs(os.path.join(gdir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(gdir, "figures"), exist_ok=True)
    macros, stats_rows = [], []
    for ds in sorted(os.listdir(cfg.out)):
        rdir = os.path.join(cfg.out, ds, "results")
        files = sorted(glob.glob(os.path.join(rdir, "seed*.json")))
        runs = [r for r in (jload(f) for f in files) if r and r.get("methods")]
        if not runs:
            continue
        nm, mac = DSNAME.get(ds, ds), DSMAC.get(ds, ds.replace("-", ""))
        n = len(runs)
        pz = os.path.join(cfg.out, ds, "prepared.npz")
        if os.path.exists(pz):
            z = np.load(pz)
            nU, nI, nN = len(z["seq_lens"]), int(z["seq_flat"].max()), int(z["seq_lens"].sum())
            macros += [f"\\newcommand{{\\{mac}Users}}{{{nU:,}}}", f"\\newcommand{{\\{mac}Items}}{{{nI:,}}}",
                       f"\\newcommand{{\\{mac}Inter}}{{{nN:,}}}", f"\\newcommand{{\\{mac}AvgLen}}{{{nN / nU:.1f}}}",
                       f"\\newcommand{{\\{mac}Density}}{{{100 * nN / (nU * nI):.3f}}}"]
        sig = f"mean $\\pm$ std over {n} seeds; $^{{\\dagger}}$: differs from \\cares{{}} (paired $t$-test, $p<0.05$)."
        main_cols = [("Recall@10", "Recall@10", 1, 4), ("NDCG@10", "NDCG@10", 1, 4)] + \
                    [(f"wm.{k}", k, s, 3) for k, s in LT]
        T = os.path.join(gdir, "tables")
        open(os.path.join(T, f"main_{ds}.tex"), "w").write(latex_table(
            runs, MAIN, main_cols, f"Accuracy and world-model sandbox results on {nm} ({sig})", f"tab:main_{ds}"))
        open(os.path.join(T, f"external_{ds}.tex"), "w").write(latex_table(
            runs, MAIN, [(f"ext.{k}", k, s, 3) for k, s in LT],
            f"Long-term results in the independent external simulator on {nm} ({sig})", f"tab:ext_{ds}"))
        open(os.path.join(T, f"ablation_{ds}.tex"), "w").write(latex_table(
            runs, ABL, [(f"wm.{k}", k, s, 3) for k, s in LT] + [(f"ext.{k}", "Ext. " + k, s, 3) for k, s in LT[1:2] + LT[4:5]],
            f"Ablation on {nm} (sandbox; last two columns: external simulator; {sig})", f"tab:abl_{ds}"))
        # CCPE
        cc = [R["ccpe"]["summary"] for R in runs if "ccpe" in R]
        if cc:
            lines = ["\\begin{table}[t]", "\\centering",
                     f"\\caption{{Off-policy estimators vs.\\ simulator ground truth on {nm} (mean $\\pm$ std over {len(cc)} seeds).}}",
                     f"\\label{{tab:ccpe_{ds}}}", "\\begin{tabular}{lccc}", "\\toprule",
                     "Estimator & Pearson $r$ $\\uparrow$ & Spearman $\\rho$ $\\uparrow$ & RMSE $\\downarrow$ \\\\", "\\midrule"]
            for e, label in [("IPS", "IPS"), ("DM", "Direct method"), ("DR", "CCPE (DR)")]:
                vals = [np.array([c[e][k] for c in cc]) for k in ["pearson", "spearman", "rmse"]]
                lines.append(label + " & " + " & ".join(fmt(v, 3 if i < 2 else 4) for i, v in enumerate(vals)) + " \\\\")
            lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
            open(os.path.join(T, f"ccpe_{ds}.tex"), "w").write("\n".join(lines))
            macros.append(f"\\newcommand{{\\{mac}CCPEr}}{{{np.mean([c['DR']['pearson'] for c in cc]):.2f}}}")
            macros.append(f"\\newcommand{{\\{mac}IPSr}}{{{np.mean([c['IPS']['pearson'] for c in cc]):.2f}}}")
            macros.append(f"\\newcommand{{\\{mac}DMr}}{{{np.mean([c['DM']['pearson'] for c in cc]):.2f}}}")
        # headline numbers: CARES vs strongest baseline per metric
        bases = [m for m in MAIN if m != "CARES"]
        for key, short, s in [("wm.Entropy", "Entropy", 1), ("wm.ECI", "ECI", -1), ("wm.LTS", "LTS", 1),
                              ("wm.APR", "APR", 1), ("ext.Entropy", "ExtEntropy", 1), ("ext.APR", "ExtAPR", 1),
                              ("ext.LTS", "ExtLTS", 1), ("Recall@10", "Recall", 1), ("NDCG@10", "NDCG", 1)]:
            means = {m: agg(runs, m, key).mean() for m in bases if len(agg(runs, m, key))}
            if not means:
                continue
            bb = (max if s > 0 else min)(means, key=means.get)
            c = agg(runs, "CARES", key).mean()
            ch = 100 * (c - means[bb]) / abs(means[bb]) if means[bb] else float("nan")
            macros.append(f"\\newcommand{{\\{mac}{short}Change}}{{{ch:+.1f}}}")
            macros.append(f"\\newcommand{{\\{mac}{short}Best}}{{{bb}}}")
        macros.append(f"\\newcommand{{\\{mac}Seeds}}{{{n}}}")
        for m in bases + ABL[1:]:
            for key in ["Recall@10", "NDCG@10"] + [f"{s}.{k}" for s in ["wm", "ext"] for k, _ in LT]:
                p = ttest(runs, "CARES", m, key)
                stats_rows.append({"dataset": ds, "vs": m, "metric": key,
                                   "cares_mean": agg(runs, "CARES", key).mean(), "other_mean": agg(runs, m, key).mean(), "p": p})
        # Pareto figure
        P = jload(os.path.join(rdir, "pareto.json"))
        if P and "points" in P:
            pts = P["points"]
            x = [p["CTR"] for p in pts]; y = [p["Entropy"] for p in pts]; f = [p.get("pareto", False) for p in pts]
            fig, ax = plt.subplots(figsize=(3.4, 2.6))
            ax.scatter([a for a, b in zip(x, f) if not b], [a for a, b in zip(y, f) if not b], c="0.6", s=18, label="dominated")
            ax.scatter([a for a, b in zip(x, f) if b], [a for a, b in zip(y, f) if b], c="C0", s=22, label="Pareto set")
            si = P.get("selected_index")
            if si is not None:
                ax.scatter([x[si]], [y[si]], marker="*", s=140, c="C3", label="selected")
            ax.set_xlabel("CTR (engagement)"); ax.set_ylabel("Interest entropy"); ax.legend(fontsize=7)
            fig.tight_layout(); fig.savefig(os.path.join(gdir, "figures", f"pareto_{ds}.pdf")); plt.close(fig)
        # APR over time
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        for m in ["SASRec", "SASRec+MMR", "RL-Engage", "CARES"]:
            curves = [np.array(R["methods"][m]["apr_t"]) for R in runs if m in R["methods"]]
            if curves:
                c = np.mean(curves, 0)
                ax.plot(np.arange(1, len(c) + 1), np.cumsum(c) / np.arange(1, len(c) + 1), label=m)
        ax.set_xlabel("Simulation step"); ax.set_ylabel("Running APR"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(gdir, "figures", f"apr_time_{ds}.pdf")); plt.close(fig)
        log(f"analysis written for {ds} ({n} seeds)")
    pd.DataFrame(stats_rows).to_csv(os.path.join(gdir, "significance.csv"), index=False)
    hp = asdict(Cfg()); hp.pop("out"); hp.pop("data_dir"); hp.pop("quick")
    lines = ["\\begin{table}[t]", "\\centering", "\\caption{Hyperparameters (shared across datasets, except SASRec uses maximum length 200 and dropout 0.2 on MovieLens-1M).}",
             "\\label{tab:hparams}", "\\footnotesize", "\\begin{tabular}{ll}", "\\toprule", "Parameter & Value \\\\", "\\midrule"]
    for k, v in hp.items():
        if k in ("dataset", "seeds", "pop_split"):
            continue
        lines.append(k.replace("_", "\\_") + " & " + str(v).replace("_", "\\_") + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(os.path.join(gdir, "tables", "hyperparams.tex"), "w").write("\n".join(lines))
    open(os.path.join(gdir, "numbers.tex"), "w").write("% generated by cares.py analyze\n" + "\n".join(macros) + "\n")
    log(f"done: {gdir}")


# =============================================================================
# CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "run", "analyze", "all"])
    for k, v in asdict(Cfg()).items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", action="store_true")
        else:
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
    a = ap.parse_args()
    cfg = Cfg()
    if a.quick:
        cfg.apply_quick()
    for k in asdict(Cfg()):
        v = getattr(a, k)
        if v is not None and v is not False:
            setattr(cfg, k, v)
    if cfg.dataset == "ml-1m" and a.maxlen is None:
        cfg.maxlen, cfg.dropout = 200, 0.2          # SASRec paper settings for MovieLens-1M
    log(f"device={DEV} dataset={cfg.dataset} quick={cfg.quick}")
    os.makedirs(os.path.join(cfg.out, cfg.dataset), exist_ok=True)
    if a.cmd != "analyze":
        jdump(asdict(cfg), os.path.join(cfg.out, cfg.dataset, "config.json"))
    if a.cmd in ("prepare", "run", "all"):
        d = prepare(cfg)
        log(f"K={d.K} categories; simulated populations train/val/test = "
            f"{len(d.pop_train)}/{len(d.pop_val)}/{len(d.pop_test)}")
    if a.cmd in ("run", "all"):
        for s in cfg.seed_list():
            t0 = time.time(); run_seed(cfg, d, s); log(f"seed {s} finished in {(time.time() - t0) / 60:.1f} min")
    if a.cmd in ("analyze", "all"):
        analyze(cfg)


if __name__ == "__main__":
    main()
