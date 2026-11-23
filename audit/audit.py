#!/usr/bin/env python
"""Ground-truth audit of learned recommender simulators and uncertainty penalties on KuaiRec.

Pre-registered plan: PREREGISTRATION.md. Stages:
  learned  train MF / DeepFM / two-tower simulators (seeds x bootstrap members) on big_matrix, score the fully observed
           small_matrix, build policies + detectors, write per-seed results and per-user arrays
  analyze  pool seeds, run H1-H3 + H5 with user-level bootstrap, write summary.json and tables
  merge    add LLM-simulator predictions (llm_sim.py output) for H4
"""
import argparse, json, math, os, time, urllib.request, zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
URLS = ["https://zenodo.org/records/18164998/files/KuaiRec.zip?download=1",
        "https://nas.chongminggao.top:4430/datasets/KuaiRec.zip"]
FAMS = ["MF", "DeepFM", "TwoTower"]
SPLIT_SEED, DEV_FRAC = 2026, 0.3
LLM_USERS, LLM_ITEMS = 300, 200
ALPHAS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
EPS = 1e-6


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def jdump(o, p):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    json.dump(o, open(p, "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))


# ----------------------------------------------------------------------------------------------------------- data
def find(name, roots, min_size=0):
    for r in roots:
        if not os.path.isdir(r):
            continue
        for dp, _, fs in os.walk(r):
            if name in fs and os.path.getsize(os.path.join(dp, name)) >= min_size:
                return os.path.join(dp, name)
    return None


def locate(data_dir):
    """Full KuaiRec 2.0 (big_matrix must be the full 1 GB file, not a positives-only copy)."""
    roots = [data_dir, "/kaggle/input"]
    need = {"big_matrix.csv": 5e8, "small_matrix.csv": 1e8, "kuairec_caption_category.csv": 1e5,
            "item_categories.csv": 1e4, "user_features.csv": 1e5, "item_daily_features.csv": 1e6}
    paths = {n: find(n, roots, s) for n, s in need.items()}
    if all(paths.values()):
        return paths
    os.makedirs(data_dir, exist_ok=True)
    z = os.path.join(data_dir, "KuaiRec.zip")
    for u in URLS:
        try:
            log("downloading", u)
            urllib.request.urlretrieve(u, z)
            break
        except Exception as e:
            log("download failed:", e)
    zipfile.ZipFile(z).extractall(data_dir)
    os.remove(z)
    return {n: find(n, [data_dir], s) for n, s in need.items()}


def split_users(small_users):
    su = np.sort(np.asarray(small_users))
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(su))
    nd = int(DEV_FRAC * len(su))
    return np.sort(su[perm[:nd]]), np.sort(su[perm[nd:]])


def llm_subset(test_users, small_items):
    u = np.sort(np.random.default_rng(7).choice(np.sort(test_users), min(LLM_USERS, len(test_users)), replace=False))
    i = np.sort(np.random.default_rng(8).choice(np.sort(small_items), min(LLM_ITEMS, len(small_items)), replace=False))
    return u, i


class D:
    pass


KUAIRAND_URL = "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz?download=1"
MASK = None   # [nSu, nSi] True where the ground-truth response is unobserved (KuaiRand); policies may not pick those


def load_kuairand(a):
    """KuaiRand-Pure (Gao et al., CIKM 2022). Training logs = the two standard (recommender-driven) logs; ground truth =
    the random-exposure log (videos shown at random), restricted to users with >= 30 random exposures. Each user's
    candidate pool is their own randomly shown videos, an unbiased sample of the catalogue. Label = long_view
    (watch_ratio >= 2 is too rare here: 0.3% of random exposures). Pairs present in both logs are removed from training."""
    import tarfile
    roots = [a.data_dir, "/kaggle/input"]
    f_rand = find("log_random_4_22_to_5_08_pure.csv", roots)
    if f_rand is None:
        os.makedirs(a.data_dir, exist_ok=True)
        z = os.path.join(a.data_dir, "KuaiRand-Pure.tar.gz")
        log("downloading KuaiRand-Pure")
        urllib.request.urlretrieve(KUAIRAND_URL, z)
        tarfile.open(z).extractall(a.data_dir)
        os.remove(z)
        roots = [a.data_dir]
        f_rand = find("log_random_4_22_to_5_08_pure.csv", roots)
    cols = ["user_id", "video_id", "time_ms", "long_view", "play_time_ms", "duration_ms"]
    std = pd.concat([pd.read_csv(find(f, roots), usecols=cols) for f in
                     ["log_standard_4_08_to_4_21_pure.csv", "log_standard_4_22_to_5_08_pure.csv"]])
    rnd = pd.read_csv(f_rand, usecols=cols).drop_duplicates(["user_id", "video_id"])
    for df in (std, rnd):
        df["watch_ratio"] = (df.play_time_ms / df.duration_ms.replace(0, np.nan)).fillna(0.0)
        df["y"] = df.long_view.astype(np.float32)
    std = std.merge(rnd[["user_id", "video_id"]], on=["user_id", "video_id"], how="left", indicator=True)
    std = std[std._merge == "left_only"].drop(columns="_merge")
    big = std.rename(columns={"time_ms": "timestamp"})[["user_id", "video_id", "timestamp", "watch_ratio", "y"]]
    cnt = rnd.groupby("user_id").size()
    keep = cnt[cnt >= 30].index.values
    keep = np.sort(np.random.default_rng(0).choice(keep, min(a.max_gt_users, len(keep)), replace=False))
    small = rnd[rnd.user_id.isin(keep)][["user_id", "video_id", "watch_ratio", "y"]]
    v = pd.read_csv(find("video_features_basic_pure.csv", roots), usecols=["video_id", "tag"])
    tags = pd.DataFrame({"video_id": v.video_id, "feat": v.tag.fillna("").astype(str)})
    cap = pd.DataFrame({"video_id": pd.Series([], dtype=int), "first_level_category_id": pd.Series([], dtype=int)})
    uf = pd.read_csv(find("user_features_pure.csv", roots))
    return big, small, cap, tags, uf


COAT_URL = "https://www.cs.cornell.edu/~schnabts/mnar/coat.zip"


def load_coat(a):
    """Coat (Schnabel et al., ICML 2016): 290 users x 300 jackets. Training logs = self-selected ratings (train.ascii,
    6,960); ground truth = ratings on 16 RANDOMLY assigned items per user (test.ascii, 4,640). Liked = rating >= 4.
    No timestamps: rows get a seeded random order so the time-based splits become random splits. The 366 pairs present
    in both files are removed from training. Category = jacket type; tags = active item one-hot features."""
    roots = [a.data_dir, "/kaggle/input"]
    f_tr = find("train.ascii", roots)
    if f_tr is None:
        os.makedirs(a.data_dir, exist_ok=True)
        z = os.path.join(a.data_dir, "coat.zip")
        log("downloading Coat")
        urllib.request.urlretrieve(COAT_URL, z)
        zipfile.ZipFile(z).extractall(a.data_dir)
        os.remove(z)
        roots = [a.data_dir]
        f_tr = find("train.ascii", roots)
    tr, te = np.loadtxt(f_tr), np.loadtxt(find("test.ascii", roots))
    tr[(tr > 0) & (te > 0)] = 0
    u, i = np.nonzero(tr)
    rng = np.random.default_rng(0)
    big = pd.DataFrame({"user_id": u, "video_id": i, "timestamp": rng.permutation(len(u)),
                        "watch_ratio": tr[u, i], "y": (tr[u, i] >= 4).astype(np.float32)})
    u2, i2 = np.nonzero(te)
    small = pd.DataFrame({"user_id": u2, "video_id": i2, "watch_ratio": te[u2, i2],
                          "y": (te[u2, i2] >= 4).astype(np.float32)})
    itf = np.loadtxt(find("item_features.ascii", roots))
    tags = pd.DataFrame({"video_id": np.arange(len(itf)),
                         "feat": [",".join(str(j) for j in np.nonzero(r)[0]) for r in itf]})
    cap = pd.DataFrame({"video_id": np.arange(len(itf)), "first_level_category_id": itf[:, 2:18].argmax(1)})
    usf = np.loadtxt(find("user_features.ascii", roots))
    groups = [(0, 2), (2, 8), (8, 11), (11, 14)]
    uf = pd.DataFrame({"user_id": np.arange(len(usf)),
                       **{f"onehot_feat{k}": usf[:, s:e].argmax(1) for k, (s, e) in enumerate(groups)}})
    return big, small, cap, tags, uf


def load(a):
    global MASK
    d = D()
    if getattr(a, "dataset", "kuairec") == "coat":
        big, small, cap, tags, uf = load_coat(a)
    elif getattr(a, "dataset", "kuairec") == "kuairand":
        big, small, cap, tags, uf = load_kuairand(a)
    else:
        P = locate(a.data_dir)
        cols = ["user_id", "video_id", "timestamp", "watch_ratio", "play_duration", "video_duration"]
        big = pd.read_csv(P["big_matrix.csv"], usecols=cols).dropna()
        small = pd.read_csv(P["small_matrix.csv"], usecols=[c for c in cols if c != "timestamp"]).dropna()
        for df in (big, small):
            if getattr(a, "label", "wr2") == "lv18":
                # long-view style label (as in KuaiRand): played >= 18 s, or the whole video if it is shorter than 18 s
                df["y"] = (df.play_duration >= np.minimum(18000, df.video_duration)).astype(np.float32)
            else:
                df["y"] = (df.watch_ratio >= 2).astype(np.float32)
        cap = pd.read_csv(P["kuairec_caption_category.csv"], lineterminator="\n", on_bad_lines="skip")
        tags = pd.read_csv(P["item_categories.csv"])
        uf = pd.read_csv(P["user_features.csv"])
    if a.quick:  # tiny smoke test: subsample logged rows and ground-truth users
        big = big.sample(frac=0.03, random_state=0)
        keep = np.sort(small.user_id.unique())[:120]
        small = small[small.user_id.isin(keep)]
    d.cold = np.array([], np.int64)
    if getattr(a, "cold_items", 0):
        # cold-start: a seeded subset of the LLM candidate videos is treated as newly uploaded -> all their log rows are
        # removed (training, validation, histories, exposure statistics); their metadata (caption, categories, tags) stays
        _, te = split_users(small.user_id.unique())
        _, li = llm_subset(te, np.sort(small.video_id.unique()))
        d.cold = np.sort(np.random.default_rng(11).choice(li, a.cold_items, replace=False))
        n0 = len(big)
        big = big[~big.video_id.isin(d.cold)]
        log(f"cold-start: {len(d.cold)} candidate videos made cold, removed {n0 - len(big):,} log rows")
    d.nU = int(max(big.user_id.max(), small.user_id.max(), uf.user_id.max())) + 1
    d.nI = int(max(big.video_id.max(), small.video_id.max(), tags.video_id.max())) + 1
    log(f"big {len(big):,} rows, small {len(small):,} rows, nU={d.nU}, nI={d.nI}")

    # categories: first-level category (fallback: first tag)
    cat = np.full(d.nI, -1, np.int64)
    cap = cap[pd.to_numeric(cap.video_id, errors="coerce").notna()].copy()
    cap["video_id"] = cap.video_id.astype(int)
    cap = cap[cap.video_id < d.nI]
    fl = pd.to_numeric(cap.first_level_category_id, errors="coerce").fillna(-1).astype(int).values
    cat[cap.video_id.values] = fl
    tags["feat"] = tags.feat.apply(lambda s: [int(x) for x in str(s).strip("[]").split(",") if x.strip() != ""])
    tag_first = np.full(d.nI, -1, np.int64)
    tag_first[tags.video_id.values] = [f[0] if f else -1 for f in tags.feat]
    miss = cat < 0
    cat[miss] = 1000 + tag_first[miss]
    _, d.cat = np.unique(cat, return_inverse=True)
    d.C = int(d.cat.max()) + 1
    d.ntag = int(max(max(f) if f else 0 for f in tags.feat)) + 2
    d.itag = np.zeros((d.nI, 4), np.int64)
    for v, f in zip(tags.video_id.values, tags.feat):
        f = [t + 1 for t in f][:4]
        d.itag[v, :len(f)] = f

    # user categorical fields
    cols = [c for c in uf.columns if c != "user_id" and (c.endswith("_range") or c.startswith("onehot") or
            c in ("user_active_degree", "is_lowactive_period", "is_live_streamer", "is_video_author"))]
    d.ufield = np.zeros((d.nU, len(cols)), np.int64)
    d.ufield_sizes = []
    for j, c in enumerate(cols):
        codes, uniq = pd.factorize(uf[c].astype(str))
        d.ufield[uf.user_id.values, j] = codes + 1
        d.ufield_sizes.append(len(uniq) + 1)

    # logged split by global time: history window < t50 (two-tower), train < t80, logged validation >= t80
    t50, t80 = big.timestamp.quantile(0.5), big.timestamp.quantile(0.8)
    d.tr = big[big.timestamp < t80]
    d.va = big[big.timestamp >= t80]
    d.tr_late = d.tr[d.tr.timestamp >= t50]
    d.exp = np.bincount(d.tr.video_id.values, minlength=d.nI).astype(np.float64)
    d.UC = np.zeros((d.nU, d.C), np.float32)  # user x category logged exposures
    np.add.at(d.UC, (d.tr.user_id.values, d.cat[d.tr.video_id.values]), 1)
    lk = d.tr[d.tr.y > 0]
    d.LC = np.zeros((d.nU, d.C), np.float32)  # user x category logged likes
    np.add.at(d.LC, (lk.user_id.values, d.cat[lk.video_id.values]), 1)

    def hist_from(df, maxlen=50):
        H = np.zeros((d.nU, maxlen), np.int64)
        df = df[df.y > 0].sort_values("timestamp")
        for u, g in df.groupby("user_id").video_id:
            v = g.values[-maxlen:] + 1
            H[u, -len(v):] = v
        return H
    d.hist_train = hist_from(big[big.timestamp < t50])   # used while training the two-tower (labels from [t50,t80))
    d.hist_full = hist_from(d.tr)                        # used at prediction time
    d.user_exp_items = {u: g.values[-500:] for u, g in d.tr.sort_values("timestamp").groupby("user_id").video_id}

    # ground truth
    d.su = np.sort(small.user_id.unique())
    d.si = np.sort(small.video_id.unique())
    ui = {u: k for k, u in enumerate(d.su)}
    ii = {v: k for k, v in enumerate(d.si)}
    d.WR = np.full((len(d.su), len(d.si)), np.nan, np.float32)
    d.WR[small.user_id.map(ui).values, small.video_id.map(ii).values] = small.watch_ratio.values
    d.Y = np.full((len(d.su), len(d.si)), np.nan, np.float32)
    d.Y[small.user_id.map(ui).values, small.video_id.map(ii).values] = small.y.values
    MASK = np.isnan(d.Y) if getattr(a, "dataset", "kuairec") in ("kuairand", "coat") else None
    dev, test = split_users(d.su)
    d.dev_idx = np.searchsorted(d.su, dev)
    d.test_idx = np.searchsorted(d.su, test)
    lu, li = llm_subset(test, d.si)
    d.llm_u, d.llm_i = np.searchsorted(d.su, lu), np.searchsorted(d.si, li)
    d.scat = d.cat[d.si]
    d.item_rate_dev = np.nan_to_num(np.nanmean(d.Y[d.dev_idx], 0), nan=float(np.nanmean(d.Y)))
    d.NOV = (d.LC[d.su][:, d.scat] == 0).astype(np.float32)          # video's category never liked by user in logs
    d.item_cov = np.log1p(d.exp[d.si]).astype(np.float32)[None, :].repeat(len(d.su), 0)
    d.ucat_cov = np.log1p(d.UC[d.su][:, d.scat]).astype(np.float32)
    q = np.bincount(d.cat, weights=d.exp, minlength=d.C) + EPS
    d.log_cat = q / q.sum()
    d.exp_share = (d.exp + 1) / (d.exp + 1).sum()
    log(f"categories={d.C}, small users={len(d.su)} (dev {len(d.dev_idx)}, test {len(d.test_idx)}), "
        f"small items={len(d.si)}, small base rate={np.nanmean(d.Y):.4f}, logged base rate={big.y.mean():.4f}")
    return d


# ----------------------------------------------------------------------------------------------------------- simulators
class Sim(nn.Module):
    def __init__(s, kind, d, dim=32, drop=0.2):
        super().__init__()
        s.kind = kind
        s.ue, s.ie = nn.Embedding(d.nU, dim), nn.Embedding(d.nI, dim)
        s.ub, s.ib = nn.Embedding(d.nU, 1), nn.Embedding(d.nI, 1)
        for e in (s.ue, s.ie):
            nn.init.normal_(e.weight, std=0.05)
        for e in (s.ub, s.ib):
            nn.init.zeros_(e.weight)
        s.g = nn.Parameter(torch.tensor([-2.5]))
        if kind in ("DeepFM", "TwoTower"):
            s.ce = nn.Embedding(d.C, dim)
            s.te = nn.EmbeddingBag(d.ntag + 1, dim, mode="sum", padding_idx=0)
        if kind == "DeepFM":
            s.uf = nn.ModuleList([nn.Embedding(n, dim) for n in d.ufield_sizes])
            nf = 4 + len(d.ufield_sizes)
            s.mlp = nn.Sequential(nn.Linear(nf * dim, 256), nn.ReLU(), nn.Dropout(drop), nn.Linear(256, 128), nn.ReLU(),
                                  nn.Dropout(drop), nn.Linear(128, 1))
        if kind == "TwoTower":
            s.he = nn.Embedding(d.nI + 1, dim, padding_idx=0)
            s.ut = nn.Sequential(nn.Linear(2 * dim, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, dim))
            s.it = nn.Sequential(nn.Linear(3 * dim, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, dim))
        for mod in s.modules():  # small init for all side embeddings (default N(0,1) makes the FM term explode)
            if isinstance(mod, (nn.Embedding, nn.EmbeddingBag)) and mod not in (s.ub, s.ib):
                nn.init.normal_(mod.weight, std=0.01)

    def forward(s, u, i, ctx, hist):
        lin = s.ub(u).squeeze(-1) + s.ib(i).squeeze(-1) + s.g
        if s.kind == "MF":
            return lin + (s.ue(u) * s.ie(i)).sum(-1)
        if s.kind == "DeepFM":
            E = [s.ue(u), s.ie(i), s.ce(ctx["cat"][i]), s.te(ctx["tag"][i])]
            uf = ctx["uf"][u]
            E += [emb(uf[:, k]) for k, emb in enumerate(s.uf)]
            E = torch.stack(E, 1)
            fm = 0.5 * (E.sum(1).pow(2) - E.pow(2).sum(1)).sum(-1)
            return lin + fm + s.mlp(E.flatten(1)).squeeze(-1)
        h = hist[u]
        m = (h > 0).float().unsqueeze(-1)
        hm = (s.he(h) * m).sum(1) / m.sum(1).clamp(min=1)
        uv = s.ut(torch.cat([s.ue(u), hm], -1))
        iv = s.it(torch.cat([s.ie(i), s.ce(ctx["cat"][i]), s.te(ctx["tag"][i])], -1))
        return lin + (uv * iv).sum(-1)


def to_t(x, dt=torch.long):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=DEV)


def make_ctx(d):
    return {"cat": to_t(d.cat), "tag": to_t(d.itag), "uf": to_t(d.ufield),
            "hist_train": to_t(d.hist_train), "hist_full": to_t(d.hist_full)}


@torch.no_grad()
def predict_pairs(m, u, i, ctx, hist, bs=262144, mc=False):
    m.train(mc)
    out = []
    for k in range(0, len(u), bs):
        out.append(torch.sigmoid(m(u[k:k + bs], i[k:k + bs], ctx, hist)).float())
    m.eval()
    return torch.cat(out)


def logloss_auc(p, y):
    from sklearn.metrics import roc_auc_score
    p = np.clip(p, EPS, 1 - EPS)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), float(roc_auc_score(y, p))


def ece(p, y, bins=15):
    e, edges = 0.0, np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    for b in range(bins):
        s = idx == b
        if s.any():
            e += s.mean() * abs(p[s].mean() - y[s].mean())
    return float(e)


def train_sim(kind, d, ctx, seed, member, a, va):
    torch.manual_seed(seed * 100 + member)
    df = d.tr_late if kind == "TwoTower" else d.tr
    hist = ctx["hist_train"] if kind == "TwoTower" else None
    u, i, y = to_t(df.user_id.values), to_t(df.video_id.values), to_t(df.y.values, torch.float32)
    g = torch.Generator(device=DEV).manual_seed(seed * 100 + member)
    w = torch.poisson(torch.ones(len(u), device=DEV), generator=g) if member > 0 else torch.ones(len(u), device=DEV)
    m = Sim(kind, d).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    vu, vi, vy = va
    best, best_state, bad = 1e9, None, 0
    for ep in range(a.epochs):
        m.train()
        perm = torch.randperm(len(u), device=DEV, generator=g)
        for k in range(0, len(u), a.batch):
            b = perm[k:k + a.batch]
            loss = (F.binary_cross_entropy_with_logits(m(u[b], i[b], ctx, hist), y[b], reduction="none") * w[b]).sum() \
                / w[b].sum().clamp(min=1)
            reg = a.l2 * (m.ue(u[b]).pow(2).sum(-1).mean() + m.ie(i[b]).pow(2).sum(-1).mean())
            opt.zero_grad(set_to_none=True)
            (loss + reg).backward()
            opt.step()
        pv = predict_pairs(m, vu, vi, ctx, ctx["hist_full"] if kind == "TwoTower" else None).cpu().numpy()
        ll, auc = logloss_auc(pv, vy)
        log(f"  {kind} s{seed} m{member} ep{ep} val logloss={ll:.4f} AUC={auc:.4f}")
        if ll < best - 1e-4:
            best, bad = ll, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 1:
                break
    m.load_state_dict(best_state)
    m.eval()
    return m


def score_small(m, kind, d, ctx, mc_passes=0):
    """Predicted like-probability for every (small user, small video) pair: [nSu, nSi] (and MC-dropout std)."""
    hist = ctx["hist_full"] if kind == "TwoTower" else None
    si = to_t(d.si)
    P, S = np.zeros((len(d.su), len(d.si)), np.float32), None
    if mc_passes:
        S = np.zeros_like(P)
    ch = max(1, 200000 // len(d.si))
    for k in range(0, len(d.su), ch):
        us = to_t(d.su[k:k + ch])
        uu, ii = us.repeat_interleave(len(si)), si.repeat(len(us))
        P[k:k + ch] = predict_pairs(m, uu, ii, ctx, hist).view(len(us), -1).cpu().numpy()
        if mc_passes:
            mc = torch.stack([predict_pairs(m, uu, ii, ctx, hist, mc=True) for _ in range(mc_passes)])
            S[k:k + ch] = mc.std(0).view(len(us), -1).cpu().numpy()
    return P, S


@torch.no_grad()
def knn_distance(item_emb, d, users, items_per_user, k=10):
    """SUMO-style: 1 - mean cosine similarity of the query video to its k nearest videos in the user's logged
    exposures (item embeddings from MF member 0)."""
    E = F.normalize(item_emb, dim=-1)
    out = []
    for u, q in zip(users, items_per_user):
        h = d.user_exp_items.get(int(u))
        if h is None or len(h) == 0:
            out.append(np.ones(len(q), np.float32))
            continue
        s = E[to_t(q)] @ E[to_t(h)].T
        out.append((1 - s.topk(min(k, s.shape[1]), dim=1).values.mean(1)).cpu().numpy())
    return out


# ----------------------------------------------------------------------------------------------------------- policies
def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p) - np.log1p(-p)


def zs(x):
    return (x - x.mean()) / (x.std() + EPS)


@torch.no_grad()
def greedy(S, nov, scat, C, alpha=0.0, beta=0.0, k=10):
    S = to_t(S, torch.float32) + alpha * to_t(nov, torch.float32)
    if MASK is not None:
        S = S.masked_fill(to_t(MASK, torch.bool), -1e9)
    sc_t = to_t(scat)
    n = S.shape[0]
    rows = torch.arange(n, device=DEV)
    cnt = torch.zeros(n, C, device=DEV)
    taken = torch.zeros_like(S, dtype=torch.bool)
    picks = []
    for _ in range(k):
        sc = (S - beta * cnt[:, sc_t]).masked_fill(taken, -1e9)
        j = sc.argmax(1)
        picks.append(j)
        taken[rows, j] = True
        cnt[rows, sc_t[j]] += 1
    return torch.stack(picks, 1).cpu().numpy()


def strat_auroc(fail, v, p, bins=10):
    """AUROC of detector v for failures, computed within deciles of the predicted probability p and averaged
    (weighted by bin size). Removes the confound that uncertainty and like-probability both scale with p."""
    from sklearn.metrics import roc_auc_score
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    num, den = 0.0, 0
    for b in np.unique(idx):
        s = idx == b
        if 0 < fail[s].sum() < s.sum():
            num += s.sum() * roc_auc_score(fail[s], v[s])
            den += s.sum()
    return float(num / den) if den else float("nan")


def gumbel_topk(S, rng, k=10):
    G = -np.log(-np.log(rng.uniform(1e-9, 1 - 1e-9, S.shape)))
    Z = S + G
    if MASK is not None:
        Z = np.where(MASK, -1e18, Z)
    return np.argpartition(-Z, k, axis=1)[:, :k]


def slate_entropy(cats, C):
    out = np.zeros(len(cats), np.float32)
    for r, c in enumerate(cats):
        p = np.bincount(c, minlength=C)
        p = p[p > 0] / len(c)
        out[r] = -(p * np.log(p)).sum()
    return out


def evaluate(picks, d, preds_ho, rows):
    """Per-user arrays on `rows` (indices into small users) for one policy."""
    pk = picks[rows]
    y = np.take_along_axis(d.Y[rows], pk, 1)
    nov = np.take_along_axis(d.NOV[rows], pk, 1)
    cats = d.scat[pk]
    wr = np.clip(np.take_along_axis(d.WR[rows], pk, 1), 0, 5)
    lift = y - d.item_rate_dev[pk]
    out = {"Liked": np.nanmean(y, 1), "Lift": np.nanmean(lift, 1), "NovelLiked": np.nanmean(y * nov, 1),
           "NovelRate": nov.mean(1),
           "WatchRatio": np.nanmean(wr, 1),
           "Entropy": slate_entropy(cats, d.C)}
    for f, P in preds_ho.items():
        out[f"pred_{f}"] = np.take_along_axis(P[rows], pk, 1).mean(1)
    pc = np.bincount(cats.ravel(), minlength=d.C) / cats.size
    nz = pc > 0
    div = {"KL_cat": float((pc[nz] * np.log(pc[nz] / d.log_cat[nz])).sum()),
           "neglog_exp": float(-np.log(d.exp_share[d.si[pk]]).mean())}
    return out, div


# ----------------------------------------------------------------------------------------------------------- stage: learned
def run_seed(a, d, ctx, seed, va):
    rng = np.random.default_rng(seed)
    P = {}            # fam -> [M, nSu, nSi] float16
    mcd = None
    val_metrics, small_metrics = {}, {}
    item_emb = None
    for f in FAMS:
        Pm = []
        for mem in range(a.members):
            m = train_sim(f, d, ctx, seed, mem, a, va)
            p, s = score_small(m, f, d, ctx, mc_passes=a.mc if (f == "DeepFM" and mem == 0) else 0)
            Pm.append(p.astype(np.float16))
            if s is not None:
                mcd = s
            if f == "MF" and mem == 0:
                item_emb = m.ie.weight.detach().clone()
            if mem == 0:
                hist = ctx["hist_full"] if f == "TwoTower" else None
                pv = predict_pairs(m, va[0], va[1], ctx, hist).cpu().numpy()
                val_metrics[f] = dict(zip(["logloss", "AUC"], logloss_auc(pv, va[2])), ECE=ece(pv, va[2]),
                                      mean_pred=float(pv.mean()), base_rate=float(va[2].mean()))
            del m
            torch.cuda.empty_cache()
        P[f] = np.stack(Pm)
    obs = ~np.isnan(d.Y)
    for f in FAMS:
        pm = P[f][:-1].astype(np.float32).mean(0)
        ll, auc = logloss_auc(pm[obs], d.Y[obs])
        gauc = []
        for r in d.test_idx:
            yy, o = d.Y[r], obs[r]
            if 0 < np.nansum(yy) < o.sum():
                from sklearn.metrics import roc_auc_score
                gauc.append(roc_auc_score(yy[o], pm[r][o]))
        small_metrics[f] = {"logloss": ll, "AUC": auc, "GAUC": float(np.mean(gauc)), "ECE": ece(pm[obs], d.Y[obs]),
                            "mean_pred": float(pm[obs].mean()), "base_rate": float(np.nanmean(d.Y))}
        log(f"seed {seed} {f}: small AUC={auc:.4f} GAUC={np.mean(gauc):.4f} mean_pred={pm[obs].mean():.4f}")

    # detectors on all small pairs
    knn = np.stack(knn_distance(item_emb, d, d.su, [d.si] * len(d.su)))
    pm_f = {f: P[f][:-1].astype(np.float32).mean(0) for f in FAMS}
    ho_f = {f: P[f][-1].astype(np.float32) for f in FAMS}
    ens_f = {f: P[f][:-1].astype(np.float32).std(0) for f in FAMS}
    cross = np.stack([pm_f[f] for f in FAMS]).std(0)
    DET = {"ens_std": None, "mc_dropout": mcd, "cross_family": cross, "knn_dist": knn,
           "neg_item_cov": -d.item_cov, "neg_ucat_cov": -d.ucat_cov}

    # conformal (split, |y-p|, target 90%) calibrated on logged validation; Mondrian by category
    conf = {}
    vcat = d.cat[va[1].cpu().numpy()]
    for f in FAMS:
        conf[f] = {}
    # detector quality + shared-error decomposition
    detq, pol_res, user_arr, recal_info, pair_tables = {}, {}, {}, {}, {}
    sel_pairs = {}
    for f in FAMS:
        DET["ens_std"] = ens_f[f]
        L = logit(pm_f[f])
        sc = float(L.std())   # alpha / beta / lambda are in units of the simulator's logit spread
        # --- policies
        pols = {}
        for al in ALPHAS:
            pols[f"greedy_a{al:g}"] = greedy(L, d.NOV, d.scat, d.C, al * sc, 0.5 * al * sc)
        for tau in [0.5, 1.0, 2.0]:
            pols[f"gumbel_t{tau:g}"] = gumbel_topk(L / tau, rng)
        for name, D_ in DET.items():
            if D_ is None:
                continue
            Z = zs(D_)
            for al in [0.0, 1.0]:
                for lam in [0.25, 0.5, 1.0, 2.0, 4.0]:
                    pols[f"pen_{name}_a{al:g}_l{lam:g}"] = greedy(L - lam * sc * Z, d.NOV, d.scat, d.C, al * sc,
                                                                   0.5 * al * sc)
        # --- recalibration from a randomized-exposure slice of dev users (budget b) or from dev users' logs
        feats = lambda idx_u, idx_i: np.stack([L[idx_u, idx_i], d.item_cov[idx_u, idx_i], d.ucat_cov[idx_u, idx_i],
                                               knn[idx_u, idx_i], d.NOV[idx_u, idx_i], ens_f[f][idx_u, idx_i]], 1)
        Xall = np.stack([L, d.item_cov, d.ucat_cov, knn, d.NOV, ens_f[f]], -1).reshape(-1, 6)
        from sklearn.linear_model import LogisticRegression
        for b in [10, 50, 200]:
            uu, iii = [], []
            for r in d.dev_idx:  # randomized-exposure slice: b random videos per dev user (same slice for both variants)
                o = np.where(~np.isnan(d.Y[r]))[0]
                c = rng.choice(o, min(b, len(o)), replace=False)
                uu += [r] * len(c)
                iii += list(c)
            uu, iii = np.array(uu), np.array(iii)
            for variant, cols in [("full", slice(None)), ("platt", slice(0, 1))]:
                X = feats(uu, iii)[:, cols]
                mu, sd = X.mean(0), X.std(0) + EPS
                lr = LogisticRegression(C=1.0, max_iter=2000).fit((X - mu) / sd, d.Y[uu, iii])
                Lr = lr.decision_function((Xall[:, cols] - mu) / sd).reshape(L.shape)
                recal_info[f"{f}_b{b}_{variant}"] = {"coef": lr.coef_.ravel().tolist(), "n": int(len(uu))}
                for al in [0.0, 0.5, 1.0, 2.0]:
                    sr = float(Lr.std())
                    pols[f"recal_{variant}_b{b}_a{al:g}"] = greedy(Lr, d.NOV, d.scat, d.C, al * sr, 0.5 * al * sr)
        # logs-only recalibration (no ground truth): dev users' logged validation rows
        vu_np, vi_np = va[0].cpu().numpy(), va[1].cpu().numpy()
        devu = set(d.su[d.dev_idx].tolist())
        sel = np.array([x in devu for x in vu_np])
        if sel.sum() > 100:
            m_u, m_i, m_y = vu_np[sel], vi_np[sel], va[2][sel]
            pv = va_preds_mean[f][sel]
            kn = np.concatenate(knn_distance(item_emb, d, *zip(*[(u, m_i[m_u == u]) for u in np.unique(m_u)])))
            order = np.concatenate([np.where(m_u == u)[0] for u in np.unique(m_u)])
            m_u, m_i, m_y, pv = m_u[order], m_i[order], m_y[order], pv[order]
            Xl = np.stack([logit(pv), np.log1p(d.exp[m_i]), np.log1p(d.UC[m_u, d.cat[m_i]]), kn,
                           (d.LC[m_u, d.cat[m_i]] == 0).astype(np.float32), va_ens[f][sel][order]], 1)
            mu, sd = Xl.mean(0), Xl.std(0) + EPS
            lr = LogisticRegression(C=1.0, max_iter=2000).fit((Xl - mu) / sd, m_y)
            Lr = lr.decision_function((Xall - mu) / sd).reshape(L.shape)
            recal_info[f"{f}_logs"] = {"coef": lr.coef_.ravel().tolist(), "n": int(len(m_y))}
            for al in [0.0, 0.5, 1.0, 2.0]:
                sr = float(Lr.std())
                pols[f"recal_logs_a{al:g}"] = greedy(Lr, d.NOV, d.scat, d.C, al * sr, 0.5 * al * sr)

        # --- evaluate every policy on test users (prediction = held-out member of each family)
        res, arr = {}, {}
        for name, pk in pols.items():
            o, dv = evaluate(pk, d, ho_f, d.test_idx)
            res[name] = {k: float(np.nanmean(v)) for k, v in o.items()} | dv
            arr[name] = np.stack([o[k] for k in ["Liked", "NovelLiked", "NovelRate", "Entropy", f"pred_{f}", "Lift"]]
                                 ).astype(np.float32)
        pol_res[f], user_arr[f] = res, arr

        # --- detector quality on (a) random observed test pairs, (b) pairs picked by greedy/diversity policies
        T = d.test_idx
        sel_mask = np.zeros_like(d.Y, dtype=bool)
        for al in ALPHAS:
            pk = pols[f"greedy_a{al:g}"]
            sel_mask[np.repeat(np.arange(len(d.su)), pk.shape[1]), pk.ravel()] = True
        tmask = np.zeros(len(d.su), bool)
        tmask[T] = True
        obs = ~np.isnan(d.Y)
        rand_mask = obs & tmask[:, None] & (rng.uniform(size=d.Y.shape) < 0.05)
        sel_mask &= obs & tmask[:, None]
        sel_pairs[f] = sel_mask
        uu_, ii_ = np.where(sel_mask)
        pair_tables[f] = {"u": uu_.astype(np.int16), "i": ii_.astype(np.int16), "y": d.Y[uu_, ii_].astype(np.int8),
                          "p": pm_f[f][uu_, ii_], "p_ho": ho_f[f][uu_, ii_], "ens": ens_f[f][uu_, ii_],
                          "mcd": (mcd[uu_, ii_] if mcd is not None else np.zeros(len(uu_), np.float32)),
                          "cross": cross[uu_, ii_], "knn": knn[uu_, ii_], "item_cov": d.item_cov[uu_, ii_],
                          "ucat_cov": d.ucat_cov[uu_, ii_], "nov": d.NOV[uu_, ii_],
                          "item_rate_dev": d.item_rate_dev[ii_].astype(np.float32)}
        P_mem = P[f][:-1].astype(np.float32)
        q = {}
        from sklearn.metrics import roc_auc_score
        from scipy.stats import spearmanr
        for set_name, M_ in [("random", rand_mask), ("selected", sel_mask)]:
            y = d.Y[M_]
            p = pm_f[f][M_]
            err = np.abs(p - y)
            shared = (P_mem[:, M_] - y).mean(0)
            dis = P_mem[:, M_].var(0)
            q[set_name] = {"n": int(M_.sum()), "mean_pred": float(p.mean()), "true_rate": float(y.mean()),
                           "shared_error_fraction": float((shared ** 2).mean() / ((shared ** 2).mean() + dis.mean())),
                           "detectors": {}}
            big_err = err >= np.quantile(err, 0.9)
            fp = (y == 0).astype(int)
            for name, D_ in DET.items():
                if D_ is None:
                    continue
                v = D_[M_]
                q[set_name]["detectors"][name] = {
                    "spearman_abs_err": float(spearmanr(v, err).correlation),
                    "auroc_top10_err": float(roc_auc_score(big_err, v)) if 0 < big_err.sum() < len(v) else float("nan"),
                    "auroc_failure": float(roc_auc_score(fp, v)) if set_name == "selected" and 0 < fp.sum() < len(fp)
                    else float("nan"),
                    "auroc_failure_pstrat": strat_auroc(fp, v, p) if set_name == "selected" else float("nan")}
            # conformal coverage (|y-p| <= q90 from logged validation; Mondrian by category)
            s_val = np.abs(va_preds_mean[f] - va[2])
            qg = np.quantile(s_val, 0.9)
            cov_g = float((err <= qg).mean())
            qc = np.array([np.quantile(s_val[vcat == c], 0.9) if (vcat == c).sum() > 50 else qg for c in range(d.C)])
            cats = np.broadcast_to(d.scat[None, :], d.Y.shape)[M_]
            cov_m = float((err <= qc[cats]).mean())
            conf[f][set_name] = {"split_conformal_coverage": cov_g, "mondrian_coverage": cov_m, "target": 0.9}
        # cell level (user x category): systematic bias of the simulator vs detectors
        cells = []
        for r in T:
            o = obs[r]
            for c in np.unique(d.scat[o]):
                mm = o & (d.scat == c)
                if mm.sum() >= 5:
                    cells.append([float(pm_f[f][r, mm].mean() - np.nanmean(d.Y[r, mm]))] +
                                 [float(DET[nm][r, mm].mean()) for nm in DET if DET[nm] is not None])
        cells = np.array(cells)
        names = [nm for nm in DET if DET[nm] is not None]
        q["cells"] = {"n": len(cells), "mean_bias": float(cells[:, 0].mean()),
                      "spearman_abs_bias": {nm: float(spearmanr(cells[:, k + 1], np.abs(cells[:, 0])).correlation)
                                            for k, nm in enumerate(names)},
                      "spearman_signed_bias": {nm: float(spearmanr(cells[:, k + 1], cells[:, 0]).correlation)
                                               for k, nm in enumerate(names)}}
        # --- selection strength: pick top-10 from random candidate pools of different sizes (test users)
        s_val = np.abs(va_preds_mean[f] - va[2])
        qg = np.quantile(s_val, 0.9)
        pool_res = {}
        for size in [16, 40, 200, 0]:
            picks_u, picks_i = [], []
            for r in T:
                o = np.where(obs[r])[0]
                if size and len(o) > size:
                    o = rng.choice(o, size, replace=False)
                if len(o) < 10:
                    continue
                top = o[np.argsort(-L[r, o])[:10]]
                picks_u += [r] * 10
                picks_i += list(top)
            pu, pi = np.array(picks_u), np.array(picks_i)
            yy, pp, ph = d.Y[pu, pi], pm_f[f][pu, pi], ho_f[f][pu, pi]
            pool_res[str(size or "all")] = {"coverage": float((np.abs(pp - yy) <= qg).mean()),
                                            "true_liked": float(yy.mean()), "pred_ho": float(ph.mean()),
                                            "optimism": float(ph.mean() - yy.mean()), "n": int(len(yy))}
        q["pool_size"] = pool_res
        # --- aggregated cells (item level and user level over test users): label noise averages out, and the
        # binomial sampling variance of the cell's true rate is subtracted from the shared error
        q["agg"] = {}
        Tm = obs[T]
        fam_means = {g: P[g][:-1].astype(np.float32).mean(0)[T] for g in FAMS}
        for axis, nmin, label in [(0, 20, "item"), (1, 10, "user")]:
            n = Tm.sum(axis)
            keep = n >= nmin
            yt = np.where(Tm, d.Y[T], 0).sum(axis)[keep] / n[keep]
            mem = np.stack([np.where(Tm, P_mem[j][T], 0).sum(axis)[keep] / n[keep] for j in range(P_mem.shape[0])])
            cross_m = np.stack([np.where(Tm, fam_means[g], 0).sum(axis)[keep] / n[keep] for g in FAMS])
            noise = (yt * (1 - yt) / n[keep]).mean()
            ag = {"n_cells": int(keep.sum()), "noise_var": float(noise)}
            for nm, M_ in [("ensemble", mem), ("cross_family", cross_m)]:
                shared = M_.mean(0) - yt
                sh2, dv = float((shared ** 2).mean()), float(M_.var(0).mean())
                ag[nm] = {"shared_sq": sh2, "disagreement_var": dv,
                           "shared_fraction_raw": sh2 / (sh2 + dv),
                           "shared_fraction_noise_corrected": max(sh2 - noise, 0.0) / (max(sh2 - noise, 0.0) + dv)}
            # does cell-level ensemble disagreement track cell-level |bias|, beyond the cell's mean prediction?
            from scipy.stats import rankdata
            sd_, ab_, pm_ = mem.std(0), np.abs(mem.mean(0) - yt), mem.mean(0)
            A_ = np.c_[np.ones(len(pm_)), rankdata(pm_)]
            res_r = lambda z: rankdata(z) - A_ @ np.linalg.lstsq(A_, rankdata(z), rcond=None)[0]
            ag["detector_ens_std_vs_absbias"] = {"spearman": float(spearmanr(sd_, ab_).correlation),
                                                  "partial_given_pred": float(np.corrcoef(res_r(sd_), res_r(ab_))[0, 1])}
            q["agg"][label] = ag
        detq[f] = q
        log(f"seed {seed} {f}: greedy Liked={res['greedy_a0']['Liked']:.4f} pred={res['greedy_a0'][f'pred_{f}']:.4f}; "
            f"shared-error frac (selected)={q['selected']['shared_error_fraction']:.3f}")

    out = {"seed": seed, "val": val_metrics, "small": small_metrics, "policies": pol_res, "detectors": detq,
           "conformal": conf, "recal": recal_info}
    rdir = os.path.join(a.out, "results")
    jdump(out, os.path.join(rdir, f"seed{seed}.json"))
    np.savez_compressed(os.path.join(rdir, f"users_seed{seed}.npz"),
                        **{f"{f}|{k}": v for f in FAMS for k, v in user_arr[f].items()})
    np.savez_compressed(os.path.join(rdir, f"pairs_seed{seed}.npz"),
                        **{f"{f}|{k}": v for f in FAMS for k, v in pair_tables[f].items()})
    # learned-simulator predictions + detectors on the LLM subset (for H4)
    sub = np.ix_(d.llm_u, d.llm_i)
    np.savez_compressed(os.path.join(rdir, f"llm_subset_seed{seed}.npz"),
                        **{f"P_{f}": P[f][:, d.llm_u][:, :, d.llm_i] for f in FAMS},
                        knn=knn[sub], item_cov=d.item_cov[sub], ucat_cov=d.ucat_cov[sub], NOV=d.NOV[sub],
                        Y=d.Y[sub], WR=d.WR[sub], users=d.su[d.llm_u], items=d.si[d.llm_i], cold=d.cold)
    if seed == a.seed_list()[0]:
        np.savez_compressed(os.path.join(rdir, f"pred_means_seed{seed}.npz"),
                            **{f: pm_f[f].astype(np.float16) for f in FAMS}, knn=knn.astype(np.float16))


va_preds, va_preds_mean, va_ens = {}, {}, {}


def stage_learned(a):
    d = load(a)
    ctx = make_ctx(d)
    jdump({"nU": d.nU, "nI": d.nI, "C": d.C, "n_small_users": len(d.su), "n_small_items": len(d.si),
           "dev": len(d.dev_idx), "test": len(d.test_idx), "train_rows": len(d.tr), "val_rows": len(d.va),
           "small_base_rate": float(np.nanmean(d.Y)), "logged_base_rate_train": float(d.tr.y.mean()),
           "args": vars(a)}, os.path.join(a.out, "results", "data_info.json"))
    vs = d.va.sample(min(len(d.va), a.val_rows), random_state=0)
    va = (to_t(vs.user_id.values), to_t(vs.video_id.values), vs.y.values.astype(np.float32))
    for seed in a.seed_list():
        if os.path.exists(os.path.join(a.out, "results", f"seed{seed}.json")):
            log(f"seed {seed} done, skipping")
            continue
        # validation predictions of every member (needed for logs-only recalibration and conformal calibration)
        for dct in (va_preds, va_preds_mean, va_ens):
            dct.clear()
        run_seed_with_val(a, d, ctx, seed, va)


def run_seed_with_val(a, d, ctx, seed, va):
    """Wraps run_seed: trains members once, keeps their validation predictions for recalibration/conformal."""
    global train_sim
    base_train = train_sim
    store = {f: [] for f in FAMS}

    def train_and_keep(kind, d_, ctx_, seed_, member, a_, va_):
        m = base_train(kind, d_, ctx_, seed_, member, a_, va_)
        hist = ctx_["hist_full"] if kind == "TwoTower" else None
        store[kind].append(predict_pairs(m, va_[0], va_[1], ctx_, hist).cpu().numpy())
        if len(store[kind]) == a_.members:
            S = np.stack(store[kind])
            va_preds[kind] = S[-1]              # held-out member
            va_preds_mean[kind] = S[:-1].mean(0)
            va_ens[kind] = S[:-1].std(0)
        return m
    train_sim = train_and_keep
    try:
        run_seed(a, d, ctx, seed, va)
    finally:
        train_sim = base_train


# ----------------------------------------------------------------------------------------------------------- stage: analyze
def boot_ci(x, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def frontier_at(ent, liked, grid):
    """Upper frontier: best Liked among policies with Entropy >= e, for each e in grid."""
    return np.array([liked[ent >= e].max() if (ent >= e).any() else np.nan for e in grid])


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[k]))
        adj[k] = run
    return adj.tolist()


def stage_analyze(a):
    from scipy.stats import spearmanr
    rdir = os.path.join(a.out, "results")
    seeds = [s for s in a.seed_list() if os.path.exists(os.path.join(rdir, f"seed{s}.json"))]
    R = [json.load(open(os.path.join(rdir, f"seed{s}.json"))) for s in seeds]
    U = [np.load(os.path.join(rdir, f"users_seed{s}.npz")) for s in seeds]
    log(f"analyzing seeds {seeds}")
    S = {"seeds": seeds, "sim_quality": {}, "H1": {}, "H2": {}, "H3": {}, "H5": {}, "conformal": {}}
    pvals, plabels = [], []
    for f in FAMS:
        S["sim_quality"][f] = {k: {m: float(np.mean([r[k][f][m] for r in R])) for m in R[0][k][f]}
                               for k in ["val", "small"]}
        names = list(R[0]["policies"][f].keys())
        # per-user metrics averaged over seeds -> bootstrap over users
        A = {n: np.mean([u[f"{f}|{n}"] for u in U], 0) for n in names}   # [5, nTest]
        liked = {n: A[n][0] for n in names}
        opt = {n: A[n][4] - A[n][0] for n in names}
        rand = None
        # H1: optimism of simulator-greedy policies; rho(divergence, optimism) over unpenalised policies
        base = [n for n in names if n.startswith("greedy_") or n.startswith("gumbel_")]
        h1 = {n: {"optimism": boot_ci(opt[n]), "true_liked": boot_ci(liked[n]),
                  "pred_liked": float(A[n][4].mean()),
                  "KL_cat": float(np.mean([r["policies"][f][n]["KL_cat"] for r in R])),
                  "neglog_exp": float(np.mean([r["policies"][f][n]["neglog_exp"] for r in R]))} for n in base}
        div = np.array([h1[n]["neglog_exp"] for n in base])
        kl = np.array([h1[n]["KL_cat"] for n in base])
        op = np.array([h1[n]["optimism"][0] for n in base])
        rng = np.random.default_rng(1)
        nT = len(liked[base[0]])
        rho_b = []
        for _ in range(1000):
            idx = rng.integers(0, nT, nT)
            rho_b.append(spearmanr(div, [opt[n][idx].mean() for n in base]).correlation)
        rho = spearmanr(div, op).correlation
        S["H1"][f] = {"policies": h1, "rho_divergence_optimism": float(rho),
                      "rho_CI": [float(np.nanquantile(rho_b, 0.025)), float(np.nanquantile(rho_b, 0.975))],
                      "rho_KL_optimism": float(spearmanr(kl, op).correlation)}
        g0 = opt["greedy_a0"]
        pvals.append(float((np.random.default_rng(2).choice(g0, (2000, len(g0))).mean(1) <= 0).mean()))
        plabels.append(f"H1 {f} greedy optimism>0")
        # H2: optimism grows with diversity tilt
        alphas = ALPHAS
        d2 = opt["greedy_a2"] - opt["greedy_a0"]
        S["H2"][f] = {"optimism_by_alpha": {str(al): boot_ci(opt[f"greedy_a{al:g}"]) for al in alphas},
                      "true_liked_by_alpha": {str(al): boot_ci(liked[f"greedy_a{al:g}"]) for al in alphas},
                      "entropy_by_alpha": {str(al): float(A[f"greedy_a{al:g}"][3].mean()) for al in alphas},
                      "diff_a2_minus_a0": boot_ci(d2)}
        pvals.append(float((np.random.default_rng(3).choice(d2, (2000, len(d2))).mean(1) <= 0).mean()))
        plabels.append(f"H2 {f} optimism(a=2)>optimism(a=0)")
        # H3: detector quality, pooled over seeds
        h3 = {}
        for st in ["random", "selected"]:
            dets = R[0]["detectors"][f][st]["detectors"].keys()
            h3[st] = {"shared_error_fraction": float(np.mean([r["detectors"][f][st]["shared_error_fraction"] for r in R])),
                      "detectors": {dn: {m: float(np.nanmean([r["detectors"][f][st]["detectors"][dn].get(m, np.nan) for r in R]))
                                         for m in ["spearman_abs_err", "auroc_top10_err", "auroc_failure", "auroc_failure_pstrat"]}
                                    for dn in dets}}
        h3["cells"] = {k: ({dn: float(np.mean([r["detectors"][f]["cells"][k][dn] for r in R]))
                            for dn in R[0]["detectors"][f]["cells"][k]} if isinstance(R[0]["detectors"][f]["cells"][k], dict)
                           else float(np.mean([r["detectors"][f]["cells"][k] for r in R])))
                       for k in ["mean_bias", "spearman_abs_bias", "spearman_signed_bias"]}
        S["H3"][f] = h3
        # seed-level paired test: ens_std vs best coverage detector on failure AUROC
        ens_a = np.array([r["detectors"][f]["selected"]["detectors"]["ens_std"]["auroc_failure"] for r in R])
        cov_a = np.array([max(r["detectors"][f]["selected"]["detectors"][k]["auroc_failure"]
                              for k in ["knn_dist", "neg_ucat_cov", "neg_item_cov"]) for r in R])
        from scipy.stats import ttest_rel
        p3 = float(ttest_rel(cov_a, ens_a, alternative="greater").pvalue) if len(R) > 1 else float("nan")
        h3["ens_vs_coverage_failure_auroc"] = {"ens": ens_a.tolist(), "best_coverage": cov_a.tolist(), "p": p3}
        pvals.append(p3)
        plabels.append(f"H3 {f} coverage AUROC > ensemble AUROC")
        # H5: frontier comparison at matched diversity (true Liked vs Entropy)
        groups = {"none": [n for n in names if n.startswith("greedy_")]}
        for dn in ["ens_std", "mc_dropout", "cross_family", "knn_dist", "neg_item_cov", "neg_ucat_cov"]:
            groups[dn] = [n for n in names if n.startswith(f"pen_{dn}_")] + groups["none"]
        for v in ["full_b10", "full_b50", "full_b200", "platt_b50"]:
            vv, b = v.split("_")
            groups[f"recal_{v}"] = [n for n in names if n.startswith(f"recal_{vv}_{b}_")]
        groups["recal_logs"] = [n for n in names if n.startswith("recal_logs_")]
        groups = {k: v for k, v in groups.items() if v}
        ent_all = np.array([A[n][3].mean() for n in names])
        grid = np.linspace(np.quantile(ent_all, 0.2), np.quantile(ent_all, 0.8), 15)
        rng = np.random.default_rng(4)
        boots = {g: [] for g in groups}
        boots_lift = {g: [] for g in groups}
        has_lift = A[names[0]].shape[0] > 5
        for bi in range(500):
            idx = rng.integers(0, nT, nT)
            for g, ns in groups.items():
                e = np.array([A[n][3][idx].mean() for n in ns])
                l = np.array([A[n][0][idx].mean() for n in ns])
                boots[g].append(frontier_at(e, l, grid))
                if has_lift:
                    boots_lift[g].append(frontier_at(e, np.array([A[n][5][idx].mean() for n in ns]), grid))
        h5 = {"grid_entropy": grid.tolist()}
        ref = np.array(boots["ens_std"])
        for g in groups:
            arr = np.array(boots[g])
            diff = np.nanmean(arr - ref, 1)
            h5[g] = {"frontier_mean": np.nanmean(arr, 0).tolist(),
                     "mean_liked_minus_ens": [float(np.nanmean(diff)), float(np.nanquantile(diff, 0.025)),
                                              float(np.nanquantile(diff, 0.975))]}
        if has_lift:
            refl = np.array(boots_lift["ens_std"])
            for g in groups:
                dl = np.nanmean(np.array(boots_lift[g]) - refl, 1)
                h5[g]["mean_lift_minus_ens"] = [float(np.nanmean(dl)), float(np.nanquantile(dl, 0.025)),
                                                float(np.nanquantile(dl, 0.975))]
        for g in ["neg_ucat_cov", "knn_dist", "recal_full_b50"]:
            if g in h5:
                dd = np.nanmean(np.array(boots[g]) - ref, 1)
                pvals.append(float((dd <= 0).mean()))
                plabels.append(f"H5 {f} {g} frontier > ens_std frontier")
        # held-out-member lambda selection (no ground truth), alpha = 1
        sel = {}
        for dn in ["ens_std", "knn_dist", "neg_ucat_cov"]:
            cands = [n for n in names if n.startswith(f"pen_{dn}_a1_")] + ["greedy_a1"]
            best = max(cands, key=lambda n: A[n][4].mean())
            sel[dn] = {"selected": best, "true_liked": float(liked[best].mean()), "entropy": float(A[best][3].mean())}
        h5["heldout_selection"] = sel
        S["H5"][f] = h5
        if "pool_size" in R[0]["detectors"][f]:
            S.setdefault("pool_size", {})[f] = {sz: {k: float(np.mean([r["detectors"][f]["pool_size"][sz][k] for r in R]))
                                                    for k in R[0]["detectors"][f]["pool_size"][sz]}
                                               for sz in R[0]["detectors"][f]["pool_size"]}
            def _avg(path):
                vals = []
                for r in R:
                    x = r["detectors"][f]["agg"]
                    for p_ in path:
                        x = x[p_]
                    vals.append(x)
                return float(np.mean(vals)), float(np.std(vals))
            S.setdefault("agg", {})[f] = {lvl: {
                "n_cells": _avg([lvl, "n_cells"])[0],
                "ensemble_shared_raw": _avg([lvl, "ensemble", "shared_fraction_raw"]),
                "ensemble_shared_noise_corrected": _avg([lvl, "ensemble", "shared_fraction_noise_corrected"]),
                "cross_family_shared_noise_corrected": _avg([lvl, "cross_family", "shared_fraction_noise_corrected"]),
                "ens_std_vs_absbias_spearman": _avg([lvl, "detector_ens_std_vs_absbias", "spearman"]),
                "ens_std_vs_absbias_partial": _avg([lvl, "detector_ens_std_vs_absbias", "partial_given_pred"])}
                for lvl in R[0]["detectors"][f]["agg"]}
        S["conformal"][f] = {st: {k: float(np.mean([r["conformal"][f][st][k] for r in R]))
                                  for k in R[0]["conformal"][f][st]} for st in ["random", "selected"]}
    S["holm"] = dict(zip(plabels, zip(pvals, holm(pvals))))
    jdump(S, os.path.join(a.out, "summary.json"))
    write_tables(S, a)
    log("summary written")


def write_tables(S, a):
    L = ["# Audit summary", f"seeds: {S['seeds']}", ""]
    L += ["## Simulator quality (logged validation vs ground truth)", "| Sim | val AUC | val ECE | small AUC | small GAUC | small ECE | mean pred | true rate |", "|---|---|---|---|---|---|---|---|"]
    for f, q in S["sim_quality"].items():
        L.append(f"| {f} | {q['val']['AUC']:.3f} | {q['val']['ECE']:.4f} | {q['small']['AUC']:.3f} | "
                 f"{q['small']['GAUC']:.3f} | {q['small']['ECE']:.4f} | {q['small']['mean_pred']:.4f} | {q['small']['base_rate']:.4f} |")
    L += ["", "## H1/H2 optimism (held-out member prediction - true Liked@10)", "| Sim | policy | true Liked | optimism [95% CI] | -log exp share |", "|---|---|---|---|---|"]
    for f, h in S["H1"].items():
        for n, v in h["policies"].items():
            o = v["optimism"]
            L.append(f"| {f} | {n} | {v['true_liked'][0]:.4f} | {o[0]:+.4f} [{o[1]:+.4f}, {o[2]:+.4f}] | {v['neglog_exp']:.2f} |")
        L.append(f"| {f} | rho(divergence, optimism) | | {h['rho_divergence_optimism']:.2f} {h['rho_CI']} | |")
    L += ["", "## H3 detectors on policy-selected pairs (AUROC for failure = recommended video not liked)", "| Sim | detector | AUROC failure | Spearman |err| | cell rho |bias| |", "|---|---|---|---|---|"]
    for f, h in S["H3"].items():
        for dn, v in h["selected"]["detectors"].items():
            L.append(f"| {f} | {dn} | {v['auroc_failure']:.3f} (p-strat {v.get('auroc_failure_pstrat', float('nan')):.3f}) | {v['spearman_abs_err']:.3f} | {h['cells']['spearman_abs_bias'].get(dn, float('nan')):.3f} |")
        L.append(f"| {f} | shared-error fraction (selected/random) | {h['selected']['shared_error_fraction']:.3f} / {h['random']['shared_error_fraction']:.3f} | | |")
    L += ["", "## H5 frontier: mean true Liked minus ensemble-penalty frontier at matched entropy", "| Sim | method | diff [95% CI] |", "|---|---|---|"]
    for f, h in S["H5"].items():
        for g, v in h.items():
            if isinstance(v, dict) and "mean_liked_minus_ens" in v:
                m = v["mean_liked_minus_ens"]
                ml = v.get("mean_lift_minus_ens", [float("nan")] * 3)
                L.append(f"| {f} | {g} | {m[0]:+.4f} [{m[1]:+.4f}, {m[2]:+.4f}] | lift {ml[0]:+.4f} [{ml[1]:+.4f}, {ml[2]:+.4f}] |")
    L += ["", "## Conformal coverage (target 0.9)", "| Sim | set | split | Mondrian |", "|---|---|---|---|"]
    for f, h in S["conformal"].items():
        for st, v in h.items():
            L.append(f"| {f} | {st} | {v['split_conformal_coverage']:.3f} | {v['mondrian_coverage']:.3f} |")
    if "pool_size" in S:
        L += ["", "## Selection strength: top-10 from random pools (coverage target 0.9)", "| Sim | pool | coverage | optimism | true liked |", "|---|---|---|---|---|"]
        for f, h in S["pool_size"].items():
            for sz, v in h.items():
                L.append(f"| {f} | {sz} | {v['coverage']:.3f} | {v['optimism']:+.4f} | {v['true_liked']:.4f} |")
    if "agg" in S:
        L += ["", "## Aggregated cells (label noise removed): shared-error fraction and ens-std vs |bias|", "| Sim | level | cells | ens shared raw | ens shared noise-corr | cross-family shared noise-corr | rho(ens std,|bias|) | partial given pred |", "|---|---|---|---|---|---|---|---|"]
        for f, h in S["agg"].items():
            for lvl, v in h.items():
                L.append(f"| {f} | {lvl} | {v['n_cells']:.0f} | {v['ensemble_shared_raw'][0]:.3f} | {v['ensemble_shared_noise_corrected'][0]:.3f} | {v['cross_family_shared_noise_corrected'][0]:.3f} | {v['ens_std_vs_absbias_spearman'][0]:.3f} | {v['ens_std_vs_absbias_partial'][0]:.3f} |")
    L += ["", "## Holm-adjusted tests", "| test | p | p_holm |", "|---|---|---|"]
    for k, (p, ph) in S["holm"].items():
        L.append(f"| {k} | {p:.4g} | {ph:.4g} |")
    open(os.path.join(a.out, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L))


# ----------------------------------------------------------------------------------------------------------- stage: merge (H4)
def platt_crossfit(p, y, users_axis_len, folds=2, seed=0):
    """Calibrate a [nU, nI] score matrix with Platt scaling, cross-fitted over users (no user calibrates itself)."""
    from sklearn.linear_model import LogisticRegression
    out = np.zeros_like(p, dtype=np.float64)
    fold = np.random.default_rng(seed).integers(0, folds, users_axis_len)
    for k in range(folds):
        tr, te = fold != k, fold == k
        x, yy = logit(p[tr]).ravel(), y[tr].ravel()
        o = ~np.isnan(yy)
        lr = LogisticRegression(max_iter=1000).fit(x[o, None], yy[o])
        out[te] = lr.predict_proba(logit(p[te]).ravel()[:, None])[:, 1].reshape(p[te].shape)
    return out


def stage_merge(a):
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    rdir = os.path.join(a.out, "results")
    T = np.load(os.path.join(a.llm_dir, "truth.npz"))
    Y = T["Y"].astype(np.float64)
    sims = {}
    seeds = [s for s in a.seed_list() if os.path.exists(os.path.join(rdir, f"llm_subset_seed{s}.npz"))]
    for f in FAMS:
        sims[f] = np.mean([np.load(os.path.join(rdir, f"llm_subset_seed{s}.npz"))[f"P_{f}"][:-1].astype(np.float32).mean(0)
                           for s in seeds], 0)
    for fn in sorted(os.listdir(a.llm_dir)):
        if fn.startswith("llm_") and fn.endswith(".npz"):
            sims["LLM:" + fn[4:-4]] = np.load(os.path.join(a.llm_dir, fn))["P"]
    ref = np.load(os.path.join(rdir, f"llm_subset_seed{seeds[0]}.npz"))
    assert np.array_equal(ref["users"], T["users"]) and np.array_equal(ref["items"], T["items"]), "subset mismatch"
    obs = ~np.isnan(Y)
    cal = {k: platt_crossfit(v.astype(np.float64), Y, Y.shape[0]) for k, v in sims.items()}
    H = {"seeds": seeds, "sims": {}, "error_corr_y0": {}, "error_corr_y1": {}, "policies": {}, "cross_family": {}}
    for k, v in sims.items():
        gauc = [roc_auc_score(Y[r][obs[r]], v[r][obs[r]]) for r in range(len(Y)) if 0 < np.nansum(Y[r]) < obs[r].sum()]
        H["sims"][k] = {"AUC": float(roc_auc_score(Y[obs], v[obs])), "GAUC": float(np.mean(gauc)),
                        "mean_raw": float(v[obs].mean()), "ECE_raw": ece(v[obs], Y[obs]),
                        "ECE_cal": ece(cal[k][obs], Y[obs]), "base_rate": float(Y[obs].mean())}
    names = list(sims)
    # personal taste vs general appeal (cf. Moltbook study, arXiv 2606.29762): does a simulator rank videos for the
    # right USER, or just predict a video's overall appeal? item appeal = mean like rate of the video over these users
    # (leave-one-user-out so a user's own label never enters its item score)
    cnt = obs.sum(0)
    tot = np.nansum(Y, 0)
    item_loo = (tot[None, :] - np.nan_to_num(Y)) / np.maximum(cnt[None, :] - obs, 1)
    from scipy.stats import spearmanr as _sp
    for k in names + ["ItemAppeal(oracle, LOO)"]:
        v = item_loo if k.startswith("ItemAppeal") else sims[k]
        g = [roc_auc_score(Y[r][obs[r]], v[r][obs[r]]) for r in range(len(Y)) if 0 < np.nansum(Y[r]) < obs[r].sum()]
        # within-user partial Spearman of simulator score and label, controlling for item appeal
        # (rank-transform all three, residualise score and label on appeal, correlate the residuals)
        from scipy.stats import rankdata
        res = []
        for r in range(len(Y)):
            o = obs[r]
            if 0 < np.nansum(Y[r][o]) < o.sum():
                rv, ry, ra = rankdata(v[r][o]), rankdata(Y[r][o]), rankdata(item_loo[r][o])
                A_ = np.c_[np.ones_like(ra), ra]
                ev = rv - A_ @ np.linalg.lstsq(A_, rv, rcond=None)[0]
                ey = ry - A_ @ np.linalg.lstsq(A_, ry, rcond=None)[0]
                if ev.std() > 0 and ey.std() > 0:
                    res.append(float(np.corrcoef(ev, ey)[0, 1]))
        H.setdefault("taste", {})[k] = {
            "AUC_overall": float(roc_auc_score(Y[obs], v[obs])), "GAUC_within_user": float(np.mean(g)),
            "spearman_with_item_appeal": float(_sp(v[obs], item_loo[obs]).correlation),
            "partial_rho_given_appeal": float(np.nanmean(res))}
    E = {k: cal[k] - Y for k in names}
    for yv, key in [(0, "error_corr_y0"), (1, "error_corr_y1")]:
        m = obs & (Y == yv)
        H[key] = {f"{x}|{z}": float(spearmanr(E[x][m], E[z][m]).correlation) for i, x in enumerate(names)
                  for z in names[i + 1:]}
    # greedy top-10 within the 200-video subset, per simulator and for the all-family ensemble
    cal["Ensemble(all)"] = np.mean([cal[k] for k in names], 0)
    cal["Ensemble(learned)"] = np.mean([cal[k] for k in FAMS], 0)
    llms = [k for k in names if k.startswith("LLM:")]
    if llms:
        cal["Ensemble(LLM)"] = np.mean([cal[k] for k in llms], 0)
    disagree = np.std([cal[k] for k in names], 0)
    rng = np.random.default_rng(0)
    for k, v in cal.items():
        pk = np.argsort(-v, 1)[:, :10]
        y = np.take_along_axis(Y, pk, 1)
        pr = np.take_along_axis(v, pk, 1)
        liked = np.nanmean(y, 1)
        opt = pr.mean(1) - liked
        H["policies"][k] = {"true_liked": boot_ci(liked), "optimism_cal": boot_ci(opt)}
    # does cross-family disagreement flag failures of the ensemble's own picks?
    v = cal["Ensemble(all)"]
    pk = np.argsort(-v, 1)[:, :10]
    sel = np.zeros_like(obs)
    sel[np.repeat(np.arange(len(Y)), 10), pk.ravel()] = True
    sel &= obs
    fail = (Y[sel] == 0).astype(int)
    H["cross_family"] = {"auroc_failure_disagreement": float(roc_auc_score(fail, disagree[sel])) if 0 < fail.sum() < len(fail) else float("nan"),
                         "auroc_failure_knn": float(roc_auc_score(fail, ref["knn"][sel])) if 0 < fail.sum() < len(fail) else float("nan"),
                         "auroc_failure_neg_ucat": float(roc_auc_score(fail, -ref["ucat_cov"][sel])) if 0 < fail.sum() < len(fail) else float("nan"),
                         "shared_error_fraction": float(((np.mean([cal[k] for k in names], 0) - Y)[sel] ** 2).mean() /
                                                       (((np.mean([cal[k] for k in names], 0) - Y)[sel] ** 2).mean() + (disagree[sel] ** 2).mean()))}
    jdump(H, os.path.join(a.out, "summary_h4.json"))
    L = ["# H4: learned vs LLM simulators on 300 test users x 200 videos", "",
         "| Simulator | AUC | GAUC | ECE raw | ECE cal | greedy true Liked@10 | optimism (cal) |", "|---|---|---|---|---|---|---|"]
    for k in cal:
        s_ = H["sims"].get(k, {})
        p_ = H["policies"][k]
        L.append(f"| {k} | {s_.get('AUC', float('nan')):.3f} | {s_.get('GAUC', float('nan')):.3f} | {s_.get('ECE_raw', float('nan')):.4f} | "
                 f"{s_.get('ECE_cal', float('nan')):.4f} | {p_['true_liked'][0]:.4f} | {p_['optimism_cal'][0]:+.4f} |")
    L += ["", "Personal taste vs general appeal:", "", "| Simulator | AUC overall | GAUC within user | rho with item appeal | partial rho given appeal |", "|---|---|---|---|---|"]
    for k, t in H.get("taste", {}).items():
        L.append(f"| {k} | {t['AUC_overall']:.3f} | {t['GAUC_within_user']:.3f} | {t['spearman_with_item_appeal']:.3f} | {t['partial_rho_given_appeal']:.3f} |")
    L += ["", "Error correlation between simulators (Spearman, calibrated, within y=0 / y=1):", ""]
    for kk in H["error_corr_y0"]:
        L.append(f"- {kk}: {H['error_corr_y0'][kk]:.3f} / {H['error_corr_y1'][kk]:.3f}")
    L += ["", f"Cross-family: {json.dumps(H['cross_family'])}"]
    open(os.path.join(a.out, "SUMMARY_H4.md"), "w", encoding="utf-8").write("\n".join(L))
    log("H4 summary written")


# ----------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["learned", "analyze", "merge", "all"])
    ap.add_argument("--llm_dir", default="./llm_out")
    ap.add_argument("--data_dir", default="./kuairec_data")
    ap.add_argument("--out", default="./audit_out")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--l2", type=float, default=1e-6)
    ap.add_argument("--mc", type=int, default=10)
    ap.add_argument("--val_rows", type=int, default=1000000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dataset", choices=["kuairec", "kuairand", "coat"], default="kuairec")
    ap.add_argument("--max_gt_users", type=int, default=4000)
    ap.add_argument("--label", choices=["wr2", "lv18"], default="wr2")
    ap.add_argument("--cold_items", type=int, default=0)
    a = ap.parse_args()
    a.seed_list = lambda: [int(s) for s in a.seeds.split(",")]
    if a.quick:
        a.members, a.epochs, a.mc, a.val_rows = 3, 1, 3, 50000
    log("device", DEV)
    if a.stage in ("learned", "all"):
        stage_learned(a)
    if a.stage in ("analyze", "all"):
        stage_analyze(a)
    if a.stage == "merge":
        stage_merge(a)


if __name__ == "__main__":
    main()
