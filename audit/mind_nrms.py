#!/usr/bin/env python
"""Stronger trained baseline for the MIND domain: an NRMS-style neural news recommender (Wu et al., EMNLP 2019 design:
attentive user encoder over clicked-news vectors, trained with one clicked and K non-clicked headlines per impression).
News encoder: frozen all-MiniLM-L6-v2 title+abstract embeddings followed by a trainable projection; user encoder:
multi-head self-attention + additive attention over the user's last 50 clicks. Trained only on training-day impressions
(same time split as llm_mind.py) and scored on the same 300 test impressions (mind_test_pairs.csv)."""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = "/kaggle/working/mind_out" if os.path.isdir("/kaggle") else "./mind_out"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def find(name):
    for r in ["/kaggle/input", "."]:
        h = sorted([p for p in glob.glob(os.path.join(r, "**", name), recursive=True) if os.path.isfile(p)],
                   key=lambda p: ("MINDsmall_train" not in p, p))
        if h:
            return h[0]
    raise FileNotFoundError(name)


class NRMS(nn.Module):
    def __init__(self, d_in=384, d=256, heads=8):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, d))
        self.mha = nn.MultiheadAttention(d, heads, dropout=0.2, batch_first=True)
        self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))

    def user(self, H, mask):                      # H [B, L, d_in], mask [B, L] True = padding
        h = self.proj(H)
        h, _ = self.mha(h, h, h, key_padding_mask=mask)
        w = self.att(h).squeeze(-1).masked_fill(mask, -1e9).softmax(-1)
        return (w.unsqueeze(-1) * h).sum(1)

    def forward(self, H, mask, C):                # C [B, K, d_in]
        return (self.user(H, mask).unsqueeze(1) * self.proj(C)).sum(-1)


def main():
    import subprocess
    subprocess.run("pip install -q sentence-transformers", shell=True)
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics import roc_auc_score
    beh = pd.read_csv(find("behaviors.tsv"), sep="\t", header=None, names=["iid", "user", "time", "history", "imp"])
    beh["time"] = pd.to_datetime(beh.time, format="%m/%d/%Y %I:%M:%S %p")
    news = pd.read_csv(find("news.tsv"), sep="\t", header=None, quoting=3,
                       names=["nid", "cat", "sub", "title", "abstract", "url", "te", "ae"])
    ids = news.nid.tolist()
    pos = {n: i + 1 for i, n in enumerate(ids)}   # 0 = padding
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(DEV))
    txt = (news.cat.fillna("") + " " + news["sub"].fillna("") + ": " + news.title.fillna("") + ". " + news.abstract.fillna("")).tolist()
    E = np.vstack([np.zeros((1, 384), np.float32), st.encode(txt, batch_size=512, normalize_embeddings=True)])
    Et = torch.tensor(E, device=DEV)
    last = beh.time.dt.normalize().max()
    tr = beh[(beh.time < last) & beh["history"].notna()]
    L, K = 50, 4
    rng = np.random.default_rng(0)
    samples = []                                   # (history ids, pos id, neg ids)
    for r in tr.itertuples():
        hist = [pos.get(x, 0) for x in r.history.split()][-L:]
        toks = [t.rsplit("-", 1) for t in r.imp.split()]
        P = [pos.get(n, 0) for n, y in toks if y == "1"]
        N = [pos.get(n, 0) for n, y in toks if y == "0"]
        if not N:
            continue
        for p in P:
            samples.append((hist, p, rng.choice(N, K, replace=len(N) < K).tolist()))
    log(f"training samples {len(samples):,}")

    def batchify(b):
        H = np.zeros((len(b), L), np.int64)
        for i, (h, _, _) in enumerate(b):
            if h:
                H[i, -len(h):] = h
        C = np.array([[p] + n for _, p, n in b], np.int64)
        return torch.tensor(H, device=DEV), torch.tensor(C, device=DEV)
    model = NRMS().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    for ep in range(3):
        idx = rng.permutation(len(samples))
        model.train()
        tot = 0.0
        for k in range(0, len(idx), 256):
            H, C = batchify([samples[i] for i in idx[k:k + 256]])
            logits = model(Et[H], H == 0, Et[C])
            loss = F.cross_entropy(logits, torch.zeros(len(C), dtype=torch.long, device=DEV))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(C)
        log(f"epoch {ep} loss {tot / len(idx):.4f}")
    model.eval()
    df = pd.read_csv(os.path.join(OUT, "mind_scored.csv"))
    scores = []
    with torch.no_grad():
        for _, g in df.groupby("iid", sort=False):
            h = [pos.get(x, 0) for x in g.history.iloc[0].split()][-L:]
            H = torch.zeros((1, L), dtype=torch.long, device=DEV)
            if h:
                H[0, -len(h):] = torch.tensor(h, device=DEV)
            C = torch.tensor([[pos.get(n, 0) for n in g.nid]], device=DEV)
            scores.append(pd.Series(model(Et[H], H == 0, Et[C])[0].sigmoid().cpu().numpy(), index=g.index))
    df["p_NRMS"] = pd.concat(scores).reindex(df.index).values
    g = [roc_auc_score(x.y, x.p_NRMS) for _, x in df.groupby("iid") if 0 < x.y.sum() < len(x)]
    top1 = df.loc[df.groupby("iid").p_NRMS.idxmax()].y.mean()
    df[["iid", "nid", "y", "p_NRMS"]].to_csv(os.path.join(OUT, "mind_nrms_scores.csv"), index=False)
    log(json.dumps({"NRMS_impression_AUC": float(np.mean(g)), "top1_real_click": float(top1)}))


if __name__ == "__main__":
    main()
