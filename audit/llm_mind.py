#!/usr/bin/env python
"""Cross-domain check for LLM user simulators on MIND (Microsoft News, English; MINDsmall train week, Kaggle mirror
arashnic/mind-news-dataset). Ground truth = real impressions: the headlines actually shown and which were clicked
(not randomised; non-clicks are real negatives). Time split: impressions on the last day are the test day; earlier
days train the learned comparison (no test-day information).

Simulators scored on 300 test users (one test-day impression each, >= 10 shown headlines, >= 1 click):
  - LLMs (zero-shot): Qwen2.5-7B-Instruct, Qwen2.5-32B-Instruct-AWQ, Phi-3.5-mini-instruct. Prompt: user's last 20
    clicked headlines (category / subcategory / title) + candidate headline; P(Yes)/(P(Yes)+P(No)).
  - Learned: logistic model on [cosine(user, headline) with MiniLM sentence embeddings, headline click-through rate
    in training days (smoothed; category CTR for unseen headlines), share of the user's history in the headline's
    category], trained on training-day impressions.
  - Popularity: training-day CTR only.
Metrics: impression-level AUC (MIND standard), mean predicted vs real click rate, real click rate of each
simulator's top-1 / top-3 pick per impression.
"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np
import pandas as pd

SYSTEM = "You simulate a real reader of a news website. Predict this reader's behaviour, not your own taste."
LLMS = ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-32B-Instruct-AWQ", "microsoft/Phi-3.5-mini-instruct"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def find(name):
    for r in ["/kaggle/input", "."]:
        h = sorted([p for p in glob.glob(os.path.join(r, "**", name), recursive=True) if os.path.isfile(p)],
                   key=lambda p: ("MINDsmall_train" not in p, p))
        if h:
            return h[0]
    raise FileNotFoundError(name)


def load():
    beh = pd.read_csv(find("behaviors.tsv"), sep="\t", header=None, names=["iid", "user", "time", "history", "imp"])
    beh["time"] = pd.to_datetime(beh.time, format="%m/%d/%Y %I:%M:%S %p")
    news = pd.read_csv(find("news.tsv"), sep="\t", header=None, quoting=3,
                       names=["nid", "cat", "sub", "title", "abstract", "url", "te", "ae"])
    return beh, news.set_index("nid")


def build(a):
    beh, news = load()
    last = beh.time.dt.normalize().max()
    train, test = beh[beh.time < last], beh[beh.time >= last]
    log(f"impressions: train {len(train):,} (until {last.date()}), test {len(test):,}")
    rng = np.random.default_rng(0)
    cand = test[test["history"].notna()].copy()
    cand["n"] = cand.imp.str.count(" ") + 1
    cand["clicks"] = cand.imp.str.count("-1")
    cand = cand[(cand.n >= 10) & (cand.clicks >= 1)].drop_duplicates("user")
    pick = cand.iloc[rng.permutation(len(cand))[:a.n_users]]
    desc = lambda nid: (f"[{news.at[nid, 'cat']}/{news.at[nid, 'sub']}] {news.at[nid, 'title']}" if nid in news.index
                        else "(unknown headline)")
    rows, prompts = [], []
    for r in pick.itertuples():
        hist = r.history.split()[-20:]
        h = "\n".join(f"- {desc(n)}" for n in hist)
        for tok in r.imp.split():
            nid, y = tok.rsplit("-", 1)
            rows.append({"iid": r.iid, "user": r.user, "nid": nid, "y": int(y), "history": " ".join(r.history.split())})
            prompts.append(f"News headlines this reader clicked recently (oldest first):\n{h}\n\nNew headline: {desc(nid)}\n\n"
                           "Will this reader click on the new headline? Answer Yes or No.")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "mind_test_pairs.csv"), index=False)
    json.dump(prompts, open(os.path.join(a.out, "mind_prompts.json"), "w", encoding="utf-8"), ensure_ascii=False)
    log(f"test: {df.iid.nunique()} impressions, {len(df)} pairs, click rate {df.y.mean():.3f}")
    return train, news, df


def learned(a, train, news, df):
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    # training-day impressions -> (user history, candidate, click)
    tr = train[train["history"].notna()].sample(min(len(train), a.n_train_imp), random_state=0)
    trows = []
    for r in tr.itertuples():
        for tok in r.imp.split():
            nid, y = tok.rsplit("-", 1)
            trows.append((r.history, nid, int(y)))
    tdf = pd.DataFrame(trows, columns=["history", "nid", "y"])
    # CTR from ALL training impressions (smoothed), category CTR fallback
    allrows = [(tok.rsplit("-", 1)[0], int(tok.rsplit("-", 1)[1])) for s in train.imp for tok in s.split()]
    ctr = pd.DataFrame(allrows, columns=["nid", "y"]).groupby("nid").y.agg(["sum", "count"])
    gm = ctr["sum"].sum() / ctr["count"].sum()
    ctr_s = (ctr["sum"] + 20 * gm) / (ctr["count"] + 20)
    catmap = news["cat"]
    cat_ctr = pd.DataFrame({"cat": catmap.reindex(ctr.index).values, "s": ctr["sum"].values, "c": ctr["count"].values}).groupby("cat").sum()
    cat_ctr = (cat_ctr.s + 20 * gm) / (cat_ctr.c + 20)
    nctr = lambda nid: float(ctr_s.get(nid, cat_ctr.get(catmap.get(nid, None), gm)))
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    ids = list(news.index)
    E = st.encode([str(news.at[n, "title"]) for n in ids], batch_size=512, normalize_embeddings=True, show_progress_bar=False)
    pos = {n: i for i, n in enumerate(ids)}

    def feats(d):
        out = []
        for h, nid in zip(d["history"], d["nid"]):
            hs = [pos[x] for x in h.split()[-50:] if x in pos]
            u = E[hs].mean(0) if hs else np.zeros(E.shape[1])
            c = E[pos[nid]] if nid in pos else np.zeros(E.shape[1])
            cats = [catmap.get(x) for x in h.split()[-50:]]
            share = np.mean([x == catmap.get(nid) for x in cats]) if cats else 0.0
            out.append([float(u @ c), np.log(nctr(nid) + 1e-4), share])
        return np.array(out)
    Xtr, Xte = feats(tdf), feats(df)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    lr = LogisticRegression(max_iter=2000).fit((Xtr - mu) / sd, tdf.y)
    df["p_learned"] = lr.predict_proba((Xte - mu) / sd)[:, 1]
    df["p_popularity"] = [nctr(n) for n in df.nid]
    log(f"learned coef (cos, log ctr, cat share): {lr.coef_.round(3).tolist()}")


def run_llm(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    prompts = json.load(open(os.path.join(a.out, "mind_prompts.json"), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(a.one, trust_remote_code=True)
    texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True) for p in prompts]
    llm = LLM(model=a.one, dtype="half", tensor_parallel_size=2, max_model_len=4096, gpu_memory_utilization=0.9,
              max_num_seqs=128, enable_prefix_caching=True, enforce_eager=True, trust_remote_code=True, seed=0,
              quantization="awq" if "AWQ" in a.one else None)
    outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20))
    p = np.full(len(outs), 0.5)
    for k, o in enumerate(outs):
        py = pn = 0.0
        for _, v in (o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}).items():
            t = (v.decoded_token or "").strip().lower()
            py += np.exp(v.logprob) if t in ("yes", "y") else 0
            pn += np.exp(v.logprob) if t in ("no", "n") else 0
        if py + pn > 0:
            p[k] = py / (py + pn)
    np.save(os.path.join(a.out, f"mind_llm_{a.one.split('/')[-1]}.npy"), p)
    log(f"{a.one}: mean p={p.mean():.3f}")


def evaluate(a):
    from sklearn.metrics import roc_auc_score
    df = pd.read_csv(os.path.join(a.out, "mind_scored.csv"))
    for f in glob.glob(os.path.join(a.out, "mind_llm_*.npy")):
        df["p_LLM:" + os.path.basename(f)[9:-4]] = np.load(f)
    cols = [c for c in df.columns if c.startswith("p_")]
    rng = np.random.default_rng(0)
    R = {"n_impressions": int(df.iid.nunique()), "n_pairs": int(len(df)), "real_click_rate": float(df.y.mean()), "sims": {}}
    imps = df.iid.unique()
    for c in cols:
        g = [roc_auc_score(x.y, x[c]) for _, x in df.groupby("iid") if 0 < x.y.sum() < len(x)]
        top1 = df.loc[df.groupby("iid")[c].idxmax()].y.mean()
        top3 = df.sort_values(c, ascending=False).groupby("iid").head(3).y.mean()
        boot = []
        for _ in range(500):
            s = rng.choice(len(g), len(g))
            boot.append(np.mean(np.array(g)[s]))
        R["sims"][c[2:]] = {"impression_AUC": float(np.mean(g)), "AUC_CI": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                            "mean_pred": float(df[c].mean()), "top1_real_click": float(top1), "top3_real_click": float(top3)}
    R["random_top1_expected"] = float(df.groupby("iid").y.mean().mean())
    json.dump(R, open(os.path.join(a.out, "mind_results.json"), "w"), indent=1)
    log(json.dumps(R, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./mind_out")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--n_users", type=int, default=300)
    ap.add_argument("--n_train_imp", type=int, default=60000)
    ap.add_argument("--one", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.one:
        return run_llm(a)
    if not os.path.exists(os.path.join(a.out, "mind_scored.csv")):
        subprocess.run("pip install -q sentence-transformers", shell=True)
        train, news, df = build(a)
        learned(a, train, news, df)
        df.to_csv(os.path.join(a.out, "mind_scored.csv"), index=False)
    subprocess.run("pip install -q vllm", shell=True)
    for m in LLMS:
        if not os.path.exists(os.path.join(a.out, f"mind_llm_{m.split('/')[-1]}.npy")):
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", m, "--out", a.out])
            log(f"{m}: exit {r.returncode}")
    evaluate(a)


if __name__ == "__main__":
    main()
