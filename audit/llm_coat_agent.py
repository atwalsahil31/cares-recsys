#!/usr/bin/env python
"""Addendum B3 (LLM simulators on Coat) and B5 (Agent4Rec-style two-stage agent on KuaiRec).

B3: Coat (Schnabel et al. 2016). Each user rated 16 RANDOMLY assigned jackets (test.ascii) = ground truth; the LLM
    sees the user's attributes and up to 15 self-selected ratings (train.ascii), jackets described by their attributes.
    Question: will the user rate the new jacket 4 or 5 stars? Score = P(Yes)/(P(Yes)+P(No)).
B5: KuaiRec 300 test users x 200 videos (same subset as llm_sim.py). Stage 1: the LLM writes a short taste profile
    from 15 rewatched and 15 skipped videos. Stage 2: it judges each candidate from that profile only.
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SYSTEM = "You simulate a real shopper/user. Predict this person's behaviour, not your own taste."
COAT_URL = "https://www.cs.cornell.edu/~schnabts/mnar/coat.zip"


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def coat_prompts(data_dir):
    import glob
    if not glob.glob(os.path.join(data_dir, "**", "train.ascii"), recursive=True):
        os.makedirs(data_dir, exist_ok=True)
        z = os.path.join(data_dir, "coat.zip")
        urllib.request.urlretrieve(COAT_URL, z)
        zipfile.ZipFile(z).extractall(data_dir)
    g = lambda n: glob.glob(os.path.join(data_dir, "**", n), recursive=True)[0]
    tr, te = np.loadtxt(g("train.ascii")), np.loadtxt(g("test.ascii"))
    itf, usf = np.loadtxt(g("item_features.ascii")), np.loadtxt(g("user_features.ascii"))
    imap = [l.strip() for l in open(g("item_features_map.txt"))]
    umap = [l.strip() for l in open(g("user_features_map.txt"))]
    idesc = lambda i: ", ".join(imap[j].split(":")[1] if not imap[j].startswith("onfrontpage")
                                else ("featured on front page" if imap[j].endswith("yes") else "not featured")
                                for j in np.nonzero(itf[i])[0])
    prompts, pairs = [], []
    for u in range(tr.shape[0]):
        prof = "; ".join(umap[j].replace(":", ": ") for j in np.nonzero(usf[u])[0])
        rated = np.nonzero(tr[u] * (te[u] == 0))[0][:15]
        hist = "\n".join(f"- {idesc(i)}: {int(tr[u, i])} stars" for i in rated) or "- (none)"
        for i in np.nonzero(te[u])[0]:
            prompts.append(f"Shopper profile: {prof}.\nJackets this shopper chose to rate (1-5 stars):\n{hist}\n\n"
                           f"New jacket: {idesc(i)}.\n\nWould this shopper rate the new jacket 4 or 5 stars? Answer Yes or No.")
            pairs.append((u, int(i), float(te[u, i])))
    return prompts, pairs


def score_yesno(llm, tok, prompts, max_tokens=1):
    from vllm import SamplingParams
    texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True) for p in prompts]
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
    return p


def run_one(a):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.one, trust_remote_code=True)
    llm = LLM(model=a.one, dtype="half", tensor_parallel_size=2, max_model_len=4096, gpu_memory_utilization=0.9,
              max_num_seqs=128, enable_prefix_caching=True, enforce_eager=True, trust_remote_code=True, seed=0,
              quantization="awq" if "AWQ" in a.one else None)
    name = a.one.split("/")[-1]
    t0 = time.time()
    if a.task == "coat":
        prompts, pairs = coat_prompts(a.data_dir)
        p = score_yesno(llm, tok, prompts)
        np.savez_compressed(os.path.join(a.out, f"coat_{name}.npz"), P=p, pairs=np.array(pairs))
    else:  # agent: two-stage on KuaiRec subset
        meta = json.load(open(os.path.join(a.out, "agent_inputs.json"), encoding="utf-8"))
        ptxt = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content":
                f"Videos this user REWATCHED:\n{h['liked']}\n\nVideos this user SKIPPED:\n{h['skipped']}\n\n"
                "In at most 80 words, describe this user's short-video taste and viewing habits (topics, length, "
                "style) so that someone could predict which new videos they would rewatch."}],
                tokenize=False, add_generation_prompt=True) for h in meta["users"]]
        profs = [o.outputs[0].text.strip() for o in llm.generate(ptxt, SamplingParams(temperature=0.0, max_tokens=160))]
        prompts = [f"User profile: {profs[ui]}\n\nNew video: {c}\n\nWill this user watch the new video at least twice "
                   f"through? Answer Yes or No." for ui in range(len(profs)) for c in meta["cands"]]
        p = score_yesno(llm, tok, prompts)
        np.savez_compressed(os.path.join(a.out, f"agent_{name}.npz"), P=p.reshape(len(profs), -1))
        json.dump(profs[:20], open(os.path.join(a.out, f"agent_profiles_{name}.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
    log(f"{a.task} {name}: {time.time() - t0:.0f}s mean p={p.mean():.3f}")


def build_agent_inputs(a):
    import audit, llm_sim, pandas as pd
    a.quick = False
    d = audit.load(a)
    P = audit.locate(a.data_dir)
    cap = pd.read_csv(P["kuairec_caption_category.csv"], lineterminator="\n", on_bad_lines="skip")
    cap = cap[pd.to_numeric(cap.video_id, errors="coerce").notna()]
    daily = pd.read_csv(P["item_daily_features.csv"], usecols=["video_id", "video_duration"])
    desc = llm_sim.describe(cap, (daily.groupby("video_id").video_duration.median() / 1000.0).to_dict())
    tr = d.tr.sort_values("timestamp")
    lk = {u: g.values[-15:] for u, g in tr[tr.y > 0].groupby("user_id").video_id}
    sk = {u: g.values[-15:] for u, g in tr[tr.watch_ratio < 0.3].groupby("user_id").video_id}
    fmt = lambda vs: "\n".join(f"- {desc.get(int(v), '(no caption)')}" for v in vs) or "- (none)"
    users, items = d.su[d.llm_u], d.si[d.llm_i]
    json.dump({"users": [{"liked": fmt(lk.get(int(u), [])), "skipped": fmt(sk.get(int(u), []))} for u in users],
               "cands": [desc.get(int(v), "(no caption)") for v in items], "user_ids": users.tolist(),
               "item_ids": items.tolist()}, open(os.path.join(a.out, "agent_inputs.json"), "w", encoding="utf-8"),
              ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./kuairec_data")
    ap.add_argument("--out", default="./llm_b_out")
    ap.add_argument("--jobs", default="coat:Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--one", default=None)
    ap.add_argument("--task", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.one:
        return run_one(a)
    jobs = [j.split(":", 1) for j in a.jobs.split(",")]
    if any(t == "agent" for t, _ in jobs):
        build_agent_inputs(a)
    for t, m in jobs:
        dd = os.path.join(a.data_dir, "coat") if t == "coat" else a.data_dir
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", m, "--task", t, "--out", a.out,
                            "--data_dir", dd])
        log(f"{t} {m}: exit {r.returncode}")


if __name__ == "__main__":
    main()
