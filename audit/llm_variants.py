#!/usr/bin/env python
"""Pre-specified robustness run for the LLM user simulators (A3), defined BEFORE seeing its results.

Base run (llm_sim.py): zero-shot, yes/no "watch at least twice", 20 liked videos as history -> AUC ~chance.
Reviewer objections addressed here (fixed in advance, no further variants will be added):
  enjoy   : same history, asks "would this user enjoy it" (taste, not rewatch habit)
  prob    : same history, asks for a 0-100 likelihood (no yes/no format bias)
  fewshot : history shows 15 rewatched AND 15 skipped (watch ratio < 0.3) videos, asks rewatch yes/no
  base    : original prompt (needed for the larger model)
Models: Qwen2.5-7B-Instruct (all 300 users) and Qwen2.5-32B-Instruct-AWQ (first 100 users; scale check).
Labels evaluated afterwards: watch_ratio >= 2 (primary) and >= 1 (gentler). Same user/video subset as llm_sim.py.
"""
import argparse, json, os, re, subprocess, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_sim import SYSTEM, describe, log  # noqa: E402

Q_REWATCH = "Will this user watch the new video at least twice through? Answer Yes or No."
TEMPL = {
    "base": "Short videos this user recently watched at least twice through (oldest first):\n{liked}\n\nNew video: {cand}\n\n" + Q_REWATCH,
    # platform statistics (information a trained simulator learns from the logs); computed from training logs only
    "stats": "Short videos this user recently watched at least twice through (oldest first):\n{liked}\n\n"
             "This user watched {urate}% of the videos they were shown at least twice through.\n"
             "New video: {cand}\nAcross all viewers on the app, {irate} of plays of this video were watched at least twice through.\n\n" + Q_REWATCH,
    "enjoy": "Short videos this user recently watched at least twice through (oldest first):\n{liked}\n\nNew video: {cand}\n\n"
             "Would this user enjoy the new video? Answer Yes or No.",
    "prob": "Short videos this user recently watched at least twice through (oldest first):\n{liked}\n\nNew video: {cand}\n\n"
            "How likely is it (0-100) that this user watches the new video at least twice through? Answer with a number only.",
    "fewshot": "Videos this user REWATCHED (watched at least twice through):\n{liked}\n\n"
               "Videos this user SKIPPED (watched less than a third):\n{skipped}\n\nNew video: {cand}\n\n" + Q_REWATCH,
}


def build(a):
    import audit
    a.quick = False
    d = audit.load(a)
    P = audit.locate(a.data_dir)
    cap = pd.read_csv(P["kuairec_caption_category.csv"], lineterminator="\n", on_bad_lines="skip")
    cap = cap[pd.to_numeric(cap.video_id, errors="coerce").notna()]
    daily = pd.read_csv(P["item_daily_features.csv"], usecols=["video_id", "video_duration"])
    desc = describe(cap, (daily.groupby("video_id").video_duration.median() / 1000.0).to_dict())
    tr = d.tr.sort_values("timestamp")
    liked20 = {u: g.values[-20:] for u, g in tr[tr.y > 0].groupby("user_id").video_id}
    urate = (tr.groupby("user_id").y.mean() * 100).round(0).astype(int).to_dict()
    ist = tr.groupby("video_id").y.agg(["sum", "count"])
    gm = float(tr.y.mean())
    irate = (((ist["sum"] + 20 * gm) / (ist["count"] + 20)) * 100).round(0).astype(int).astype(str).add("%").to_dict()
    liked15 = {u: g.values[-15:] for u, g in tr[tr.y > 0].groupby("user_id").video_id}
    skipped15 = {u: g.values[-15:] for u, g in tr[tr.watch_ratio < 0.3].groupby("user_id").video_id}
    users_all, items = d.su[d.llm_u], d.si[d.llm_i]
    fmt = lambda vs: "\n".join(f"- {desc.get(int(v), '(no caption)')}" for v in vs) or "- (none)"
    for v in a.variants.split(","):
        for n in sorted({int(x) for x in a.n_users.split(",")}):
            users = users_all[:n]
            pr = []
            for u in users:
                L20, L15, S15 = fmt(liked20.get(int(u), [])), fmt(liked15.get(int(u), [])), fmt(skipped15.get(int(u), []))
                for it in items:
                    c = desc.get(int(it), "(no caption)")
                    pr.append(TEMPL[v].format(liked=L15 if v == "fewshot" else L20, skipped=S15, cand=c,
                                              urate=urate.get(int(u), round(gm * 100)),
                                              irate=irate.get(int(it), "an unknown share")))
            json.dump(pr, open(os.path.join(a.out, f"prompts_{v}_{n}.json"), "w", encoding="utf-8"), ensure_ascii=False)
            log(f"variant {v}, {n} users: {len(pr)} prompts; example tail:\n{pr[0][-400:]}")
    sub = np.ix_(d.llm_u, d.llm_i)
    np.savez_compressed(os.path.join(a.out, "truth.npz"), Y=d.Y[sub], WR=d.WR[sub], users=users_all, items=items)


def run_one(a):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    prompts = json.load(open(os.path.join(a.out, f"prompts_{a.variant}_{a.n}.json"), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(a.one, trust_remote_code=True)
    texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True) for p in prompts]
    llm = LLM(model=a.one, dtype="half", tensor_parallel_size=2, max_model_len=4096, gpu_memory_utilization=0.9,
              max_num_seqs=128, enable_prefix_caching=True, enforce_eager=True, trust_remote_code=True, seed=0,
              quantization="awq" if "AWQ" in a.one else None)
    t0 = time.time()
    if a.variant == "prob":
        outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=4))
        vals = []
        for o in outs:
            m = re.search(r"\d+", o.outputs[0].text)
            vals.append(min(100, int(m.group())) / 100 if m else np.nan)
        p = np.array(vals, dtype=float)
        miss = int(np.isnan(p).sum())
        p = np.where(np.isnan(p), np.nanmedian(p), p)
    else:
        outs = llm.generate(texts, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20))
        py, pn = np.zeros(len(outs)), np.zeros(len(outs))
        for k, o in enumerate(outs):
            for _, v in (o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}).items():
                t = (v.decoded_token or "").strip().lower()
                if t in ("yes", "y"):
                    py[k] += np.exp(v.logprob)
                elif t in ("no", "n"):
                    pn[k] += np.exp(v.logprob)
        miss = int(((py + pn) == 0).sum())
        p = np.where(py + pn > 0, py / np.maximum(py + pn, 1e-12), 0.5)
    name = f"{a.one.split('/')[-1]}_{a.variant}_{a.n}"
    np.savez_compressed(os.path.join(a.out, f"var_{name}.npz"), P=p.reshape(a.n, -1).astype(np.float32))
    json.dump({"model": a.one, "variant": a.variant, "n_users": a.n, "seconds": time.time() - t0, "missing": miss,
               "mean_p": float(p.mean()), "frac_gt_half": float((p > 0.5).mean()), "example": texts[0][-1500:]},
              open(os.path.join(a.out, f"var_{name}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"{name}: {time.time() - t0:.0f}s, mean p={p.mean():.3f}, missing={miss}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./kuairec_data")
    ap.add_argument("--out", default="./llm_var_out")
    ap.add_argument("--jobs", default="Qwen/Qwen2.5-7B-Instruct:enjoy:300,Qwen/Qwen2.5-7B-Instruct:prob:300,"
                                      "Qwen/Qwen2.5-7B-Instruct:fewshot:300")
    ap.add_argument("--one", default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.one:
        return run_one(a)
    jobs = [j.rsplit(":", 2) for j in a.jobs.split(",")]
    a.variants = ",".join(sorted({v for _, v, _ in jobs}))
    a.n_users = ",".join(sorted({n for _, _, n in jobs}))
    build(a)
    for m, v, n in jobs:
        if os.path.exists(os.path.join(a.out, f"var_{m.split('/')[-1]}_{v}_{n}.npz")):
            continue
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", m, "--variant", v, "--n", n,
                            "--out", a.out, "--data_dir", a.data_dir])
        log(f"{m} {v} {n}: exit {r.returncode}")


if __name__ == "__main__":
    main()
