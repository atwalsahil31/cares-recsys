#!/usr/bin/env python
"""Zero-shot LLM user simulators on the KuaiRec audit subset (H4 in PREREGISTRATION.md).

For each of 300 test users x 200 videos (identical subset to audit.py), the LLM sees the user's 20 most recent liked
videos from the logged window (caption + category) and is asked whether the user will watch the new video at least
twice through (= the ground-truth label, watch_ratio >= 2). Score = P(Yes) / (P(Yes) + P(No)) from next-token
log-probabilities. Each model runs in its own subprocess so GPU memory is fully released between models.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import pandas as pd

MODELS = ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "01-ai/Yi-1.5-9B-Chat", "internlm/internlm2_5-7b-chat"]
SYSTEM = "You simulate a real user of a Chinese short-video app. Predict this user's behaviour, not your own taste."
PROMPT = ("Short videos this user recently watched at least twice through (oldest first):\n{hist}\n\n"
          "New video: {cand}\n\nWill this user watch the new video at least twice through? Answer Yes or No.")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def describe(cap, dur):
    def txt(r):
        for k in ["caption", "manual_cover_text", "topic_tag"]:
            v = r.get(k)
            if isinstance(v, str) and v.strip() and v.strip() not in ("UNKNOWN", "[]"):
                return v.strip().replace("\n", " ")[:40]
        return "(no caption)"

    def cats(r):
        c = [str(r.get(k)) for k in ["first_level_category_name", "second_level_category_name"]]
        return "/".join(x for x in c if x and x not in ("UNKNOWN", "nan"))
    def length(v):
        s = dur.get(v)
        return f", {s:.0f}s" if s and s > 0 else ""
    return {int(r["video_id"]): f"{txt(r)} [{cats(r) or 'unknown category'}{length(int(r['video_id']))}]"
            for r in cap.to_dict("records")}


def build_prompts(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import audit
    a.quick = False
    d = audit.load(a)
    P = audit.locate(a.data_dir)
    cap = pd.read_csv(P["kuairec_caption_category.csv"], lineterminator="\n", on_bad_lines="skip")
    cap = cap[pd.to_numeric(cap.video_id, errors="coerce").notna()]
    daily = pd.read_csv(P["item_daily_features.csv"], usecols=["video_id", "video_duration"])
    dur = (daily.groupby("video_id").video_duration.median() / 1000.0).to_dict()   # ms -> s
    desc = describe(cap, dur)
    lk = d.tr[d.tr.y > 0].sort_values("timestamp")
    hist = {u: g.values[-a.hist:] for u, g in lk.groupby("user_id").video_id}
    users, items = d.su[d.llm_u], d.si[d.llm_i]
    prompts = []
    for u in users:
        h = "\n".join(f"- {desc.get(int(v), '(no caption)')}" for v in hist.get(int(u), [])) or "- (no history)"
        for v in items:
            prompts.append(PROMPT.format(hist=h, cand=desc.get(int(v), "(no caption)")))
    return users, items, prompts, d


def run_one(a):
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    meta = json.load(open(os.path.join(a.out, "prompts_meta.json")))
    prompts = json.load(open(os.path.join(a.out, "prompts.json")))
    tok = AutoTokenizer.from_pretrained(a.one, trust_remote_code=True)

    def chat(p):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return tok.apply_chat_template([{"role": "user", "content": SYSTEM + "\n\n" + p}], tokenize=False,
                                           add_generation_prompt=True)
    texts = [chat(p) for p in prompts]
    llm = LLM(model=a.one, dtype="half", tensor_parallel_size=a.tp, max_model_len=a.max_len,
              gpu_memory_utilization=0.88, max_num_seqs=128, enable_prefix_caching=True, enforce_eager=True,
              trust_remote_code=True, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    t0 = time.time()
    outs = llm.generate(texts, sp)
    py, pn, miss = np.zeros(len(outs)), np.zeros(len(outs)), 0
    for k, o in enumerate(outs):
        lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
        for _, v in lp.items():
            t = (v.decoded_token or "").strip().lower()
            if t in ("yes", "y"):
                py[k] += np.exp(v.logprob)
            elif t in ("no", "n"):
                pn[k] += np.exp(v.logprob)
        if py[k] + pn[k] == 0:
            miss += 1
    p = np.where(py + pn > 0, py / np.maximum(py + pn, 1e-12), 0.5)
    U, I = meta["n_users"], meta["n_items"]
    name = a.one.split("/")[-1]
    np.savez_compressed(os.path.join(a.out, f"llm_{name}.npz"), P=p.reshape(U, I).astype(np.float32),
                        mass=(py + pn).reshape(U, I).astype(np.float32))
    json.dump({"model": a.one, "seconds": time.time() - t0, "missing_yes_no": miss, "n": len(outs),
               "mean_p": float(p.mean()), "mean_yes_no_mass": float((py + pn).mean()),
               "example_prompt": texts[0][:3000]},
              open(os.path.join(a.out, f"llm_{name}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"{a.one}: done in {time.time() - t0:.0f}s, mean p={p.mean():.3f}, missing={miss}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./kuairec_data")
    ap.add_argument("--out", default="./llm_out")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--one", default=None)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=3072)
    ap.add_argument("--hist", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N prompts")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.one:
        return run_one(a)
    users, items, prompts, d = build_prompts(a)
    if a.limit:
        prompts = prompts[:a.limit]
    json.dump(prompts, open(os.path.join(a.out, "prompts.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"n_users": len(users) if not a.limit else 1, "n_items": len(items) if not a.limit else a.limit,
               "users": users.tolist(), "items": items.tolist()}, open(os.path.join(a.out, "prompts_meta.json"), "w"))
    np.savez_compressed(os.path.join(a.out, "truth.npz"), Y=d.Y[np.ix_(d.llm_u, d.llm_i)],
                        WR=d.WR[np.ix_(d.llm_u, d.llm_i)], users=users, items=items)
    log(f"{len(prompts)} prompts; example:\n{prompts[0][:800]}")
    for m in a.models.split(","):
        if os.path.exists(os.path.join(a.out, f"llm_{m.split('/')[-1]}.npz")):
            continue
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", m, "--out", a.out, "--tp", str(a.tp),
                            "--max_len", str(a.max_len), "--data_dir", a.data_dir])
        log(f"{m}: exit {r.returncode}")


if __name__ == "__main__":
    main()
