#!/usr/bin/env python
"""Addendum D: matched-data learning curve for the fine-tuned LLM simulator + natural-distribution calibration data.

Uses exactly the 8,000 balanced training examples of llm_ft.py (same deterministic sampling, same order); the subset of
size n is the FIRST n examples (nested subsets). The information-matched GBT (d_curve.py, local) is trained on the same
nested subsets with the same 10-video histories. Each adapter is scored on (a) the 300 test users x 200 videos subset and
(b) 100 dev users x the same 200 videos (natural positive rate), used only to fit Platt recalibration.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llm_ft  # noqa: E402
from llm_ft import MODEL, SYSTEM, PROMPT, log  # noqa: E402


def build(a):
    import audit, llm_sim, pandas as pd
    a.quick = False
    llm_ft.build(a)                                   # ft_train.json (8,000, fixed order), ft_eval.json, truth.npz
    d = audit.load(a)
    P = audit.locate(a.data_dir)
    cap = pd.read_csv(P["kuairec_caption_category.csv"], lineterminator="\n", on_bad_lines="skip")
    cap = cap[pd.to_numeric(cap.video_id, errors="coerce").notna()]
    daily = pd.read_csv(P["item_daily_features.csv"], usecols=["video_id", "video_duration"])
    desc = llm_sim.describe(cap, (daily.groupby("video_id").video_duration.median() / 1000.0).to_dict())
    fmt = lambda vs: "\n".join(f"- {desc.get(int(v), '(no caption)')}" for v in vs) or "- (none)"
    tr = d.tr.sort_values("timestamp")
    liked = {u: g.video_id.values for u, g in tr[tr.y > 0].groupby("user_id")}
    dev_u = np.sort(np.random.default_rng(9).choice(d.dev_idx, 100, replace=False))
    items = d.si[d.llm_i]
    devp = []
    for u in d.su[dev_u]:
        h = fmt(liked.get(int(u), np.array([]))[-10:])
        devp += [PROMPT.format(hist=h, cand=desc.get(int(v), "(no caption)")) for v in items]
    json.dump(devp, open(os.path.join(a.out, "ft_dev.json"), "w", encoding="utf-8"), ensure_ascii=False)
    np.savez_compressed(os.path.join(a.out, "truth_dev.npz"), Y=d.Y[np.ix_(dev_u, d.llm_i)], users=d.su[dev_u], items=items)
    log(f"dev prompts {len(devp)}, dev positive rate {np.nanmean(d.Y[np.ix_(dev_u, d.llm_i)]):.4f}")


def infer_hf(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    chat = lambda ps: [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                               tokenize=False, add_generation_prompt=True) for p in ps]
    sets = {"test": chat(json.load(open(os.path.join(a.out, "ft_eval.json"), encoding="utf-8"))),
            "dev": chat(json.load(open(os.path.join(a.out, "ft_dev.json"), encoding="utf-8")))}
    for n, sets_n in a.jobs:
        ad = os.path.join(a.adapters, f"lora_n{n}") if n != "8000ref" else a.ref_adapter
        for s in sets_n:
            fn = os.path.join(a.out, f"curve_n{n}_{s}.npz")
            if not os.path.exists(fn):
                t0 = time.time()
                p = llm_ft.hf_score(sets[s], ad)
                np.savez_compressed(fn, P=p.reshape(-1, 200).astype(np.float32))
                log(f"n={n} {s}: {time.time() - t0:.0f}s mean p={p.mean():.3f}")


def infer(a):
    if os.environ.get("FT_HF_INFER") == "1":
        return infer_hf(a)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = LLM(model=MODEL, dtype="half", tensor_parallel_size=2, max_model_len=4096, gpu_memory_utilization=0.88,
              max_num_seqs=128, enable_prefix_caching=True, enforce_eager=True, seed=0, enable_lora=True, max_lora_rank=16)
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    chat = lambda ps: [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                               tokenize=False, add_generation_prompt=True) for p in ps]
    sets = {"test": chat(json.load(open(os.path.join(a.out, "ft_eval.json"), encoding="utf-8"))),
            "dev": chat(json.load(open(os.path.join(a.out, "ft_dev.json"), encoding="utf-8")))}
    for k, (n, sets_n) in enumerate(a.jobs):
        ad = os.path.join(a.adapters, f"lora_n{n}") if n != "8000ref" else a.ref_adapter
        lora = LoRARequest(f"ft{n}", k + 1, ad)
        for s in sets_n:
            fn = os.path.join(a.out, f"curve_n{n}_{s}.npz")
            if os.path.exists(fn):
                continue
            t0 = time.time()
            outs = llm.generate(sets[s], sp, lora_request=lora)
            p = np.full(len(outs), 0.5)
            for j, o in enumerate(outs):
                py = pn = 0.0
                for _, v in (o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}).items():
                    t = (v.decoded_token or "").strip().lower()
                    py += np.exp(v.logprob) if t in ("yes", "y") else 0
                    pn += np.exp(v.logprob) if t in ("no", "n") else 0
                if py + pn > 0:
                    p[j] = py / (py + pn)
            np.savez_compressed(fn, P=p.reshape(-1, 200).astype(np.float32))
            log(f"n={n} {s}: {time.time() - t0:.0f}s mean p={p.mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./kuairec_data")
    ap.add_argument("--out", default="./llm_ft_out")
    ap.add_argument("--sizes", default="500,4000")
    ap.add_argument("--ref_adapter", default="")          # existing 8,000-example adapter -> dev predictions only
    ap.add_argument("--stage", default="all")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--p100", action="store_true")
    a = ap.parse_args()
    if a.p100:
        os.environ.update(FT_NOQUANT="1", FT_HF_INFER="1")
    os.makedirs(a.out, exist_ok=True)
    a.n_train = 8000
    if a.ref_adapter == "auto":                          # adapter from the attached B4 kernel output
        import glob
        g = glob.glob("/kaggle/input/**/lora_adapter/adapter_config.json", recursive=True)
        a.ref_adapter = os.path.dirname(g[0]) if g else ""
        log("reference adapter:", a.ref_adapter or "NOT FOUND")
    a.adapters = os.path.join(a.out, "adapters")
    if a.stage == "train":                               # one subset, separate process (frees GPU memory afterwards)
        rows = json.load(open(os.path.join(a.out, "ft_train.json"), encoding="utf-8"))[:a.n]
        sub = os.path.join(a.out, f"train_n{a.n}")
        os.makedirs(sub, exist_ok=True)
        json.dump(rows, open(os.path.join(sub, "ft_train.json"), "w", encoding="utf-8"), ensure_ascii=False)
        a.out = sub
        llm_ft.train(a)
        os.makedirs(a.adapters, exist_ok=True)
        os.replace(os.path.join(sub, "lora_adapter"), os.path.join(a.adapters, f"lora_n{a.n}"))
        return
    if a.stage == "infer":
        a.jobs = [(n, ["test", "dev"]) for n in a.sizes.split(",") if n] + ([("8000ref", ["dev"])] if a.ref_adapter else [])
        return infer(a)
    if not os.path.exists(os.path.join(a.out, "ft_dev.json")):
        build(a)
    for n in [int(x) for x in a.sizes.split(",") if x]:
        if not os.path.exists(os.path.join(a.adapters, f"lora_n{n}")):
            r = subprocess.run([sys.executable, __file__, "--stage", "train", "--n", str(n), "--out", a.out,
                                "--data_dir", a.data_dir, "--max_len", str(a.max_len)])
            log(f"train n={n}: exit {r.returncode}")
    if os.environ.get("FT_HF_INFER") != "1":
        subprocess.run("pip install -q vllm", shell=True)
    subprocess.run([sys.executable, __file__, "--stage", "infer", "--out", a.out, "--data_dir", a.data_dir,
                    "--sizes", a.sizes, "--ref_adapter", a.ref_adapter])


if __name__ == "__main__":
    main()
