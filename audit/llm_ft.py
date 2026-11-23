#!/usr/bin/env python
"""Addendum B4: fine-tuned LLM user simulator.

Qwen2.5-7B-Instruct + LoRA (QLoRA, 4-bit) trained on KuaiRec big-matrix logs only. Each training example: the user's 10
most recent rewatched videos BEFORE the interaction's timestamp (no look-ahead), the candidate video, label = watch
ratio >= 2 (answer "Yes"/"No"); balanced sample. Evaluated on the 300 test users x 200 videos ground-truth subset
(identical to llm_sim.py) with the same 10-video prompt, together with the zero-shot model in that same format, so the
effect of fine-tuning is isolated. Ground-truth pairs never occur in the logs (verified: big matrix has no rows on
small-matrix users x small-matrix videos).
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODEL = os.environ.get("FT_MODEL", "Qwen/Qwen2.5-3B-Instruct")   # 7B does not fit QLoRA training on one 16 GB T4
SYSTEM = "You simulate a real user of a Chinese short-video app. Predict this user's behaviour, not your own taste."
PROMPT = ("Short videos this user recently watched at least twice through (oldest first):\n{hist}\n\n"
          "New video: {cand}\n\nWill this user watch the new video at least twice through? Answer Yes or No.")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def build(a):
    import audit, llm_sim, pandas as pd
    a.quick = False
    d = audit.load(a)
    P = audit.locate(a.data_dir)
    cap = pd.read_csv(P["kuairec_caption_category.csv"], lineterminator="\n", on_bad_lines="skip")
    cap = cap[pd.to_numeric(cap.video_id, errors="coerce").notna()]
    daily = pd.read_csv(P["item_daily_features.csv"], usecols=["video_id", "video_duration"])
    desc = llm_sim.describe(cap, (daily.groupby("video_id").video_duration.median() / 1000.0).to_dict())
    fmt = lambda vs: "\n".join(f"- {desc.get(int(v), '(no caption)')}" for v in vs) or "- (none)"
    tr = d.tr.sort_values("timestamp")
    liked = {u: (g.timestamp.values, g.video_id.values) for u, g in tr[tr.y > 0].groupby("user_id")}
    rng = np.random.default_rng(0)
    late = tr[tr.timestamp >= tr.timestamp.quantile(0.5)]
    pos, neg = late[late.y > 0], late[late.y == 0]
    ex = pd.concat([pos.sample(a.n_train // 2, random_state=0), neg.sample(a.n_train // 2, random_state=1)]).sample(frac=1, random_state=2)
    train = []
    for u, v, ts, y in zip(ex.user_id.values, ex.video_id.values, ex.timestamp.values, ex.y.values):
        t_, it = liked.get(u, (np.array([]), np.array([])))
        h = it[t_ < ts][-10:]
        train.append({"prompt": PROMPT.format(hist=fmt(h), cand=desc.get(int(v), "(no caption)")),
                      "answer": "Yes" if y > 0 else "No"})
    users, items = d.su[d.llm_u], d.si[d.llm_i]
    evalp = []
    for u in users:
        t_, it = liked.get(int(u), (np.array([]), np.array([])))
        h = fmt(it[-10:])
        evalp += [PROMPT.format(hist=h, cand=desc.get(int(v), "(no caption)")) for v in items]
    json.dump(train, open(os.path.join(a.out, "ft_train.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(evalp, open(os.path.join(a.out, "ft_eval.json"), "w", encoding="utf-8"), ensure_ascii=False)
    np.savez_compressed(os.path.join(a.out, "truth.npz"), Y=d.Y[np.ix_(d.llm_u, d.llm_i)], users=users, items=items)
    log(f"train examples {len(train)} (pos rate {np.mean([t['answer'] == 'Yes' for t in train]):.2f}), eval {len(evalp)}")


def train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = json.load(open(os.path.join(a.out, "ft_train.json"), encoding="utf-8"))

    def enc(r):
        prompt = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}],
                                         tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"][-(a.max_len - 4):]
        a_ids = tok(r["answer"], add_special_tokens=False)["input_ids"] + [tok.convert_tokens_to_ids("<|im_end|>")]
        return {"input_ids": p_ids + a_ids, "attention_mask": [1] * (len(p_ids) + len(a_ids)),
                "labels": [-100] * len(p_ids) + a_ids}
    ds = Dataset.from_list(rows).map(enc, remove_columns=["prompt", "answer"])

    def collate(b):
        n = max(len(x["input_ids"]) for x in b)
        pad = tok.pad_token_id or tok.eos_token_id
        return {k: torch.tensor([x[k] + [v] * (n - len(x[k])) for x in b]) for k, v in
                [("input_ids", pad), ("attention_mask", 0), ("labels", -100)]}
    if os.environ.get("FT_NOQUANT") == "1":            # P100 path: fp16 base + LoRA, no bitsandbytes
        model = AutoModelForCausalLM.from_pretrained(MODEL, device_map={"": 0}, torch_dtype=torch.float16)
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL, device_map={"": 0}, torch_dtype=torch.float16,
                                                     quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                                            bnb_4bit_compute_dtype=torch.float16))
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    if os.environ.get("FT_NOQUANT") == "1":
        for p_ in model.parameters():
            if p_.requires_grad:
                p_.data = p_.data.float()
    model.config.use_cache = False
    args = TrainingArguments(output_dir="/tmp/ft_ckpt", per_device_train_batch_size=1, gradient_accumulation_steps=16,
                             num_train_epochs=1, learning_rate=1e-4, lr_scheduler_type="cosine", warmup_ratio=0.03,
                             logging_steps=20, save_strategy="no", fp16=True, report_to=[], seed=0)
    Trainer(model=model, args=args, train_dataset=ds, data_collator=collate).train()
    model.save_pretrained(os.path.join(a.out, "lora_adapter"))
    tok.save_pretrained(os.path.join(a.out, "lora_adapter"))
    log("adapter saved")


def hf_score(texts, adapter=None, bs=16):
    """P(Yes)/(P(Yes)+P(No)) for the first generated token, with transformers (+ optional LoRA adapter)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map={"": 0}, torch_dtype=torch.float16)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    yes = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", " Yes", "yes", " yes"]})
    no = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["No", " No", "no", " no"]})
    order = np.argsort([len(t) for t in texts])            # length-sorted batches
    out = np.full(len(texts), 0.5)
    with torch.no_grad():
        for k in range(0, len(texts), bs):
            idx = order[k:k + bs]
            enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(0)
            lp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), -1)
            py, pn = lp[:, yes].exp().sum(1), lp[:, no].exp().sum(1)
            out[idx] = (py / (py + pn)).cpu().numpy()
            if k % (bs * 200) == 0:
                log(f"  scored {k}/{len(texts)}")
    del model
    torch.cuda.empty_cache()
    return out


def infer(a):
    if os.environ.get("FT_HF_INFER") == "1":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL)
        prompts = json.load(open(os.path.join(a.out, "ft_eval.json"), encoding="utf-8"))
        texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                         tokenize=False, add_generation_prompt=True) for p in prompts]
        Y = np.load(os.path.join(a.out, "truth.npz"))["Y"]
        from sklearn.metrics import roc_auc_score
        for tag, ad in [("finetuned", os.path.join(a.out, "lora_adapter"))] + ([] if os.environ.get("FT_SKIP_ZS") == "1" else [("zeroshot_10hist", None)]):
            P = hf_score(texts, ad).reshape(Y.shape)
            np.savez_compressed(os.path.join(a.out, f"ft_{tag}.npz"), P=P.astype(np.float32))
            o = ~np.isnan(Y)
            log(f"{tag}: AUC={roc_auc_score(Y[o], P[o]):.3f} mean p={P.mean():.3f}")
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained(MODEL)
    prompts = json.load(open(os.path.join(a.out, "ft_eval.json"), encoding="utf-8"))
    texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True) for p in prompts]
    llm = LLM(model=MODEL, dtype="half", tensor_parallel_size=2, max_model_len=4096, gpu_memory_utilization=0.88,
              max_num_seqs=128, enable_prefix_caching=True, enforce_eager=True, seed=0, enable_lora=True, max_lora_rank=16)
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    Y = np.load(os.path.join(a.out, "truth.npz"))["Y"]
    for tag, lora in [("zeroshot_10hist", None), ("finetuned", LoRARequest("ft", 1, os.path.join(a.out, "lora_adapter")))]:
        outs = llm.generate(texts, sp, lora_request=lora)
        p = np.full(len(outs), 0.5)
        for k, o in enumerate(outs):
            py = pn = 0.0
            for _, v in (o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}).items():
                t = (v.decoded_token or "").strip().lower()
                py += np.exp(v.logprob) if t in ("yes", "y") else 0
                pn += np.exp(v.logprob) if t in ("no", "n") else 0
            if py + pn > 0:
                p[k] = py / (py + pn)
        P = p.reshape(Y.shape)
        np.savez_compressed(os.path.join(a.out, f"ft_{tag}.npz"), P=P.astype(np.float32))
        from sklearn.metrics import roc_auc_score
        o = ~np.isnan(Y)
        log(f"{tag}: AUC={roc_auc_score(Y[o], P[o]):.3f} mean p={P.mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./kuairec_data")
    ap.add_argument("--out", default="./llm_ft_out")
    ap.add_argument("--stage", default="all")
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--cold_items", type=int, default=0)
    ap.add_argument("--p100", action="store_true")
    ap.add_argument("--skip_zs", action="store_true")   # cold-start variant: candidate videos removed from all logs
    a = ap.parse_args()
    if a.p100:                                             # no bitsandbytes / vLLM (both need newer GPUs than P100)
        os.environ.update(FT_NOQUANT="1", FT_HF_INFER="1")
    if a.skip_zs:
        os.environ["FT_SKIP_ZS"] = "1"
    os.makedirs(a.out, exist_ok=True)
    if a.stage in ("build", "all") and not os.path.exists(os.path.join(a.out, "ft_eval.json")):
        build(a)
    if a.stage in ("train", "all") and not os.path.exists(os.path.join(a.out, "lora_adapter")):
        r = subprocess.run([sys.executable, __file__, "--stage", "train", "--out", a.out, "--data_dir", a.data_dir,
                            "--max_len", str(a.max_len)]) if a.stage == "all" else None
        if a.stage == "train":
            train(a)
    if a.stage == "all":
        if os.environ.get("FT_HF_INFER") != "1":
            subprocess.run("pip install -q vllm", shell=True)
        subprocess.run([sys.executable, __file__, "--stage", "infer", "--out", a.out, "--data_dir", a.data_dir])
    if a.stage == "infer":
        infer(a)


if __name__ == "__main__":
    main()
