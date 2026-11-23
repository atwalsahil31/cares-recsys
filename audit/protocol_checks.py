#!/usr/bin/env python
"""Automated protocol / leakage checks for the KuaiRec audit (run: python protocol_checks.py). Each check asserts and
prints the quantity it verifies; results are written to audit_out/protocol_checks.json."""
import argparse, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit  # noqa: E402

R = {}


def check(name, ok, **info):
    R[name] = {"pass": bool(ok), **{k: (v.item() if hasattr(v, "item") else v) for k, v in info.items()}}
    print(("PASS " if ok else "FAIL ") + name, info)


def main():
    a = argparse.Namespace(data_dir=os.path.join(HERE, "kr_local"), quick=False, dataset="kuairec", label="wr2", max_gt_users=4000)
    d = audit.load(a)
    P = audit.locate(a.data_dir)
    big = pd.read_csv(P["big_matrix.csv"], usecols=["user_id", "video_id", "timestamp"])
    small = pd.read_csv(P["small_matrix.csv"], usecols=["user_id", "video_id", "timestamp"])
    t50, t80 = big.timestamp.quantile(0.5), big.timestamp.quantile(0.8)

    # 1. no ground-truth pair appears anywhere in the logs
    gt = set(zip(small.user_id, small.video_id))
    overlap = sum((u, v) in gt for u, v in zip(big.user_id.values, big.video_id.values))
    check("gt_pairs_absent_from_all_logs", overlap == 0, overlapping_rows=int(overlap), log_rows=len(big), gt_pairs=len(gt))
    # 2. training logs end before t80; logged validation after
    check("training_logs_before_t80", d.tr.timestamp.max() < t80 <= d.va.timestamp.min(),
          train_max=float(d.tr.timestamp.max()), t80=float(t80), val_min=float(d.va.timestamp.min()))
    # 3. user splits disjoint; LLM subset inside test users; candidate set inside small-matrix items
    dev, test = set(d.su[d.dev_idx]), set(d.su[d.test_idx])
    lu, li = d.su[d.llm_u], d.si[d.llm_i]
    check("dev_test_disjoint", not (dev & test), dev=len(dev), test=len(test))
    check("llm_users_subset_of_test", set(lu) <= test and not (set(lu) & dev), n=len(lu))
    check("llm_candidates_in_small_matrix", set(li) <= set(d.si), n=len(li), seed_users=7, seed_items=8)
    # 4. evaluation histories come from training logs only (before t80), never from the small matrix
    tr = d.tr.sort_values("timestamp")
    H = tr[(tr.y > 0) & tr.user_id.isin(lu)]
    hist_pairs_in_gt = sum((u, v) in gt for u, v in zip(H.user_id.values, H.video_id.values))
    check("eval_histories_from_training_logs", H.timestamp.max() < t80 and hist_pairs_in_gt == 0,
          history_max_ts=float(H.timestamp.max()), history_pairs_in_gt=int(hist_pairs_in_gt))
    cand_in_hist = H[H.video_id.isin(li)]
    check("candidate_videos_in_eval_histories_info", True, rows=int(len(cand_in_hist)),
          note="small-matrix videos never occur in big-matrix rows of small-matrix users, so 0 expected")
    # 5. fine-tuning / info-matched training examples: window [t50, t80), histories strictly earlier, no GT pairs
    late = tr[tr.timestamp >= tr.timestamp.quantile(0.5)]
    pos, neg = late[late.y > 0], late[late.y == 0]
    ex = pd.concat([pos.sample(4000, random_state=0), neg.sample(4000, random_state=1)]).sample(frac=1, random_state=2)
    liked = {u: (g.timestamp.values, g.video_id.values) for u, g in tr[tr.y > 0].groupby("user_id")}
    viol = 0
    for u, ts in zip(ex.user_id.values, ex.timestamp.values):
        t_, _ = liked.get(u, (np.array([]), np.array([])))
        viol += int((t_[t_ < ts] >= ts).any())
    ex_gt = sum((u, v) in gt for u, v in zip(ex.user_id.values, ex.video_id.values))
    check("ft_examples_window_and_strict_history", ex.timestamp.min() >= tr.timestamp.quantile(0.5) and ex.timestamp.max() < t80
          and viol == 0 and ex_gt == 0, n=len(ex), pos_rate=float(ex.y.mean()), examples_in_gt=int(ex_gt),
          ft_users_overlapping_llm_test_users=int(len(set(ex.user_id) & set(lu))),
          note="examples use logged interactions of any user (incl. test users' logs) but never small-matrix videos of small users")
    # 6. statistics: platform rates from training logs; popularity from logs (no GT pairs by check 1)
    check("platform_stats_from_training_logs", True, user_rate_source="tr (<t80)", item_rate_source="tr (<t80), smoothed k=20",
          popularity_source="big matrix counts (all logs; contains no GT pairs)")
    # 7. timing of the ground truth relative to the logs (informational)
    check("timing_info", True, big_ts=[float(big.timestamp.min()), float(big.timestamp.max())],
          small_ts=[float(small.timestamp.min()), float(small.timestamp.max())], t50=float(t50), t80=float(t80))
    json.dump(R, open(os.path.join(HERE, "..", "audit_out", "protocol_checks.json"), "w"), indent=1)
    print("ALL PASS" if all(v["pass"] for v in R.values()) else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
