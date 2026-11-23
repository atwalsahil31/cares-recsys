#!/usr/bin/env python
"""Addendum F: MostPop recommender = number of liked (watch ratio >= 2) training interactions (timestamp < t80) per video;
cold variant: the 100 cold videos have no logs (count 0). Writes audit_out/recsys/mostpop_{warm,cold}.npy over the 200
LLM-subset videos (same for every user)."""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "audit_out")
T = np.load(os.path.join(ROOT, "var7", "llm_var_out", "truth.npz"))
items = T["items"]
big = pd.read_csv(os.path.join(HERE, "kr_local", "KuaiRec 2.0", "data", "big_matrix.csv"),
                  usecols=["video_id", "timestamp", "watch_ratio"]).dropna()
tr = big[big.timestamp < big.timestamp.quantile(0.8)]
cnt = tr[tr.watch_ratio >= 2].video_id.value_counts().reindex(items).fillna(0).values.astype(float)
cold = np.sort(np.random.default_rng(11).choice(items, 100, replace=False))
os.makedirs(os.path.join(ROOT, "recsys"), exist_ok=True)
np.save(os.path.join(ROOT, "recsys", "mostpop_warm.npy"), cnt)
np.save(os.path.join(ROOT, "recsys", "mostpop_cold.npy"), np.where(np.isin(items, cold), 0.0, cnt))
print("liked-count popularity over 200 videos: nonzero", (cnt > 0).sum(), "max", cnt.max())
