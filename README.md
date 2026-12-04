# Recommender-simulator research: decision-validity audit + CARES

Two related lines of work on user simulators for recommender systems, from M.Tech research at Jaypee University of
Information Technology (JUIT), Waknaghat.

## 1. Auditing LLM and trained user simulators (`audit/`, `audit_out/`)

*Auditing LLM and Trained User Simulators for Recommender Selection Against Ground Truth* (Sahil Atwal, Aman Sharma),
accepted at IICTDS.

User simulators, learned from logs or built by prompting LLMs, are increasingly used to decide which recommender to
deploy. The audit tests those decisions against observed responses on user–item pairs excluded from training, using
the nearly fully observed KuaiRec matrix, with KuaiRand, Coat and MIND as boundary cases.

| Finding (KuaiRec, 300 test users × 200 videos) | Result |
|---|---|
| Zero-shot open LLMs (Qwen2.5 3B–32B, Yi-1.5-9B, InternLM2.5-7B) predicting held-out responses | AUC 0.39–0.60 |
| Trained simulators (MF, DeepFM, two-tower) on the same pairs | AUC 0.81–0.85 |
| Feature-matched GBDT given only the LLM prompt's information | AUC 0.81 |
| Zero-shot LLMs ranking a menu of 22 recommenders | Kendall τ −0.60 to −0.09; regret 0.09–0.13 |
| Trained simulators and a LoRA-fine-tuned Qwen2.5-3B (8,000 logged interactions) | τ 0.86–0.91; regret ≤ 0.04 |
| New (cold) videos | ID-based simulators lose decision validity; a content model trained on behaviour keeps it |

Trained simulators choose well but misestimate the engagement of what they select. On Coat and MIND there is no
clear gap between LLMs and the trained baselines.

| Path | What it is |
|---|---|
| `audit/PREREGISTRATION.md` | Pre-registered splits, hypotheses and models, with dated addenda |
| `audit/audit.py` | Trained simulators (MF, DeepFM, two-tower; ensembles, MC dropout), calibration, selection, conformal |
| `audit/llm_sim.py`, `llm_variants.py`, `llm_ft.py`, `llm_coat_agent.py`, `llm_mind.py` | LLM simulators: zero-shot, prompt variants, LoRA fine-tuning, agent |
| `audit/recsys_baselines.py`, `mostpop.py` | BPR-MF, LightGCN, SASRec and MostPop recommenders |
| `audit/*_analysis.py`, `ppi_ope.py`, `protocol_checks.py` | Analyses behind each table, automated leakage checks |
| `audit_out/` | Summary results (JSON/MD/CSV) |
| `paper_b/` | Earlier long-form paper source |

Prediction arrays (`*.npz`), LoRA weights and prompt dumps are not tracked because of their size.
`audit/make_audit_kernel.py` packs scripts into Kaggle kernels; all GPU experiments ran on Kaggle.

## 2. CARES (`cares.py`, `paper/`)

A causal world model plus an RL policy, evaluated in a learned sandbox, an external simulator and on KuaiRec real
counterfactuals (Amazon Beauty, MovieLens-1M, KuaiRec). Baselines: Pop, BPR, LightGCN, SASRec, MMR, DPP, calibration,
SlateQ and a DORL-style policy. `make_kernel.py` builds Kaggle kernels; outputs go to `cares_out/` (not tracked).

## Data (not included)

Download each dataset from its original source under its own license:
[KuaiRec](https://kuairec.com/), [KuaiRand](https://kuairand.com/),
[Coat](https://www.cs.cornell.edu/~schnabts/mnar/), [MIND](https://msnews.github.io/),
[Amazon Beauty](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html) and
[MovieLens-1M](https://grouplens.org/datasets/movielens/1m/).

## License

Code: MIT, see [LICENSE](LICENSE). Datasets keep their original licenses.
