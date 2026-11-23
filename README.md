# Recommender-simulator research (CARES + simulator audit)

Two related lines of work on simulators for recommender systems.

## 1. CARES (`cares.py`, `paper/`)
Causal world model + RL policy evaluated in a learned sandbox, an external simulator and on KuaiRec real counterfactuals
(Beauty, ML-1M, KuaiRec). Baselines: Pop, BPR, LightGCN, SASRec, MMR, DPP, calibration, SlateQ, DORL-style.
`make_kernel.py` builds Kaggle kernels; outputs go to `cares_out/` (not tracked).

## 2. Audit of recommender simulators (`audit/`, `audit_out/`, `paper_b/`)
Do trained and LLM-based user simulators give *decision-valid* answers? Ground truth from fully observed / randomly exposed
data (KuaiRec small matrix, KuaiRand-Pure random log, Coat, MIND). Pre-registration and addenda: `audit/PREREGISTRATION.md`.

- `audit/audit.py` trained simulators (MF, DeepFM, two-tower; ensembles, MC dropout), calibration, selection, conformal
- `audit/llm_sim.py`, `llm_variants.py`, `llm_ft.py`, `llm_coat_agent.py`, `llm_mind.py` LLM simulators (zero-shot, prompt variants, LoRA fine-tune, agent)
- `audit/*_analysis.py`, `ppi_ope.py`, `protocol_checks.py` analyses behind each paper table
- `audit_out/` summary results (JSON/MD/CSV). Prediction arrays (`*.npz`), LoRA weights and prompt dumps are not tracked (size)
- `paper_b/` paper source (ACM sigconf)

## Data (not included)
KuaiRec, KuaiRand-Pure, Coat, MIND, Amazon Beauty, MovieLens-1M: download from the original sources under their licenses.
