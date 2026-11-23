# Pessimistic / uncertainty-penalized model-based offline RL for recommender systems: novelty check for CARES-P

Search date: 2026-11-20. Primary full texts read: DORL (arXiv 2307.04571), DARLR (arXiv 2505.07257), ROLeR (arXiv 2407.13163v2 HTML), R3S (arXiv 2506.22112 HTML). Other items were checked only at abstract or search-snippet level, and are marked where that matters.

CARES-P, as specified: an RL slate recommender trained inside a bootstrap ensemble of learned user world models (interest-transition model plus engagement model). The reward is penalized by ensemble disagreement: the std of predicted slate engagement plus the std of the predicted next interest state. One ensemble member is held out and never trained against. The penalty strength is chosen by evaluating candidate policies on that held-out member, subject to an offline accuracy guardrail. The target is transfer of long-term diversity and interest-health gains to independent environments and real data.

## Q1. MOPO/MOReL/COMBO-style pessimism in recommendation (DORL, CIRS, ROLeR, DARLR, R3S, others): what they penalize, how they pick the penalty, how they evaluate

### Takeaway
An ensemble-uncertainty reward penalty in a model-based offline RL recommender is well established. DORL (SIGIR 2023) is the canonical version, and it already uses a K-member ensemble penalty (max predicted Gaussian variance), with a MOPO baseline. Every follow-up in this line (ROLeR, DARLR, R3S) penalizes reward uncertainty only. None penalizes uncertainty in the *state or interest transition*. All of them tune penalty coefficients by grid search with no validation scheme described, and DORL's paper indicates the grid search ran on the evaluation environments themselves. All of them evaluate on the same KuaiRec/KuaiRand/Coat/Yahoo simulators with a category-repeat quit rule.

### Cited Findings
**DORL**: Gao, Huang, Chen, Zhang, Li, Jiang, Wang, "Alleviating Matthew Effect of Offline Reinforcement Learning in Interactive Recommendation", SIGIR 2023, pp. 238-248, Best Paper Honorable Mention. Sources: [arXiv](https://arxiv.org/abs/2307.04571), [researchr](https://researchr.org/publication/GaoHCZLJW0023/bibliographies), [USTC page](https://data-science.ustc.edu.cn/_upload/tpl/15/04/5380/template5380/publication/sigir23-alleviating-matthew.html), [code](https://github.com/chongminggao/DORL-codes).
- Argument: the conservatism used against value overestimation in offline RL is what amplifies the Matthew effect (popularity bias) — [arXiv HTML](https://arxiv.org/html/2307.04571v1).
- Penalty: modified reward = fitted reward minus λ1·P_U plus λ2·P_E (Eq. 9). P_U = max over k of σ²_θk, the largest *predicted aleatoric variance* among K Gaussian-probabilistic DeepFM reward models. The fitted reward is the ensemble mean. The paper describes P_U as capturing both the epistemic uncertainty (via the ensemble) and the aleatoric uncertainty. P_E is an entropy term over the logging policy's behavior in the user's last k items, which relaxes pessimism in high-entropy states — [DORL PDF](https://arxiv.org/pdf/2307.04571).
- The penalty covers the reward model only. The "state tracker" is a simple average layer and is not part of any uncertainty penalty — [DORL PDF](https://arxiv.org/pdf/2307.04571).
- Penalty selection: "We use the grid search technique on the key parameters to tune all methods in the two environments." λ1 and λ2 are each searched over {0.001 … 100}. Reported values are λ1=0.01, λ2=0.05 on KuaiRand and λ1=0.05, λ2=5 on KuaiRec. The same paper states that the evaluation environments "are not available in the training stage", yet the tuning sentence says tuning happened "in the two environments" — [DORL PDF](https://arxiv.org/pdf/2307.04571).
- Evaluation: KuaiRec has a fully observed 1,411x3,327 matrix used as ground truth. KuaiRand-Pure has a completed matrix built from random exposures. Quit rule M=0, N=4 (a session ends if a category repeats within 4 rounds), a 30-round cap, 100 trajectories per epoch over 200 epochs. Metrics: R_tra (cumulative reward), R_each, Length, and MCD (majority category domination). Baselines: ε-greedy, UCB, SQN, BCQ, CQL, CRR, MBPO, IPS, MOPO — [DORL PDF](https://arxiv.org/pdf/2307.04571).

**CIRS**: Gao et al., "CIRS: Bursting Filter Bubbles by Counterfactual Interactive Recommender System", ACM TOIS (DOI 10.1145/3594871; DBLP lists it under 2024, arXiv 2204.01266). It learns a causal user model with an overexposure/satisfaction effect and uses it to plan an offline RL policy. It introduced the KuaiEnv environment. This item was checked at abstract level only — [arXiv](https://arxiv.org/abs/2204.01266v2), [DBLP](https://dblp.uni-trier.de/rec/journals/tois/GaoWLCHLLZJ24.html).

**ROLeR**: Zhang, Qiu, Liu, Wang, "ROLeR: Effective Reward Shaping in Offline Reinforcement Learning for Recommender Systems", CIKM 2024 (DOI 10.1145/3627673.3679633) — [arXiv](https://arxiv.org/abs/2407.13163v2).
- It replaces the ensemble penalty with a non-parametric one: the average cosine distance from a user to its k nearest neighbours. Reward = r̃·(1−P̃_U) + λ_E·P_E, where r̃ is the kNN-averaged reward. The paper explicitly argues that ensemble penalties "inevitably suffer from the inaccurate prediction of the reward functions" and needlessly couple the penalty to world-model learning — [ROLeR HTML](https://arxiv.org/html/2407.13163v2).
- Hyperparameters: k and the entropy coefficient are "simply tuned" over per-dataset ranges. No validation split is described, and the paper does not say which environment the tuning used — [ROLeR HTML](https://arxiv.org/html/2407.13163v2).
- Evaluation follows the DORL protocol (M=0, N=4, cap 30) on KuaiRec, KuaiRand, Coat and Yahoo. For Coat, Yahoo and KuaiRand, the evaluation rewards come from DeepFM models fit to test data, so the "ground truth" is itself a model — [ROLeR HTML](https://arxiv.org/html/2407.13163v2).

**DARLR**: Zhang, Qiu, Xu, Liu, Wang, "DARLR: Dual-Agent Offline Reinforcement Learning for Recommender Systems with Dynamic Reward", SIGIR 2025 (DOI 10.1145/3726302.3729942) — [arXiv](https://arxiv.org/abs/2505.07257), [code](https://github.com/ArronDZhang/DARLR).
- A selector agent picks reference users to shape rewards dynamically, and a dynamic uncertainty penalty is derived from those users' representativeness. Its critique is that penalties in prior work "are also frozen during policy learning" — [DARLR PDF](https://arxiv.org/pdf/2505.07257).
- λ_U and λ_E are "tuned in [0.01, 0.05, 0.1, 0.5, 1] across all datasets". No validation environment is described. Future work names "more efficient hyperparameter tuning ... LLMs and meta-learning", which acknowledges that tuning is still an open problem — [DARLR PDF](https://arxiv.org/pdf/2505.07257).
- Evaluation uses the same protocol and metrics as DORL and ROLeR (R_tra, R_each, Length, MCD). Baselines cited include DORL, ROLeR, MOPO, MOReL, COMBO, RAMBO, CQL and BCQ — [DARLR PDF](https://arxiv.org/pdf/2505.07257).

**R3S**: Shu et al., "Reward Balancing Revisited: Enhancing Offline Reinforcement Learning for Recommender Systems", WWW Companion 2025. It uses a diffusion world model (DiffRec-based). The uncertainty term is the variance across M reverse-diffusion samples, so no ensemble is needed. It adds DORL's entropy penalty plus an "interactive" entropy penalty. The paper does not report how λ1 or λ2 were chosen. Evaluation on Coat, Yahoo and KuaiRand — [arXiv HTML](https://arxiv.org/html/2506.22112).

**Other related work**:
- VPQ, "Value Penalized Q-Learning for Recommender Systems": a model-free Q-ensemble with uncertainty-aware penalized targets (arXiv 2110.07923; venue not verified here) — [arXiv](https://arxiv.org/html/2110.07923).
- BRAVE, "Aggressive Exploration in Offline Reinforcement Learning for Better Recommendations" (Springer LNCS chapter, 2025): it treats uncertainty as an exploration *bonus* rather than a penalty, on KuaiRec, KuaiRand and Yahoo. Only the search snippet was checked — [Springer](https://link.springer.com/chapter/10.1007/978-3-032-06096-9_29).
- EasyRL4Rec (arXiv 2402.15164; venue not verified here): a library that includes DeepFM user-model-based training, BCQ/CQL/CRR, and a quit-mechanism simulator. It reports a "Preference Overestimation" issue in offline RL — [arXiv](https://arxiv.org/abs/2402.15164v3), [GitHub](https://github.com/chongminggao/EasyRL4Rec).
- KuaiSim (arXiv 2309.12645): a multi-behavior simulator with leave and retention, built on KuaiRand — [arXiv](https://arxiv.org/pdf/2309.12645).
- Survey: "On the Opportunities and Challenges of Offline Reinforcement Learning for Recommender Systems" (arXiv 2308.11336) names counterfactual augmentation as a common causal-RL4RS application — [arXiv](https://arxiv.org/pdf/2308.11336).
- MACS (counterfactual policy synthesis for data augmentation in RL recommenders) — [arXiv 2208.05142](https://ar5iv.labs.arxiv.org/html/2208.05142).

**Generic offline RL anchor**: MOPO (Yu et al., NeurIPS 2020) penalizes reward by estimated dynamics uncertainty, motivated by "overfitting to the errors of the dynamics" — [NeurIPS PDF](https://proceedings.nips.cc/paper/2020/file/a322852ce0df73e204b7e67cbbef0d0a-Paper.pdf). Citations to MOReL (Kidambi et al., 2020), COMBO (Yu et al., 2021) and RAMBO (Rigter et al., 2022) appear in DARLR's bibliography — [DARLR PDF](https://arxiv.org/pdf/2505.07257). Their primary sources were not re-fetched here.

### Inferences
- An ensemble-disagreement reward penalty alone is **not new** for recommenders. DORL already has a K-ensemble penalty plus a MOPO baseline. CARES-P's engagement-std term is essentially MOPO/DORL's P_U. The difference is that it uses ensemble-mean disagreement (std across members) rather than DORL's max predicted aleatoric variance.
- The **interest-state disagreement term** (std of the predicted next latent interest state) appears not to exist in the RL4RS line. DORL, ROLeR, DARLR and R3S all penalize reward uncertainty only, and DORL's state tracker is a deterministic average layer. In generic offline RL, MOPO/MOReL do penalize dynamics or next-state disagreement, so this term is a domain transfer of MOPO's original dynamics penalty to user-interest dynamics, not a new idea in offline RL.
- **Slate actions**: DORL, ROLeR and DARLR recommend one item per step, as the KuaiRec/KuaiRand protocol suggests. I did not verify this for every paper. A slate-level penalty is a modest difference.
- The **penalty-selection protocol** is a real weakness across the RL4RS line. DORL appears to tune on the test environments, and ROLeR, DARLR and R3S give no protocol. This is the most defensible place for CARES-P to claim a contribution.
- All of these papers evaluate on simulators fit to the same datasets, which share inductive biases with the training world model. None reports transfer to an *independently constructed* environment. The "transfer to independent environments" framing is therefore a differentiator, if the experiments really use structurally different simulators (e.g., KuaiSim, or a separately built simulator).

### Gaps
- I did not read the CIRS full text to confirm how its causal user model is trained, or whether it uses any penalty.
- I did not check DARLR's text for which environment its hyperparameter tuning used. It is likely the same evaluation simulator, but that is unverified.
- A full 2025-2026 sweep (RecSys 2025, KDD 2025/2026, WSDM 2026) for ensemble world-model RL recommenders was not exhaustive. A targeted DBLP search for "offline reinforcement learning recommendation 2026" is still worth running.

## Q2. Is "hold out an ensemble member as a validation simulator for hyperparameter selection" done anywhere?

### Takeaway
I found no paper, in recsys or in generic offline RL, that trains a policy against K−1 bootstrap world models and picks the penalty coefficient by evaluating on a held-out K-th model. The closest relatives:
- Leave-one-block-out ensembles of dynamics models used to rank hyperparameters (Coblin et al., 2026).
- Selecting algorithms or hyperparameters by average performance across a bootstrap simulator ensemble (Guo et al., 2026).
- Model-based OPE with learned dynamics models (Zhang et al., ICLR 2021).

These make the idea *close to existing practice but not identical*, and two of the three are very recent (2026).

### Cited Findings
- Coblin, Wang, White, White, "Dynamics Models for Offline Hyperparameter Selection in Real-World RL" (arXiv 2608.11349, Aug 2026). A kNN "calibration model" trained on logged data ranks hyperparameters (TD learning rates at a water-treatment plant). A *leave-one-block-out ensemble of five models aggregates by worst rank*, and validation checks whether the model ranking matches the held-out ranking. Read via the Pith summary only — [Pith](https://pith.science/paper/2608.11349). A related or identical work appears in RLJ 2026 — [RLJ PDF](https://rlj.cs.umass.edu/2026/papers/Paper65.pdf). Its exact relation to the arXiv paper is unverified.
- Guo, Xu, Xu, Zhang, "Uncertainty-Aware Selection of Online Algorithms with Simulator Ensembles" (arXiv 2609.32170, Sep 2026). It builds a bootstrap ensemble of simulators from offline data and selects the algorithm or reward-shaping hyperparameters with the best *average* performance across the ensemble. It shows lower regret than "Plug-In" selection on a single fitted simulator (bandits theory; deep RL robotics experiments). The abstract does not say that members are held out from training — [arXiv](https://arxiv.org/abs/2609.32170).
- Zhang et al., "Autoregressive Dynamics Models for Offline Policy Evaluation and Optimization" (ICLR 2021). It evaluates policies by rollouts in learned dynamics models (model-based OPE) and validates the models on held-out transitions — [OpenReview](https://openreview.net/forum?id=kmqjgSNXby), [arXiv](https://arxiv.org/pdf/2104.13877).
- In MOPO-style practice, the standard model selection keeps the ensemble members with the lowest validation error. A 2025 paper argues that both validation loss and OPE are unreliable under distribution shift and proposes BOMS, Bayesian-optimization model selection using about 1-2.5% online interaction — [arXiv 2502.11480](https://arxiv.org/pdf/2502.11480), [Springer MLJ](https://link.springer.com/article/10.1007/s10994-026-07119-6).

### Inferences
- The mechanism of "train on K−1 members, select λ on the held-out member" is a model-level analogue of cross-validation. The idea is natural, but I found no instance of it in the literature. CARES-P can claim it as a *protocol* contribution for RL4RS. A reviewer will likely point to Guo et al. 2026 (ensemble-based selection) and Coblin et al. 2026 (leave-one-out ensemble ranking), so both should be cited, and CARES-P should be framed as complementary to them:
  - Coblin et al. hold out data blocks.
  - Guo et al. use ensemble averaging for algorithm selection, not penalty selection against a member that was never trained on.
  - CARES-P holds out a model and adds an accuracy guardrail.
- Known weakness: a held-out bootstrap member is fit to the same data with the same architecture, so its errors are strongly correlated with the training members'. It measures robustness to *estimation variance*, not to *model misspecification*. Expect reviewers to ask whether held-out-member selection predicts performance in an independent simulator. This needs an explicit correlation analysis (selected-λ ranking on the held-out member vs ranking on independent environments).

### Gaps
- I did not find or verify "Pessimistic Model Selection for Offline Deep RL" (Yang et al., possibly UAI 2023) or Fu et al., "Benchmarks for Deep Off-Policy Evaluation" (ICLR 2021). Both are likely relevant but are unverified here.
- I did not read the full texts of Guo et al. 2026 or Coblin et al. 2026, so I cannot rule out that one of them uses an "untrained-against member".

## Q3. Ensemble world models and uncertainty-aware user simulators for recommendation (2024-2026)

### Takeaway
Ensembles in RL4RS are used almost only as reward-model ensembles for penalties (DORL lineage). The 2024-2025 trend actually moves *away* from ensembles: ROLeR uses kNN uncertainty, DARLR uses reference-user-based uncertainty, and R3S uses diffusion-sample variance. I found no 2024-2026 recsys paper that ensembles *interest-transition* models or uses ensemble members as validation simulators.

### Cited Findings
- ROLeR explicitly removes "the need for an ensemble of world models" — [arXiv](https://arxiv.org/abs/2407.13163v2).
- DARLR proposes an uncertainty penalty "independent of the world modeling learning" — [DARLR PDF](https://arxiv.org/pdf/2505.07257).
- R3S uses diffusion-sample variance in place of an ensemble — [arXiv HTML](https://arxiv.org/html/2506.22112).
- KuaiSim (2023) and the user simulator in UNEX-RL (arXiv 2401.06470) are single simulators, not ensembles — [KuaiSim](https://arxiv.org/pdf/2309.12645), [UNEX-RL](https://arxiv.org/pdf/2401.06470).
- In generic MBRL, ensemble penalties correlate best with true model error among the heuristics compared (Lu, Ball, Parker-Holder, Osborne, Roberts, "Revisiting Design Choices in Offline Model-Based RL", ICLR 2022 spotlight). The same paper finds that Bayesian-optimization-tuned penalty and horizon settings differ substantially from hand-tuned ones and perform better — [arXiv](https://arxiv.org/abs/2110.04135v2), [ICLR](https://iclr.cc/virtual/2022/spotlight/6700).

### Inferences
- Choosing ensembles runs against the recent RL4RS trend. CARES-P should justify the choice: ensembles give a disagreement signal over *dynamics* (interest state), which kNN or reward-only methods cannot provide, and they supply the held-out member for free.
- Lu et al.'s BO tuning, as I recall, used true-environment returns for selection. That is unverified here, but if true it is another example of the "tune on the real env" practice that CARES-P avoids.

### Gaps
- LLM-based user simulators (2024-2026) with uncertainty or confidence estimates were not covered. They are out of scope but could be a reviewer question.

## Q4. Offline hyperparameter/policy selection for offline RL: relevance

### Takeaway
There is a mature literature on choosing offline-RL hyperparameters without online access: FQE-based selection (Paine et al. 2020), active offline policy selection with a small online budget (Konyushkova et al. 2021), healthcare model selection (Tang and Wiens 2021), and BOMS (2025). None of these is used in RL4RS papers, which tune on the evaluation simulator. CARES-P's held-out-member selection belongs to this literature, and it should be benchmarked against at least an FQE- or OPE-based selector and against "oracle" (test-env) tuning.

### Cited Findings
- Paine et al., "Hyperparameter Selection for Offline Reinforcement Learning" (arXiv 2007.09055, 2020): an empirical study that finds FQE useful for offline hyperparameter selection on control benchmarks — [arXiv](https://arxiv.org/pdf/2007.09055).
- Konyushkova et al., "Active Offline Policy Selection" (NeurIPS 2021): spends a limited online budget on the most promising policies — [Semantic Scholar](https://www.semanticscholar.org/paper/Active-Offline-Policy-Selection-Konyushkova-Chen/3054ecd8f34292f0b38c62afdcc7d65366a72784/figure/0).
- "Offline Policy Selection under Uncertainty" (arXiv 2012.06919): frames offline policy selection as a formalization of Paine et al.'s hyperparameter-selection problem — [arXiv](https://arxiv.org/pdf/2012.06919).
- "Model Selection for Offline Reinforcement Learning: Practical Considerations for Healthcare Settings" (arXiv 2107.11003). Attributed to Tang and Wiens, but the authorship was not confirmed from the snippet — [arXiv](https://arxiv.org/pdf/2107.11003).
- Kumar et al., "A Workflow for Offline Model-Free Robotic Reinforcement Learning" (arXiv 2109.10813; CoRL 2021 venue not verified here): offline workflow and diagnostics for tuning CQL-type methods without online evaluation — [arXiv](https://arxiv.org/html/2109.10813v1).
- BOMS (arXiv 2502.11480, Machine Learning journal 2026): offline model selection by validation loss or OPE is unreliable, and a small online budget helps — [arXiv](https://arxiv.org/pdf/2502.11480).

### Inferences
- A natural ablation set for CARES-P's selection rule:
  1. Oracle selection on the test simulator (the DORL practice).
  2. Fixed λ.
  3. Selection by mean return across the training ensemble (in the spirit of Guo et al. 2026).
  4. FQE-based selection (Paine et al. 2020).
  5. Held-out-member selection with the guardrail.

  The reported measure should be the rank correlation and regret against the independent environment.

### Gaps
- I did not verify any RL4RS paper that uses FQE or OPE for hyperparameter selection. I found none.

## Q5. Verdict: is CARES-P incremental relative to DORL etc.? What differentiation is defensible?

### Takeaway
As an *algorithm*, CARES-P is incremental: an ensemble-disagreement reward penalty in a model-based offline RL recommender is DORL/MOPO. Three differentiators can be defended if CARES-P demonstrates them empirically:
1. A penalty on **user-interest-state (dynamics) disagreement**, which the RL4RS line (DORL, ROLeR, DARLR, R3S) does not have.
2. A **leakage-free penalty-selection protocol**: a held-out ensemble member plus an offline accuracy guardrail, replacing grid search on the evaluation simulator. That grid search is the documented practice in DORL, and ROLeR and DARLR leave their protocol unspecified.
3. Evaluation of **transfer to independently constructed environments and real data**, with long-term diversity and interest-health targets rather than only R_tra and MCD under the M=0, N=4 quit rule.

### Cited Findings
- DORL already has an ensemble reward-variance penalty, a MOPO baseline, and diversity motivation (Matthew effect, MCD metric). It tuned λ "in the two environments", which are also its evaluation environments — [DORL PDF](https://arxiv.org/pdf/2307.04571).
- ROLeR, DARLR and R3S penalize reward uncertainty only and do not describe a validation protocol for penalty strength — [ROLeR](https://arxiv.org/html/2407.13163v2), [DARLR](https://arxiv.org/pdf/2505.07257), [R3S](https://arxiv.org/html/2506.22112).
- Simulator-ensemble-based selection (Guo et al. 2026) and leave-one-out dynamics-model ensembles for hyperparameter ranking (Coblin et al. 2026) exist outside recsys — [arXiv 2609.32170](https://arxiv.org/abs/2609.32170), [Pith on 2608.11349](https://pith.science/paper/2608.11349).

### Inferences
- **What is not new:** using a world-model ensemble for an uncertainty-penalized reward (MOPO 2020, DORL 2023); diversity or anti-Matthew-effect goals in offline RL4RS (DORL, CIRS); and the KuaiRec/KuaiRand simulator evaluation itself.
- **What is plausibly new, as a combination and in the domain:**
  - The interest-transition disagreement penalty for recommenders.
  - The held-out never-trained-against member used to *select λ*, with an accuracy guardrail.
  - The explicit claim and test that this selection improves out-of-simulator transfer of diversity and interest-health gains.
- **Risk:** reviewers may see (2) as cross-validation over models, and the 2026 papers narrow the gap. The contribution therefore stands or falls on empirical evidence that held-out-member selection beats oracle and ensemble-average selection *on independent environments*, and on an honest analysis of correlated bootstrap errors.
- **Suggested framing:** "a leakage-free, model-based selection protocol and a dynamics-aware pessimism for long-term-diversity RL recommenders, evaluated for cross-simulator transfer", rather than "a new pessimistic offline RL algorithm".

### Gaps
- It is not confirmed that no RecSys/KDD/WSDM 2025-2026 paper does cross-simulator transfer evaluation for offline RL4RS. A final DBLP keyword sweep is recommended before submission.
