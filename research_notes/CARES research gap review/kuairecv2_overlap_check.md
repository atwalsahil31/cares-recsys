# KuaiRecV2 (arXiv 2611.16795) and 2025-2026 cross-simulator / sim-to-real transfer work: overlap check for CARES

Checked 2026-11-20. Budget was about 10 tool calls (arXiv abs and HTML, GitHub, 5 web searches, 2 paper fetches), so this is a fast check, not a full survey.

## Q1. Does arXiv 2611.16795 exist, and what does it provide?

### Takeaway
It exists, but the brief described it wrongly. KuaiRecV2 is a large-scale benchmark for **offline continual learning, diversity and multi-task retrieval** on sparse Kuaishou logs (NeurIPS 2026). It is not a long-term RL benchmark. It has no user simulator, no sim-to-real or cross-simulator evaluation, and no fully observed matrix. It does not pre-empt CARES.

### Cited Findings
- Exact title: "KuaiRecV2: Benchmarking Large-Scale Continual Learning for Diversified and Multi-task Recommendation". Authors: Chenxu Li, Shuchang Liu, Hantao Shu, Wei Yuan, Zhe Xu, Guoqing Hu, Yan Wang, Biao Yang, Xiang Li, Cheng Ling, Fan Yang, Yongqi Liu, Lantao Hu, Han Li, Kaiqiao Zhan, Kun Gai, An Zhang, Xiang Wang. v1 submitted 12 Nov 2026, cs.IR. Comment: "accepted to NeurIPS 2026". — [arXiv abs](https://arxiv.org/abs/2611.16795); [NeurIPS 2026 poster page](https://neurips.cc/virtual/2026/poster/139710)
- Motivation: offline evaluations disagree with online results. Three challenges: (1) large-scale continual learning with shifting item pools and distributions, (2) combinatorial diversity at token and item level, (3) multi-task reward balancing for generative recommenders. Rule: "an effective advancement occurs if and only if the new method improves all metrics." — [arXiv abs](https://arxiv.org/abs/2611.16795)
- Data: million-scale multi-modal item information, 30 days of interaction records, a dynamic video candidate pool. FullMonth split: 124,055 users, 24,898,648 items, 484,045,145 records, 99.9843% sparse. Small split: 124,054 users, 2,452,987 items, 38,955,949 records, 99.9871% sparse. — [arXiv HTML](https://arxiv.org/html/2611.16795)
- No part is fully observed. The paper contrasts itself with KuaiRec, which "focuses on fully-observed dataset evaluation in a much smaller-scale setting." — [arXiv HTML](https://arxiv.org/html/2611.16795)
- Protocol: offline daily leave-one-out with continual training from day 1 to day 30. The last day is held out for an online leaderboard. A "single-retrieval evaluate-all strategy" is used. RL rewards are "implemented merely as training signals but not evaluation metrics." The paper mentions no user simulator, interactive environment or sim-to-real evaluation. — [arXiv HTML](https://arxiv.org/html/2611.16795) (first ~100k of 166k characters read; the rest was not checked)
- Diversity metrics are per list, not longitudinal: Item Coverage, Gini (over items exposed at least once), and token-level TopK Layer Diversity, Average Path Diversity, Average Layer Unique Tokens and Average Layer Entropy. No homogenization metric or user interest-state metric. Forgetting is measured as backward transfer of Day-1 HR@50. — [arXiv HTML](https://arxiv.org/html/2611.16795)
- Baselines: SASRec, GRURec, TIGER, LLaDA-Rec, MiniOneRec (0.5B). MiniOneRec is also run with EWC-LoRA and 5% Replay, and as SFT-only, RL-only and alternating SFT/RL. — [arXiv HTML](https://arxiv.org/html/2611.16795)
- Code: github.com/cxli2333/KuaiRecV2, with folders `other_model` and `streaming_MiniOneRec`. At check time: 5 commits, no listed releases, no data-download links visible on the landing page. — [GitHub](https://github.com/cxli2333/KuaiRecV2)

### Inferences
- **No pre-emption.** KuaiRecV2 does not train RL agents in a learned or hand-made user simulator. It does not measure whether long-term or diversity gains transfer across simulators or to real feedback. Its diversity metrics are static list measures, not interest entropy over time or across-user homogenization.
- **It does not make the KuaiRec small-matrix test obsolete.** It provides no dense matrix, so it cannot stand in for real one-step responses to arbitrary actions. Its own paper describes KuaiRec as the fully observed resource. CARES's KuaiRec small-matrix test stays the relevant real-feedback check.
- **Limited use as an extra real-data test.** The 30-day sparse logs could at most support (a) fitting or validating a CARES interest-dynamics world model at scale, or (b) an observational check that predicted interest drift matches real 30-day drift. Policy evaluation on these logs would need off-policy estimation on sparse data, which brings back the problem CARES avoids by using the dense matrix. Optional extension, not needed.
- Worth citing in related work as recent evidence that the offline-vs-online gap is still unsolved and that diversity matters. Also point out that it evaluates diversity offline, per list, on sparse logs, while CARES measures longitudinal interest health and how well it transfers.

### Gaps
- The last ~66k characters of the HTML (appendix, possibly more data or protocol details) were not read. A long-horizon simulator in the appendix seems unlikely given the main text, but was not verified.
- README contents, data hosting and licence were not visible from the GitHub landing page.
- The brief's description ("long-term RL and diversity benchmark based on KuaiRec") does not match the paper. It reads like a guess from the title.

## Q2. Is there other 2025-2026 work measuring sandbox-vs-independent-simulator or sandbox-vs-real gaps for long-term or diversity metrics?

### Takeaway
None found. Recent long-term and diversity RL recommender papers evaluate in **one** simulator (KuaiSim, an LLM-agent loop, or a KuaiRec/KuaiRand fully observed environment). Sim-to-real recommender work (Sim2Rec, S2R-Rec) targets return or engagement, not the transfer of diversity or interest-health gains. The closest prior art concerns method components, not CARES's measurement contribution.

### Cited Findings
- LERL ("LLM-Enhanced Reinforcement Learning for Long-Term User Satisfaction in Interactive Recommendation", arXiv 2601.19585, 2026) targets filter-bubble mitigation and long-term satisfaction in a single simulator, KuaiSim, against DNaIR. — [arXiv 2601.19585](https://arxiv.org/pdf/2601.19585)
- "Do Generative Recommenders Deepen the Information Cocoon? A Closed-Loop Simulation with LLM-powered User Simulators" (arXiv 2606.17707, 2026): one framework (RecLoop) with LLM user agents, four recommenders, two Amazon datasets, several feedback cycles. The abstract mentions no comparison across simulators and no validation against real longitudinal data. — [arXiv 2606.17707](https://arxiv.org/abs/2606.17707)
- "Breaking the Filter Bubble: A Semantic Pareto-DQN Framework" (arXiv 2606.24042, 2026) measures filter bubbles via user-embedding variance on MovieLens. It uses a single environment. — [arXiv 2606.24042](https://arxiv.org/abs/2606.24042) (search snippet only)
- Sim2Rec (2023) trains over a set of simulators with an environment-parameter extractor, aiming to optimize real-world long-term engagement. S2R-Rec (2021) uses off-dynamics RL to close the sim-to-real gap. Both are pre-2025 and target engagement or return, not diversity or interest-health transfer. — [Sim2Rec arXiv 2305.04832](https://arxiv.org/html/2305.04832); [S2R-Rec, Offline RL Workshop NeurIPS 2021](https://offline-rl-neurips.github.io/2021/pdf/50.pdf)
- A 2025 survey of sim-to-real methods in RL lists a "Sim2Real evaluation gap" for recommenders as an open component. — [arXiv 2502.13187](https://arxiv.org/pdf/2502.13187) (search snippet only)
- **Important prior art for CARES-P and the KuaiRec protocol.** DORL (SIGIR 2023, "Alleviating Matthew Effect of Offline RL in Interactive Recommendation") already does the following:
  - trains model-based offline RL on a DeepFM ensemble world model and evaluates on KuaiRec's fully observed matrix (1,411 users x 3,327 videos) and KuaiRand-Pure;
  - penalizes reward uncertainty P_U = max_k σ²_k over the K ensemble members and adds a behavior-policy entropy term: r̃ = r̂ − λ1·P_U + λ2·P_E;
  - measures Majority Category Domination, plus interaction length under a quit rule that ends the session when the same category repeats within N rounds. — [DORL arXiv 2307.04571](https://arxiv.org/html/2307.04571)
- Follow-ups on the same KuaiRec offline-RL line change the penalty. ROLeR (2024) replaces it with a kNN or clustering distance. DARLR (2025) uses a dynamic penalty because static penalties freeze the world model's reward. R3S (arXiv 2506.22112, 2025) uses variance from a diffusion world model. — [ROLeR arXiv 2407.13163](https://arxiv.org/pdf/2407.13163); [DARLR arXiv 2505.07257](https://arxiv.org/pdf/2505.07257); [R3S summary (automated, unverified)](https://pith.science/paper/2506.22112)

### Inferences
- CARES's core question, how much of the interest-health gain from training in a learned world model survives (a) a structurally different hand-made simulator and (b) real one-step KuaiRec responses, does not appear to be answered by any 2025-2026 paper found.
- CARES-P is only partly new. Ensemble-disagreement penalties on predicted engagement or reward, evaluated on KuaiRec's fully observed matrix, are established (DORL, then ROLeR, DARLR, R3S). The new parts are (i) adding disagreement over the **next interest state** to the penalty and (ii) choosing the penalty weight on a **held-out ensemble member** as a model-selection proxy. CARES must cite DORL and its successors and include DORL (and ideally ROLeR or DARLR) as baselines.
- DORL's KuaiRec evaluation already uses a long-horizon proxy (a quit rule plus category domination) on real one-step responses. CARES should explain how its KuaiRec test differs: interest-health metrics (entropy, across-user variance, new-category engagement) and an explicit transfer gap between the learned simulator and real responses, rather than final performance alone.

### Gaps
- Searches were quick (4 queries). Semantic Scholar or Google Scholar citation checks of KuaiSim, DORL and KuaiRec for 2025-2026 "simulator fidelity" or "policy ranking across simulators" papers were not done. A small benchmarking paper on simulator agreement could still exist.
- LERL, RecLoop and Pareto-DQN were judged from abstracts or snippets only.

## Q3. Implications for CARES

### Takeaway
No fatal overlap. Cite KuaiRecV2 and set CARES apart from it. Do not adopt it as the main dataset. The real novelty risk sits in CARES-P against DORL-style ensemble penalties on KuaiRec, not in KuaiRecV2.

### Cited Findings
- KuaiRecV2 provides only sparse offline logs, has no simulator, and does not use RL rewards as evaluation metrics. — [arXiv HTML](https://arxiv.org/html/2611.16795)
- DORL already combines an ensemble penalty, the KuaiRec fully observed evaluation and a filter-bubble metric. — [DORL arXiv 2307.04571](https://arxiv.org/html/2307.04571)

### Inferences
- **KuaiRecV2:** cite it as evidence that the offline-online gap persists and that diversity is a first-class axis. Note that it evaluates per-list diversity offline on sparse logs, with no interactive dynamics or transfer measurement. Optional: use its 30-day logs to validate interest-drift dynamics in the world model, not to evaluate policies.
- **KuaiRec small matrix:** still the right real-feedback test. KuaiRecV2's own paper confirms KuaiRec is the fully observed resource.
- **Framing:** lead with the measurement contribution (how much long-term or diversity gain transfers across learned, independent and real environments). That appears new as of Nov 2026.
- **CARES-P:** present it as an extension of DORL-style uncertainty penalties: interest-state disagreement plus held-out-member selection. Include DORL as a baseline and show its value with an ablation (engagement-only penalty vs engagement plus interest-state penalty).

### Gaps
- Whether a 2026 paper builds on DORL with interest-state uncertainty or held-out-member tuning was not checked specifically. One targeted Scholar search on "DORL" citations before writing is recommended.
