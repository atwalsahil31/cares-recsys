# Long-term RL, user simulators and world models for filter-bubble mitigation (prior-art map for CARES)

Scope note: about 25 search/fetch calls. Venue, year and authors were checked against arXiv abstract pages, DBLP/Crossref, ACM or proceedings pages wherever a link is given. Anything not checked this way is marked **[UNVERIFIED]**. Today's date: 2026-11-20. Several hits are 2026 preprints (arXiv IDs 26xx); these are real arXiv listings, but most are not yet peer-reviewed.

CARES components used in the closeness ratings below: (C1) a learned category-to-category interest-dynamics world model used as a simulator; (C2) an RL slate re-ranker (REINFORCE, Plackett-Luce over SASRec candidates) with a multi-objective reward of engagement, diversity, satisfaction and "adaptive preference resilience"; (C3) Pareto selection of reward weights under an offline-accuracy guardrail; (C4) a pre-deployment audit on simulated user populations.

## Q1: Which 2024-2026 papers (and 2022-2023 anchors) optimize long-term experience, diversity, exploration or retention, or counter filter bubbles, with RL or simulators?

### Takeaway
This area is crowded. Ever since CIRS and DORL, a USTC/Kuaishou line of work has trained RL recommenders in learned user models or simulators built from KuaiRec/KuaiRand, with exposure and boredom effects and long-term (cumulative or interaction-length) metrics. KuaiSim gives a standard retention and quit simulator. From 2024 to 2026, papers add diversity penalties, LLM planners and exploration populations on top of this. "RL in a simulator to burst filter bubbles" is not novel in itself.

### Cited Findings
**Anchors (2021-2023)**
- **CIRS: Bursting Filter Bubbles by Counterfactual Interactive Recommender System.** Authors: Chongming Gao, Shiqi Wang, Shijun Li, Jiawei Chen, Xiangnan He, Wenqiang Lei, Biao Li, Yuan Zhang, Peng Jiang. Published in ACM TOIS vol. 42(1), article 14, DOI 10.1145/3594871. Crossref and DBLP give the year as **2024** (print Jan 2024); the arXiv v2 is from Apr 2023. It combines offline RL with causal inference: a causal user model that captures overexposure effects becomes the environment for an RL policy that maximizes long-term satisfaction. Code: github.com/chongminggao/CIRS-codes. — [arXiv 2204.01266](https://arxiv.org/abs/2204.01266v2); [DBLP](https://dblp.uni-trier.de/rec/journals/tois/GaoWLCHLLZJ24.html); [Crossref](https://api.crossref.org/works/10.1145%2F3594871)
  - Closeness: **high to C1 + C2.** It is a learned user model with interest/overexposure dynamics, used as a simulator to train an RL policy against filter bubbles, evaluated in KuaiEnv.
- **DORL: Alleviating Matthew Effect of Offline Reinforcement Learning in Interactive Recommendation.** Chongming Gao, Kexin Huang et al., SIGIR 2023 (Taipei), DOI 10.1145/3539618.3591636; reported as a Best Paper Honorable Mention. It is a debiased model-based offline RL method. The authors show that the conservatism of offline RL amplifies the Matthew effect (popular items and categories get pushed further). DORL adds a penalty that relaxes pessimism in states where the logging policy has high entropy. Environments: KuaiRand-v0 and KuaiEnv (KuaiRec). Long-term evaluation uses cumulative reward and interaction length, with a quit mechanism triggered by repeated categories, plus a Matthew-effect metric (MCD). — [arXiv 2307.04571](https://arxiv.org/pdf/2307.04571); [code](https://github.com/chongminggao/DORL-codes); [USTC page](https://data-science.ustc.edu.cn/_upload/tpl/15/04/5380/template5380/publication/sigir23-alleviating-matthew.html)
  - Closeness: **high to C1 + C2.** It learns a world model from logs, trains RL in it, and judges success by category-level diversity and long-term interaction. CARES's category-level quit and boredom ideas are already the evaluation protocol here.
- **KuaiSim: A Comprehensive Simulator for Recommender Systems.** Kesen Zhao, Shuchang Liu, Qingpeng Cai, Xiangyu Zhao, Ziru Liu, Dong Zheng, Peng Jiang, Kun Gai. NeurIPS 2023 Datasets & Benchmarks. It provides a user environment with multi-behavior and cross-session feedback and three tasks: request-level list-wise (slate) recommendation, whole-session sequential recommendation, and cross-session retention, with leave and return modules. It is built on KuaiRand with a MovieLens-1M demo and ships RL baselines. — [NeurIPS poster](https://neurips.cc/virtual/2023/poster/73528); [arXiv 2309.12645](https://arxiv.org/abs/2309.12645v2)
  - Closeness: **high to C1 (as infrastructure) and C2 (it already has a list-wise slate RL benchmark).**
- **RLUR: Reinforcing User Retention in a Billion Scale Short Video Recommender System** (Kuaishou). It applies RL to retention, handling uncertainty, bias and long delays in the retention signal. Live A/B results: +0.053% day-1 retention and +0.063% day-7 retention. It has been deployed in Kuaishou for a long time. The ACM DOI prefix 10.1145/3543873 corresponds to WWW '23 Companion, so it is **WWW 2023 (Companion)**, not KDD. The task brief said "KDD 2023"; venue only partially verified via DOI prefix. — [arXiv 2302.01724](https://arxiv.org/pdf/2302.01724); [ACM](https://dl.acm.org/doi/fullHtml/10.1145/3543873.3584640)
- **Values of User Exploration in Recommender Systems** (Google, RecSys 2021). In live experiments, serendipity correlated most with long-term user experience. Higher diversity or novelty on its own did not reliably improve it. — [ACM](https://dl.acm.org/doi/fullHtml/10.1145/3460231.3474236)
- **FeedRec: Reinforcement Learning to Optimize Long-term User Engagement in Recommender Systems** (KDD 2019) [venue UNVERIFIED in this session]. Engagement peaks at an intermediate entropy, and both higher and lower entropy lead to dissatisfaction. This is evidence against simply rewarding diversity. — [arXiv 1902.05570](https://arxiv.org/pdf/1902.05570)
- RecSim NG (Mladenov et al., 2021): **[UNVERIFIED in this session]**. The search returned nothing; check DBLP before citing.

**2024-2026**
- **UOEP: User-Oriented Exploration Policy for Enhancing Long-Term User Experiences in Recommender Systems.** Changshuo Zhang, Sirui Chen, Xiao Zhang, Sunhao Dai, Weijie Yu, Jun Xu (Renmin Univ.). arXiv Jan 2024; the RUC host PDF indicates **SIGIR 2024** [venue only partly verified]. A distributional critic optimizes different quantiles of cumulative reward, corresponding to user activity levels. A population of actors explores per user group, with a population-diversity regularizer. Reports better long-term performance and fairness for low-activity users. — [arXiv 2401.09034](https://arxiv.org/abs/2401.09034); [RUC PDF](http://ai.ruc.edu.cn/uploads/20240724/12dfc69039e072de3d3ecc921e0b8404.pdf)
  - Closeness: medium to C2 (RL exploration for long-term experience) and C4-ish (per-population evaluation).
- **LERL: LLM-Enhanced Reinforcement Learning for Long-Term User Satisfaction in Interactive Recommendation.** Chongjun Xia, Yanchun Peng, Xianzhi Wang. **DASFAA 2026** (Springer LNCS 16535). arXiv Jan 2026. Hierarchical design: an LLM planner picks semantically diverse *categories*, and a low-level RL policy picks items within them. Explicitly framed against filter bubbles and overexposure. Evaluated in a KuaiSim-style simulator where consecutive same-category lists reduce the user's remaining interactions (a boredom/quit mechanism). — [arXiv 2601.19585](https://arxiv.org/abs/2601.19585); [Springer](https://link.springer.com/chapter/10.1007/978-981-92-0363-5_28); [HTML](https://arxiv.org/html/2601.19585)
  - Closeness: **high to C2.** It is category-level, diversity-aware, long-term RL in a simulator.
- **LAAC: Large Language Model-Enhanced Reinforcement Learning for Diverse and Novel Recommendations.** Jiin Woo, Alireza Bagheri Garakani, Tianchen Zhou, Zhishen Huang, Yan Gao. arXiv Jul 2025, no venue listed. An LLM proposes novel items, and an adversarial actor-critic refines them, with a critic regularizer against overestimating unexplored items. No long-term evaluation is mentioned in the abstract. — [arXiv 2507.21274](https://arxiv.org/abs/2507.21274)
- **DNaIR (Diversity-Novelty-aware Interactive Recommendation).** Augments offline RL to expose high-quality long-tail items and argues that diversity and novelty are equally crucial for satisfaction. Title, authors and venue **[UNVERIFIED]**; seen only in search snippets. — (snippet via [search](https://arxiv.org/html/2507.21274))
- **ICLR 2025: "Looking into User's Long-term Interests ..."** (evidential conservative Q-learning). Combines RL with evidential learning to recommend diverse items that reflect long-term interest without drifting too far from current interest. Full title and authors not captured. — [ICLR 2025 proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/eb1a323fa10d4102ff13422476a744ff-Paper-Conference.pdf)
- **Modeling User Retention through Generative Flow Networks** (Kuaishou-related, 2024). Venue **[UNVERIFIED]**; my recollection is KDD 2024, not confirmed. — [arXiv 2406.06043](https://arxiv.org/pdf/2406.06043)
- **Stratified Expert Cloning for Retention-Aware Recommendation at Scale** (Kuaishou + PKU, 2025). Frames retention as imitation learning instead of RL because of delayed credit assignment. A/B results: +0.098% (Kuaishou) and +0.122% (Kuaishou Lite) cumulative retention. — [alphaXiv 2504.05628](https://www.alphaxiv.org/abs/2504.05628)
- **RecoMind: A Reinforcement Learning Framework for Optimizing In-Session User Satisfaction** (2025). Builds a simulator from a trained one-step model to act as the transition function, then trains RL in it. — [arXiv 2508.00201](https://arxiv.org/html/2508.00201v1)
- **Uncovering the Deep Filter Bubble: Narrow Exposure in Short-Video Recommendation** (arXiv 2403.04511, 2024). A measurement study on large real short-video logs that labels users in or out of a bubble per time window. Uses a category hierarchy, finding narrowing at fine-grained levels. — [arXiv](https://arxiv.org/html/2403.04511)
- **Filter Bubble or Homogenization? Disentangling the Long-Term Effects of Recommendations on User Consumption Patterns** (arXiv 2402.15013, 2024). Separates intra-user diversity (filter bubble) from inter-user homogenization in long-term simulation. — [arXiv](https://arxiv.org/pdf/2402.15013)
- **SimTok: Simulating Filter Bubble on Short-video Recommender System with LLM Agents** (arXiv 2504.08742, 2025). LLM-agent users plus a recommender. Reports the bubble is most severe at category level 1 (coarse) and less at levels 2 and 3. — [arXiv](https://arxiv.org/html/2504.08742)

### Inferences
- Gao et al.'s CIRS → DORL line, plus KuaiSim, LERL and DARLR, already establishes the full recipe: learn a user model from KuaiRec/KuaiRand, add exposure-driven boredom and quit, train RL, and report cumulative reward, interaction length and category diversity. CARES evaluated on KuaiRec/KuaiRand would be directly compared to these and needs to beat DORL/CIRS/LERL as baselines.
- FeedRec and Google RecSys'21 both suggest that naive diversity rewards are not monotonic with satisfaction. This supports CARES's separate "satisfaction" and "resilience" terms, but those terms need to be grounded empirically.

### Gaps
- No full-text check of datasets for UOEP, LAAC or the ICLR 2025 paper. DNaIR's citation is unverified.
- RecSim NG and FeedRec venues were not verified this session.

## Q2: Which use learned user-state / interest-dynamics models or world models (model-based RL, decision transformers, generative user models)?

### Takeaway
Learned world models for recommendation RL are mainstream: CIRS, DORL, DARLR, the diffusion world model in R3S, energy-guided diffusion, the 2026 WMG-RL user-engagement world model, and LLM-agent simulators. What I did **not** find is a world model whose state is explicitly a *category-to-category interest transition matrix over item clusters*, used to model interest drift and adoption of new interests. That factorization is the most defensible novel angle of C1. It is a modelling choice, though, not a new paradigm.

### Cited Findings
- **DARLR: Dual-Agent Offline RL for Recommender Systems with Dynamic Reward** (arXiv 2505.07257, 2025). Model-based offline RL in which a second agent iteratively refines the reward in the world model. Evaluates diversity with a majority-category-domination metric and cites ROLeR (2024) as a related reward-shaping world-model method. Venue **[UNVERIFIED]**. — [arXiv](https://arxiv.org/html/2505.07257)
- **R3S: Reward Balancing Revisited: Enhancing Offline RL for Recommender Systems** (arXiv 2506.22112, 2025). A diffusion-based world model estimates intrinsic preferences for unlogged items, paired with an A2C policy and decaying diversity penalties. — [arXiv](https://arxiv.org/html/2506.22112)
- **Energy-Guided Diffusion Sampling for Long-Term User Behavior Prediction in RL-based Recommendation** (arXiv 2510.12815, 2025). — [arXiv](https://arxiv.org/pdf/2510.12815)
- **WMG-RL: World Model-Guided Reinforcement Learning via Counterfactual User Engagement Simulation.** Ang Li, Xin Xu, Bin Liang, Yue Ma, Fubang Zhao, Yangyang Kang, Kam-Fai Wong. arXiv 2609.01067, Sep 2026, comment "EMNLP'26". A frozen User Engagement World Model takes item=action and feedback=observation, infers user-specific dynamics, and supplies dense rewards to train a 1.7B LLM recommender policy "before real user exposure". The abstract does not mention diversity or filter bubbles. — [arXiv](https://arxiv.org/abs/2609.01067v1)
  - Closeness: **high to C1's concept (a world model as pre-exposure reward simulator).** Different state design, and it does not target diversity.
- **Reinforcing User Interest Evolution in Multi-Scenario Learning for Recommender Systems** (arXiv 2506.17682; search snippets say CIKM 2025 **[venue UNVERIFIED]**). RL modelling of interest evolution across scenarios. — [arXiv](https://arxiv.org/abs/2506.17682)
- **Agent4Rec: On Generative Agents in Recommendation** (An Zhang et al.; SIGIR 2024 per my knowledge, **[venue UNVERIFIED this session]**). 1,000 LLM agents initialized from MovieLens, each with profile, memory and action modules. Reproduced the filter bubble: iterative retraining reduced content diversity over time. **RecAgent** (Wang et al., 2023) is described as the first LLM-agent user simulator for recommendation. — [arXiv 2310.10108](https://arxiv.org/html/2310.10108v2)
- **Mirroring Users: Towards Building Preference-aligned User Simulator with User Feedback in Recommendation** (arXiv 2508.18142, 2025). — [arXiv](https://arxiv.org/html/2508.18142v1)
- A 2026 agentic-recommender roadmap survey notes that simulators already model interest drift via memory-decay rates, and that hybrid LLM-plus-statistical simulators are used to generate RL training data. — [arXiv 2607.04433](https://arxiv.org/pdf/2607.04433)
- **Long-term User Engagement Optimization through Model-agnostic Downstream Rewards Learning** (arXiv 2607.14192, 2026). Only the title was seen. — [arXiv](https://arxiv.org/pdf/2607.14192)

### Inferences
- C1 as "learned world model / simulator for RL" is **not novel** (CIRS, DORL, DARLR, R3S, WMG-RL). Only its specific state abstraction (cluster-level transition dynamics capturing interest adoption and decay) could be claimed. Reviewers will ask why a coarse Markov transition model is better than KuaiSim's or DORL's user models; CARES needs a fidelity validation (e.g., held-out transition likelihood, reproducing the narrowing curves from 2403.04511).
- Decision-transformer recommenders (e.g., DT4Rec) were not searched this session.

### Gaps
- No paper found that models user *category transitions* explicitly as the simulator state. Absence of evidence from about 25 calls is not proof. Recommend a targeted search for "interest transition", "Markov interest drift simulator", "topic transition user model".

## Q3: Industry work on interest exploration, long-term value, "interest health"

### Takeaway
Google/YouTube, Kuaishou and Spotify have all published large-scale online evidence that exploration and diversity trade short-term engagement for long-term gains: about 25% more unique topics per user, small but significant retention and DAU gains. The finding that "interest exploration has long-term value" is established industry knowledge. No paper found uses the term "interest health".

### Cited Findings
- **Long-Term Value of Exploration: Measurements, Findings and Algorithms** (Yi Su et al., Google/YouTube; WSDM 2024 per search snippets **[venue partially verified]**). Three-month experiments on a short-form video platform with billions of users. Exploration gave about +25% unique topics per user (new interest discovery), at a short-term engagement cost but with long-term satisfaction and diversity gains. — [arXiv 2305.07764](https://arxiv.org/pdf/2305.07764)
  - Closeness: **directly anticipates the "adaptive preference resilience" idea** (sustained engagement with newly discovered topics is their measured outcome).
- **User Feedback Alignment for LLM-powered Exploration in Large-scale Recommendation Systems** (Google DeepMind/YouTube, ACL 2025 Industry). LLM-driven novel-interest exploration launched in production with a high novel-item ratio and satisfaction gains. — [ACL Anthology](https://aclanthology.org/2025.acl-industry.70.pdf)
- **YouTube intent-aware (familiar vs. novel) recommendation** (Google + Stanford, 2025). Reported a +0.05% DAU gain. Source is a press article, not the paper. — [Stanford News](https://news.stanford.edu/stories/2025/09/behavioral-insights-user-intent-ai-driven-recommendations-youtube)
- **Item Level Exploration Traffic Allocation in Large-scale Recommendation Systems** (arXiv 2505.09033, 2025). — [arXiv](https://arxiv.org/pdf/2505.09033)
- **Spotify:** "Optimizing for the Long-Term Without Delay" (arXiv 2501.07761) frames long-term content-exploration satisfaction as a bandit with delayed rewards and reports substantial A/B gains — [arXiv](https://arxiv.org/pdf/2501.07761). Spotify research blog (Sep 2025) on calibrated contextual bandits for the homepage — [Spotify Research](https://research.atspotify.com/2025/9/calibrated-recommendations-with-contextual-bandits-on-spotify-homepage). Spotify engineering (Jan 2026) states that optimizing a single short-term objective reduces music discovery and harms long-term satisfaction, and that retention is measured after several weeks — [Spotify Engineering](https://engineering.atspotify.com/2026/1/why-we-use-separate-tech-stacks-for-personalization-and-experimentation)
- **Kuaishou:** RLUR (above). Stratified Expert Cloning (above). The OneRec-V2 technical report shows +0.069% 7-day retention and +0.467% stay time with a generative recommender — [alphaXiv 2508.20900](https://www.alphaxiv.org/overview/2508.20900)
- **Alibaba:** the DeepPRL online test (Q4).
- The Georgetown KGI "Better Feeds" policy report (2025) recommends continuous long-term (12-month or longer) holdout experiments. — [PDF](https://kgi.georgetown.edu/wp-content/uploads/2025/02/Better-Feeds_-Algorithms-That-Put-People-First.pdf)

### Inferences
- CARES's "resilience" term (sustained engagement with new categories) is close to YouTube's measured "unique topics per user" and its follow-up exploration work. The novelty is in turning this into an RL reward computed inside a learned simulator, not in the concept.

### Gaps
- No Meta, TikTok or Netflix paper on this was found in this session. The Spotify "engagement-diversity connection" field experiment was seen only as a citation title [UNVERIFIED].

## Q4: Is multi-objective RL with Pareto selection common in recommendation?

### Takeaway
Multi-objective recommendation with Pareto optimization is well established, and MORL with Pareto fronts has recent recommendation instances, including an Alibaba deployment. Selecting weights on a Pareto front *subject to an offline-accuracy guardrail* is standard constrained model selection. It is a sensible evaluation protocol but not a contribution in itself.

### Cited Findings
- **Deep Pareto Reinforcement Learning for Multi-Objective Recommender Systems.** Pan Li, Alexander Tuzhilin. arXiv Jul 2024 (v4 Feb 2026), **accepted at MIS Quarterly**. Learns context-dependent objective weights, optimizes both short- and long-term objectives, and reports Pareto dominance. In a controlled online experiment on Alibaba's video platform it improved three conflicting business objectives at once. — [arXiv 2407.03580](https://arxiv.org/abs/2407.03580)
- **Multi-Objective Recommendation via Multivariate Policy Learning** (arXiv 2405.02141, 2024). Learns scalarization weights tied to a long-term "North Star" reward and discusses choosing where to sit on the Pareto front. Notes that linear scalarization covers only convex fronts. — [arXiv](https://arxiv.org/pdf/2405.02141)
- General MORL weight adaptation and non-convex fronts: dynamic reward weighting (TACL 2026, arXiv 2509.11452), for LLM alignment rather than recommendation — [arXiv](https://arxiv.org/abs/2509.11452). Weighted-Chebyshev actor-critic (arXiv 2507.21397) — [arXiv](https://arxiv.org/pdf/2507.21397)

### Inferences
- If CARES uses fixed linear scalarization plus a weight grid, then picks Pareto points, it is *behind* DeepPRL (learned, contextual weights). Present C3 as a methodology or audit tool, or adopt Chebyshev scalarization to reach non-convex regions.

### Gaps
- Pre-2024 Pareto multi-objective recommendation work (e.g., Alibaba PE-LTR, RecSys 2019) was not re-verified this session.

## Q5: Who audits recommendation policies on simulated populations (pre-deployment, sock puppets)?

### Takeaway
Simulation-based filter-bubble auditing is now an active 2025-2026 topic: PersonaAct, Bubble Escape Potential, RecLoop, SimTok, Agent4Rec. Sock-puppet audits of live platforms are mature (e.g., SOAP 2025). These works audit *existing* recommenders or model families. I found none that audits *candidate RL policies before deployment as a gate in the training pipeline*. That framing is thin but defensible.

### Cited Findings
- **PersonaAct: Simulating Short-Video Users with Personalized Agents for Counterfactual Filter Bubble Auditing.** Shilong Zhao, Qinggang Yang, Zhiyi Yin, Xiaoshi Wang, Zhenxing Chen, Du Su, Xueqi Cheng. arXiv 2601.22547, Jan 2026, no venue. Personas come from automated interviews. Persona-conditioned multimodal agents are trained with SFT and RL on real traces (Bilibili named), then used to audit bubble *breadth* (content diversity) and *depth* (escape potential). Findings: content narrows significantly over interaction, and Bilibili has the strongest escape potential. — [arXiv](https://arxiv.org/abs/2601.22547)
  - Closeness: **high to C4.**
- **Quantifying the Potential to Escape Filter Bubbles: A Behavior-Aware Measure via Contrastive Simulation.** Difu Feng, Qianqian Xu, Zitai Wang, Cong Hua, Zhiyong Yang, Qingming Huang. arXiv 2512.03067, Nov 2025. Defines Bubble Escape Potential using contrastive simulated user groups. Finds an accuracy-versus-escape-potential trade-off across user groups, and that mild random recommendation does *not* reduce bubbles. — [arXiv](https://arxiv.org/abs/2512.03067)
  - Closeness: high to C4. Also directly relevant to C3's accuracy guardrail, since it gives empirical evidence of the trade-off.
- **Do Generative Recommenders Deepen the Information Cocoon? A Closed-Loop Simulation with LLM-powered User Simulators** (RecLoop). Jiyuan Yang, Gengxin Sun, Mengqi Zhang, Lingjie Wang, Yuanzi Li, Hongxi Cui, Xin Xin, Pengjie Ren. arXiv 2606.17707, Jun 2026. Closed-loop multi-cycle simulation on two Amazon datasets. Generative (semantic-ID) recommenders produce fewer exposure-level cocoons than sequential baselines such as SASRec-type models, but they concentrate in code space. — [arXiv](https://arxiv.org/abs/2606.17707)
  - Closeness: medium-high to C4 (closed-loop comparison of recommender families on simulated populations).
- **SOAP: Scrutinizing Systemic Risks in Personalized Recommender Systems Through Sock-Puppet Auditing of VLOPs** (ACM, 2025). An open-source sock-puppet framework that uses multimodal LLMs to emulate users. Targets filter bubbles and radicalization, in the context of DSA systemic-risk audits. — [ACM](https://dl.acm.org/doi/full/10.1145/3795516)
- **Auditing the audits: evaluating methodologies for social media recommender system audits** (Applied Network Science, Springer, 2024). A simulated Twitter-like platform shows audit conclusions depend on arbitrary parameters such as friend count and session length. — [Springer](https://link.springer.com/article/10.1007/s41109-024-00668-6)
- **Auditing Recommender Systems** (Interface/EU policy report, and arXiv 2302.04556) notes that sock puppets differ from real users and that platforms may detect them. — [arXiv](https://arxiv.org/pdf/2302.04556); [Interface](https://www.interface-eu.org/publications/auditing-recommender-systems)
- **How to Train Your YouTube Recommender to Avoid Unwanted Videos** (arXiv 2307.14551). A sock-puppet study of user controls. — [arXiv](https://arxiv.org/html/2307.14551v3)

### Inferences
- C4 is novel only as "audit trained RL policies across heterogeneous simulated user types (e.g., explorers, narrow users, low-activity users) before deployment", and it is weakened by UOEP's per-quantile analysis and by PersonaAct/BEP. Adopting BEP or PersonaAct-style breadth and depth metrics would make CARES's audit comparable to theirs.

### Gaps
- No paper found that frames simulation auditing as a *deployment gate for RL policies*. Not exhaustive.

## Q6: Blunt novelty verdict per CARES component

### Takeaway
Taken separately, none of the four components is novel. CIRS/DORL/KuaiSim/LERL/WMG-RL cover C1 and C2. DeepPRL and multivariate policy learning cover C3. PersonaAct, BEP and RecLoop cover C4. Any defensible novelty is narrow: (a) the explicit cluster-level interest-transition world model, (b) the "adaptive preference resilience" reward that operationalizes YouTube's measured long-term value of new-topic discovery as an RL objective, and (c) integrating these into one train-select-audit pipeline. Expect reviewers to call it incremental unless the resilience reward and transition model show clear, validated gains over DORL/CIRS/LERL in KuaiRand/KuaiSim.

### Cited Findings
- C1 (learned simulator for RL against filter bubbles) is anticipated by CIRS (TOIS 2024), DORL (SIGIR 2023) and WMG-RL (2026). — [CIRS](https://arxiv.org/abs/2204.01266v2); [DORL](https://arxiv.org/pdf/2307.04571); [WMG-RL](https://arxiv.org/abs/2609.01067v1)
- C2 (category-aware RL with diversity and long-term reward, slate setting) is anticipated by LERL (DASFAA 2026), KuaiSim's list-wise task, R3S's diversity penalties, UOEP and DeepPRL. — [LERL](https://arxiv.org/abs/2601.19585); [KuaiSim](https://arxiv.org/abs/2309.12645v2); [R3S](https://arxiv.org/html/2506.22112)
- The resilience concept is empirically anticipated by YouTube's "Long-Term Value of Exploration" (unique topics per user). — [arXiv 2305.07764](https://arxiv.org/pdf/2305.07764)
- C3 is anticipated by DeepPRL (MISQ) and multivariate policy learning (2024). — [DeepPRL](https://arxiv.org/abs/2407.03580); [2405.02141](https://arxiv.org/pdf/2405.02141)
- C4 is anticipated by PersonaAct (2026), BEP (2025), RecLoop (2026) and Agent4Rec. — [PersonaAct](https://arxiv.org/abs/2601.22547); [BEP](https://arxiv.org/abs/2512.03067); [RecLoop](https://arxiv.org/abs/2606.17707)

### Inferences
- Must-have baselines: DORL, CIRS, LERL (if code is available at github.com/1163710212/LERL), a SASRec greedy re-ranker, an MMR/DPP diversity re-ranker, and ideally UOEP.
- Riskiest point: evaluating a policy in the same learned simulator it was trained in is circular. DORL and CIRS already reduce this by using KuaiRec's fully observed matrix or KuaiSim. CARES should train in its own transition model and evaluate in an *independent* simulator (KuaiSim or an LLM-agent simulator) to make the audit claim credible.
- REINFORCE with a Plackett-Luce policy over SASRec candidates is a standard slate re-ranking setup. Treat it as an implementation choice, not a contribution.

### Gaps
- Searches for decision-transformer recommenders, Meta/TikTok/Netflix papers, and pre-2024 multi-objective Pareto recommendation work were not run within the tool budget.
- Several venues are marked [UNVERIFIED] or [partially verified] above (RLUR venue, UOEP, Agent4Rec, GFlowNet retention, CIKM 2025 RUIE, WSDM 2024 for Su et al., RecSim NG, FeedRec). Confirm them on DBLP before citing.
