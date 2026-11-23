# Pre-registration: ground-truth audit of recommender simulators and uncertainty penalties

Written 2026-11-21, BEFORE any audit run. Committed to git so the timestamp is verifiable.
Any deviation from this plan will be listed in the paper's "Deviations" paragraph.

## Setting
- Logged data: KuaiRec big_matrix (12.53M exposures, 7,176 users, 10,728 videos), produced by the platform policy.
- Ground truth: KuaiRec small_matrix (1,411 users x 3,327 videos, ~99.7% observed).
- Verified before writing: big_matrix contains 0 rows on (small users x small videos). Every ground-truth pair is
  unseen by every simulator; users and videos are each seen with other partners.
- Outcome: liked = watch_ratio >= 2 (base rate 4.65% on small, 7.47% on big). Secondary: watch_ratio clipped to [0,5].
- Small-matrix users are split once (seed 2026) into dev (30%) and test (70%). All headline numbers are on test users.

## Simulators (each trained 5 seeds x 5 bootstrap members on big_matrix only)
1. MF: logistic matrix factorisation.
2. DeepFM (KuaiEnv/DORL-style user-item reward model): ids + user features + video tags.
3. Two-tower with history: user encoded from liked videos in an earlier time window (no target leakage).
4. LLM simulators (zero-shot, persona from history captions): Qwen2.5-7B-Instruct, Qwen2.5-3B-Instruct,
   Yi-1.5-9B-Chat, InternLM2.5-7B-Chat, on 300 test users x 200 random videos.

## Policies (slate size 10, scored on test users)
Simulator-greedy; diversity-tilted greedy (novel-category bonus alpha in {0.25,0.5,1,2} + within-slate category
repeat penalty); Gumbel-top-k sampling (tau in {0.5,1,2}); popularity; exposure-proportional (logging proxy); random;
penalised variants (score - lambda * detector, lambda in {0.25,0.5,1,2,4}, detector z-scored); recalibrated variants.

## Uncertainty / error detectors (per user-video pair)
Deep-ensemble std (MOPO/DORL); MC-dropout std; cross-family std (learned and LLM); SUMO-style kNN distance to the
user's logged videos; item exposure coverage; user-category coverage; split-conformal and Mondrian (category)
conformal intervals calibrated on the logged validation window.

## Hypotheses (each tested with user-level bootstrap, B=1000, and across 5 seeds; Holm correction over H1-H5)
- H1 (optimism): for simulator-greedy and diversity-tilted policies, predicted Liked@10 exceeds true Liked@10
  (held-out ensemble member used as the predictor). Optimism increases with policy divergence from the logging
  distribution: Spearman rho(divergence, optimism) > 0 across policies.
- H2 (diversity hides cost): optimism on Liked@10 increases with the diversity tilt alpha, i.e. simulators understate
  the engagement cost of diversity.
- H3 (detector quality): on policy-selected pairs, ensemble std ranks absolute error worse (AUROC, Spearman) than
  coverage-based detectors (kNN distance, user-category coverage). We also report the shared-error fraction:
  share of ensemble error not explained by member disagreement.
- H4 (shared bias across families): errors of learned and LLM simulators are positively correlated on the same pairs,
  so cross-family disagreement also misses a substantial part of the error.
- H5 (remedy): at matched true slate diversity, policies built from (a) coverage-penalised scores or (b) scores
  recalibrated on a small randomized-exposure slice from dev users reach higher true Liked@10 than
  ensemble-std-penalised (MOPO/DORL-style) policies. Compared by true Liked vs true diversity frontiers on test users.

Each hypothesis is reported whether it holds or not. A negative H3/H5 (ensemble disagreement works as well) is
reported as a validation of current practice.

## Fixed analysis choices
- Divergence: KL between the policy's slate category distribution and the logged exposure category distribution,
  plus mean -log exposure share of recommended videos.
- Lambda selection: (i) full frontier (no selection, primary); (ii) held-out member (no ground truth);
  (iii) dev-user selection (uses the randomized slice; only for the recalibration comparison).
- No hyperparameter is tuned on test users.

## Addendum B (2026-11-22, before running): LLM user simulators as the headline (A3 extension)
Written after the zero-shot LLM results and prompt variants were known; these analyses are fixed now and will be
reported whatever they show.
- B1 Policy-ranking fidelity (A/B replacement): on the 300 test users x 200 videos, a fixed set of policies
  (greedy top-10 by each learned simulator, popularity, random, diversity-tilted, each LLM's own greedy) is valued by
  (i) real responses, (ii) each LLM simulator, (iii) each learned simulator. Report Kendall/Spearman rank agreement
  with the real ranking and whether the real winner is picked; user-level bootstrap.
- B2 Population fidelity: predicted vs real engagement rate, per-user rate distribution (Wasserstein), category-level
  preference correlation, and between-user spread (homogenisation).
- B3 Cross-domain: the same zero-shot LLM simulators on Coat (fashion; ratings on 16 random items per user; item
  described by its one-hot attributes, user by attributes + self-selected rated items). Label: rating >= 4.
- B4 Fine-tuned LLM simulator: Qwen2.5-7B-Instruct + LoRA fine-tuned on KuaiRec big-matrix logs (same prompt format,
  label watch_ratio >= 2, users/videos disjoint from the ground-truth pairs by construction), evaluated on the same
  300 x 200 ground-truth subset.
- B5 Agent framework: Agent4Rec-style two stage - the LLM writes a taste profile from the history, then judges each
  candidate from the profile (Qwen2.5-7B and 32B-AWQ).
No further LLM variants will be added after these.
- B6 (added 2026-11-22, before running): LLM simulators on MIND (English news; MINDsmall train week via Kaggle mirror
  arashnic/mind-news-dataset; last day = test). Ground truth = real impressions (shown + clicked; not randomised).
  300 test users. LLMs: Qwen2.5-7B, Qwen2.5-32B-AWQ, Phi-3.5-mini. Learned: MiniLM content + CTR logistic model;
  popularity. Metrics: impression-level AUC with bootstrap CI, mean predicted vs real click rate, top-1/top-3 real click.

- Deviation (B4): fine-tuning Qwen2.5-7B ran out of memory on a 16 GB T4 twice (batch 4 and batch 1); B4 uses Qwen2.5-3B-Instruct instead, with its own zero-shot baseline in the same prompt format.
- Addendum C (2026-11-22, after external reviews, before running): (C1) LLM given platform statistics (user's own rewatch
  rate and the video's smoothed rewatch rate, both from training logs only), Qwen2.5-7B (300 users) and 32B-AWQ (100 users);
  (C2) duration-only baseline and duration-binned AUC; (C3) information-matched trained baseline (no IDs; same 20-video
  history, candidate caption/category/duration); (C4) policy values, regret and bootstrap winner frequencies; (C5)
  sensitivity of the shared-error decomposition. These are exploratory additions requested by reviewers.

## Addendum D/E (2026-11-22, second external review; exploratory, recorded before the cold-start and learning-curve runs finished)
- D1 optimisation-strength sweep (popularity-to-simulator mixtures, alpha 0..1); practitioner rule: alpha chosen on a random half of users by the simulator's own calibrated estimate, reported on the other half.
- D2 candidate-pool robustness: 20 draws of 50/100/150 of the 200 candidates (seed 3), full and neutral menus.
- D3 paired user-bootstrap intervals; sources of variation (users, candidates, training seeds).
- Recalibration: cross-fitted Platt scaling over two halves of users.
- Protocol checks (protocol_checks.py).
- E cold-start: 100 of the 200 candidate videos (seed 11) removed from all logs; trained simulators, fine-tuned LLM and information-matched model retrained; evaluated on cold vs warm candidates. Planned reading: if the fine-tuned LLM does not exceed the information-matched model on cold videos, we report that content plus behavioural supervision, not the LLM, explains cold-start performance.
- Learning curve: fine-tuned LLM on nested subsets (500/1,000/2,000/4,000 of the same 8,000 examples); optional, reported only if completed.
- DR/PPI evaluation with a random-exposure label budget (ppi_ope.py); supporting analysis, no method claim.
- Deviation: the fine-tuned LLM cold-start run uses an fp16 LoRA on P100 or the original 4-bit QLoRA on T4, whichever GPU is available first.
- Outcome E (2026-11-23): the fp16/P100 path diverged (NaN); the cold-start fine-tuned LLM used the original 4-bit QLoRA on T4. Fine-tuned LLM does not exceed the information-matched model on cold videos (paired AUC -0.015 [-0.027, -0.002]) -> reported as planned. Learning curve not run (GPU quota exhausted); no data-efficiency claim.

## Addendum F (2026-11-23, self-review; exploratory, recorded before the menu analyses were re-run)
- F1 named recommenders: BPR-MF (Rendle 2009), LightGCN (He 2020; 3 layers) and SASRec (Kang & McAuley 2018; 2 blocks,
  full softmax) trained on the same KuaiRec training logs (timestamp < t80, positives watch ratio >= 2), plus MostPop
  (liked-count popularity in the training logs). Early stopping on a random 5% holdout of training positives; quality
  reported on the logged validation period and on DEV-user ground truth only. Recommenders only (never simulators).
  Added to every menu (full and neutral; candidate pools D2; practitioner reference in D1; cold-start E, retrained
  without the cold videos). Seeds 0-2 (seed 0 in main tables; 1-2 as sensitivity).
- F2 decision validity on Coat: 16 random candidates per user, top-3 selection (top-5 sensitivity), trained and B3 LLM
  simulators, named BPR-MF and LightGCN trained on Coat's self-selected ratings; SASRec not applicable (no timestamps).
- Planned reading: if conclusions on Q2/Q3 change when established recommenders are on the menu, the paper reports the
  new numbers as primary and the old menus as a sensitivity analysis.
