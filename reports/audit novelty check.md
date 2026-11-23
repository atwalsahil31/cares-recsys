# Novelty check for the simulator-audit paper (full check, 2026-11-21)

Method: targeted web searches (simulator fidelity, uncertainty vs error, winner's curse, conformal under selection,
LLM vs learned simulators); Semantic Scholar citation chase of DORL (101 citers), KuaiRec (324), ROLeR (13);
full-text reads of Sato RecSys'24, ROLeR, R3S, UA-TWM, ACRC. Could NOT read: Coscrato & Bridge TORS'23 (UCC/ACM
block automated access), Sato TORS'26 (not found), Fan et al. ICLR'23 (abstract-level only).

## Verdict per contribution

### A1 "simulators are wrong on the items policies pick, measured on KuaiRec" -> NOT NEW
- Sato, "Calibrating the Predictions for Top-N Recommendations", RecSys 2024 (arXiv 2408.11596): uses KuaiRec's
  fully observed matrix; top-N predictions miscalibrated in BOTH directions (underestimate at ranks <=10,
  overestimate ranks 20-200) while all-item ECE looks perfect (0.001 vs ECE@N 0.070).
- Fan, Si, Zhang, "Calibration Matters: Tackling Maximization Bias in Large-scale Advertising Recommendation
  Systems", ICLR 2023: selecting the max-scored items overestimates them (winner's curse); VAD subtracts
  variance-based overestimate.
- ROLeR (CIKM 2024): shows DORL's reward prediction error on KuaiRec is high across reward intervals.
=> A1 can only be a replication/extension (to diversity-tilted policies and divergence), cited as such.

### A2 "do uncertainty signals detect simulator error on policy-selected items" -> core finding already published (Coscrato & Bridge 2023); only an extension remains
- Not tested in any recsys paper I could read: ROLeR argues uncertainty penalties suffer from inaccurate rewards
  but does not test it; R3S, UA-TWM, ACRC, DORL do not test uncertainty-vs-error.
- Indirect evidence already exists: Sato reports VAD (variance-based correction) increases calibration error
  in almost all cases on KuaiRec.
- Outside recsys it is studied: Lu et al. ICLR 2022 (offline MBRL); "Right Ranking, Wrong Scale" arXiv 2611.02699
  (robotic world model: ensemble disagreement ranks errors right, scale wrong); NeurIPS 2022 deep-ensemble analysis.
- Coscrato & Bridge, TORS 2023 (READ in full, reports/papers/coscrato_bridge_2023_tors.pdf): explicit ratings,
  MovieLens + Netflix (logged, MNAR; single chronological split), 9 estimators incl. ENSEMBLE (N=5) and RESAMPLE.
  ENSEMBLE uncertainty barely tracks error (Spearman 0.02-0.03, worst of all); they conclude "multi-modelling
  strategies are not useful for uncertainty quantification in the case of top-n recommendation", and that
  error-based estimators fail on top-n because recommended items are outliers (a selection effect).
  => The core A2 finding "ensemble disagreement is a poor error signal in recommenders, esp. on recommended items"
  is ALREADY published (on logged explicit-rating data). Remaining delta for A2: implicit feedback; errors measured
  on unexposed pairs via a fully observed matrix (they can only score rated items); the offline-RL use of the
  signal (MOPO/DORL penalties) and its effect on policies; coverage-based alternatives; remedies.

### A3 "learned vs LLM simulators on the same ground truth; shared errors" -> no prior work found
- LLM simulators' positive/acceptance bias is documented (e.g., Amazon-data studies; "Simulated Customers Never
  Walk Away" 2026). Shared bias across LLM simulators: Zerhoudi, NeurIPS 2026 workshop (opinion surveys).
- No paper found comparing learned and LLM recommender simulators against fully observed ground truth.

## Honest claim (to our knowledge, scoped)
"Prior work shows that recommender predictions are miscalibrated on selected items (Fan et al. 2023; Sato 2024)
and that offline-RL reward models err on KuaiRec (ROLeR). We ask whether the uncertainty signals used to guard
against this - ensemble disagreement, MC dropout, coverage - actually identify those errors, and whether LLM-based
simulators, a different family, err on the same pairs."
Strength: modest. A1 = replication (Sato'24, Fan'23, ROLeR). A2 = extension of Coscrato & Bridge'23 to implicit
feedback, true counterfactual errors, and offline-RL penalties. A3 = the least-covered part.

## Must cite
KuaiRec; DORL; ROLeR; R3S; Sato RecSys'24 (+TORS'26 if found); Fan ICLR'23; Coscrato & Bridge TORS'23;
Lu ICLR'22; arXiv 2611.02699; Zerhoudi'26; LLM-as-a-Judge KDD'26; Simulated Customers'26; RL4Rec reproducibility;
ACRC (arXiv 2611.01053); UA-TWM (arXiv 2609.30711).

## Open before submission
Find Sato TORS'26; read Fan ICLR'23 full;
re-run citation chase.

## Recheck: KuaiRec/KuaiRand/KuaiSim used to train and test SIMULATORS (2026-11-21, evening)
Method: Semantic Scholar forward citations with abstracts - KuaiRec 324, KuaiRand 261, KuaiSim 88 citers; filtered for
simulator + ground-truth/fully-observed terms and for LLM user-simulator papers; full-text check of the 5 closest.
- Learned-simulator use of KuaiRec small matrix as ground truth: CIRS (TOIS), DORL, ROLeR, KuaiEnv-based offline RL -
  policy evaluation, not simulator-fidelity audits (ROLeR shows DORL reward error, already noted).
- LLM-simulator papers citing KuaiRec (checked in full text):
  * UserMirrorer (ACL 2026, 2508.18142): USES KuaiRec2 but only the big log with SYNTHETIC exposure lists; accuracy on
    logged choices; explicitly not exposed-but-not-interacted items. Not ground-truth on unexposed pairs.
  * OmniBehavior (2604.08362): Kuaishou logs (not KuaiRec), 11 LLMs vs human baseline, held-out logs. KEY finding to cite:
    LLM simulators overestimate positive rates by 40-60% ("hyper-activity") and homogenise personalities.
  * APG4RecSim (SIGIR 2026), DyTA4Rec (CIKM 2025), LLM-Powered User Simulator (AAAI, 2412.16984): cite KuaiRec at most;
    evaluate on ML-1M/Amazon/Yelp held-out logs; no ground truth on unexposed items; no learned-vs-LLM fidelity audit.
- Verdict: still no paper found that scores LLM user simulators (or learned and LLM side by side) against KuaiRec's fully
  observed small matrix. Our A3 remains, to our knowledge, unclaimed. Must cite OmniBehavior and UserMirrorer as closest.
