# Related-work additions for CARES (verified 2026-11-20)

Source: user-pasted AI summary, each item checked on arXiv / RecSys site. Use only the verified fields.

| Paper | Verified | Use in CARES |
|---|---|---|
| Tang, Huang, Sang. "Mitigating Filter Bubble from the Perspective of Community Detection: A Universal Framework" (CD-CGCN). arXiv 2508.11239, 2025. Venue not confirmed. | arXiv page | Related work: model-agnostic bubble mitigation (adversarial community reweighting); optional baseline if code is public. Measures in one setting, no transfer test. |
| Sukiennik, Wang, Zeng, Gao, Li. "Simulating Filter Bubble on Short-video Recommender System with Large Language Model Agents". arXiv 2504.08742, 2025 (submitted to IJCAI 2025; acceptance not confirmed). NOT named "SimTok" on arXiv. | arXiv page | LLM-agent simulator for bubble interventions; its findings are themselves simulator-bound -> motivates our transfer question. |
| Zhang, Wang, Song, Hong. "ConAlign: Conditional Alignment Framework for Balancing Biased and Unbiased Recommendation". arXiv 2607.24092, 2026; related ACM DOI 10.1145/3773078.3831873 (venue unconfirmed; RecSys 2026 listing NOT verified). | arXiv page | Industrial debiasing vs interest collapse; reports "Valid Interest Number" with online A/B -> closest industrial analogue of APR. |
| De Toni, Purificato, Gomez, Passerini, Lepri, Consonni. "You Don't Bring Me Flowers: Mitigating Unwanted Recommendations Through Conformal Risk Control". RecSys 2025. (The "implicit feedback" wording from the summary is NOT confirmed.) | RecSys 2025 accepted list | Related work: controllable reduction of unwanted exposure. |
| PNAS 2025 "Short-term exposure to filter-bubble recommendation systems has limited polarization effects" (Liu et al.?) | NOT VERIFIED (need DOI) | Motivation: polarization effects are small -> frame CARES around exposure/discovery/homogenization, not polarization. Verify DOI before citing. |

Framing decision (from the gap review, reports/CARES research gap review.md): measurement paper first —
"Do interest-health gains survive outside the world model?"; CARES-P is a candidate remedy evaluated inside it.
Motivation = interest narrowing, discovery, homogenization (not political polarization).
