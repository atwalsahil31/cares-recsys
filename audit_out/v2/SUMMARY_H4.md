# H4: learned vs LLM simulators on 300 test users x 200 videos

| Simulator | AUC | GAUC | ECE raw | ECE cal | greedy true Liked@10 | optimism (cal) |
|---|---|---|---|---|---|---|
| MF | 0.822 | 0.755 | 0.0131 | 0.0025 | 0.1487 | +0.0370 |
| DeepFM | 0.835 | 0.756 | 0.0035 | 0.0027 | 0.1546 | -0.0037 |
| TwoTower | 0.810 | 0.743 | 0.0036 | 0.0034 | 0.1237 | +0.0091 |
| LLM:Qwen2.5-3B-Instruct | 0.480 | 0.487 | 0.2893 | 0.0055 | 0.0430 | +0.0046 |
| LLM:Qwen2.5-7B-Instruct | 0.485 | 0.441 | 0.1366 | 0.0063 | 0.0421 | +0.0012 |
| LLM:Yi-1.5-9B-Chat | 0.386 | 0.507 | 0.5872 | 0.0075 | 0.0313 | +0.0380 |
| LLM:internlm2_5-7b-chat | 0.555 | 0.500 | 0.6367 | 0.0018 | 0.0407 | +0.0131 |
| Ensemble(all) | nan | nan | nan | nan | 0.1516 | -0.0632 |
| Ensemble(learned) | nan | nan | nan | nan | 0.1502 | -0.0002 |
| Ensemble(LLM) | nan | nan | nan | nan | 0.0302 | +0.0187 |

Personal taste vs general appeal:

| Simulator | AUC overall | GAUC within user | rho with item appeal | partial rho given appeal |
|---|---|---|---|---|
| MF | 0.822 | 0.755 | 0.683 | 0.043 |
| DeepFM | 0.835 | 0.756 | 0.570 | 0.042 |
| TwoTower | 0.810 | 0.743 | 0.556 | 0.033 |
| LLM:Qwen2.5-3B-Instruct | 0.480 | 0.487 | -0.057 | 0.002 |
| LLM:Qwen2.5-7B-Instruct | 0.485 | 0.441 | -0.158 | -0.009 |
| LLM:Yi-1.5-9B-Chat | 0.386 | 0.507 | 0.018 | -0.002 |
| LLM:internlm2_5-7b-chat | 0.555 | 0.500 | 0.027 | -0.002 |
| ItemAppeal(oracle, LOO) | 0.732 | 0.756 | 1.000 | -0.005 |

Error correlation between simulators (Spearman, calibrated, within y=0 / y=1):

- MF|DeepFM: 0.883 / 0.935
- MF|TwoTower: 0.791 / 0.733
- MF|LLM:Qwen2.5-3B-Instruct: 0.095 / 0.121
- MF|LLM:Qwen2.5-7B-Instruct: 0.106 / 0.149
- MF|LLM:Yi-1.5-9B-Chat: 0.201 / 0.270
- MF|LLM:internlm2_5-7b-chat: 0.174 / 0.086
- DeepFM|TwoTower: 0.839 / 0.749
- DeepFM|LLM:Qwen2.5-3B-Instruct: 0.113 / 0.115
- DeepFM|LLM:Qwen2.5-7B-Instruct: 0.102 / 0.145
- DeepFM|LLM:Yi-1.5-9B-Chat: 0.294 / 0.312
- DeepFM|LLM:internlm2_5-7b-chat: 0.232 / 0.102
- TwoTower|LLM:Qwen2.5-3B-Instruct: 0.048 / 0.063
- TwoTower|LLM:Qwen2.5-7B-Instruct: 0.049 / 0.018
- TwoTower|LLM:Yi-1.5-9B-Chat: 0.237 / 0.243
- TwoTower|LLM:internlm2_5-7b-chat: 0.146 / -0.004
- LLM:Qwen2.5-3B-Instruct|LLM:Qwen2.5-7B-Instruct: 0.634 / 0.626
- LLM:Qwen2.5-3B-Instruct|LLM:Yi-1.5-9B-Chat: 0.205 / 0.191
- LLM:Qwen2.5-3B-Instruct|LLM:internlm2_5-7b-chat: -0.069 / -0.082
- LLM:Qwen2.5-7B-Instruct|LLM:Yi-1.5-9B-Chat: 0.201 / 0.278
- LLM:Qwen2.5-7B-Instruct|LLM:internlm2_5-7b-chat: 0.125 / 0.152
- LLM:Yi-1.5-9B-Chat|LLM:internlm2_5-7b-chat: 0.054 / 0.008

Cross-family: {"auroc_failure_disagreement": 0.2648909464638233, "auroc_failure_knn": 0.473163335642796, "auroc_failure_neg_ucat": 0.4596454576585234, "shared_error_fraction": 0.9549644449152883}