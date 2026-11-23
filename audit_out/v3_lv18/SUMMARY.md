# Audit summary
seeds: [0, 1, 2, 3, 4]

## Simulator quality (logged validation vs ground truth)
| Sim | val AUC | val ECE | small AUC | small GAUC | small ECE | mean pred | true rate |
|---|---|---|---|---|---|---|---|
| MF | 0.727 | 0.0689 | 0.835 | 0.819 | 0.0142 | 0.3208 | 0.3268 |
| DeepFM | 0.755 | 0.0333 | 0.835 | 0.820 | 0.0095 | 0.3197 | 0.3268 |
| TwoTower | 0.756 | 0.0349 | 0.810 | 0.804 | 0.0110 | 0.3246 | 0.3268 |

## H1/H2 optimism (held-out member prediction - true Liked@10)
| Sim | policy | true Liked | optimism [95% CI] | -log exp share |
|---|---|---|---|---|
| MF | greedy_a0 | 0.9097 | -0.0307 [-0.0377, -0.0235] | 8.41 |
| MF | greedy_a0.1 | 0.9076 | -0.0292 [-0.0363, -0.0221] | 8.38 |
| MF | greedy_a0.25 | 0.9000 | -0.0273 [-0.0339, -0.0203] | 8.39 |
| MF | greedy_a0.5 | 0.8739 | -0.0233 [-0.0297, -0.0167] | 8.48 |
| MF | greedy_a1 | 0.8164 | -0.0165 [-0.0233, -0.0087] | 8.55 |
| MF | greedy_a2 | 0.7553 | -0.0136 [-0.0218, -0.0050] | 8.52 |
| MF | gumbel_t0.5 | 0.7665 | -0.0177 [-0.0227, -0.0124] | 8.51 |
| MF | gumbel_t1 | 0.6411 | -0.0090 [-0.0150, -0.0036] | 8.55 |
| MF | gumbel_t2 | 0.5148 | -0.0044 [-0.0103, +0.0005] | 8.61 |
| MF | rho(divergence, optimism) | | 0.90 [0.7999999999999999, 0.9333333333333332] | |
| DeepFM | greedy_a0 | 0.9087 | -0.0368 [-0.0437, -0.0298] | 8.11 |
| DeepFM | greedy_a0.1 | 0.9074 | -0.0377 [-0.0445, -0.0307] | 8.11 |
| DeepFM | greedy_a0.25 | 0.9007 | -0.0407 [-0.0475, -0.0342] | 8.15 |
| DeepFM | greedy_a0.5 | 0.8694 | -0.0374 [-0.0436, -0.0311] | 8.22 |
| DeepFM | greedy_a1 | 0.8119 | -0.0338 [-0.0410, -0.0264] | 8.33 |
| DeepFM | greedy_a2 | 0.7505 | -0.0305 [-0.0387, -0.0224] | 8.42 |
| DeepFM | gumbel_t0.5 | 0.7539 | -0.0320 [-0.0371, -0.0268] | 8.48 |
| DeepFM | gumbel_t1 | 0.6326 | -0.0245 [-0.0303, -0.0188] | 8.58 |
| DeepFM | gumbel_t2 | 0.5053 | -0.0128 [-0.0187, -0.0073] | 8.64 |
| DeepFM | rho(divergence, optimism) | | 0.87 [0.39999999999999997, 0.9333333333333332] | |
| TwoTower | greedy_a0 | 0.9050 | -0.0718 [-0.0789, -0.0633] | 8.55 |
| TwoTower | greedy_a0.1 | 0.9004 | -0.0685 [-0.0760, -0.0602] | 8.52 |
| TwoTower | greedy_a0.25 | 0.8873 | -0.0635 [-0.0712, -0.0558] | 8.56 |
| TwoTower | greedy_a0.5 | 0.8556 | -0.0573 [-0.0656, -0.0495] | 8.55 |
| TwoTower | greedy_a1 | 0.7932 | -0.0486 [-0.0567, -0.0403] | 8.57 |
| TwoTower | greedy_a2 | 0.7380 | -0.0446 [-0.0533, -0.0354] | 8.61 |
| TwoTower | gumbel_t0.5 | 0.7172 | -0.0269 [-0.0333, -0.0205] | 8.57 |
| TwoTower | gumbel_t1 | 0.5937 | -0.0112 [-0.0180, -0.0044] | 8.62 |
| TwoTower | gumbel_t2 | 0.4787 | +0.0002 [-0.0063, +0.0069] | 8.65 |
| TwoTower | rho(divergence, optimism) | | 0.95 [0.9500000000000001, 0.9500000000000001] | |

## H3 detectors on policy-selected pairs (AUROC for failure = recommended video not liked)
| Sim | detector | AUROC failure | Spearman |err| | cell rho |bias| |
|---|---|---|---|---|
| MF | ens_std | 0.703 (p-strat 0.495) | 0.733 | 0.124 |
| MF | mc_dropout | 0.632 (p-strat 0.519) | 0.588 | 0.068 |
| MF | cross_family | 0.573 (p-strat 0.545) | 0.274 | 0.131 |
| MF | knn_dist | 0.642 (p-strat 0.540) | 0.325 | -0.009 |
| MF | neg_item_cov | 0.512 (p-strat 0.522) | 0.014 | 0.011 |
| MF | neg_ucat_cov | 0.637 (p-strat 0.540) | 0.326 | 0.144 |
| MF | shared-error fraction (selected/random) | 0.985 / 0.988 | | |
| DeepFM | ens_std | 0.667 (p-strat 0.489) | 0.655 | 0.108 |
| DeepFM | mc_dropout | 0.642 (p-strat 0.499) | 0.611 | 0.084 |
| DeepFM | cross_family | 0.562 (p-strat 0.525) | 0.242 | 0.159 |
| DeepFM | knn_dist | 0.633 (p-strat 0.539) | 0.306 | -0.010 |
| DeepFM | neg_item_cov | 0.519 (p-strat 0.502) | 0.059 | 0.014 |
| DeepFM | neg_ucat_cov | 0.637 (p-strat 0.536) | 0.339 | 0.143 |
| DeepFM | shared-error fraction (selected/random) | 0.976 / 0.980 | | |
| TwoTower | ens_std | 0.590 (p-strat 0.502) | 0.453 | 0.133 |
| TwoTower | mc_dropout | 0.616 (p-strat 0.591) | 0.414 | 0.064 |
| TwoTower | cross_family | 0.578 (p-strat 0.532) | 0.403 | 0.287 |
| TwoTower | knn_dist | 0.661 (p-strat 0.558) | 0.351 | -0.001 |
| TwoTower | neg_item_cov | 0.475 (p-strat 0.492) | -0.064 | -0.008 |
| TwoTower | neg_ucat_cov | 0.635 (p-strat 0.552) | 0.307 | 0.097 |
| TwoTower | shared-error fraction (selected/random) | 0.975 / 0.978 | | |

## H5 frontier: mean true Liked minus ensemble-penalty frontier at matched entropy
| Sim | method | diff [95% CI] |
|---|---|---|
| MF | none | -0.0000 [+0.0000, +0.0000] | lift -0.0103 [-0.0187, -0.0020] |
| MF | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| MF | mc_dropout | -0.0004 [-0.0011, +0.0000] | lift +0.0054 [+0.0012, +0.0102] |
| MF | cross_family | +0.0000 [+0.0000, +0.0000] | lift -0.0102 [-0.0182, -0.0020] |
| MF | knn_dist | +0.0014 [+0.0000, +0.0033] | lift -0.0109 [-0.0189, -0.0032] |
| MF | neg_item_cov | +0.0001 [-0.0002, +0.0006] | lift +0.0106 [+0.0038, +0.0173] |
| MF | neg_ucat_cov | +0.0016 [+0.0000, +0.0036] | lift -0.0106 [-0.0188, -0.0029] |
| MF | recal_full_b10 | -0.0242 [-0.0306, -0.0180] | lift -0.0074 [-0.0156, +0.0000] |
| MF | recal_full_b50 | -0.0308 [-0.0369, -0.0255] | lift -0.0071 [-0.0152, +0.0007] |
| MF | recal_full_b200 | -0.0309 [-0.0373, -0.0256] | lift -0.0076 [-0.0158, +0.0006] |
| MF | recal_platt_b50 | -0.0226 [-0.0270, -0.0188] | lift -0.0103 [-0.0187, -0.0020] |
| MF | recal_logs | -0.0214 [-0.0273, -0.0151] | lift -0.0060 [-0.0140, +0.0015] |
| DeepFM | none | -0.0004 [-0.0041, +0.0000] | lift -0.0119 [-0.0196, -0.0040] |
| DeepFM | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| DeepFM | mc_dropout | -0.0003 [-0.0009, +0.0000] | lift +0.0081 [+0.0027, +0.0129] |
| DeepFM | cross_family | -0.0004 [-0.0041, +0.0001] | lift -0.0090 [-0.0147, -0.0027] |
| DeepFM | knn_dist | +0.0027 [+0.0000, +0.0035] | lift -0.0119 [-0.0196, -0.0040] |
| DeepFM | neg_item_cov | +0.0001 [-0.0001, +0.0004] | lift +0.0163 [+0.0090, +0.0236] |
| DeepFM | neg_ucat_cov | +0.0032 [+0.0000, +0.0038] | lift -0.0119 [-0.0196, -0.0040] |
| DeepFM | recal_full_b10 | -0.0185 [-0.0236, -0.0145] | lift -0.0127 [-0.0209, -0.0047] |
| DeepFM | recal_full_b50 | -0.0273 [-0.0313, -0.0234] | lift -0.0120 [-0.0208, -0.0037] |
| DeepFM | recal_full_b200 | -0.0267 [-0.0313, -0.0221] | lift -0.0125 [-0.0215, -0.0038] |
| DeepFM | recal_platt_b50 | -0.0240 [-0.0289, -0.0206] | lift -0.0121 [-0.0202, -0.0040] |
| DeepFM | recal_logs | -0.0166 [-0.0210, -0.0133] | lift -0.0124 [-0.0205, -0.0047] |
| TwoTower | none | -0.0001 [-0.0020, +0.0000] | lift -0.0042 [-0.0116, +0.0000] |
| TwoTower | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| TwoTower | mc_dropout | +0.0018 [-0.0000, +0.0024] | lift +0.0087 [+0.0035, +0.0139] |
| TwoTower | cross_family | -0.0001 [-0.0020, +0.0000] | lift -0.0015 [-0.0065, +0.0030] |
| TwoTower | knn_dist | +0.0073 [+0.0002, +0.0086] | lift -0.0041 [-0.0116, +0.0000] |
| TwoTower | neg_item_cov | +0.0019 [+0.0000, +0.0035] | lift +0.0122 [+0.0055, +0.0192] |
| TwoTower | neg_ucat_cov | +0.0070 [+0.0000, +0.0080] | lift -0.0042 [-0.0116, +0.0000] |
| TwoTower | recal_full_b10 | -0.0244 [-0.0334, -0.0164] | lift -0.0071 [-0.0154, -0.0012] |
| TwoTower | recal_full_b50 | -0.0302 [-0.0359, -0.0246] | lift -0.0068 [-0.0149, -0.0007] |
| TwoTower | recal_full_b200 | -0.0206 [-0.0308, -0.0147] | lift -0.0076 [-0.0156, -0.0016] |
| TwoTower | recal_platt_b50 | -0.0294 [-0.0339, -0.0257] | lift -0.0042 [-0.0118, +0.0000] |
| TwoTower | recal_logs | -0.0162 [-0.0250, -0.0116] | lift -0.0065 [-0.0141, -0.0009] |

## Conformal coverage (target 0.9)
| Sim | set | split | Mondrian |
|---|---|---|---|
| MF | random | 0.955 | 0.950 |
| MF | selected | 0.959 | 0.938 |
| DeepFM | random | 0.923 | 0.923 |
| DeepFM | selected | 0.931 | 0.921 |
| TwoTower | random | 0.919 | 0.919 |
| TwoTower | selected | 0.933 | 0.914 |

## Selection strength: top-10 from random pools (coverage target 0.9)
| Sim | pool | coverage | optimism | true liked |
|---|---|---|---|---|
| MF | 16 | 0.962 | +0.0023 | 0.4510 |
| MF | 40 | 0.967 | -0.0073 | 0.6501 |
| MF | 200 | 0.947 | -0.0142 | 0.7879 |
| MF | all | 0.961 | -0.0307 | 0.9097 |
| DeepFM | 16 | 0.920 | -0.0144 | 0.4543 |
| DeepFM | 40 | 0.925 | -0.0234 | 0.6471 |
| DeepFM | 200 | 0.911 | -0.0308 | 0.7884 |
| DeepFM | all | 0.943 | -0.0367 | 0.9085 |
| TwoTower | 16 | 0.917 | +0.0033 | 0.4492 |
| TwoTower | 40 | 0.927 | -0.0137 | 0.6247 |
| TwoTower | 200 | 0.911 | -0.0354 | 0.7764 |
| TwoTower | all | 0.942 | -0.0718 | 0.9050 |

## Aggregated cells (label noise removed): shared-error fraction and ens-std vs |bias|
| Sim | level | cells | ens shared raw | ens shared noise-corr | cross-family shared noise-corr | rho(ens std,|bias|) | partial given pred |
|---|---|---|---|---|---|---|---|
| MF | item | 3327 | 0.850 | 0.841 | 0.609 | 0.326 | 0.190 |
| MF | user | 988 | 0.858 | 0.856 | 0.655 | 0.027 | 0.021 |
| DeepFM | item | 3327 | 0.685 | 0.664 | 0.609 | 0.349 | 0.160 |
| DeepFM | user | 988 | 0.788 | 0.785 | 0.655 | 0.046 | 0.022 |
| TwoTower | item | 3327 | 0.849 | 0.846 | 0.609 | 0.310 | 0.183 |
| TwoTower | user | 988 | 0.849 | 0.847 | 0.655 | 0.089 | 0.040 |

## Holm-adjusted tests
| test | p | p_holm |
|---|---|---|
| H1 MF greedy optimism>0 | 1 | 1 |
| H2 MF optimism(a=2)>optimism(a=0) | 0 | 0 |
| H3 MF coverage AUROC > ensemble AUROC | 0.9989 | 1 |
| H5 MF neg_ucat_cov frontier > ens_std frontier | 0.508 | 1 |
| H5 MF knn_dist frontier > ens_std frontier | 0.064 | 0.768 |
| H5 MF recal_full_b50 frontier > ens_std frontier | 1 | 1 |
| H1 DeepFM greedy optimism>0 | 1 | 1 |
| H2 DeepFM optimism(a=2)>optimism(a=0) | 0.0925 | 0.925 |
| H3 DeepFM coverage AUROC > ensemble AUROC | 0.9797 | 1 |
| H5 DeepFM neg_ucat_cov frontier > ens_std frontier | 0.08 | 0.88 |
| H5 DeepFM knn_dist frontier > ens_std frontier | 0.046 | 0.644 |
| H5 DeepFM recal_full_b50 frontier > ens_std frontier | 1 | 1 |
| H1 TwoTower greedy optimism>0 | 1 | 1 |
| H2 TwoTower optimism(a=2)>optimism(a=0) | 0 | 0 |
| H3 TwoTower coverage AUROC > ensemble AUROC | 0.002572 | 0.03859 |
| H5 TwoTower neg_ucat_cov frontier > ens_std frontier | 0.048 | 0.644 |
| H5 TwoTower knn_dist frontier > ens_std frontier | 0 | 0 |
| H5 TwoTower recal_full_b50 frontier > ens_std frontier | 1 | 1 |