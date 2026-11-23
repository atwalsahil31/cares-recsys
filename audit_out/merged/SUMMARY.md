# Audit summary
seeds: [0, 1, 2, 3, 4]

## Simulator quality (logged validation vs ground truth)
| Sim | val AUC | val ECE | small AUC | small GAUC | small ECE | mean pred | true rate |
|---|---|---|---|---|---|---|---|
| MF | 0.758 | 0.0053 | 0.832 | 0.804 | 0.0099 | 0.0516 | 0.0465 |
| DeepFM | 0.771 | 0.0171 | 0.845 | 0.805 | 0.0019 | 0.0462 | 0.0465 |
| TwoTower | 0.778 | 0.0111 | 0.821 | 0.789 | 0.0029 | 0.0472 | 0.0465 |

## H1/H2 optimism (held-out member prediction - true Liked@10)
| Sim | policy | true Liked | optimism [95% CI] | -log exp share |
|---|---|---|---|---|
| MF | greedy_a0 | 0.6608 | -0.1263 [-0.1372, -0.1142] | 8.12 |
| MF | greedy_a0.1 | 0.6590 | -0.1268 [-0.1381, -0.1142] | 8.15 |
| MF | greedy_a0.25 | 0.6557 | -0.1298 [-0.1414, -0.1171] | 8.23 |
| MF | greedy_a0.5 | 0.6368 | -0.1243 [-0.1352, -0.1118] | 8.25 |
| MF | greedy_a1 | 0.5911 | -0.1069 [-0.1171, -0.0953] | 8.31 |
| MF | greedy_a2 | 0.4679 | -0.0719 [-0.0821, -0.0605] | 8.51 |
| MF | gumbel_t0.5 | 0.4208 | -0.0600 [-0.0669, -0.0524] | 8.70 |
| MF | gumbel_t1 | 0.1665 | -0.0090 [-0.0131, -0.0047] | 8.90 |
| MF | gumbel_t2 | 0.0784 | +0.0055 [+0.0023, +0.0085] | 8.81 |
| MF | rho(divergence, optimism) | | 0.92 [0.8333333333333333, 0.9666666666666667] | |
| DeepFM | greedy_a0 | 0.6634 | -0.0605 [-0.0716, -0.0487] | 8.22 |
| DeepFM | greedy_a0.1 | 0.6635 | -0.0619 [-0.0726, -0.0498] | 8.23 |
| DeepFM | greedy_a0.25 | 0.6590 | -0.0651 [-0.0762, -0.0530] | 8.30 |
| DeepFM | greedy_a0.5 | 0.6371 | -0.0642 [-0.0750, -0.0524] | 8.32 |
| DeepFM | greedy_a1 | 0.5689 | -0.0543 [-0.0642, -0.0428] | 8.42 |
| DeepFM | greedy_a2 | 0.4602 | -0.0397 [-0.0499, -0.0288] | 8.55 |
| DeepFM | gumbel_t0.5 | 0.4989 | -0.0446 [-0.0531, -0.0357] | 8.43 |
| DeepFM | gumbel_t1 | 0.2376 | -0.0190 [-0.0238, -0.0139] | 8.62 |
| DeepFM | gumbel_t2 | 0.0917 | -0.0012 [-0.0043, +0.0016] | 8.68 |
| DeepFM | rho(divergence, optimism) | | 0.85 [0.75, 0.9500000000000001] | |
| TwoTower | greedy_a0 | 0.6649 | -0.1034 [-0.1146, -0.0906] | 8.56 |
| TwoTower | greedy_a0.1 | 0.6609 | -0.0990 [-0.1103, -0.0859] | 8.54 |
| TwoTower | greedy_a0.25 | 0.6510 | -0.0935 [-0.1046, -0.0809] | 8.54 |
| TwoTower | greedy_a0.5 | 0.6219 | -0.0844 [-0.0957, -0.0718] | 8.54 |
| TwoTower | greedy_a1 | 0.5501 | -0.0633 [-0.0733, -0.0517] | 8.57 |
| TwoTower | greedy_a2 | 0.4406 | -0.0358 [-0.0459, -0.0254] | 8.60 |
| TwoTower | gumbel_t0.5 | 0.4692 | -0.0518 [-0.0604, -0.0428] | 8.59 |
| TwoTower | gumbel_t1 | 0.2013 | -0.0099 [-0.0146, -0.0052] | 8.70 |
| TwoTower | gumbel_t2 | 0.0865 | -0.0007 [-0.0037, +0.0024] | 8.71 |
| TwoTower | rho(divergence, optimism) | | 0.85 [0.8499999999999999, 0.8499999999999999] | |

## H3 detectors on policy-selected pairs (AUROC for failure = recommended video not liked)
| Sim | detector | AUROC failure | Spearman |err| | cell rho |bias| |
|---|---|---|---|---|
| MF | ens_std | 0.390 | 0.182 | 0.305 |
| MF | mc_dropout | 0.355 | 0.284 | 0.209 |
| MF | cross_family | 0.458 | 0.115 | 0.333 |
| MF | knn_dist | 0.603 | -0.173 | 0.143 |
| MF | neg_item_cov | 0.547 | -0.039 | 0.135 |
| MF | neg_ucat_cov | 0.565 | -0.095 | 0.189 |
| MF | shared-error fraction (selected/random) | 0.985 / 0.995 | | |
| DeepFM | ens_std | 0.452 | 0.148 | 0.515 |
| DeepFM | mc_dropout | 0.360 | 0.252 | 0.463 |
| DeepFM | cross_family | 0.451 | 0.101 | 0.349 |
| DeepFM | knn_dist | 0.598 | -0.119 | 0.104 |
| DeepFM | neg_item_cov | 0.538 | 0.011 | 0.047 |
| DeepFM | neg_ucat_cov | 0.568 | -0.074 | 0.161 |
| DeepFM | shared-error fraction (selected/random) | 0.971 / 0.986 | | |
| TwoTower | ens_std | 0.418 | 0.163 | 0.531 |
| TwoTower | mc_dropout | 0.336 | 0.265 | 0.393 |
| TwoTower | cross_family | 0.469 | 0.079 | 0.404 |
| TwoTower | knn_dist | 0.604 | -0.140 | 0.105 |
| TwoTower | neg_item_cov | 0.521 | -0.009 | 0.018 |
| TwoTower | neg_ucat_cov | 0.563 | -0.104 | 0.128 |
| TwoTower | shared-error fraction (selected/random) | 0.968 / 0.987 | | |

## H5 frontier: mean true Liked minus ensemble-penalty frontier at matched entropy
| Sim | method | diff [95% CI] |
|---|---|---|
| MF | none | +0.0000 [+0.0000, +0.0000] |
| MF | ens_std | +0.0000 [+0.0000, +0.0000] |
| MF | mc_dropout | -0.0050 [-0.0113, +0.0000] |
| MF | cross_family | -0.0047 [-0.0109, +0.0000] |
| MF | knn_dist | +0.0004 [+0.0001, +0.0007] |
| MF | neg_item_cov | +0.0138 [+0.0101, +0.0178] |
| MF | neg_ucat_cov | +0.0014 [+0.0008, +0.0027] |
| MF | recal_full_b10 | -0.0047 [-0.0078, +0.0016] |
| MF | recal_full_b50 | -0.0100 [-0.0152, -0.0031] |
| MF | recal_full_b200 | -0.0047 [-0.0095, +0.0019] |
| MF | recal_platt_b50 | -0.0117 [-0.0146, -0.0091] |
| MF | recal_logs | +0.0000 [-0.0057, +0.0075] |
| DeepFM | none | -0.0035 [-0.0056, -0.0020] |
| DeepFM | ens_std | +0.0000 [+0.0000, +0.0000] |
| DeepFM | mc_dropout | -0.0072 [-0.0133, -0.0021] |
| DeepFM | cross_family | -0.0033 [-0.0120, +0.0007] |
| DeepFM | knn_dist | -0.0033 [-0.0056, -0.0014] |
| DeepFM | neg_item_cov | +0.0159 [+0.0104, +0.0216] |
| DeepFM | neg_ucat_cov | +0.0066 [+0.0034, +0.0100] |
| DeepFM | recal_full_b10 | -0.0375 [-0.0441, -0.0320] |
| DeepFM | recal_full_b50 | -0.0293 [-0.0351, -0.0223] |
| DeepFM | recal_full_b200 | -0.0244 [-0.0305, -0.0184] |
| DeepFM | recal_platt_b50 | -0.0168 [-0.0202, -0.0138] |
| DeepFM | recal_logs | -0.0326 [-0.0434, -0.0221] |
| TwoTower | none | +0.0000 [+0.0000, +0.0000] |
| TwoTower | ens_std | +0.0000 [+0.0000, +0.0000] |
| TwoTower | mc_dropout | -0.0013 [-0.0081, +0.0000] |
| TwoTower | cross_family | +0.0034 [+0.0024, +0.0063] |
| TwoTower | knn_dist | +0.0019 [+0.0000, +0.0053] |
| TwoTower | neg_item_cov | +0.0169 [+0.0143, +0.0196] |
| TwoTower | neg_ucat_cov | +0.0136 [+0.0111, +0.0159] |
| TwoTower | recal_full_b10 | -0.0233 [-0.0291, -0.0199] |
| TwoTower | recal_full_b50 | -0.0049 [-0.0107, +0.0036] |
| TwoTower | recal_full_b200 | +0.0005 [-0.0056, +0.0082] |
| TwoTower | recal_platt_b50 | -0.0093 [-0.0112, -0.0078] |
| TwoTower | recal_logs | -0.0162 [-0.0240, -0.0039] |

## Conformal coverage (target 0.9)
| Sim | set | split | Mondrian |
|---|---|---|---|
| MF | random | 0.938 | 0.943 |
| MF | selected | 0.062 | 0.310 |
| DeepFM | random | 0.943 | 0.945 |
| DeepFM | selected | 0.200 | 0.402 |
| TwoTower | random | 0.944 | 0.944 |
| TwoTower | selected | 0.190 | 0.398 |

## Holm-adjusted tests
| test | p | p_holm |
|---|---|---|
| H1 MF greedy optimism>0 | 1 | 1 |
| H2 MF optimism(a=2)>optimism(a=0) | 0 | 0 |
| H3 MF coverage AUROC > ensemble AUROC | 6.21e-06 | 7.452e-05 |
| H5 MF neg_ucat_cov frontier > ens_std frontier | 0 | 0 |
| H5 MF knn_dist frontier > ens_std frontier | 0.014 | 0.14 |
| H5 MF recal_full_b50 frontier > ens_std frontier | 0.992 | 1 |
| H1 DeepFM greedy optimism>0 | 1 | 1 |
| H2 DeepFM optimism(a=2)>optimism(a=0) | 0 | 0 |
| H3 DeepFM coverage AUROC > ensemble AUROC | 0.0001711 | 0.001882 |
| H5 DeepFM neg_ucat_cov frontier > ens_std frontier | 0.016 | 0.144 |
| H5 DeepFM knn_dist frontier > ens_std frontier | 1 | 1 |
| H5 DeepFM recal_full_b50 frontier > ens_std frontier | 1 | 1 |
| H1 TwoTower greedy optimism>0 | 1 | 1 |
| H2 TwoTower optimism(a=2)>optimism(a=0) | 0 | 0 |
| H3 TwoTower coverage AUROC > ensemble AUROC | 2.899e-06 | 3.769e-05 |
| H5 TwoTower neg_ucat_cov frontier > ens_std frontier | 0 | 0 |
| H5 TwoTower knn_dist frontier > ens_std frontier | 0.044 | 0.352 |
| H5 TwoTower recal_full_b50 frontier > ens_std frontier | 0.822 | 1 |