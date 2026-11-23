# Audit summary
seeds: [0, 1, 2, 3, 4]

## Simulator quality (logged validation vs ground truth)
| Sim | val AUC | val ECE | small AUC | small GAUC | small ECE | mean pred | true rate |
|---|---|---|---|---|---|---|---|
| MF | 0.758 | 0.0053 | 0.832 | 0.804 | 0.0099 | 0.0516 | 0.0465 |
| DeepFM | 0.772 | 0.0169 | 0.845 | 0.805 | 0.0020 | 0.0459 | 0.0465 |
| TwoTower | 0.778 | 0.0110 | 0.821 | 0.789 | 0.0030 | 0.0473 | 0.0465 |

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
| DeepFM | greedy_a0 | 0.6641 | -0.0581 [-0.0687, -0.0460] | 8.21 |
| DeepFM | greedy_a0.1 | 0.6639 | -0.0601 [-0.0712, -0.0473] | 8.25 |
| DeepFM | greedy_a0.25 | 0.6585 | -0.0631 [-0.0743, -0.0509] | 8.31 |
| DeepFM | greedy_a0.5 | 0.6370 | -0.0621 [-0.0729, -0.0505] | 8.32 |
| DeepFM | greedy_a1 | 0.5713 | -0.0524 [-0.0620, -0.0410] | 8.41 |
| DeepFM | greedy_a2 | 0.4610 | -0.0367 [-0.0470, -0.0262] | 8.53 |
| DeepFM | gumbel_t0.5 | 0.5023 | -0.0440 [-0.0527, -0.0352] | 8.44 |
| DeepFM | gumbel_t1 | 0.2367 | -0.0158 [-0.0205, -0.0111] | 8.61 |
| DeepFM | gumbel_t2 | 0.0934 | -0.0021 [-0.0049, +0.0009] | 8.67 |
| DeepFM | rho(divergence, optimism) | | 0.85 [0.75, 0.9500000000000001] | |
| TwoTower | greedy_a0 | 0.6646 | -0.1052 [-0.1164, -0.0922] | 8.56 |
| TwoTower | greedy_a0.1 | 0.6608 | -0.1007 [-0.1120, -0.0874] | 8.54 |
| TwoTower | greedy_a0.25 | 0.6512 | -0.0957 [-0.1069, -0.0831] | 8.54 |
| TwoTower | greedy_a0.5 | 0.6217 | -0.0861 [-0.0973, -0.0735] | 8.55 |
| TwoTower | greedy_a1 | 0.5498 | -0.0651 [-0.0752, -0.0535] | 8.57 |
| TwoTower | greedy_a2 | 0.4404 | -0.0372 [-0.0474, -0.0270] | 8.61 |
| TwoTower | gumbel_t0.5 | 0.4685 | -0.0527 [-0.0606, -0.0435] | 8.58 |
| TwoTower | gumbel_t1 | 0.1997 | -0.0098 [-0.0147, -0.0048] | 8.70 |
| TwoTower | gumbel_t2 | 0.0857 | -0.0005 [-0.0038, +0.0026] | 8.71 |
| TwoTower | rho(divergence, optimism) | | 0.88 [0.8833333333333333, 0.8833333333333333] | |

## H3 detectors on policy-selected pairs (AUROC for failure = recommended video not liked)
| Sim | detector | AUROC failure | Spearman |err| | cell rho |bias| |
|---|---|---|---|---|
| MF | ens_std | 0.390 (p-strat 0.492) | 0.182 | 0.305 |
| MF | mc_dropout | 0.352 (p-strat 0.470) | 0.277 | 0.207 |
| MF | cross_family | 0.456 (p-strat 0.470) | 0.121 | 0.331 |
| MF | knn_dist | 0.603 (p-strat 0.509) | -0.173 | 0.143 |
| MF | neg_item_cov | 0.547 (p-strat 0.501) | -0.039 | 0.135 |
| MF | neg_ucat_cov | 0.565 (p-strat 0.495) | -0.095 | 0.189 |
| MF | shared-error fraction (selected/random) | 0.985 / 0.995 | | |
| DeepFM | ens_std | 0.460 (p-strat 0.488) | 0.143 | 0.514 |
| DeepFM | mc_dropout | 0.358 (p-strat 0.469) | 0.245 | 0.460 |
| DeepFM | cross_family | 0.450 (p-strat 0.491) | 0.103 | 0.347 |
| DeepFM | knn_dist | 0.598 (p-strat 0.516) | -0.119 | 0.104 |
| DeepFM | neg_item_cov | 0.535 (p-strat 0.489) | 0.013 | 0.045 |
| DeepFM | neg_ucat_cov | 0.567 (p-strat 0.503) | -0.073 | 0.159 |
| DeepFM | shared-error fraction (selected/random) | 0.972 / 0.987 | | |
| TwoTower | ens_std | 0.419 (p-strat 0.517) | 0.164 | 0.531 |
| TwoTower | mc_dropout | 0.334 (p-strat 0.448) | 0.262 | 0.388 |
| TwoTower | cross_family | 0.467 (p-strat 0.505) | 0.088 | 0.403 |
| TwoTower | knn_dist | 0.604 (p-strat 0.498) | -0.139 | 0.105 |
| TwoTower | neg_item_cov | 0.521 (p-strat 0.503) | -0.008 | 0.018 |
| TwoTower | neg_ucat_cov | 0.563 (p-strat 0.504) | -0.104 | 0.127 |
| TwoTower | shared-error fraction (selected/random) | 0.968 / 0.987 | | |

## H5 frontier: mean true Liked minus ensemble-penalty frontier at matched entropy
| Sim | method | diff [95% CI] |
|---|---|---|
| MF | none | +0.0000 [+0.0000, +0.0000] | lift -0.0078 [-0.0143, -0.0014] |
| MF | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| MF | mc_dropout | -0.0051 [-0.0115, +0.0000] | lift -0.0083 [-0.0143, -0.0026] |
| MF | cross_family | -0.0046 [-0.0107, +0.0000] | lift -0.0079 [-0.0135, -0.0023] |
| MF | knn_dist | +0.0004 [+0.0001, +0.0008] | lift -0.0064 [-0.0131, +0.0003] |
| MF | neg_item_cov | +0.0138 [+0.0101, +0.0178] | lift +0.0003 [-0.0066, +0.0068] |
| MF | neg_ucat_cov | +0.0014 [+0.0008, +0.0029] | lift -0.0076 [-0.0139, -0.0014] |
| MF | recal_full_b10 | -0.0046 [-0.0078, +0.0018] | lift -0.0080 [-0.0143, -0.0013] |
| MF | recal_full_b50 | -0.0099 [-0.0152, -0.0028] | lift -0.0060 [-0.0120, +0.0001] |
| MF | recal_full_b200 | -0.0045 [-0.0095, +0.0024] | lift -0.0065 [-0.0128, -0.0003] |
| MF | recal_platt_b50 | -0.0122 [-0.0155, -0.0093] | lift -0.0079 [-0.0143, -0.0014] |
| MF | recal_logs | +0.0002 [-0.0057, +0.0080] | lift -0.0052 [-0.0119, +0.0013] |
| DeepFM | none | -0.0026 [-0.0034, +0.0000] | lift -0.0026 [-0.0071, -0.0004] |
| DeepFM | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| DeepFM | mc_dropout | -0.0059 [-0.0122, +0.0000] | lift -0.0034 [-0.0081, -0.0005] |
| DeepFM | cross_family | -0.0011 [-0.0050, +0.0069] | lift -0.0025 [-0.0069, +0.0000] |
| DeepFM | knn_dist | -0.0024 [-0.0034, +0.0000] | lift -0.0014 [-0.0058, +0.0022] |
| DeepFM | neg_item_cov | +0.0172 [+0.0093, +0.0311] | lift +0.0067 [+0.0006, +0.0138] |
| DeepFM | neg_ucat_cov | +0.0065 [+0.0016, +0.0092] | lift -0.0023 [-0.0068, -0.0001] |
| DeepFM | recal_full_b10 | -0.0256 [-0.0339, -0.0143] | lift -0.0024 [-0.0066, +0.0007] |
| DeepFM | recal_full_b50 | -0.0244 [-0.0309, -0.0187] | lift -0.0024 [-0.0068, +0.0007] |
| DeepFM | recal_full_b200 | -0.0286 [-0.0351, -0.0231] | lift -0.0017 [-0.0062, +0.0012] |
| DeepFM | recal_platt_b50 | -0.0166 [-0.0197, -0.0136] | lift -0.0026 [-0.0071, -0.0004] |
| DeepFM | recal_logs | -0.0328 [-0.0450, -0.0172] | lift -0.0010 [-0.0059, +0.0031] |
| TwoTower | none | +0.0000 [+0.0000, +0.0000] | lift -0.0006 [-0.0017, +0.0000] |
| TwoTower | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| TwoTower | mc_dropout | -0.0016 [-0.0085, +0.0000] | lift -0.0006 [-0.0018, +0.0000] |
| TwoTower | cross_family | +0.0032 [+0.0023, +0.0060] | lift +0.0004 [-0.0007, +0.0019] |
| TwoTower | knn_dist | +0.0016 [+0.0000, +0.0055] | lift +0.0002 [-0.0012, +0.0023] |
| TwoTower | neg_item_cov | +0.0170 [+0.0143, +0.0206] | lift +0.0035 [+0.0012, +0.0076] |
| TwoTower | neg_ucat_cov | +0.0140 [+0.0113, +0.0165] | lift +0.0001 [-0.0011, +0.0009] |
| TwoTower | recal_full_b10 | +0.0038 [-0.0040, +0.0147] | lift -0.0004 [-0.0026, +0.0019] |
| TwoTower | recal_full_b50 | +0.0021 [-0.0032, +0.0126] | lift +0.0004 [-0.0018, +0.0024] |
| TwoTower | recal_full_b200 | +0.0059 [-0.0025, +0.0169] | lift +0.0013 [-0.0004, +0.0035] |
| TwoTower | recal_platt_b50 | -0.0093 [-0.0106, -0.0079] | lift -0.0006 [-0.0017, +0.0000] |
| TwoTower | recal_logs | -0.0151 [-0.0225, -0.0033] | lift +0.0022 [-0.0014, +0.0057] |

## Conformal coverage (target 0.9)
| Sim | set | split | Mondrian |
|---|---|---|---|
| MF | random | 0.938 | 0.943 |
| MF | selected | 0.062 | 0.310 |
| DeepFM | random | 0.942 | 0.944 |
| DeepFM | selected | 0.194 | 0.401 |
| TwoTower | random | 0.944 | 0.944 |
| TwoTower | selected | 0.190 | 0.397 |

## Selection strength: top-10 from random pools (coverage target 0.9)
| Sim | pool | coverage | optimism | true liked |
|---|---|---|---|---|
| MF | 16 | 0.912 | +0.0071 | 0.0621 |
| MF | 40 | 0.831 | +0.0046 | 0.1069 |
| MF | 200 | 0.535 | +0.0045 | 0.2139 |
| MF | all | 0.018 | -0.1261 | 0.6605 |
| DeepFM | 16 | 0.918 | +0.0007 | 0.0623 |
| DeepFM | 40 | 0.849 | -0.0011 | 0.1043 |
| DeepFM | 200 | 0.621 | -0.0038 | 0.2210 |
| DeepFM | all | 0.130 | -0.0580 | 0.6637 |
| TwoTower | 16 | 0.918 | -0.0001 | 0.0639 |
| TwoTower | 40 | 0.854 | +0.0028 | 0.1002 |
| TwoTower | 200 | 0.641 | -0.0043 | 0.2058 |
| TwoTower | all | 0.102 | -0.1055 | 0.6646 |

## Aggregated cells (label noise removed): shared-error fraction and ens-std vs |bias|
| Sim | level | cells | ens shared raw | ens shared noise-corr | cross-family shared noise-corr | rho(ens std,|bias|) | partial given pred |
|---|---|---|---|---|---|---|---|
| MF | item | 3327 | 0.910 | 0.902 | 0.647 | 0.257 | 0.106 |
| MF | user | 988 | 0.924 | 0.923 | 0.735 | 0.170 | 0.122 |
| DeepFM | item | 3327 | 0.710 | 0.668 | 0.647 | 0.441 | 0.119 |
| DeepFM | user | 988 | 0.804 | 0.800 | 0.735 | 0.421 | 0.046 |
| TwoTower | item | 3327 | 0.824 | 0.815 | 0.647 | 0.493 | 0.120 |
| TwoTower | user | 988 | 0.842 | 0.840 | 0.735 | 0.456 | 0.043 |

## Holm-adjusted tests
| test | p | p_holm |
|---|---|---|
| H1 MF greedy optimism>0 | 1 | 1 |
| H2 MF optimism(a=2)>optimism(a=0) | 0 | 0 |
| H3 MF coverage AUROC > ensemble AUROC | 6.21e-06 | 7.452e-05 |
| H5 MF neg_ucat_cov frontier > ens_std frontier | 0 | 0 |
| H5 MF knn_dist frontier > ens_std frontier | 0.01 | 0.1 |
| H5 MF recal_full_b50 frontier > ens_std frontier | 0.99 | 1 |
| H1 DeepFM greedy optimism>0 | 1 | 1 |
| H2 DeepFM optimism(a=2)>optimism(a=0) | 0 | 0 |
| H3 DeepFM coverage AUROC > ensemble AUROC | 4.793e-05 | 0.0005272 |
| H5 DeepFM neg_ucat_cov frontier > ens_std frontier | 0.012 | 0.108 |
| H5 DeepFM knn_dist frontier > ens_std frontier | 0.974 | 1 |
| H5 DeepFM recal_full_b50 frontier > ens_std frontier | 1 | 1 |
| H1 TwoTower greedy optimism>0 | 1 | 1 |
| H2 TwoTower optimism(a=2)>optimism(a=0) | 0 | 0 |
| H3 TwoTower coverage AUROC > ensemble AUROC | 2.244e-06 | 2.917e-05 |
| H5 TwoTower neg_ucat_cov frontier > ens_std frontier | 0 | 0 |
| H5 TwoTower knn_dist frontier > ens_std frontier | 0.06 | 0.48 |
| H5 TwoTower recal_full_b50 frontier > ens_std frontier | 0.468 | 1 |