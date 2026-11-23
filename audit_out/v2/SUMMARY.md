# Audit summary
seeds: [0, 1, 2, 3, 4]

## Simulator quality (logged validation vs ground truth)
| Sim | val AUC | val ECE | small AUC | small GAUC | small ECE | mean pred | true rate |
|---|---|---|---|---|---|---|---|
| MF | 0.758 | 0.0053 | 0.832 | 0.804 | 0.0099 | 0.0516 | 0.0465 |
| DeepFM | 0.772 | 0.0169 | 0.845 | 0.805 | 0.0019 | 0.0463 | 0.0465 |
| TwoTower | 0.778 | 0.0110 | 0.821 | 0.789 | 0.0029 | 0.0472 | 0.0465 |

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
| DeepFM | greedy_a0 | 0.6635 | -0.0643 [-0.0749, -0.0527] | 8.20 |
| DeepFM | greedy_a0.1 | 0.6614 | -0.0645 [-0.0755, -0.0518] | 8.21 |
| DeepFM | greedy_a0.25 | 0.6572 | -0.0675 [-0.0787, -0.0552] | 8.28 |
| DeepFM | greedy_a0.5 | 0.6361 | -0.0656 [-0.0764, -0.0544] | 8.31 |
| DeepFM | greedy_a1 | 0.5709 | -0.0554 [-0.0650, -0.0436] | 8.40 |
| DeepFM | greedy_a2 | 0.4596 | -0.0363 [-0.0465, -0.0255] | 8.53 |
| DeepFM | gumbel_t0.5 | 0.4980 | -0.0440 [-0.0529, -0.0351] | 8.43 |
| DeepFM | gumbel_t1 | 0.2352 | -0.0171 [-0.0219, -0.0122] | 8.62 |
| DeepFM | gumbel_t2 | 0.0911 | -0.0004 [-0.0035, +0.0025] | 8.68 |
| DeepFM | rho(divergence, optimism) | | 0.85 [0.8333333333333333, 0.9833333333333333] | |
| TwoTower | greedy_a0 | 0.6648 | -0.1048 [-0.1158, -0.0920] | 8.56 |
| TwoTower | greedy_a0.1 | 0.6611 | -0.1005 [-0.1120, -0.0875] | 8.54 |
| TwoTower | greedy_a0.25 | 0.6515 | -0.0955 [-0.1066, -0.0827] | 8.54 |
| TwoTower | greedy_a0.5 | 0.6217 | -0.0856 [-0.0966, -0.0728] | 8.54 |
| TwoTower | greedy_a1 | 0.5507 | -0.0651 [-0.0752, -0.0533] | 8.57 |
| TwoTower | greedy_a2 | 0.4407 | -0.0369 [-0.0470, -0.0266] | 8.61 |
| TwoTower | gumbel_t0.5 | 0.4690 | -0.0529 [-0.0614, -0.0439] | 8.59 |
| TwoTower | gumbel_t1 | 0.2011 | -0.0104 [-0.0151, -0.0058] | 8.70 |
| TwoTower | gumbel_t2 | 0.0863 | -0.0008 [-0.0038, +0.0023] | 8.71 |
| TwoTower | rho(divergence, optimism) | | 0.85 [0.8499999999999999, 0.8499999999999999] | |

## H3 detectors on policy-selected pairs (AUROC for failure = recommended video not liked)
| Sim | detector | AUROC failure | Spearman |err| | cell rho |bias| |
|---|---|---|---|---|
| MF | ens_std | 0.390 (p-strat 0.492) | 0.182 | 0.305 |
| MF | mc_dropout | 0.353 (p-strat 0.467) | 0.281 | 0.208 |
| MF | cross_family | 0.459 (p-strat 0.471) | 0.116 | 0.331 |
| MF | knn_dist | 0.603 (p-strat 0.509) | -0.173 | 0.143 |
| MF | neg_item_cov | 0.547 (p-strat 0.501) | -0.039 | 0.135 |
| MF | neg_ucat_cov | 0.565 (p-strat 0.495) | -0.095 | 0.189 |
| MF | shared-error fraction (selected/random) | 0.985 / 0.995 | | |
| DeepFM | ens_std | 0.460 (p-strat 0.484) | 0.147 | 0.514 |
| DeepFM | mc_dropout | 0.359 (p-strat 0.465) | 0.250 | 0.460 |
| DeepFM | cross_family | 0.453 (p-strat 0.491) | 0.101 | 0.349 |
| DeepFM | knn_dist | 0.598 (p-strat 0.518) | -0.123 | 0.105 |
| DeepFM | neg_item_cov | 0.537 (p-strat 0.489) | 0.011 | 0.046 |
| DeepFM | neg_ucat_cov | 0.568 (p-strat 0.504) | -0.076 | 0.159 |
| DeepFM | shared-error fraction (selected/random) | 0.972 / 0.986 | | |
| TwoTower | ens_std | 0.419 (p-strat 0.517) | 0.165 | 0.531 |
| TwoTower | mc_dropout | 0.334 (p-strat 0.447) | 0.263 | 0.389 |
| TwoTower | cross_family | 0.470 (p-strat 0.507) | 0.081 | 0.404 |
| TwoTower | knn_dist | 0.604 (p-strat 0.497) | -0.140 | 0.105 |
| TwoTower | neg_item_cov | 0.520 (p-strat 0.502) | -0.007 | 0.018 |
| TwoTower | neg_ucat_cov | 0.562 (p-strat 0.505) | -0.103 | 0.127 |
| TwoTower | shared-error fraction (selected/random) | 0.968 / 0.987 | | |

## H5 frontier: mean true Liked minus ensemble-penalty frontier at matched entropy
| Sim | method | diff [95% CI] |
|---|---|---|
| MF | none | +0.0000 [+0.0000, +0.0000] | lift -0.0078 [-0.0143, -0.0014] |
| MF | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| MF | mc_dropout | -0.0051 [-0.0116, +0.0000] | lift -0.0084 [-0.0144, -0.0027] |
| MF | cross_family | -0.0045 [-0.0105, +0.0000] | lift -0.0079 [-0.0135, -0.0023] |
| MF | knn_dist | +0.0004 [+0.0001, +0.0007] | lift -0.0064 [-0.0131, +0.0003] |
| MF | neg_item_cov | +0.0138 [+0.0101, +0.0178] | lift +0.0003 [-0.0066, +0.0070] |
| MF | neg_ucat_cov | +0.0014 [+0.0008, +0.0027] | lift -0.0076 [-0.0139, -0.0014] |
| MF | recal_full_b10 | -0.0047 [-0.0078, +0.0016] | lift -0.0080 [-0.0143, -0.0013] |
| MF | recal_full_b50 | -0.0100 [-0.0152, -0.0031] | lift -0.0060 [-0.0120, +0.0001] |
| MF | recal_full_b200 | -0.0047 [-0.0095, +0.0019] | lift -0.0065 [-0.0128, -0.0003] |
| MF | recal_platt_b50 | -0.0117 [-0.0146, -0.0091] | lift -0.0079 [-0.0143, -0.0014] |
| MF | recal_logs | +0.0000 [-0.0057, +0.0075] | lift -0.0052 [-0.0119, +0.0013] |
| DeepFM | none | -0.0032 [-0.0058, -0.0021] | lift -0.0019 [-0.0060, -0.0005] |
| DeepFM | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| DeepFM | mc_dropout | -0.0069 [-0.0126, -0.0009] | lift -0.0026 [-0.0063, -0.0005] |
| DeepFM | cross_family | -0.0023 [-0.0115, +0.0007] | lift -0.0017 [-0.0053, -0.0000] |
| DeepFM | knn_dist | -0.0031 [-0.0058, +0.0000] | lift -0.0010 [-0.0049, +0.0021] |
| DeepFM | neg_item_cov | +0.0159 [+0.0067, +0.0210] | lift +0.0067 [+0.0011, +0.0132] |
| DeepFM | neg_ucat_cov | +0.0059 [-0.0010, +0.0085] | lift -0.0016 [-0.0055, -0.0000] |
| DeepFM | recal_full_b10 | -0.0376 [-0.0439, -0.0328] | lift -0.0049 [-0.0090, -0.0022] |
| DeepFM | recal_full_b50 | -0.0302 [-0.0371, -0.0247] | lift -0.0036 [-0.0074, -0.0011] |
| DeepFM | recal_full_b200 | -0.0251 [-0.0318, -0.0199] | lift -0.0019 [-0.0059, +0.0004] |
| DeepFM | recal_platt_b50 | -0.0162 [-0.0197, -0.0132] | lift -0.0019 [-0.0060, -0.0005] |
| DeepFM | recal_logs | -0.0320 [-0.0430, -0.0226] | lift -0.0009 [-0.0061, +0.0035] |
| TwoTower | none | +0.0000 [+0.0000, +0.0000] | lift -0.0007 [-0.0018, +0.0000] |
| TwoTower | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| TwoTower | mc_dropout | -0.0017 [-0.0084, +0.0000] | lift -0.0007 [-0.0019, +0.0001] |
| TwoTower | cross_family | +0.0035 [+0.0024, +0.0065] | lift +0.0002 [-0.0008, +0.0016] |
| TwoTower | knn_dist | +0.0016 [+0.0000, +0.0053] | lift -0.0000 [-0.0015, +0.0018] |
| TwoTower | neg_item_cov | +0.0169 [+0.0143, +0.0199] | lift +0.0033 [+0.0010, +0.0074] |
| TwoTower | neg_ucat_cov | +0.0138 [+0.0112, +0.0159] | lift -0.0001 [-0.0012, +0.0008] |
| TwoTower | recal_full_b10 | -0.0223 [-0.0255, -0.0160] | lift -0.0012 [-0.0029, +0.0006] |
| TwoTower | recal_full_b50 | -0.0043 [-0.0105, +0.0039] | lift +0.0005 [-0.0015, +0.0025] |
| TwoTower | recal_full_b200 | +0.0013 [-0.0052, +0.0082] | lift -0.0001 [-0.0020, +0.0017] |
| TwoTower | recal_platt_b50 | -0.0094 [-0.0107, -0.0080] | lift -0.0007 [-0.0018, +0.0000] |
| TwoTower | recal_logs | -0.0153 [-0.0228, -0.0036] | lift +0.0017 [-0.0021, +0.0052] |

## Conformal coverage (target 0.9)
| Sim | set | split | Mondrian |
|---|---|---|---|
| MF | random | 0.938 | 0.943 |
| MF | selected | 0.062 | 0.310 |
| DeepFM | random | 0.943 | 0.945 |
| DeepFM | selected | 0.194 | 0.399 |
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
| H3 DeepFM coverage AUROC > ensemble AUROC | 0.0001135 | 0.001248 |
| H5 DeepFM neg_ucat_cov frontier > ens_std frontier | 0.038 | 0.342 |
| H5 DeepFM knn_dist frontier > ens_std frontier | 0.984 | 1 |
| H5 DeepFM recal_full_b50 frontier > ens_std frontier | 1 | 1 |
| H1 TwoTower greedy optimism>0 | 1 | 1 |
| H2 TwoTower optimism(a=2)>optimism(a=0) | 0 | 0 |
| H3 TwoTower coverage AUROC > ensemble AUROC | 3.019e-06 | 3.924e-05 |
| H5 TwoTower neg_ucat_cov frontier > ens_std frontier | 0 | 0 |
| H5 TwoTower knn_dist frontier > ens_std frontier | 0.072 | 0.576 |
| H5 TwoTower recal_full_b50 frontier > ens_std frontier | 0.768 | 1 |