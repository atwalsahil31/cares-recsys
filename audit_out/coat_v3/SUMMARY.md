# Audit summary
seeds: [0, 1, 2, 3, 4]

## Simulator quality (logged validation vs ground truth)
| Sim | val AUC | val ECE | small AUC | small GAUC | small ECE | mean pred | true rate |
|---|---|---|---|---|---|---|---|
| MF | 0.670 | 0.0835 | 0.688 | 0.640 | 0.0365 | 0.1590 | 0.1853 |
| DeepFM | 0.717 | 0.0454 | 0.734 | 0.678 | 0.0599 | 0.2453 | 0.1853 |
| TwoTower | 0.688 | 0.0621 | 0.700 | 0.652 | 0.0667 | 0.2444 | 0.1853 |

## H1/H2 optimism (held-out member prediction - true Liked@10)
| Sim | policy | true Liked | optimism [95% CI] | -log exp share |
|---|---|---|---|---|
| MF | greedy_a0 | 0.2209 | -0.0512 [-0.0762, -0.0261] | 5.77 |
| MF | greedy_a0.1 | 0.2198 | -0.0501 [-0.0752, -0.0248] | 5.77 |
| MF | greedy_a0.25 | 0.2189 | -0.0493 [-0.0744, -0.0245] | 5.77 |
| MF | greedy_a0.5 | 0.2153 | -0.0464 [-0.0713, -0.0215] | 5.78 |
| MF | greedy_a1 | 0.2106 | -0.0430 [-0.0678, -0.0187] | 5.78 |
| MF | greedy_a2 | 0.2032 | -0.0379 [-0.0625, -0.0146] | 5.79 |
| MF | gumbel_t0.5 | 0.2089 | -0.0439 [-0.0676, -0.0201] | 5.80 |
| MF | gumbel_t1 | 0.2005 | -0.0387 [-0.0615, -0.0169] | 5.82 |
| MF | gumbel_t2 | 0.1941 | -0.0352 [-0.0568, -0.0132] | 5.83 |
| MF | rho(divergence, optimism) | | 0.90 [0.6833333333333333, 0.9833333333333333] | |
| DeepFM | greedy_a0 | 0.2317 | +0.0502 [+0.0277, +0.0728] | 5.75 |
| DeepFM | greedy_a0.1 | 0.2308 | +0.0510 [+0.0286, +0.0738] | 5.75 |
| DeepFM | greedy_a0.25 | 0.2285 | +0.0529 [+0.0303, +0.0764] | 5.75 |
| DeepFM | greedy_a0.5 | 0.2261 | +0.0531 [+0.0300, +0.0761] | 5.75 |
| DeepFM | greedy_a1 | 0.2185 | +0.0557 [+0.0335, +0.0783] | 5.76 |
| DeepFM | greedy_a2 | 0.2074 | +0.0570 [+0.0358, +0.0780] | 5.79 |
| DeepFM | gumbel_t0.5 | 0.2171 | +0.0530 [+0.0331, +0.0753] | 5.77 |
| DeepFM | gumbel_t1 | 0.2091 | +0.0503 [+0.0301, +0.0722] | 5.80 |
| DeepFM | gumbel_t2 | 0.2009 | +0.0479 [+0.0303, +0.0682] | 5.82 |
| DeepFM | rho(divergence, optimism) | | 0.00 [-0.6166666666666666, 0.7833333333333333] | |
| TwoTower | greedy_a0 | 0.2244 | +0.0317 [+0.0083, +0.0565] | 5.75 |
| TwoTower | greedy_a0.1 | 0.2230 | +0.0330 [+0.0097, +0.0572] | 5.75 |
| TwoTower | greedy_a0.25 | 0.2213 | +0.0343 [+0.0105, +0.0586] | 5.76 |
| TwoTower | greedy_a0.5 | 0.2167 | +0.0374 [+0.0132, +0.0619] | 5.76 |
| TwoTower | greedy_a1 | 0.2113 | +0.0396 [+0.0146, +0.0644] | 5.78 |
| TwoTower | greedy_a2 | 0.2049 | +0.0418 [+0.0166, +0.0661] | 5.79 |
| TwoTower | gumbel_t0.5 | 0.2048 | +0.0402 [+0.0166, +0.0632] | 5.80 |
| TwoTower | gumbel_t1 | 0.1975 | +0.0434 [+0.0220, +0.0669] | 5.82 |
| TwoTower | gumbel_t2 | 0.1931 | +0.0455 [+0.0247, +0.0692] | 5.83 |
| TwoTower | rho(divergence, optimism) | | 0.97 [0.4666666666666666, 0.9833333333333333] | |

## H3 detectors on policy-selected pairs (AUROC for failure = recommended video not liked)
| Sim | detector | AUROC failure | Spearman |err| | cell rho |bias| |
|---|---|---|---|---|
| MF | ens_std | 0.336 (p-strat 0.464) | 0.520 | 0.176 |
| MF | mc_dropout | 0.277 (p-strat 0.364) | 0.616 | 0.101 |
| MF | cross_family | 0.333 (p-strat 0.374) | 0.299 | 0.094 |
| MF | knn_dist | 0.606 (p-strat 0.532) | -0.270 | -0.042 |
| MF | neg_item_cov | 0.569 (p-strat 0.517) | -0.187 | -0.325 |
| MF | neg_ucat_cov | 0.509 (p-strat 0.496) | -0.033 | 0.003 |
| MF | shared-error fraction (selected/random) | 0.971 / 0.974 | | |
| DeepFM | ens_std | 0.385 (p-strat 0.504) | 0.537 | 0.032 |
| DeepFM | mc_dropout | 0.283 (p-strat 0.450) | 0.734 | -0.076 |
| DeepFM | cross_family | 0.335 (p-strat 0.501) | 0.520 | -0.054 |
| DeepFM | knn_dist | 0.581 (p-strat 0.555) | -0.169 | 0.181 |
| DeepFM | neg_item_cov | 0.560 (p-strat 0.510) | -0.174 | -0.084 |
| DeepFM | neg_ucat_cov | 0.515 (p-strat 0.515) | -0.024 | -0.102 |
| DeepFM | shared-error fraction (selected/random) | 0.972 / 0.975 | | |
| TwoTower | ens_std | 0.376 (p-strat 0.506) | 0.502 | -0.099 |
| TwoTower | mc_dropout | 0.273 (p-strat 0.352) | 0.603 | -0.115 |
| TwoTower | cross_family | 0.335 (p-strat 0.462) | 0.581 | 0.029 |
| TwoTower | knn_dist | 0.592 (p-strat 0.577) | -0.164 | 0.168 |
| TwoTower | neg_item_cov | 0.565 (p-strat 0.546) | -0.146 | -0.164 |
| TwoTower | neg_ucat_cov | 0.512 (p-strat 0.508) | -0.028 | -0.177 |
| TwoTower | shared-error fraction (selected/random) | 0.981 / 0.983 | | |

## H5 frontier: mean true Liked minus ensemble-penalty frontier at matched entropy
| Sim | method | diff [95% CI] |
|---|---|---|
| MF | none | -0.0001 [-0.0006, +0.0000] | lift -0.0003 [-0.0010, +0.0000] |
| MF | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| MF | mc_dropout | -0.0001 [-0.0005, +0.0000] | lift -0.0002 [-0.0010, +0.0005] |
| MF | cross_family | -0.0001 [-0.0006, +0.0000] | lift -0.0002 [-0.0010, +0.0003] |
| MF | knn_dist | +0.0013 [-0.0001, +0.0047] | lift +0.0004 [-0.0008, +0.0035] |
| MF | neg_item_cov | +0.0007 [-0.0004, +0.0025] | lift -0.0002 [-0.0010, +0.0003] |
| MF | neg_ucat_cov | +0.0010 [+0.0000, +0.0025] | lift +0.0009 [-0.0007, +0.0035] |
| MF | recal_full_b10 | -0.0004 [-0.0042, +0.0036] | lift +0.0033 [-0.0015, +0.0079] |
| MF | recal_full_b50 | +0.0005 [-0.0032, +0.0044] | lift +0.0034 [-0.0009, +0.0077] |
| MF | recal_full_b200 | +0.0005 [-0.0032, +0.0044] | lift +0.0034 [-0.0009, +0.0077] |
| MF | recal_platt_b50 | -0.0017 [-0.0029, -0.0007] | lift -0.0015 [-0.0028, -0.0003] |
| MF | recal_logs | +0.0033 [-0.0002, +0.0069] | lift +0.0027 [-0.0015, +0.0070] |
| DeepFM | none | -0.0003 [-0.0011, +0.0000] | lift -0.0007 [-0.0028, +0.0000] |
| DeepFM | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| DeepFM | mc_dropout | -0.0000 [-0.0006, +0.0003] | lift -0.0001 [-0.0020, +0.0010] |
| DeepFM | cross_family | -0.0001 [-0.0006, +0.0004] | lift +0.0001 [-0.0015, +0.0019] |
| DeepFM | knn_dist | +0.0003 [-0.0007, +0.0015] | lift +0.0028 [-0.0006, +0.0074] |
| DeepFM | neg_item_cov | -0.0001 [-0.0009, +0.0008] | lift -0.0005 [-0.0027, +0.0005] |
| DeepFM | neg_ucat_cov | +0.0004 [-0.0006, +0.0015] | lift +0.0004 [-0.0019, +0.0033] |
| DeepFM | recal_full_b10 | -0.0015 [-0.0046, +0.0013] | lift +0.0023 [-0.0011, +0.0056] |
| DeepFM | recal_full_b50 | +0.0000 [-0.0035, +0.0034] | lift +0.0036 [+0.0003, +0.0074] |
| DeepFM | recal_full_b200 | +0.0000 [-0.0035, +0.0034] | lift +0.0036 [+0.0003, +0.0074] |
| DeepFM | recal_platt_b50 | -0.0016 [-0.0028, -0.0006] | lift -0.0014 [-0.0039, -0.0002] |
| DeepFM | recal_logs | +0.0024 [-0.0012, +0.0061] | lift +0.0056 [+0.0014, +0.0095] |
| TwoTower | none | -0.0000 [-0.0004, +0.0000] | lift -0.0001 [-0.0009, +0.0000] |
| TwoTower | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| TwoTower | mc_dropout | -0.0000 [-0.0004, +0.0000] | lift +0.0004 [-0.0006, +0.0022] |
| TwoTower | cross_family | -0.0000 [-0.0003, +0.0003] | lift +0.0001 [-0.0007, +0.0017] |
| TwoTower | knn_dist | +0.0018 [+0.0000, +0.0056] | lift +0.0037 [-0.0000, +0.0100] |
| TwoTower | neg_item_cov | +0.0004 [-0.0003, +0.0019] | lift +0.0003 [-0.0007, +0.0025] |
| TwoTower | neg_ucat_cov | +0.0020 [+0.0002, +0.0050] | lift +0.0019 [-0.0001, +0.0061] |
| TwoTower | recal_full_b10 | +0.0013 [-0.0030, +0.0055] | lift +0.0032 [-0.0013, +0.0079] |
| TwoTower | recal_full_b50 | +0.0019 [-0.0020, +0.0061] | lift +0.0032 [-0.0010, +0.0071] |
| TwoTower | recal_full_b200 | +0.0019 [-0.0020, +0.0061] | lift +0.0032 [-0.0010, +0.0071] |
| TwoTower | recal_platt_b50 | -0.0023 [-0.0041, -0.0008] | lift -0.0014 [-0.0036, +0.0000] |
| TwoTower | recal_logs | +0.0044 [-0.0000, +0.0084] | lift +0.0063 [+0.0007, +0.0108] |

## Conformal coverage (target 0.9)
| Sim | set | split | Mondrian |
|---|---|---|---|
| MF | random | 0.926 | 0.923 |
| MF | selected | 0.947 | 0.944 |
| DeepFM | random | 0.940 | 0.938 |
| DeepFM | selected | 0.945 | 0.935 |
| TwoTower | random | 0.949 | 0.955 |
| TwoTower | selected | 0.945 | 0.942 |

## Selection strength: top-10 from random pools (coverage target 0.9)
| Sim | pool | coverage | optimism | true liked |
|---|---|---|---|---|
| MF | 16 | 0.958 | -0.0511 | 0.2208 |
| MF | 40 | 0.958 | -0.0511 | 0.2208 |
| MF | 200 | 0.958 | -0.0511 | 0.2208 |
| MF | all | 0.958 | -0.0511 | 0.2208 |
| DeepFM | 16 | 0.945 | +0.0502 | 0.2317 |
| DeepFM | 40 | 0.945 | +0.0502 | 0.2317 |
| DeepFM | 200 | 0.945 | +0.0502 | 0.2317 |
| DeepFM | all | 0.945 | +0.0502 | 0.2317 |
| TwoTower | 16 | 0.945 | +0.0318 | 0.2243 |
| TwoTower | 40 | 0.945 | +0.0318 | 0.2243 |
| TwoTower | 200 | 0.945 | +0.0318 | 0.2243 |
| TwoTower | all | 0.945 | +0.0318 | 0.2243 |

## Aggregated cells (label noise removed): shared-error fraction and ens-std vs |bias|
| Sim | level | cells | ens shared raw | ens shared noise-corr | cross-family shared noise-corr | rho(ens std,|bias|) | partial given pred |
|---|---|---|---|---|---|---|---|
| MF | item | 5 | 0.972 | 0.959 | 0.660 | 0.680 | 0.617 |
| MF | user | 203 | 0.978 | 0.969 | 0.816 | 0.140 | 0.034 |
| DeepFM | item | 5 | 0.923 | 0.885 | 0.660 | -0.340 | -0.116 |
| DeepFM | user | 203 | 0.922 | 0.885 | 0.816 | 0.154 | -0.009 |
| TwoTower | item | 5 | 0.891 | 0.787 | 0.660 | -0.220 | 0.032 |
| TwoTower | user | 203 | 0.945 | 0.925 | 0.816 | 0.178 | 0.007 |

## Holm-adjusted tests
| test | p | p_holm |
|---|---|---|
| H1 MF greedy optimism>0 | 1 | 1 |
| H2 MF optimism(a=2)>optimism(a=0) | 0.0005 | 0.007 |
| H3 MF coverage AUROC > ensemble AUROC | 1.125e-05 | 0.00018 |
| H5 MF neg_ucat_cov frontier > ens_std frontier | 0.038 | 0.342 |
| H5 MF knn_dist frontier > ens_std frontier | 0.052 | 0.364 |
| H5 MF recal_full_b50 frontier > ens_std frontier | 0.414 | 1 |
| H1 DeepFM greedy optimism>0 | 0 | 0 |
| H2 DeepFM optimism(a=2)>optimism(a=0) | 0.0415 | 0.342 |
| H3 DeepFM coverage AUROC > ensemble AUROC | 9.177e-06 | 0.000156 |
| H5 DeepFM neg_ucat_cov frontier > ens_std frontier | 0.25 | 1 |
| H5 DeepFM knn_dist frontier > ens_std frontier | 0.332 | 1 |
| H5 DeepFM recal_full_b50 frontier > ens_std frontier | 0.5 | 1 |
| H1 TwoTower greedy optimism>0 | 0.009 | 0.108 |
| H2 TwoTower optimism(a=2)>optimism(a=0) | 0.01 | 0.11 |
| H3 TwoTower coverage AUROC > ensemble AUROC | 2.907e-05 | 0.0004361 |
| H5 TwoTower neg_ucat_cov frontier > ens_std frontier | 0.004 | 0.052 |
| H5 TwoTower knn_dist frontier > ens_std frontier | 0.026 | 0.26 |
| H5 TwoTower recal_full_b50 frontier > ens_std frontier | 0.194 | 1 |