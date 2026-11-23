# Audit summary
seeds: [0, 1, 2, 3, 4]

## Simulator quality (logged validation vs ground truth)
| Sim | val AUC | val ECE | small AUC | small GAUC | small ECE | mean pred | true rate |
|---|---|---|---|---|---|---|---|
| MF | 0.713 | 0.0347 | 0.658 | 0.600 | 0.1207 | 0.2057 | 0.0850 |
| DeepFM | 0.734 | 0.0269 | 0.683 | 0.586 | 0.2197 | 0.3047 | 0.0850 |
| TwoTower | 0.725 | 0.0320 | 0.668 | 0.585 | 0.1984 | 0.2834 | 0.0850 |

## H1/H2 optimism (held-out member prediction - true Liked@10)
| Sim | policy | true Liked | optimism [95% CI] | -log exp share |
|---|---|---|---|---|
| MF | greedy_a0 | 0.1483 | +0.2073 [+0.2011, +0.2133] | 8.61 |
| MF | greedy_a0.1 | 0.1466 | +0.2082 [+0.2020, +0.2139] | 8.63 |
| MF | greedy_a0.25 | 0.1436 | +0.2085 [+0.2024, +0.2143] | 8.67 |
| MF | greedy_a0.5 | 0.1397 | +0.2062 [+0.2000, +0.2119] | 8.75 |
| MF | greedy_a1 | 0.1325 | +0.1992 [+0.1934, +0.2047] | 8.88 |
| MF | greedy_a2 | 0.1204 | +0.1837 [+0.1780, +0.1888] | 9.10 |
| MF | gumbel_t0.5 | 0.1265 | +0.1740 [+0.1690, +0.1785] | 9.30 |
| MF | gumbel_t1 | 0.1095 | +0.1502 [+0.1459, +0.1540] | 9.65 |
| MF | gumbel_t2 | 0.0983 | +0.1317 [+0.1279, +0.1351] | 9.88 |
| MF | rho(divergence, optimism) | | -0.93 [-0.9833333333333333, -0.8833333333333333] | |
| DeepFM | greedy_a0 | 0.1302 | +0.3414 [+0.3357, +0.3471] | 9.18 |
| DeepFM | greedy_a0.1 | 0.1294 | +0.3408 [+0.3352, +0.3465] | 9.17 |
| DeepFM | greedy_a0.25 | 0.1275 | +0.3376 [+0.3320, +0.3435] | 9.19 |
| DeepFM | greedy_a0.5 | 0.1235 | +0.3307 [+0.3250, +0.3365] | 9.25 |
| DeepFM | greedy_a1 | 0.1145 | +0.3163 [+0.3108, +0.3218] | 9.41 |
| DeepFM | greedy_a2 | 0.1023 | +0.2937 [+0.2885, +0.2992] | 9.60 |
| DeepFM | gumbel_t0.5 | 0.1118 | +0.2909 [+0.2861, +0.2957] | 9.68 |
| DeepFM | gumbel_t1 | 0.1022 | +0.2603 [+0.2559, +0.2646] | 9.89 |
| DeepFM | gumbel_t2 | 0.0946 | +0.2411 [+0.2370, +0.2451] | 9.99 |
| DeepFM | rho(divergence, optimism) | | -0.98 [-1.0, -0.9666666666666667] | |
| TwoTower | greedy_a0 | 0.1373 | +0.2990 [+0.2934, +0.3047] | 8.93 |
| TwoTower | greedy_a0.1 | 0.1369 | +0.2983 [+0.2927, +0.3042] | 8.93 |
| TwoTower | greedy_a0.25 | 0.1355 | +0.2962 [+0.2907, +0.3018] | 8.95 |
| TwoTower | greedy_a0.5 | 0.1321 | +0.2916 [+0.2863, +0.2973] | 9.04 |
| TwoTower | greedy_a1 | 0.1245 | +0.2816 [+0.2766, +0.2873] | 9.21 |
| TwoTower | greedy_a2 | 0.1099 | +0.2648 [+0.2598, +0.2700] | 9.48 |
| TwoTower | gumbel_t0.5 | 0.1159 | +0.2524 [+0.2480, +0.2568] | 9.65 |
| TwoTower | gumbel_t1 | 0.1032 | +0.2279 [+0.2240, +0.2317] | 9.90 |
| TwoTower | gumbel_t2 | 0.0953 | +0.2121 [+0.2083, +0.2158] | 10.01 |
| TwoTower | rho(divergence, optimism) | | -0.98 [-1.0, -0.9833333333333333] | |

## H3 detectors on policy-selected pairs (AUROC for failure = recommended video not liked)
| Sim | detector | AUROC failure | Spearman |err| | cell rho |bias| |
|---|---|---|---|---|
| MF | ens_std | 0.405 (p-strat 0.493) | 0.514 | 0.319 |
| MF | mc_dropout | 0.372 (p-strat 0.463) | 0.529 | 0.255 |
| MF | cross_family | 0.472 (p-strat 0.452) | 0.140 | 0.200 |
| MF | knn_dist | 0.592 (p-strat 0.476) | -0.442 | -0.236 |
| MF | neg_item_cov | 0.626 (p-strat 0.553) | -0.403 | -0.086 |
| MF | neg_ucat_cov | 0.566 (p-strat 0.502) | -0.181 | 0.019 |
| MF | shared-error fraction (selected/random) | 0.979 / 0.984 | | |
| DeepFM | ens_std | 0.481 (p-strat 0.507) | 0.215 | 0.434 |
| DeepFM | mc_dropout | 0.377 (p-strat 0.477) | 0.562 | 0.468 |
| DeepFM | cross_family | 0.499 (p-strat 0.544) | 0.360 | 0.557 |
| DeepFM | knn_dist | 0.578 (p-strat 0.526) | -0.135 | -0.199 |
| DeepFM | neg_item_cov | 0.612 (p-strat 0.575) | -0.138 | -0.031 |
| DeepFM | neg_ucat_cov | 0.563 (p-strat 0.528) | -0.053 | 0.044 |
| DeepFM | shared-error fraction (selected/random) | 0.984 / 0.979 | | |
| TwoTower | ens_std | 0.424 (p-strat 0.505) | 0.445 | 0.461 |
| TwoTower | mc_dropout | 0.367 (p-strat 0.461) | 0.491 | 0.306 |
| TwoTower | cross_family | 0.502 (p-strat 0.526) | 0.277 | 0.446 |
| TwoTower | knn_dist | 0.590 (p-strat 0.526) | -0.191 | -0.188 |
| TwoTower | neg_item_cov | 0.616 (p-strat 0.564) | -0.225 | -0.013 |
| TwoTower | neg_ucat_cov | 0.567 (p-strat 0.531) | -0.086 | 0.034 |
| TwoTower | shared-error fraction (selected/random) | 0.976 / 0.977 | | |

## H5 frontier: mean true Liked minus ensemble-penalty frontier at matched entropy
| Sim | method | diff [95% CI] |
|---|---|---|
| MF | none | -0.0002 [-0.0006, +0.0000] | lift -0.0037 [-0.0062, -0.0016] |
| MF | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| MF | mc_dropout | +0.0001 [+0.0000, +0.0003] | lift -0.0012 [-0.0029, +0.0005] |
| MF | cross_family | +0.0004 [+0.0000, +0.0008] | lift +0.0041 [+0.0020, +0.0062] |
| MF | knn_dist | +0.0002 [-0.0002, +0.0006] | lift -0.0035 [-0.0060, -0.0015] |
| MF | neg_item_cov | +0.0038 [+0.0022, +0.0057] | lift -0.0037 [-0.0062, -0.0016] |
| MF | neg_ucat_cov | +0.0032 [+0.0020, +0.0043] | lift +0.0003 [-0.0022, +0.0026] |
| MF | recal_full_b10 | +0.0024 [+0.0006, +0.0041] | lift +0.0009 [-0.0016, +0.0032] |
| MF | recal_full_b50 | +0.0032 [+0.0015, +0.0050] | lift +0.0007 [-0.0019, +0.0029] |
| MF | recal_full_b200 | +0.0032 [+0.0015, +0.0049] | lift +0.0004 [-0.0021, +0.0026] |
| MF | recal_platt_b50 | -0.0031 [-0.0041, -0.0022] | lift -0.0045 [-0.0071, -0.0023] |
| MF | recal_logs | -0.0026 [-0.0040, -0.0013] | lift -0.0063 [-0.0089, -0.0040] |
| DeepFM | none | -0.0009 [-0.0012, -0.0006] | lift -0.0096 [-0.0127, -0.0067] |
| DeepFM | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| DeepFM | mc_dropout | -0.0007 [-0.0010, -0.0004] | lift -0.0081 [-0.0103, -0.0061] |
| DeepFM | cross_family | +0.0050 [+0.0035, +0.0067] | lift +0.0072 [+0.0047, +0.0096] |
| DeepFM | knn_dist | +0.0008 [+0.0003, +0.0014] | lift -0.0068 [-0.0099, -0.0036] |
| DeepFM | neg_item_cov | +0.0189 [+0.0162, +0.0217] | lift -0.0057 [-0.0093, -0.0024] |
| DeepFM | neg_ucat_cov | +0.0065 [+0.0050, +0.0079] | lift -0.0031 [-0.0064, -0.0001] |
| DeepFM | recal_full_b10 | +0.0187 [+0.0164, +0.0208] | lift -0.0065 [-0.0104, -0.0030] |
| DeepFM | recal_full_b50 | +0.0189 [+0.0166, +0.0213] | lift -0.0066 [-0.0102, -0.0030] |
| DeepFM | recal_full_b200 | +0.0193 [+0.0169, +0.0216] | lift -0.0065 [-0.0103, -0.0029] |
| DeepFM | recal_platt_b50 | -0.0035 [-0.0044, -0.0025] | lift -0.0111 [-0.0145, -0.0083] |
| DeepFM | recal_logs | +0.0064 [+0.0051, +0.0076] | lift -0.0097 [-0.0133, -0.0066] |
| TwoTower | none | -0.0007 [-0.0008, -0.0006] | lift -0.0059 [-0.0095, -0.0023] |
| TwoTower | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| TwoTower | mc_dropout | -0.0005 [-0.0007, -0.0000] | lift -0.0053 [-0.0079, -0.0020] |
| TwoTower | cross_family | +0.0024 [+0.0017, +0.0034] | lift +0.0094 [+0.0065, +0.0122] |
| TwoTower | knn_dist | +0.0003 [+0.0000, +0.0006] | lift -0.0046 [-0.0082, -0.0011] |
| TwoTower | neg_item_cov | +0.0117 [+0.0092, +0.0142] | lift -0.0041 [-0.0079, -0.0005] |
| TwoTower | neg_ucat_cov | +0.0047 [+0.0036, +0.0060] | lift -0.0012 [-0.0048, +0.0025] |
| TwoTower | recal_full_b10 | +0.0118 [+0.0099, +0.0138] | lift -0.0050 [-0.0091, -0.0012] |
| TwoTower | recal_full_b50 | +0.0126 [+0.0109, +0.0144] | lift -0.0048 [-0.0090, -0.0008] |
| TwoTower | recal_full_b200 | +0.0128 [+0.0110, +0.0146] | lift -0.0049 [-0.0089, -0.0009] |
| TwoTower | recal_platt_b50 | -0.0026 [-0.0033, -0.0020] | lift -0.0063 [-0.0099, -0.0028] |
| TwoTower | recal_logs | +0.0039 [+0.0029, +0.0049] | lift -0.0069 [-0.0106, -0.0032] |

## Conformal coverage (target 0.9)
| Sim | set | split | Mondrian |
|---|---|---|---|
| MF | random | 0.952 | 0.951 |
| MF | selected | 0.960 | 0.959 |
| DeepFM | random | 0.955 | 0.954 |
| DeepFM | selected | 0.927 | 0.922 |
| TwoTower | random | 0.958 | 0.956 |
| TwoTower | selected | 0.949 | 0.946 |

## Selection strength: top-10 from random pools (coverage target 0.9)
| Sim | pool | coverage | optimism | true liked |
|---|---|---|---|---|
| MF | 16 | 0.956 | +0.1438 | 0.1016 |
| MF | 40 | 0.967 | +0.1902 | 0.1310 |
| MF | 200 | 0.958 | +0.2074 | 0.1472 |
| MF | all | 0.958 | +0.2073 | 0.1483 |
| DeepFM | 16 | 0.953 | +0.2693 | 0.1018 |
| DeepFM | 40 | 0.930 | +0.3225 | 0.1202 |
| DeepFM | 200 | 0.902 | +0.3408 | 0.1299 |
| DeepFM | all | 0.901 | +0.3414 | 0.1303 |
| TwoTower | 16 | 0.964 | +0.2379 | 0.1002 |
| TwoTower | 40 | 0.958 | +0.2800 | 0.1241 |
| TwoTower | 200 | 0.938 | +0.2981 | 0.1370 |
| TwoTower | all | 0.937 | +0.2990 | 0.1373 |

## Aggregated cells (label noise removed): shared-error fraction and ens-std vs |bias|
| Sim | level | cells | ens shared raw | ens shared noise-corr | cross-family shared noise-corr | rho(ens std,|bias|) | partial given pred |
|---|---|---|---|---|---|---|---|
| MF | item | 7237 | 0.979 | 0.977 | 0.926 | 0.299 | -0.022 |
| MF | user | 2800 | 0.977 | 0.976 | 0.917 | 0.116 | -0.052 |
| DeepFM | item | 7237 | 0.981 | 0.980 | 0.926 | 0.137 | 0.094 |
| DeepFM | user | 2800 | 0.972 | 0.972 | 0.917 | 0.270 | 0.031 |
| TwoTower | item | 7237 | 0.977 | 0.976 | 0.926 | 0.202 | -0.046 |
| TwoTower | user | 2800 | 0.973 | 0.972 | 0.917 | 0.265 | 0.046 |

## Holm-adjusted tests
| test | p | p_holm |
|---|---|---|
| H1 MF greedy optimism>0 | 0 | 0 |
| H2 MF optimism(a=2)>optimism(a=0) | 1 | 1 |
| H3 MF coverage AUROC > ensemble AUROC | 2.453e-09 | 1.962e-08 |
| H5 MF neg_ucat_cov frontier > ens_std frontier | 0 | 0 |
| H5 MF knn_dist frontier > ens_std frontier | 0.23 | 0.92 |
| H5 MF recal_full_b50 frontier > ens_std frontier | 0 | 0 |
| H1 DeepFM greedy optimism>0 | 0 | 0 |
| H2 DeepFM optimism(a=2)>optimism(a=0) | 1 | 1 |
| H3 DeepFM coverage AUROC > ensemble AUROC | 4.518e-06 | 2.711e-05 |
| H5 DeepFM neg_ucat_cov frontier > ens_std frontier | 0 | 0 |
| H5 DeepFM knn_dist frontier > ens_std frontier | 0 | 0 |
| H5 DeepFM recal_full_b50 frontier > ens_std frontier | 0 | 0 |
| H1 TwoTower greedy optimism>0 | 0 | 0 |
| H2 TwoTower optimism(a=2)>optimism(a=0) | 1 | 1 |
| H3 TwoTower coverage AUROC > ensemble AUROC | 1.108e-06 | 7.756e-06 |
| H5 TwoTower neg_ucat_cov frontier > ens_std frontier | 0 | 0 |
| H5 TwoTower knn_dist frontier > ens_std frontier | 0.014 | 0.07 |
| H5 TwoTower recal_full_b50 frontier > ens_std frontier | 0 | 0 |