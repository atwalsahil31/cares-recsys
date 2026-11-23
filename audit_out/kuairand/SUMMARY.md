# Audit summary
seeds: [0, 1, 2, 3, 4]

## Simulator quality (logged validation vs ground truth)
| Sim | val AUC | val ECE | small AUC | small GAUC | small ECE | mean pred | true rate |
|---|---|---|---|---|---|---|---|
| MF | 0.713 | 0.0347 | 0.658 | 0.600 | 0.1207 | 0.2057 | 0.0850 |
| DeepFM | 0.734 | 0.0269 | 0.683 | 0.586 | 0.2196 | 0.3045 | 0.0850 |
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
| DeepFM | greedy_a0 | 0.1303 | +0.3413 [+0.3357, +0.3470] | 9.18 |
| DeepFM | greedy_a0.1 | 0.1295 | +0.3407 [+0.3350, +0.3464] | 9.17 |
| DeepFM | greedy_a0.25 | 0.1274 | +0.3377 [+0.3322, +0.3436] | 9.19 |
| DeepFM | greedy_a0.5 | 0.1235 | +0.3307 [+0.3249, +0.3364] | 9.25 |
| DeepFM | greedy_a1 | 0.1146 | +0.3162 [+0.3107, +0.3217] | 9.41 |
| DeepFM | greedy_a2 | 0.1023 | +0.2937 [+0.2884, +0.2991] | 9.60 |
| DeepFM | gumbel_t0.5 | 0.1127 | +0.2904 [+0.2856, +0.2951] | 9.68 |
| DeepFM | gumbel_t1 | 0.1012 | +0.2612 [+0.2567, +0.2656] | 9.89 |
| DeepFM | gumbel_t2 | 0.0955 | +0.2401 [+0.2359, +0.2440] | 10.00 |
| DeepFM | rho(divergence, optimism) | | -0.98 [-1.0, -0.9833333333333333] | |
| TwoTower | greedy_a0 | 0.1373 | +0.2990 [+0.2934, +0.3047] | 8.93 |
| TwoTower | greedy_a0.1 | 0.1369 | +0.2983 [+0.2927, +0.3042] | 8.93 |
| TwoTower | greedy_a0.25 | 0.1355 | +0.2962 [+0.2907, +0.3018] | 8.95 |
| TwoTower | greedy_a0.5 | 0.1321 | +0.2916 [+0.2863, +0.2973] | 9.04 |
| TwoTower | greedy_a1 | 0.1245 | +0.2816 [+0.2766, +0.2873] | 9.21 |
| TwoTower | greedy_a2 | 0.1099 | +0.2648 [+0.2598, +0.2700] | 9.48 |
| TwoTower | gumbel_t0.5 | 0.1147 | +0.2540 [+0.2492, +0.2584] | 9.65 |
| TwoTower | gumbel_t1 | 0.1035 | +0.2276 [+0.2235, +0.2315] | 9.88 |
| TwoTower | gumbel_t2 | 0.0960 | +0.2117 [+0.2081, +0.2152] | 10.00 |
| TwoTower | rho(divergence, optimism) | | -0.98 [-1.0, -0.9833333333333333] | |

## H3 detectors on policy-selected pairs (AUROC for failure = recommended video not liked)
| Sim | detector | AUROC failure | Spearman |err| | cell rho |bias| |
|---|---|---|---|---|
| MF | ens_std | 0.405 (p-strat 0.493) | 0.514 | 0.319 |
| MF | mc_dropout | 0.373 (p-strat 0.464) | 0.522 | 0.250 |
| MF | cross_family | 0.472 (p-strat 0.452) | 0.140 | 0.200 |
| MF | knn_dist | 0.592 (p-strat 0.476) | -0.442 | -0.236 |
| MF | neg_item_cov | 0.626 (p-strat 0.553) | -0.403 | -0.086 |
| MF | neg_ucat_cov | 0.566 (p-strat 0.502) | -0.181 | 0.019 |
| MF | shared-error fraction (selected/random) | 0.979 / 0.984 | | |
| DeepFM | ens_std | 0.481 (p-strat 0.507) | 0.214 | 0.434 |
| DeepFM | mc_dropout | 0.378 (p-strat 0.478) | 0.558 | 0.459 |
| DeepFM | cross_family | 0.499 (p-strat 0.543) | 0.360 | 0.557 |
| DeepFM | knn_dist | 0.578 (p-strat 0.525) | -0.135 | -0.199 |
| DeepFM | neg_item_cov | 0.612 (p-strat 0.575) | -0.138 | -0.031 |
| DeepFM | neg_ucat_cov | 0.562 (p-strat 0.528) | -0.053 | 0.044 |
| DeepFM | shared-error fraction (selected/random) | 0.984 / 0.979 | | |
| TwoTower | ens_std | 0.424 (p-strat 0.505) | 0.445 | 0.461 |
| TwoTower | mc_dropout | 0.369 (p-strat 0.462) | 0.485 | 0.300 |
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
| MF | mc_dropout | +0.0001 [+0.0000, +0.0003] | lift -0.0011 [-0.0028, +0.0007] |
| MF | cross_family | +0.0004 [+0.0000, +0.0008] | lift +0.0042 [+0.0020, +0.0062] |
| MF | knn_dist | +0.0002 [-0.0002, +0.0007] | lift -0.0035 [-0.0060, -0.0015] |
| MF | neg_item_cov | +0.0038 [+0.0022, +0.0057] | lift -0.0037 [-0.0062, -0.0016] |
| MF | neg_ucat_cov | +0.0032 [+0.0020, +0.0043] | lift +0.0003 [-0.0022, +0.0026] |
| MF | recal_full_b10 | +0.0024 [+0.0007, +0.0041] | lift +0.0009 [-0.0016, +0.0032] |
| MF | recal_full_b50 | +0.0032 [+0.0015, +0.0050] | lift +0.0008 [-0.0018, +0.0029] |
| MF | recal_full_b200 | +0.0032 [+0.0015, +0.0049] | lift +0.0004 [-0.0021, +0.0026] |
| MF | recal_platt_b50 | -0.0031 [-0.0041, -0.0022] | lift -0.0045 [-0.0071, -0.0023] |
| MF | recal_logs | -0.0026 [-0.0039, -0.0013] | lift -0.0063 [-0.0089, -0.0040] |
| DeepFM | none | -0.0009 [-0.0012, -0.0006] | lift -0.0095 [-0.0127, -0.0066] |
| DeepFM | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| DeepFM | mc_dropout | -0.0007 [-0.0010, -0.0004] | lift -0.0082 [-0.0104, -0.0060] |
| DeepFM | cross_family | +0.0050 [+0.0034, +0.0067] | lift +0.0074 [+0.0048, +0.0097] |
| DeepFM | knn_dist | +0.0008 [+0.0003, +0.0014] | lift -0.0067 [-0.0098, -0.0036] |
| DeepFM | neg_item_cov | +0.0189 [+0.0162, +0.0216] | lift -0.0057 [-0.0092, -0.0025] |
| DeepFM | neg_ucat_cov | +0.0065 [+0.0049, +0.0079] | lift -0.0031 [-0.0064, -0.0000] |
| DeepFM | recal_full_b10 | +0.0189 [+0.0167, +0.0212] | lift -0.0064 [-0.0099, -0.0028] |
| DeepFM | recal_full_b50 | +0.0194 [+0.0171, +0.0217] | lift -0.0063 [-0.0101, -0.0027] |
| DeepFM | recal_full_b200 | +0.0194 [+0.0170, +0.0216] | lift -0.0064 [-0.0102, -0.0027] |
| DeepFM | recal_platt_b50 | -0.0035 [-0.0045, -0.0025] | lift -0.0110 [-0.0144, -0.0081] |
| DeepFM | recal_logs | +0.0064 [+0.0050, +0.0077] | lift -0.0097 [-0.0131, -0.0064] |
| TwoTower | none | -0.0007 [-0.0008, -0.0006] | lift -0.0059 [-0.0095, -0.0023] |
| TwoTower | ens_std | +0.0000 [+0.0000, +0.0000] | lift +0.0000 [+0.0000, +0.0000] |
| TwoTower | mc_dropout | -0.0003 [-0.0007, +0.0001] | lift -0.0053 [-0.0081, -0.0020] |
| TwoTower | cross_family | +0.0024 [+0.0017, +0.0034] | lift +0.0094 [+0.0065, +0.0122] |
| TwoTower | knn_dist | +0.0003 [+0.0000, +0.0007] | lift -0.0046 [-0.0082, -0.0011] |
| TwoTower | neg_item_cov | +0.0120 [+0.0095, +0.0143] | lift -0.0040 [-0.0079, -0.0005] |
| TwoTower | neg_ucat_cov | +0.0048 [+0.0036, +0.0060] | lift -0.0011 [-0.0048, +0.0025] |
| TwoTower | recal_full_b10 | +0.0128 [+0.0108, +0.0149] | lift -0.0043 [-0.0083, -0.0004] |
| TwoTower | recal_full_b50 | +0.0128 [+0.0111, +0.0146] | lift -0.0047 [-0.0088, -0.0006] |
| TwoTower | recal_full_b200 | +0.0130 [+0.0111, +0.0149] | lift -0.0048 [-0.0089, -0.0008] |
| TwoTower | recal_platt_b50 | -0.0026 [-0.0033, -0.0020] | lift -0.0063 [-0.0099, -0.0028] |
| TwoTower | recal_logs | +0.0039 [+0.0029, +0.0050] | lift -0.0069 [-0.0106, -0.0032] |

## Conformal coverage (target 0.9)
| Sim | set | split | Mondrian |
|---|---|---|---|
| MF | random | 0.952 | 0.951 |
| MF | selected | 0.960 | 0.959 |
| DeepFM | random | 0.954 | 0.953 |
| DeepFM | selected | 0.927 | 0.922 |
| TwoTower | random | 0.958 | 0.956 |
| TwoTower | selected | 0.949 | 0.946 |

## Holm-adjusted tests
| test | p | p_holm |
|---|---|---|
| H1 MF greedy optimism>0 | 0 | 0 |
| H2 MF optimism(a=2)>optimism(a=0) | 1 | 1 |
| H3 MF coverage AUROC > ensemble AUROC | 2.453e-09 | 1.962e-08 |
| H5 MF neg_ucat_cov frontier > ens_std frontier | 0 | 0 |
| H5 MF knn_dist frontier > ens_std frontier | 0.228 | 0.912 |
| H5 MF recal_full_b50 frontier > ens_std frontier | 0 | 0 |
| H1 DeepFM greedy optimism>0 | 0 | 0 |
| H2 DeepFM optimism(a=2)>optimism(a=0) | 1 | 1 |
| H3 DeepFM coverage AUROC > ensemble AUROC | 3.968e-06 | 2.381e-05 |
| H5 DeepFM neg_ucat_cov frontier > ens_std frontier | 0 | 0 |
| H5 DeepFM knn_dist frontier > ens_std frontier | 0 | 0 |
| H5 DeepFM recal_full_b50 frontier > ens_std frontier | 0 | 0 |
| H1 TwoTower greedy optimism>0 | 0 | 0 |
| H2 TwoTower optimism(a=2)>optimism(a=0) | 1 | 1 |
| H3 TwoTower coverage AUROC > ensemble AUROC | 1.108e-06 | 7.757e-06 |
| H5 TwoTower neg_ucat_cov frontier > ens_std frontier | 0 | 0 |
| H5 TwoTower knn_dist frontier > ens_std frontier | 0.014 | 0.07 |
| H5 TwoTower recal_full_b50 frontier > ens_std frontier | 0 | 0 |