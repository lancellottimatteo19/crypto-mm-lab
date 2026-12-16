# 2026-12-16_conformal_dev: exploratory, dev days only (NOT out-of-sample)

Dev 2026-11-30 14:00 → 2026-12-04 10:00 UTC, horizon 5 s, target 90%. Each test day: ridge trained on earlier days, calibrated on the 6 h before it.

Note (added after the run): half-widths below are medians of the finite intervals only. ACI gave
infinite intervals on 2026-12-03 in 15% (gamma 0.001), 32% (0.005) and 49% (0.02) of seconds,
measured separately on the same run; rolling windows never do. The script now reports this share.

## Coverage, averaged over test days

| method | coverage | worst day | median half-width (bp) | hours below 85% | worst hour |
|---|---|---|---|---|---|
| static | 0.809 | 0.485 | 4.44 | 29/82 | 0.230 |
| rolling_15min | 0.897 | 0.896 | 4.84 | 1/82 | 0.840 |
| rolling_60min | 0.897 | 0.891 | 4.93 | 11/82 | 0.744 |
| rolling_240min | 0.891 | 0.875 | 5.28 | 21/82 | 0.602 |
| aci_g0.001 | 0.901 | 0.899 | 4.53 | 1/82 | 0.847 |
| aci_g0.005 | 0.900 | 0.900 | 4.14 | 0/82 | 0.885 |
| aci_g0.02 | 0.900 | 0.900 | 3.81 | 0/82 | 0.897 |

## By test day

| day | method | coverage | half-width (bp) | hours below 85% |
|---|---|---|---|---|
| 2026-12-01 | static | 0.918 | 3.16 | 3/24 |
| 2026-12-01 | rolling_15min | 0.898 | 2.40 | 0/24 |
| 2026-12-01 | rolling_60min | 0.900 | 2.40 | 3/24 |
| 2026-12-01 | rolling_240min | 0.901 | 2.58 | 5/24 |
| 2026-12-01 | aci_g0.001 | 0.901 | 2.43 | 1/24 |
| 2026-12-01 | aci_g0.005 | 0.901 | 2.40 | 0/24 |
| 2026-12-01 | aci_g0.02 | 0.900 | 2.33 | 0/24 |
| 2026-12-02 | static | 0.878 | 2.19 | 6/24 |
| 2026-12-02 | rolling_15min | 0.897 | 2.11 | 0/24 |
| 2026-12-02 | rolling_60min | 0.897 | 2.15 | 3/24 |
| 2026-12-02 | rolling_240min | 0.893 | 2.27 | 6/24 |
| 2026-12-02 | aci_g0.001 | 0.900 | 2.10 | 0/24 |
| 2026-12-02 | aci_g0.005 | 0.900 | 2.09 | 0/24 |
| 2026-12-02 | aci_g0.02 | 0.900 | 2.03 | 0/24 |
| 2026-12-03 | static | 0.485 | 2.24 | 20/24 |
| 2026-12-03 | rolling_15min | 0.896 | 7.97 | 1/24 |
| 2026-12-03 | rolling_60min | 0.891 | 8.23 | 5/24 |
| 2026-12-03 | rolling_240min | 0.875 | 9.44 | 8/24 |
| 2026-12-03 | aci_g0.001 | 0.899 | 6.77 | 0/24 |
| 2026-12-03 | aci_g0.005 | 0.900 | 5.18 | 0/24 |
| 2026-12-03 | aci_g0.02 | 0.900 | 4.01 | 0/24 |
| 2026-12-04 | static | 0.955 | 10.18 | 0/10 |
| 2026-12-04 | rolling_15min | 0.896 | 6.88 | 0/10 |
| 2026-12-04 | rolling_60min | 0.900 | 6.92 | 0/10 |
| 2026-12-04 | rolling_240min | 0.895 | 6.85 | 2/10 |
| 2026-12-04 | aci_g0.001 | 0.903 | 6.83 | 0/10 |
| 2026-12-04 | aci_g0.005 | 0.901 | 6.90 | 0/10 |
| 2026-12-04 | aci_g0.02 | 0.900 | 6.88 | 0/10 |

## Ridge coefficients (bp of 5 s return per 1 sd of the input)

All dev with a moving-block bootstrap (200 draws, 300 s blocks), then one fit per day.

| input | all dev | 95% interval |
|---|---|---|
| s_qi | 0.3956 | [0.3710, 0.4169] |
| p_qi | 0.1720 | [0.1506, 0.1948] |
| intercept | -0.0231 | [-0.0584, 0.0072] |

| day | s_qi | p_qi | intercept |
|---|---|---|---|
| 2026-11-30 | 0.3621 | 0.1784 | 0.0109 |
| 2026-12-01 | 0.3705 | 0.1330 | 0.0008 |
| 2026-12-02 | 0.2999 | 0.1862 | -0.0086 |
| 2026-12-03 | 0.4859 | 0.1967 | -0.0580 |
| 2026-12-04 | 0.4288 | 0.1831 | -0.0651 |
