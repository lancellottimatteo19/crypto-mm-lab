# 2026-12-16_ofi_decay: cross-validation on dev

Dev 2026-11-30 14:00 → 2026-12-04 10:00 UTC, ridge alpha 1000, 5 purged folds. Code 9769ea0 (modified).
Variants tried: 3 × 2 horizons.

### Horizon 5 s  (330495 test seconds, coverage 99.8%)

| variant | R² vs 0 (mean ± sd) | Δ R² vs baseline | folds better | DM t | BH q | Pearson IC | Spearman IC |
|---|---|---|---|---|---|---|---|
| baseline | 0.0385 ± 0.0263 | +0.0000 | 0/5 | – | – | 0.1892 | 0.2619 |
| ofi_decay | 0.0379 ± 0.0271 | -0.0006 | 1/5 | -2.47 | 0.993 | 0.1864 | 0.2602 |
| flow_decay | 0.0375 ± 0.0263 | -0.0010 | 2/5 | -0.83 | 0.993 | 0.1872 | 0.2613 |
| both | 0.0369 ± 0.0269 | -0.0016 | 1/5 | -2.40 | 0.993 | 0.1848 | 0.2598 |

### Horizon 30 s  (330436 test seconds, coverage 99.8%)

| variant | R² vs 0 (mean ± sd) | Δ R² vs baseline | folds better | DM t | BH q | Pearson IC | Spearman IC |
|---|---|---|---|---|---|---|---|
| baseline | 0.0094 ± 0.0063 | +0.0000 | 0/5 | – | – | 0.0975 | 0.1122 |
| ofi_decay | 0.0088 ± 0.0063 | -0.0006 | 3/5 | -0.63 | 0.993 | 0.0950 | 0.1067 |
| flow_decay | 0.0086 ± 0.0066 | -0.0008 | 0/5 | -0.79 | 0.993 | 0.0924 | 0.1091 |
| both | 0.0082 ± 0.0064 | -0.0011 | 1/5 | -1.02 | 0.993 | 0.0924 | 0.1041 |

DM t: Diebold-Mariano on out-of-fold squared errors, variant vs baseline, Newey-West errors; > 0 means the variant is better. BH q: Benjamini-Hochberg over every variant and horizon in this table (q < 0.05: unlikely to be luck).
