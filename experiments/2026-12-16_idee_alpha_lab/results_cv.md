# 2026-12-16_idee_alpha_lab: cross-validation on dev

Dev 2026-11-30 14:00 → 2026-12-04 10:00 UTC, ridge alpha 1000, 5 purged folds. Code a325de6 (modified).
Variants tried: 4 × 2 horizons.

### Horizon 5 s  (329595 test seconds, coverage 99.5%)

| variant | R² vs 0 (mean ± sd) | Δ R² vs baseline | folds better | DM t | BH q | Pearson IC | Spearman IC |
|---|---|---|---|---|---|---|---|
| baseline | 0.0385 ± 0.0263 | +0.0000 | 0/5 | – | – | 0.1891 | 0.2621 |
| ofi_norm | 0.0381 ± 0.0269 | -0.0004 | 2/5 | -2.46 | 0.993 | 0.1876 | 0.2608 |
| quote_rate | 0.0385 ± 0.0263 | -0.0000 | 4/5 | +0.06 | 0.936 | 0.1890 | 0.2620 |
| basis_ema | 0.0384 ± 0.0265 | -0.0001 | 3/5 | -0.77 | 0.936 | 0.1890 | 0.2619 |

### Horizon 30 s  (329536 test seconds, coverage 99.5%)

| variant | R² vs 0 (mean ± sd) | Δ R² vs baseline | folds better | DM t | BH q | Pearson IC | Spearman IC |
|---|---|---|---|---|---|---|---|
| baseline | 0.0091 ± 0.0066 | +0.0000 | 0/5 | – | – | 0.0966 | 0.1115 |
| ofi_norm | 0.0092 ± 0.0066 | +0.0001 | 2/5 | +0.35 | 0.936 | 0.0976 | 0.1094 |
| quote_rate | 0.0090 ± 0.0066 | -0.0001 | 1/5 | -0.69 | 0.936 | 0.0961 | 0.1113 |
| basis_ema | 0.0092 ± 0.0061 | +0.0001 | 4/5 | +0.28 | 0.936 | 0.0975 | 0.1130 |

DM t: Diebold-Mariano on out-of-fold squared errors, variant vs baseline, Newey-West errors; > 0 means the variant is better. BH q: Benjamini-Hochberg over every variant and horizon in this table (q < 0.05: unlikely to be luck).

## Walk-forward: rolling ridge vs online ridge (inputs = baseline)

Ridge refitted every 2 h on the last 16 h; RLS learns each second. Same test seconds.

| horizon | model | R² vs 0 | Pearson IC | DM t vs ridge | BH q | test seconds |
|---|---|---|---|---|---|---|
| 5 | ridge_rolling | 0.0104 | 0.1185 | – | – | 273031 |
| 5 | rls_hl4h | 0.0157 | 0.1267 | +1.01 | 0.313 | 273031 |
| 30 | ridge_rolling | 0.0042 | 0.0721 | – | – | 272971 |
| 30 | rls_hl4h | -0.0045 | 0.0341 | -1.61 | 0.946 | 272971 |
