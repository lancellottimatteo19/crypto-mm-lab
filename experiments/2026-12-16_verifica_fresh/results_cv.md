# 2026-12-16_verifica_fresh: cross-validation on dev

Dev 2026-11-30 14:00 → 2026-12-04 10:00 UTC, ridge alpha 1000, 5 purged folds. Code 595ca8d (modified).
Variants tried: 1 × 2 horizons.

### Horizon 5 s  (330495 test seconds, coverage 99.8%)

| variant | R² vs 0 (mean ± sd) | Δ R² vs baseline | folds better | DM t | BH q | Pearson IC | Spearman IC |
|---|---|---|---|---|---|---|---|
| baseline | 0.0371 ± 0.0260 | +0.0000 | 0/5 | – | – | 0.1825 | 0.2591 |
| basis | 0.0385 ± 0.0263 | +0.0015 | 5/5 | +0.86 | 0.194 | 0.1892 | 0.2619 |

### Horizon 30 s  (330436 test seconds, coverage 99.8%)

| variant | R² vs 0 (mean ± sd) | Δ R² vs baseline | folds better | DM t | BH q | Pearson IC | Spearman IC |
|---|---|---|---|---|---|---|---|
| baseline | 0.0081 ± 0.0069 | +0.0000 | 0/5 | – | – | 0.0874 | 0.1051 |
| basis | 0.0094 ± 0.0063 | +0.0013 | 4/5 | +1.13 | 0.194 | 0.0975 | 0.1122 |

DM t: Diebold-Mariano on out-of-fold squared errors, variant vs baseline, Newey-West errors; > 0 means the variant is better. BH q: Benjamini-Hochberg over every variant and horizon in this table (q < 0.05: unlikely to be luck).
