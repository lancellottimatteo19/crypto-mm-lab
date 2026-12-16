# 2026-12-15_sei_feature: cross-validation on dev

Dev 2026-11-30 14:00 → 2026-12-04 10:00 UTC, ridge alpha 1000, 5 purged folds. Code a325de6 (modified).
Variants tried: 7 × 2 horizons.

### Horizon 5 s  (330476 test seconds, coverage 99.8%)

| variant | R² vs 0 (mean ± sd) | Δ R² vs baseline | folds better | DM t | BH q | Pearson IC | Spearman IC |
|---|---|---|---|---|---|---|---|
| baseline | 0.0371 ± 0.0260 | +0.0000 | 0/5 | – | – | 0.1825 | 0.2591 |
| basis | 0.0385 ± 0.0264 | +0.0014 | 5/5 | +0.80 | 0.341 | 0.1891 | 0.2619 |
| reversion | 0.0365 ± 0.0256 | -0.0005 | 3/5 | +0.78 | 0.341 | 0.1824 | 0.2575 |
| quote_age | 0.0372 ± 0.0260 | +0.0001 | 5/5 | +1.50 | 0.333 | 0.1826 | 0.2590 |
| microprice | 0.0371 ± 0.0261 | +0.0000 | 4/5 | -0.30 | 0.719 | 0.1824 | 0.2591 |
| book_slope | 0.0375 ± 0.0264 | +0.0004 | 4/5 | +1.27 | 0.333 | 0.1833 | 0.2599 |
| ofi_windows | 0.0365 ± 0.0255 | -0.0005 | 2/5 | -0.26 | 0.719 | 0.1810 | 0.2551 |
| all6 | 0.0382 ± 0.0262 | +0.0011 | 3/5 | +0.91 | 0.341 | 0.1884 | 0.2569 |

### Horizon 30 s  (330416 test seconds, coverage 99.8%)

| variant | R² vs 0 (mean ± sd) | Δ R² vs baseline | folds better | DM t | BH q | Pearson IC | Spearman IC |
|---|---|---|---|---|---|---|---|
| baseline | 0.0081 ± 0.0069 | +0.0000 | 0/5 | – | – | 0.0875 | 0.1052 |
| basis | 0.0094 ± 0.0063 | +0.0013 | 4/5 | +1.14 | 0.333 | 0.0977 | 0.1123 |
| reversion | 0.0083 ± 0.0072 | +0.0003 | 3/5 | +1.16 | 0.333 | 0.0939 | 0.0983 |
| quote_age | 0.0080 ± 0.0069 | -0.0001 | 2/5 | -0.44 | 0.722 | 0.0871 | 0.1051 |
| microprice | 0.0080 ± 0.0070 | -0.0001 | 2/5 | -1.15 | 0.876 | 0.0868 | 0.1050 |
| book_slope | 0.0084 ± 0.0071 | +0.0003 | 5/5 | +1.07 | 0.333 | 0.0880 | 0.1062 |
| ofi_windows | 0.0065 ± 0.0040 | -0.0016 | 3/5 | -0.13 | 0.719 | 0.0836 | 0.0912 |
| all6 | 0.0087 ± 0.0049 | +0.0006 | 2/5 | +1.20 | 0.333 | 0.1011 | 0.0978 |

DM t: Diebold-Mariano on out-of-fold squared errors, variant vs baseline, Newey-West errors; > 0 means the variant is better. BH q: Benjamini-Hochberg over every variant and horizon in this table (q < 0.05: unlikely to be luck).
