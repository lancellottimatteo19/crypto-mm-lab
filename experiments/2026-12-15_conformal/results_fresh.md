# 2026-12-15_conformal: conformal intervals on the fresh period (scored once)

Ridge on ['s_qi', 'p_qi'] (alpha 1000), horizon 5 s, target coverage 90%. Code unknown (no git).

- Train 2026-11-30 14:00 → 2026-12-03 10:00 UTC, calibration 2026-12-03 10:00 → 2026-12-04 10:00 UTC (86279 seconds), fresh 2026-12-06 00:00 → 2026-12-15 00:00 UTC (776270 usable seconds).
- Point forecast on fresh: R² vs 0 0.0253, Pearson IC 0.1591.
- Rolling window 3600 s; ACI gamma 0.005.

| method | coverage | median half-width (bp) | hours below 85% | worst hour | worst day | ρ(hourly coverage, hourly σ_y) |
|---|---|---|---|---|---|---|
| static | 0.987 | 9.61 | 2/216 | 0.840 | 0.967 | -0.93 |
| rolling_1h | 0.899 | 3.55 | 20/216 | 0.779 | 0.896 | -0.17 |
| aci | 0.900 | 3.47 | 0/216 | 0.879 | 0.900 | -0.06 |

ACI gave an infinite interval in 0.02% of seconds.

## Coverage by day

| day | seconds | σ_y (bp) | static | rolling_1h | aci |
|---|---|---|---|---|---|
| 2026-12-06 | 86361 | 4.28 | 0.967 | 0.901 | 0.901 |
| 2026-12-07 | 86090 | 3.77 | 0.977 | 0.899 | 0.900 |
| 2026-12-08 | 86370 | 2.91 | 0.989 | 0.900 | 0.900 |
| 2026-12-09 | 86334 | 3.47 | 0.980 | 0.897 | 0.900 |
| 2026-12-10 | 86015 | 2.83 | 0.989 | 0.898 | 0.900 |
| 2026-12-11 | 85993 | 2.45 | 0.993 | 0.901 | 0.901 |
| 2026-12-12 | 86369 | 1.59 | 0.997 | 0.898 | 0.900 |
| 2026-12-13 | 86344 | 1.65 | 0.997 | 0.899 | 0.900 |
| 2026-12-14 | 86394 | 2.39 | 0.994 | 0.896 | 0.900 |
