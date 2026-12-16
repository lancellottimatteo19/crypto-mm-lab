# Registro degli esperimenti

One line per experiment, newest last. Read this first: it says what was tried, what it
gave and what was decided. Each folder has its config.yaml and the results written by
`scripts/run_experiment.py`.

How to add one: copy a folder, rename it `YYYY-MM-DD_short_name`, edit config.yaml, run
`python scripts/run_experiment.py experiments/<folder>`, then add a line here.
A new feature goes in `src/raven/feature_lib.py`, never in a script of its own.

Variants tried so far count against us (more tries, more luck): keep the running total.

| date | folder | question | variants × horizons | result (CV) | fresh period | decision |
|---|---|---|---|---|---|---|
| 2026-12-15 | 2026-12-15_sei_feature | Do 6 microstructure ideas add to the queue-imbalance ridge? | 7 × 2 (total 14) | pending | not run | pending |
| 2026-12-15 | 2026-12-15_conformal | Does a 90% conformal interval around the 5 s baseline keep 90% coverage on unseen data, and which recalibration (static, rolling 1 h, ACI) keeps it? Run with `scripts/run_conformal.py`. | 3 methods × 1 horizon (no feature choice) | n/a (no CV) | run 16 Dec, 6–15 Dec: static 98.7% (2/216 h < 85%, ρ with σ −0.93), rolling 89.9% (20/216 h < 85%), ACI 90.0% (0/216 h, half-width 3.47 bp) | ACI as default interval; next: normalised and weighted scores |
| 2026-12-16 | 2026-12-16_conformal_dev | EXPLORATORY (dev days, not out-of-sample): does the conformal result repeat on 1–4 Dec, which ACI step (0.001/0.005/0.02) and rolling window (15 min/1 h/4 h) work best, and how stable are the ridge coefficients? Run with `scripts/explore_conformal_dev.py`. | 7 interval settings × 1 horizon (no feature choice) | static 80.9% (3 Dec 48.5%); rolling 15 min 89.7%, 1/82 h < 85%, never infinite; ACI ~90% but infinite on 3 Dec in 15–49% of seconds; coefficients s_qi 0.40 [0.37, 0.42], p_qi 0.17 [0.15, 0.19] bp/sd, s_qi 0.30–0.49 by day | not used | proposed for 15 Dec+: rolling 15 min main, ACI γ 0.001 as comparison, always report infinite share |
