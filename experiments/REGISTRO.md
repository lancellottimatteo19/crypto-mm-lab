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
| 2026-12-15 | 2026-12-15_conformal | Does a 90% conformal interval around the 5 s baseline keep 90% coverage on unseen data, and which recalibration (static, rolling 1 h, ACI) keeps it? Run with `scripts/run_conformal.py`. | 3 methods × 1 horizon (no feature choice) | n/a (no CV) | pending (counts as one use) | pending |
