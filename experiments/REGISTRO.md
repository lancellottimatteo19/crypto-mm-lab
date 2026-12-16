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
| 2026-12-15 | 2026-12-15_sei_feature | Do 6 microstructure ideas add to the queue-imbalance ridge? | 7 × 2 (total 14) | Only basis vs its 5/30-min mean + z helps: R² 5 s 0.0371→0.0385 (5/5 folds), 30 s 0.0081→0.0094 (4/5, one fold dominates). Quote age, microprice, book slope ≈ 0; reversion and 7-window OFI worse; all six < basis alone. Diebold-Mariano (Newey-West 600 s, BH): nothing significant, basis t = +0.80 / +1.14, lowest q = 0.33 | not run | Basis is at best a weak lead; the rest dropped |
| 2026-12-16 | 2026-12-16_idee_alpha_lab | On top of qi + basis: depth-normalised OFI, quote update rate, EMA basis? Online ridge (RLS) vs ridge refitted every 2 h? | 4 × 2 (total 22) | Nothing adds to qi + basis (all q ≥ 0.31; normalised OFI worse at 5 s, t = −2.46). Walk-forward: RLS R² 5 s 0.0157 vs 0.0104 for the rolling ridge (t = +1.01, q = 0.31); 30 s worse (−0.0045 vs 0.0042) | not run | No new feature kept; RLS a weak lead at 5 s only |
