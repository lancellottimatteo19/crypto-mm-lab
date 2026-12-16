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
| 2026-12-16 | 2026-12-16_verifica_fresh | One-time test on 6–14 Dec (never used before): do qi + basis and an online ridge beat qi alone? | 2 × 2 on fresh days | dev CV as in 2026-12-15_sei_feature | basis significant: R² 5 s 0.0253→0.0322 (DM t +4.03, q < 0.001, 9/9 days), 30 s 0.0042→0.0083 (t +2.05, q 0.04, 6/9 days). Online ridge blew up from 10 Dec (wind-up bug, fixed in 052ca42): no verdict | Keep qi + basis. 6–14 Dec are now used (also by the conformal run); next one-time test from 15 Dec |
| 2026-12-16 | 2026-12-16_ofi_decay | Exponentially decayed OFI and signed taker flow (e_t = e_{t-1}·d + f_t, half-lives 1/5/30 s) on top of qi + basis? | 3 × 2 (total 28) | All worse: Δ R² 5 s −0.0006 / −0.0010 / −0.0016 (OFI t = −2.47), 30 s −0.0006 / −0.0008 / −0.0011 | not run | Dropped; fresh days from 15 Dec kept for the fixed online ridge |
| 2026-12-16 | 2026-12-16_profilo, _profilo_dopo | Where does the pipeline spend its time? | study, no variant | 49 s → 24 s per 2 h without cache after sharing one quote read per hour and listing only the asked days; book rebuild is now ~79% | – | Book rebuild left as is (only book slope, dropped, needs it) |
| 2026-12-16 | 2026-12-16_latenza | How much forecast survives compute time and the trip to Binance? | study, no variant | Compute ~20 µs. One-way ~146 ms, round trip ~290 ms: 5 s keeps 20% of pooled R² (43% if refitted for the delay), 30 s keeps 54% | – | Next: market-making replay with ~290 ms |
| 2026-12-16 | 2026-12-16_amm_lead_lag | Does the Base cbBTC-USDC AMM lead Binance spot? (7–14 Dec) | study, no variant | It follows: Binance → AMM corr 0.2–0.6 (t up to 19); AMM → Binance ≈ 0 | – | No AMM features |
