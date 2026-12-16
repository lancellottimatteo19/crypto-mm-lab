# Base AMM vs Binance spot: 2026-12-07 15:00 → 2026-12-15 00:00 UTC

Swaps after de-duplication: 160203. Delay ts_local − block time: median -18 ms, 90th pct 92 ms (block time has 1 s or 200 ms steps).


| pool | swaps | question | h (s) | corr | t (HAC) |
|---|---|---|---|---|---|
| aerodrome_cl_100 | 42906 | A gap → future Binance | 5 | +0.0039 | +0.3 |
| aerodrome_cl_100 | 42906 | B past Binance → future AMM | 5 | +0.3315 | +16.8 |
| aerodrome_cl_100 | 42906 | D AMM flow 30 s → future Binance | 5 | +0.0083 | +1.3 |
| aerodrome_cl_100 | 42906 | A gap → future Binance | 30 | -0.0051 | -0.2 |
| aerodrome_cl_100 | 42906 | B past Binance → future AMM | 30 | +0.2698 | +19.4 |
| aerodrome_cl_100 | 42906 | D AMM flow 30 s → future Binance | 30 | +0.0055 | +0.5 |
| uniswap_v3_3000 | 9806 | A gap → future Binance | 5 | +nan | +nan |
| uniswap_v3_3000 | 9806 | B past Binance → future AMM | 5 | +0.2090 | +8.6 |
| uniswap_v3_3000 | 9806 | D AMM flow 30 s → future Binance | 5 | +0.0092 | +0.8 |
| uniswap_v3_3000 | 9806 | A gap → future Binance | 30 | +nan | +nan |
| uniswap_v3_3000 | 9806 | B past Binance → future AMM | 30 | +0.2686 | +9.2 |
| uniswap_v3_3000 | 9806 | D AMM flow 30 s → future Binance | 30 | -0.0015 | -0.1 |
| uniswap_v3_500 | 107491 | A gap → future Binance | 5 | +0.0151 | +1.4 |
| uniswap_v3_500 | 107491 | B past Binance → future AMM | 5 | +0.3259 | +18.1 |
| uniswap_v3_500 | 107491 | D AMM flow 30 s → future Binance | 5 | +0.0119 | +1.7 |
| uniswap_v3_500 | 107491 | A gap → future Binance | 30 | +0.0041 | +0.3 |
| uniswap_v3_500 | 107491 | B past Binance → future AMM | 30 | +0.2432 | +19.1 |
| uniswap_v3_500 | 107491 | D AMM flow 30 s → future Binance | 30 | +0.0106 | +0.9 |

Cross-correlation of 5 s returns: Binance at t vs AMM at t + k (k > 0: the AMM moves after Binance).

| pool | k (s) | corr | t |
|---|---|---|---|
| aerodrome_cl_100 | -30 | +0.0033 | +0.6 |
| aerodrome_cl_100 | -25 | +0.0020 | +0.4 |
| aerodrome_cl_100 | -20 | -0.0031 | -0.5 |
| aerodrome_cl_100 | -15 | +0.0123 | +1.9 |
| aerodrome_cl_100 | -10 | +0.0122 | +1.7 |
| aerodrome_cl_100 | -5 | +0.0060 | +0.9 |
| aerodrome_cl_100 | +0 | +0.5587 | +15.8 |
| aerodrome_cl_100 | +5 | +0.3315 | +16.8 |
| aerodrome_cl_100 | +10 | +0.1546 | +19.5 |
| aerodrome_cl_100 | +15 | +0.0998 | +14.4 |
| aerodrome_cl_100 | +20 | +0.0778 | +13.4 |
| aerodrome_cl_100 | +25 | +0.0510 | +10.7 |
| aerodrome_cl_100 | +30 | +0.0466 | +9.1 |
| uniswap_v3_3000 | -30 | +0.0095 | +1.2 |
| uniswap_v3_3000 | -25 | +0.0018 | +0.2 |
| uniswap_v3_3000 | -20 | -0.0052 | -0.6 |
| uniswap_v3_3000 | -15 | +0.0060 | +0.7 |
| uniswap_v3_3000 | -10 | +0.0034 | +0.3 |
| uniswap_v3_3000 | -5 | +0.0128 | +1.5 |
| uniswap_v3_3000 | +0 | +0.3097 | +8.7 |
| uniswap_v3_3000 | +5 | +0.2090 | +8.6 |
| uniswap_v3_3000 | +10 | +0.1169 | +8.7 |
| uniswap_v3_3000 | +15 | +0.0884 | +7.8 |
| uniswap_v3_3000 | +20 | +0.0738 | +7.9 |
| uniswap_v3_3000 | +25 | +0.0574 | +7.7 |
| uniswap_v3_3000 | +30 | +0.0542 | +7.1 |
| uniswap_v3_500 | -30 | -0.0003 | -0.1 |
| uniswap_v3_500 | -25 | +0.0031 | +0.6 |
| uniswap_v3_500 | -20 | -0.0019 | -0.3 |
| uniswap_v3_500 | -15 | +0.0131 | +2.0 |
| uniswap_v3_500 | -10 | +0.0139 | +1.9 |
| uniswap_v3_500 | -5 | +0.0089 | +1.1 |
| uniswap_v3_500 | +0 | +0.6182 | +15.9 |
| uniswap_v3_500 | +5 | +0.3259 | +18.1 |
| uniswap_v3_500 | +10 | +0.1460 | +19.1 |
| uniswap_v3_500 | +15 | +0.0916 | +14.1 |
| uniswap_v3_500 | +20 | +0.0691 | +12.0 |
| uniswap_v3_500 | +25 | +0.0437 | +9.2 |
| uniswap_v3_500 | +30 | +0.0443 | +8.5 |
