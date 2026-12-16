# Latency study: dev 2026-11-30 14:00 → 2026-12-04 10:00 UTC

Model: ridge (alpha 1000) on queue imbalances + basis, out-of-fold (5 purged folds).
Target: spot mid move from t + L to t + L + h (the order reaches Binance L ms after the decision).

One-way delay Binance → VPS (median of ts_local − ts_exchange on spot trades): **146 ms**, 90th percentile 482 ms (clocks not synchronised: an estimate).
Compute time of one decision: **17.5 µs** in numpy, 698 µs through sklearn's predict.

| horizon | L (ms) | R² vs 0 | share of R² at L = 0 | Pearson IC | IC t (HAC) |
|---|---|---|---|---|---|
| 5 | 0 | 0.0186 | 100% | 0.1377 | +13.7 |
| 5 | 10 | 0.0173 | 93% | 0.1335 | +15.5 |
| 5 | 50 | 0.0136 | 73% | 0.1215 | +18.0 |
| 5 | 100 | 0.0105 | 56% | 0.1118 | +19.1 |
| 5 | 150 | 0.0084 | 45% | 0.1053 | +17.2 |
| 5 | 200 | 0.0065 | 35% | 0.0990 | +16.0 |
| 5 | 250 | 0.0049 | 26% | 0.0938 | +14.1 |
| 5 | 300 | 0.0034 | 18% | 0.0891 | +13.6 |
| 5 | 500 | -0.0009 | -5% | 0.0753 | +11.5 |
| 5 | 1000 | -0.0057 | -31% | 0.0599 | +8.3 |
| 30 | 0 | 0.0061 | 100% | 0.0769 | +5.0 |
| 30 | 10 | 0.0059 | 97% | 0.0754 | +5.0 |
| 30 | 50 | 0.0053 | 86% | 0.0711 | +4.8 |
| 30 | 100 | 0.0047 | 77% | 0.0673 | +4.6 |
| 30 | 150 | 0.0042 | 69% | 0.0642 | +4.3 |
| 30 | 200 | 0.0039 | 63% | 0.0618 | +4.1 |
| 30 | 250 | 0.0035 | 57% | 0.0594 | +3.9 |
| 30 | 300 | 0.0032 | 53% | 0.0577 | +3.7 |
| 30 | 500 | 0.0024 | 39% | 0.0518 | +3.3 |
| 30 | 1000 | 0.0012 | 19% | 0.0439 | +2.8 |

At the real delay (~146 ms, interpolated) the 5 s forecast keeps R² ≈ 0.0086 (46% of the value at L = 0).

At the real delay (~146 ms, interpolated) the 30 s forecast keeps R² ≈ 0.0043 (70% of the value at L = 0).
