# Offline sample

This sample contains public BTCUSDT messages from 2026-12-01 14:45:00 through
14:51:31 UTC, from the pre-holdout capture. The spot depth diffs, initial
snapshot and aggregate trades are retained for quote replay. For the spot
bookTicker, the last message at or before each 100 ms boundary is kept. For
the perpetual bookTicker the same selection uses a one-second grid. All kept
messages retain their original receipt timestamp. The one-second forecasting
grid is preserved by this selection. The captured spot quotes give a
100 ms sampling grid for replay markouts.

Run the sample commands in the repository README. The short interval is
for exercising the pipeline.
