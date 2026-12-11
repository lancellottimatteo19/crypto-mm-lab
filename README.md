# crypto-mm-lab

Work in progress: one library for recording crypto market data across venues, forecasting
short-horizon price moves and simulating market making with queue position and latency.

Step 1 (this commit): the research package from my Raven BTC challenge entry, copied unchanged
as the starting point, with its tests, the live collector and a small public sample of Binance BTCUSDT data.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,collector]" -r collector/requirements.txt   # Windows: .venv\Scripts\pip
.venv/bin/python -m pytest -q tests collector
```
