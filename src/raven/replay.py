"""Settings shared by the market-making replays."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReplayConfig:
    tick: float = 0.01
    size: float = 0.001
    limit: float = 0.01
    fee_bps: float = 1.0
    insert_ms: int = 50
    cancel_ms: int = 50
    skew_bps: float = 0.5
    signal_multiplier: float = 0.25
    widen_usdt: float = 0.0
