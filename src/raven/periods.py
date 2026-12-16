"""The fixed periods of the Raven data, and the guard that keeps the holdout untouched.

Collection for the challenge: 2026-11-30 13:47 UTC to 2026-12-05 about 11:00 UTC.
The last 20% of it is the frozen holdout, already evaluated once: it starts about
2026-12-04 11:37 UTC. The guard below is wider on both sides on purpose (exact start
not at hand when this was written): nothing between HOLDOUT_GUARD_START and
HOLDOUT_GUARD_END may be read by an experiment.

After the challenge the collector kept recording. Data from FRESH_START on was never
used by the study: it is a clean out-of-sample period, to be scored once per idea.
"""
from __future__ import annotations

from .io import to_us

HOLDOUT_GUARD_START = to_us("2026-12-04 11:00")
HOLDOUT_GUARD_END = to_us("2026-12-05 12:00")
FRESH_START = to_us("2026-12-06 00:00")
# 6-14 Dec were scored once on 16 Dec (2026-12-16_verifica_fresh) and by the conformal run:
# a new one-time test must start after them.
FRESH_USED_UNTIL = to_us("2026-12-15 00:00")

# Features may look back up to this long before a period start (30-min averages, book rebuild).
MAX_HISTORY_S = 3 * 3600


def check_outside_holdout(start_us: int, end_us: int, history_s: int = MAX_HISTORY_S) -> None:
    """Raise if [start - history, end + 60 s of labels) touches the holdout guard."""
    lo, hi = start_us - history_s * 1_000_000, end_us + 60 * 1_000_000
    if lo < HOLDOUT_GUARD_END and hi > HOLDOUT_GUARD_START:
        raise ValueError("This period (with its feature history and labels) overlaps the frozen "
                         "holdout, 2026-12-04 11:00 to 2026-12-05 12:00 UTC. Choose another period.")


def check_fresh_unused(start_us: int) -> None:
    """Raise if a one-time test would score days already used by an earlier one."""
    if start_us < FRESH_USED_UNTIL:
        raise ValueError("6-14 Dec were already used for a one-time test (16 Dec). "
                         "A new fresh test must start on or after 2026-12-15 00:00 UTC.")
