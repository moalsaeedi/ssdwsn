# Enhanced SSDWSN trusted core (staging)

Path: `validation/enhanced-ssdwsn/`

## Status
This is a **fresh, self-contained implementation** of the S1 fixes, written
from `../ORIGINAL_SSDWSN_AUDIT.md`. It is **not** a copy of the original
SSDWSN tree, and the original code was not modified. Porting these corrected
semantics into the original tree is a separate integration step.

## Modes
- `Config()` — **enhanced (default)**. Corrected semantics.
- `Config(mode=Mode.LEGACY)` — labelled reproduction of audited defects
  (fixed 5 s phase-only reporting, non-expiring entries, >26 neighbours
  report zero, flat RX energy, free side channel on, 200 ms delay
  censoring, src/dst/type-only matching, cross-node action renormalisation,
  inverted routing cost, no aggregation timer flush). For comparison only;
  never for headline claims.
- Side channel: off by default in enhanced, on in legacy;
  `Config(side_channel_enabled=True)` re-enables it **costed** (airtime
  delay + TX charge) in enhanced mode.

## Run tests
`python3 -m unittest discover -s tests -v` — 29 tests, no sockets,
no wall clock, deterministic.

## Files
- `enhanced_ssdwsn/core.py` — all fixes (see DEFECT_FIXES.md)
- `enhanced_ssdwsn/__init__.py`
- `tests/test_enhanced.py` — 29 deterministic tests
- `DEFECT_FIXES.md` — defect-by-defect map and remaining gaps
