#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
Shared LEGACY / ENHANCED mode configuration for the SSDWSN staging tree.

This module is deliberately dependency-free (standard library only, no
sockets, no wall clock) so every helper here is deterministically testable
without root, a wpan interface, or the process-per-node harness.

Environment variables (read on every ``get_config()`` call, never cached at
import time, so tests and launchers can switch mode per process/run):

- ``SSDWSN_MODE``: ``enhanced`` (default) or ``legacy``.
  ENHANCED applies the corrected semantics. LEGACY reproduces the audited
  defects (fixed 5 s reporting cycle with phase-only interval, neighbour
  reports collapsing to zero above 26 neighbours, flat RX energy, free
  ZeroMQ side channel on, 200 ms delay censoring, no aggregation timer
  flush) for labelled old-vs-new comparison only; legacy numbers must not
  support headline claims.
- ``SSDWSN_SEED``: integer master seed (default 5, matching
  ``Constants.RANDOM_SEED``). All randomness must come from
  ``Config.rng(stream)``; nothing may reseed from the wall clock.
- ``SSDWSN_SIDE_CHANNEL``: ``1/true/on/yes`` or ``0/false/off/no``.
  Unset means: on in legacy (free, audited defect), off in enhanced.
  Explicitly enabling it in enhanced mode keeps it but *costs* it
  (radio airtime delay + TX charge, see ``Battery.sideChannel``).
- Optional numeric overrides: ``SSDWSN_AGG_TTL_S``,
  ``SSDWSN_AGG_FLUSH_S``, ``SSDWSN_BITRATE_BPS``.

Copyright (C) 2022 ssdwsn. GPL-3.0-or-later, as the rest of the tree.
"""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Mapping, Optional, Tuple, Union

__all__ = [
    "Mode",
    "Config",
    "get_config",
    "current_mode",
    "is_enhanced",
    "is_legacy",
    "report_times",
    "period_sleeps_s",
    "should_drop_for_delay",
    "airtime_s",
    "side_channel_cost",
    "aggregation_flush_due",
    "aggregation_entry_expired",
]


class Mode(str, Enum):
    """Simulation semantics selector."""

    LEGACY = "legacy"      # audited defects, labelled, comparison only
    ENHANCED = "enhanced"  # corrected semantics (default)

    @classmethod
    def parse(cls, value: Union[str, "Mode", None]) -> "Mode":
        if value is None:
            return cls.ENHANCED
        if isinstance(value, cls):
            return value
        text = str(value).strip().lower()
        if text in ("", "enhanced", "enhance", "new"):
            return cls.ENHANCED
        if text in ("legacy", "original", "old"):
            return cls.LEGACY
        raise ValueError(
            "SSDWSN_MODE must be 'enhanced' or 'legacy', got %r" % (value,)
        )


_TRUE = {"1", "true", "on", "yes", "y"}
_FALSE = {"0", "false", "off", "no", "n"}


def _parse_bool(value: Optional[str], name: str) -> Optional[bool]:
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError("%s must be a boolean (1/0, true/false, on/off), got %r"
                     % (name, value))


def _parse_float(value: Optional[str], default: float, name: str) -> float:
    if value is None or str(value).strip() == "":
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be a number, got %r" % (name, value))


@dataclass(frozen=True)
class Config:
    """Immutable per-run configuration. Prefer passing this explicitly;
    ``config=None`` in helpers means "read the environment now"."""

    mode: Mode = Mode.ENHANCED
    seed: int = 5
    # None -> legacy: on (free), enhanced: off. Explicit True in enhanced
    # mode keeps the side channel but charges it; explicit False removes
    # it in either mode.
    side_channel: Optional[bool] = None
    max_neighbours_per_report: int = 26   # Constants.MAX_NEIG
    legacy_cycle_s: float = 5.0           # Constants.MAX_RP_TTI / 1000
    max_delay_ms: float = 200.0           # Constants.MAX_DELAY (legacy only)
    bitrate_bps: float = 250_000.0        # IEEE 802.15.4 default radio
    tx_current_ma: float = 17.4           # Constants.RADIO_TX (mC per second)
    rx_current_ma: float = 19.7           # Constants.RADIO_RX (mC per second)
    idle_current_ma: float = 0.426        # CC2420-class idle listening
    sleep_current_ma: float = 0.001
    keep_alive_ma: float = 8.0            # Constants.KEEP_ALIVE (legacy)
    aggregation_ttl_s: float = 15.0       # delta-cache entry lifetime
    aggregation_flush_s: float = 5.0      # max wait before timer flush

    def __post_init__(self):
        # Normalise mode given as a plain string, keep frozen semantics.
        object.__setattr__(self, "mode", Mode.parse(self.mode))
        object.__setattr__(self, "seed", int(self.seed))
        if self.max_neighbours_per_report <= 0:
            raise ValueError("max_neighbours_per_report must be > 0")
        if self.bitrate_bps <= 0:
            raise ValueError("bitrate_bps must be > 0")
        if self.aggregation_ttl_s < 0 or self.aggregation_flush_s < 0:
            raise ValueError("aggregation TTL/flush must be >= 0")

    # -- mode predicates ---------------------------------------------------
    @property
    def enhanced(self) -> bool:
        return self.mode is Mode.ENHANCED

    @property
    def legacy(self) -> bool:
        return self.mode is Mode.LEGACY

    @property
    def side_channel_enabled(self) -> bool:
        if self.side_channel is not None:
            return bool(self.side_channel)
        return self.legacy

    # -- environment ---------------------------------------------------------
    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> "Config":
        env = os.environ if environ is None else environ
        raw_seed = env.get("SSDWSN_SEED")
        if raw_seed is None or str(raw_seed).strip() == "":
            seed = 5
        else:
            try:
                seed = int(str(raw_seed).strip(), 10)
            except ValueError:
                raise ValueError(
                    "SSDWSN_SEED must be an integer, got %r" % (raw_seed,))
        return cls(
            mode=Mode.parse(env.get("SSDWSN_MODE")),
            seed=seed,
            side_channel=_parse_bool(env.get("SSDWSN_SIDE_CHANNEL"),
                                     "SSDWSN_SIDE_CHANNEL"),
            bitrate_bps=_parse_float(env.get("SSDWSN_BITRATE_BPS"),
                                     250_000.0, "SSDWSN_BITRATE_BPS"),
            aggregation_ttl_s=_parse_float(env.get("SSDWSN_AGG_TTL_S"),
                                           15.0, "SSDWSN_AGG_TTL_S"),
            aggregation_flush_s=_parse_float(env.get("SSDWSN_AGG_FLUSH_S"),
                                             5.0, "SSDWSN_AGG_FLUSH_S"),
        )

    # -- seeded RNG ------------------------------------------------------------
    def derived_seed(self, stream: str) -> int:
        """Stable per-stream seed: same master seed + stream name always
        gives the same stream, independent of other streams/nodes and of
        the wall clock."""
        digest = hashlib.sha256(
            ("%d:%s" % (self.seed, stream)).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big")

    def rng(self, stream: str) -> random.Random:
        return random.Random(self.derived_seed(stream))

    # -- radio -------------------------------------------------------------------
    def airtime_s(self, nbytes: int,
                  bitrate_bps: Optional[float] = None) -> float:
        return airtime_s(nbytes, bitrate_bps or self.bitrate_bps)


def get_config(config: Optional[Config] = None) -> Config:
    """Return ``config`` unchanged, or build one from the environment."""
    return config if config is not None else Config.from_env()


def current_mode() -> Mode:
    return Config.from_env().mode


def is_enhanced(config: Optional[Config] = None) -> bool:
    return get_config(config).enhanced


def is_legacy(config: Optional[Config] = None) -> bool:
    return get_config(config).legacy


# --- Variable reporting / beacon period -------------------------------------
def report_times(interval_s: float, duration_s: float,
                 config: Optional[Config] = None,
                 start_s: float = 0.0) -> List[float]:
    """Report instants (simulated seconds, caller-supplied clock).

    Enhanced: the period *is* ``interval_s``. Legacy: one report per fixed
    5 s cycle and ``interval_s`` only shifts the phase within the cycle
    (audited defect, preserved labelled).
    """
    cfg = get_config(config)
    if interval_s <= 0:
        raise ValueError("interval_s must be > 0")
    if duration_s < 0:
        raise ValueError("duration_s must be >= 0")
    out: List[float] = []
    if cfg.legacy:
        t = start_s + min(interval_s, cfg.legacy_cycle_s)
        step = cfg.legacy_cycle_s
    else:
        t = start_s + interval_s
        step = interval_s
    while t <= start_s + duration_s + 1e-9:
        out.append(round(t, 9))
        t += step
    return out


def period_sleeps_s(interval_ms: float, cycle_ms: float,
                    config: Optional[Config] = None) -> Tuple[float, ...]:
    """Sleeps for one worker cycle, in seconds.

    Enhanced: a single sleep of the commanded interval, so the period
    varies with the command. Legacy: sleep the interval, act, then sleep
    the remainder of the fixed cycle (``cycle_ms``, 5000 ms for reports),
    so the period is constant and the interval is only a phase.
    Callers act between the first and second sleep in legacy mode and
    after the only sleep in enhanced mode; see ``Node.reportWorker``.
    """
    cfg = get_config(config)
    interval_s = max(0.0, float(interval_ms)) / 1000.0
    if cfg.enhanced:
        return (interval_s,)
    cycle_s = max(0.0, float(cycle_ms)) / 1000.0
    return (interval_s, max(0.0, cycle_s - interval_s))


# --- Delay censoring ----------------------------------------------------------
def should_drop_for_delay(delay_ms: float,
                          config: Optional[Config] = None) -> bool:
    """Enhanced: never censor; every delay sample is recorded and the
    packet is processed. Legacy: drop at/above ``MAX_DELAY`` (200 ms),
    exactly as the original ``rxPacket`` did."""
    cfg = get_config(config)
    if cfg.enhanced:
        return False
    return float(delay_ms) >= cfg.max_delay_ms


# --- Energy / side channel ------------------------------------------------------
def airtime_s(nbytes: int, bitrate_bps: float = 250_000.0) -> float:
    if nbytes < 0:
        raise ValueError("nbytes must be >= 0")
    if bitrate_bps <= 0:
        raise ValueError("bitrate_bps must be > 0")
    return float(nbytes) * 8.0 / float(bitrate_bps)


def side_channel_cost(nbytes: int,
                      config: Optional[Config] = None) -> Tuple[bool, float, float]:
    """Return ``(allowed, delay_s, charge_mc)`` for one side-channel message.

    Disabled: ``(False, 0, 0)`` and the caller must not publish (in-band
    REPORT is the replacement). Legacy enabled: delivered free (defect).
    Enhanced enabled: charged as if sent over the radio at the configured
    bitrate, so using it can never be a free lunch in the results.
    """
    cfg = get_config(config)
    if not cfg.side_channel_enabled:
        return (False, 0.0, 0.0)
    if cfg.legacy:
        return (True, 0.0, 0.0)
    delay = cfg.airtime_s(nbytes)
    return (True, delay, cfg.tx_current_ma * delay)


# --- Aggregation TTL / timer flush ----------------------------------------------
def aggregation_entry_expired(installed_s: float, now_s: float,
                              config: Optional[Config] = None) -> bool:
    """Enhanced: a delta-cache entry older than the TTL is expired, so the
    next report from that source is forwarded in full instead of as a
    delta against a stale base. Legacy: entries never expire."""
    cfg = get_config(config)
    if cfg.legacy:
        return False
    return (float(now_s) - float(installed_s)) >= cfg.aggregation_ttl_s


def aggregation_flush_due(queued_s: Iterable[float], now_s: float,
                          config: Optional[Config] = None,
                          max_wait_s: Optional[float] = None) -> bool:
    """Enhanced: pending aggregated payloads flush once the oldest has
    waited ``aggregation_flush_s`` (timer flush), even below the size
    threshold. Legacy: size threshold only, never timer-flush."""
    cfg = get_config(config)
    if cfg.legacy:
        return False
    wait = cfg.aggregation_flush_s if max_wait_s is None else float(max_wait_s)
    return any((float(now_s) - float(t)) >= wait for t in queued_s)
