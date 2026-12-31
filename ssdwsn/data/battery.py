#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
 * Copyright (C) 2022 ssdwsn
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

from typing import Optional

from ssdwsn.util.constants import Constants as ct
from ssdwsn.util.mode import Config, get_config, side_channel_cost

# Radio states charged by duration in enhanced mode. Currents are mA, i.e.
# mC per second, matching Constants.RADIO_TX / RADIO_RX / KEEP_ALIVE units.
_RADIO_STATES = ("tx", "rx", "idle", "sleep", "keep_alive")


class Battery(object):
    """Battery Abstract Object.

    Energy semantics depend on the shared mode config
    (``ssdwsn.util.mode``, env ``SSDWSN_MODE``, default enhanced):

    - Enhanced: TX/RX charge is current x airtime
      (``nbytes * 8 / bitrate`` when ``nbytes`` is given, otherwise
      current x the supplied duration), and idle/sleep are distinct
      radio states. ``keepAlive`` charges idle listening.
    - Legacy: flat audited charges -- RX is a flat ``RADIO_RX`` mC per
      packet regardless of size/duration, TX is ``RADIO_TX`` x the
      ``sendto`` duration, ``keepAlive`` is ``KEEP_ALIVE`` x duration.

    Every charge method returns the mC deducted (previously ``None``;
    returning a value is backward compatible) and accumulates per-state
    accounting in ``by_state_mc`` / ``consumed_mc``.
    """

    def __init__(self, level: int = None, config: Optional[Config] = None):
        # level=0 is a real empty battery (the original ``if level:``
        # silently turned it into a full one).
        self.level = ct.MAX_LEVEL if level is None else level
        self.initLevel = self.level
        self._config = config
        self.by_state_mc = {}
        self.consumed_mc = 0.0

    @property
    def config(self) -> Config:
        # Explicit config wins; otherwise read the environment at use
        # time so a launcher/test can select the mode per run.
        return get_config(self._config)

    def getInitLevel(self):
        return int(self.initLevel)

    def getLevel(self):
        return int(self.level)

    def setLevel(self, batteryLevel):
        self.level = batteryLevel if batteryLevel >= 0 else 0

    def isDead(self):
        return self.level <= 0

    # Backwards-friendly alias.
    dead = isDead

    def _charge(self, state, charge_mc):
        charge_mc = max(0.0, float(charge_mc))
        self.setLevel(self.level - charge_mc)
        self.by_state_mc[state] = self.by_state_mc.get(state, 0.0) + charge_mc
        self.consumed_mc += charge_mc
        return charge_mc

    def _current_ma(self, state):
        cfg = self.config
        return {
            "tx": cfg.tx_current_ma,
            "rx": cfg.rx_current_ma,
            "idle": cfg.idle_current_ma,
            "sleep": cfg.sleep_current_ma,
            "keep_alive": cfg.keep_alive_ma,
        }[state]

    def airtime(self, nbytes, bitrate_bps=None):
        """Radio airtime in seconds for ``nbytes`` (enhanced costing)."""
        return self.config.airtime_s(nbytes, bitrate_bps)

    def radioState(self, state, duration_s):
        """Charge a duration-based radio state: tx/rx/idle/sleep/keep_alive.

        Legacy has no idle/sleep distinction: both collapse onto the
        flat keep-alive current, as in the original model.
        """
        if state not in _RADIO_STATES:
            raise ValueError("unknown radio state %r (expected one of %s)"
                             % (state, ", ".join(_RADIO_STATES)))
        if duration_s is None or float(duration_s) < 0:
            raise ValueError("duration_s must be >= 0")
        if self.config.legacy and state in ("idle", "sleep"):
            state = "keep_alive"
        return self._charge(state, self._current_ma(state) * float(duration_s))

    def idleRadio(self, duration_s):
        return self.radioState("idle", duration_s)

    def sleepRadio(self, duration_s):
        return self.radioState("sleep", duration_s)

    def transmitRadio(self, t=None, nbytes=None, bitrate_bps=None):
        """Charge one transmission.

        Callers pass both ``t`` (measured sendto duration) and
        ``nbytes``; enhanced charges airtime from ``nbytes`` (falling
        back to ``t`` as an airtime), legacy charges ``RADIO_TX * t``
        exactly as before.
        """
        cfg = self.config
        if cfg.enhanced and nbytes is not None:
            return self._charge("tx", cfg.tx_current_ma
                                * cfg.airtime_s(nbytes, bitrate_bps))
        if t is None:
            raise ValueError("transmitRadio needs t and/or nbytes")
        return self._charge("tx", cfg.tx_current_ma * float(t))

    def receivedRadio(self, t=None, nbytes=None, bitrate_bps=None):
        """Charge one reception.

        Enhanced: ``RADIO_RX`` x airtime (from ``nbytes``, else ``t``).
        Legacy: flat ``RADIO_RX`` mC per packet, size/duration ignored
        (audited defect, preserved labelled).
        """
        cfg = self.config
        if cfg.legacy:
            return self._charge("rx", cfg.rx_current_ma)
        if nbytes is not None:
            return self._charge("rx", cfg.rx_current_ma
                                * cfg.airtime_s(nbytes, bitrate_bps))
        if t is None:
            raise ValueError("receivedRadio needs t and/or nbytes")
        return self._charge("rx", cfg.rx_current_ma * float(t))

    def keepAlive(self, t):
        """Periodic housekeeping charge. Enhanced: idle listening
        current. Legacy: flat ``KEEP_ALIVE`` current, as before."""
        if self.config.enhanced:
            return self.radioState("idle", t)
        return self.radioState("keep_alive", t)

    def sideChannel(self, nbytes):
        """Charge one ZeroMQ side-channel message; returns mC deducted.

        Returns 0 and charges nothing when the side channel is removed
        (enhanced default, or ``SSDWSN_SIDE_CHANNEL=0``) or in legacy
        mode where it is free. When explicitly enabled in enhanced
        mode it is charged at TX airtime cost. Callers must check
        ``config.side_channel_enabled`` to decide whether to publish
        at all; this method only does the accounting.
        """
        allowed, _delay_s, charge_mc = side_channel_cost(nbytes, self.config)
        if not allowed or charge_mc == 0.0:
            return 0.0
        return self._charge("side_channel", charge_mc)


class Dischargable(Battery):
    """Dischargable Battery"""
    def __init__(self, level: int = None, config: Optional[Config] = None):
        """Initiate a dischargable battery

        Args:
            level (int, optional): charging level. Defaults to None.
            config (Config, optional): mode config. Defaults to env.
        """
        super().__init__(level, config=config)


class Chargable(Battery):
    """Chargable Battery (mains powered: never discharges)"""
    def __init__(self, level: int = None, config: Optional[Config] = None):
        """Initiate a chargable battery"""
        super().__init__(level, config=config)

    def transmitRadio(self, t=None, nbytes=None, bitrate_bps=None):
        return 0.0

    def receivedRadio(self, t=None, nbytes=None, bitrate_bps=None):
        return 0.0

    def keepAlive(self, t):
        return 0.0

    def radioState(self, state, duration_s):
        return 0.0

    def sideChannel(self, nbytes):
        return 0.0
