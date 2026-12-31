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
"""This code is a refactoring of the logic written in SDN-Wise implementation of OpenFlow protocol.
Ref:https://github.com/sdnwiselab/sdn-wise-java
@article{Anadiotis:2019,
    author    = {{Angelos-Christos} Anadiotis and Laura Galluccio and Sebastiano Milardo and Giacomo Morabito and Sergio Palazzo},
    title     = {{SD-WISE: A Software-Defined WIreless SEnsor network}},
    journal   = {Computer Networks},
    volume    = {159},
    pages     = {84 - 95},
    year      = {2019},
    doi       = {10.1016/j.comnet.2019.04.029},
    url       = {http://www.sciencedirect.com/science/article/pii/S1389128618312192},
}
"""

import os
import struct
import time
from ssdwsn.util.constants import Constants as ct


# --- Shared mode convention -------------------------------------------------
# SSDWSN_MODE env var, default "enhanced"; "legacy" reproduces the audited
# defects and must be labelled as legacy in any reported result. Prefer
# ssdwsn.util.mode (created by another worker) but import it defensively so
# this module still works if that file is absent.
def resolve_mode(mode=None):
    """Normalise ``mode`` (str / Enum / Config-like / None) to a string.

    ``None`` means: read the shared convention now (util.mode if present,
    else the SSDWSN_MODE environment variable, default "enhanced").
    """
    if mode is not None:
        value = getattr(mode, "mode", mode)          # Config-like
        value = getattr(value, "value", value)       # Enum-like
        text = str(value).strip().lower()
        if text in ("", "enhanced", "enhance", "new"):
            return "enhanced"
        if text in ("legacy", "original", "old"):
            return "legacy"
        raise ValueError("mode must be 'enhanced' or 'legacy', got %r" % (mode,))
    try:
        from ssdwsn.util.mode import current_mode
        return resolve_mode(current_mode())
    except Exception:
        return resolve_mode(os.environ.get("SSDWSN_MODE", "enhanced"))


def is_legacy_mode(mode=None):
    return resolve_mode(mode) == "legacy"


def is_enhanced_mode(mode=None):
    return resolve_mode(mode) == "enhanced"


class Stat(object):
    """Flow Table Entry's Statistics"""
    def __init__(self, stats:bytearray=None):
        """Initiate the statistical part of an entry

        Args:
            stats (bytearray, optional): array of bytes contains (TTL, IDLE, PCOUNT, BCOUNT). Defaults to None.
                TTL : elapsed time the flow entry has been installed
                IDLE: elapsed time for which the flow entry has not matched any packet. values from 0 to 254. IDLE_TIME = 255 means that the entry is install permanently
                PCOUNT: number of packets matched by a flow entry
                BCOUNT: number of bytes in packets matched by a flow entry
        """
        self.stats = bytearray(ct.ST_LEN)
        # Enhanced-mode bookkeeping (not on the wire): the configured
        # idle timeout to restore on a match, fractional tick remainder,
        # and whether the owning entry is a DROP rule (set by Entry).
        self._idle_timeout = None
        self._idle_remainder = 0.0
        self._is_drop = False
        if stats:
            size = len(stats)
            if size == ct.ST_LEN:
                self.stats[:] = stats[:ct.ST_LEN]
            elif size == 12:
                self.stats[ct.ST_TTL_INDEX:ct.ST_TTL_INDEX+ct.ST_TTL_LEN] = stats[ct.ST_TTL_INDEX:ct.ST_TTL_INDEX+ct.ST_TTL_LEN]
                self.stats[ct.ST_IDLE_INDEX] = stats[ct.ST_IDLE_INDEX]    
                self.stats[ct.ST_PCOUNT_INDEX:ct.ST_PCOUNT_INDEX+ct.ST_PCOUNT_LEN] = stats[ct.ST_PCOUNT_INDEX:ct.ST_PCOUNT_INDEX+ct.ST_PCOUNT_LEN]
                self.stats[ct.ST_BCOUNT_INDEX:ct.ST_BCOUNT_INDEX+ct.ST_BCOUNT_LEN] = stats[ct.ST_BCOUNT_INDEX:ct.ST_BCOUNT_INDEX+ct.ST_BCOUNT_LEN]
            elif size == 5:
                self.stats[ct.ST_TTL_INDEX:ct.ST_TTL_INDEX+ct.ST_TTL_LEN] = stats[ct.ST_TTL_INDEX:ct.ST_TTL_INDEX+ct.ST_TTL_LEN]
                self.stats[ct.ST_IDLE_INDEX] = stats[ct.ST_IDLE_INDEX]  
                self.stats[ct.ST_PCOUNT_INDEX:ct.ST_PCOUNT_INDEX+ct.ST_PCOUNT_LEN] = int.to_bytes(0, 4,'big')
                self.stats[ct.ST_BCOUNT_INDEX:ct.ST_BCOUNT_INDEX+ct.ST_BCOUNT_LEN] = int.to_bytes(0, 4,'big')
            else:
                self.stats[ct.ST_TTL_INDEX:ct.ST_TTL_INDEX+ct.ST_TTL_LEN] = struct.pack(">i", int(time.time()))
                self.stats[ct.ST_IDLE_INDEX] = ct.RL_IDLE 
                self.stats[ct.ST_PCOUNT_INDEX:ct.ST_PCOUNT_INDEX+ct.ST_PCOUNT_LEN] = int.to_bytes(0, 4,'big')
                self.stats[ct.ST_BCOUNT_INDEX:ct.ST_BCOUNT_INDEX+ct.ST_BCOUNT_LEN] = int.to_bytes(0, 4,'big')
        else:
            self.stats[ct.ST_TTL_INDEX:ct.ST_TTL_INDEX+ct.ST_TTL_LEN] = struct.pack(">i", int(time.time()))
            self.stats[ct.ST_IDLE_INDEX] = ct.RL_IDLE 
            self.stats[ct.ST_PCOUNT_INDEX:ct.ST_PCOUNT_INDEX+ct.ST_PCOUNT_LEN] = int.to_bytes(0, 4,'big')
            self.stats[ct.ST_BCOUNT_INDEX:ct.ST_BCOUNT_INDEX+ct.ST_BCOUNT_LEN] = int.to_bytes(0, 4,'big')
    
        self._sync_idle_timeout()

    def _sync_idle_timeout(self):
        idle = self.getIdle()
        self._idle_timeout = None if idle == ct.RL_IDLE_PERM else idle
        self._idle_remainder = 0.0

    @classmethod
    def fromString(cls, val:str):
        frm = Stat()
        stats = val.split(",")
        for stat in stats:
            tmp = stat.split(":")
            lhs = tmp[0].strip()
            rhs = "255" if tmp[1].strip() == "PERM" else tmp[1].strip()        
            {
                "TTL": lambda: frm.setTtl(int(rhs)),
                "IDLE": lambda : frm.setIdle(int(rhs)),
                "PCOUNT": lambda : frm.setPCounter(int(rhs)),
                "BCOUNT": lambda : frm.setBCounter(int(rhs))
            }.get(lhs)()

        return frm        
    
    def getPCounter(self):
        return self.stats[ct.ST_PCOUNT_INDEX:ct.ST_PCOUNT_INDEX+ct.ST_PCOUNT_LEN]
    
    def setPCounter(self, count:int):
        self.stats[ct.ST_PCOUNT_INDEX:ct.ST_PCOUNT_INDEX+ct.ST_PCOUNT_LEN] = int.to_bytes(count, 4,'big')
        
    def getBCounter(self):
        return self.stats[ct.ST_BCOUNT_INDEX:ct.ST_BCOUNT_INDEX+ct.ST_BCOUNT_LEN]
    
    def setBCounter(self, count:int):
        self.stats[ct.ST_BCOUNT_INDEX:ct.ST_BCOUNT_INDEX+ct.ST_BCOUNT_LEN] = int.to_bytes(count, 4,'big')
        
    def increasePCounter(self):
        try:
            self.stats[ct.ST_PCOUNT_INDEX:ct.ST_PCOUNT_INDEX+ct.ST_PCOUNT_LEN] = (int.from_bytes(self.stats[ct.ST_PCOUNT_INDEX:ct.ST_PCOUNT_INDEX+ct.ST_PCOUNT_LEN], 'big') + 1).to_bytes(4, 'big')
        except:
            print('Flow entry reached its max counter usage.')
            
    def increaseBCounter(self, count:int):
        try:
            self.stats[ct.ST_BCOUNT_INDEX:ct.ST_BCOUNT_INDEX+ct.ST_BCOUNT_LEN] = (int.from_bytes(self.stats[ct.ST_BCOUNT_INDEX:ct.ST_BCOUNT_INDEX+ct.ST_BCOUNT_LEN], 'big') + count).to_bytes(4, 'big')
        except:
            print('Flow entry reached its max counter usage.')
    
    def getTtl(self):
        return int.from_bytes(self.stats[ct.ST_TTL_INDEX:ct.ST_TTL_INDEX+ct.ST_TTL_LEN], 'big')
    
    def setTtl(self, ttl:int):
        self.stats[ct.ST_TTL_INDEX:ct.ST_TTL_INDEX+ct.ST_TTL_LEN] = struct.pack(">i", ttl)
    
    def getIdle(self):
        return self.stats[ct.ST_IDLE_INDEX]
        
    def _set_idle_byte(self, value:int):
        self.stats[ct.ST_IDLE_INDEX] = max(0, min(ct.RL_IDLE_PERM, int(value)))

    def setIdle(self, idle_timeout:int):
        """Set the configured idle timeout (seconds, 255 = permanent).

        Enhanced mode remembers this value: a match restores the entry to
        its configured timeout, not to the RL_IDLE default (the original
        restoreIdle() silently shortened e.g. a 15 s REPORT-drop rule to
        RL_IDLE on its first match).
        """
        self._set_idle_byte(idle_timeout)
        self._sync_idle_timeout()

    def getIdleTimeout(self):
        """Configured idle timeout in seconds, or None if permanent."""
        return self._idle_timeout

    def setPermanent(self):
        self.setIdle(ct.RL_IDLE_PERM)

    def isPermanent(self):
        return True if self.getIdle() == ct.RL_IDLE_PERM else False

    def restoreIdle(self, mode=None):
        """Reset the idle countdown after a match.

        Legacy: original behaviour, always back to RL_IDLE (even for DROP
        rules, so a REPORT-drop rule that keeps matching never idles out).
        Enhanced: back to the configured timeout, except DROP rules are
        not renewed by matching -- a drop rule is a bounded suppression
        window and must expire on schedule so reporting recovers.
        """
        if self.isPermanent():
            return
        if is_legacy_mode(mode):
            self._set_idle_byte(ct.RL_IDLE)
        elif getattr(self, "_is_drop", False):
            return
        else:
            timeout = self._idle_timeout
            self._set_idle_byte(ct.RL_IDLE if timeout is None else timeout)
        self._idle_remainder = 0.0

    def tick_idle(self, span_seconds:float, mode=None) -> bool:
        """Advance the idle countdown by ``span_seconds`` (caller clock).

        Returns True only in enhanced mode when the entry has expired
        (countdown reached zero); the caller must then actually delete
        the entry from the flow table (see
        ``ssdwsn.openflow.entry.expire_flow_entries``). Legacy mode still
        decrements the byte, as the original did, but never reports
        expiry -- the audited ``del value`` defect, labelled.
        Fractional spans accumulate, so repeated sub-second ticks are
        neither lost (original int() truncation) nor rounded up.
        """
        span = float(span_seconds)
        if span < 0:
            raise ValueError("span_seconds must be >= 0")
        if self.isPermanent():
            return False
        total = self._idle_remainder + span
        whole = int(total)
        self._idle_remainder = total - whole
        if whole:
            self._set_idle_byte(self.getIdle() - whole)
        if is_legacy_mode(mode):
            return False
        return self.getIdle() == 0

    def is_expired(self, mode=None) -> bool:
        """Enhanced: non-permanent entry whose countdown reached zero."""
        return (not is_legacy_mode(mode) and not self.isPermanent()
                and self.getIdle() == 0)

    def decrementIdle(self, val:int, mode=None) -> bool:
        """Back-compatible alias for tick_idle(); returns expiry flag."""
        return self.tick_idle(val, mode=mode)
        
    def toByteArray(self):
        return self.stats
         
    def __str__(self):
        if self.getIdle() == ct.RL_IDLE_PERM:
            return f"IDLE: PERM, PCOUNT: {int.from_bytes(self.getPCounter(), 'big')}, BCOUNT: {int.from_bytes(self.getBCounter(), 'big')}"
        else:
            return f"IDLE: {self.getIdle()}, PCOUNT: {int.from_bytes(self.getPCounter(), 'big')}, BCOUNT: {int.from_bytes(self.getBCounter(), 'big')}"
        
        
    