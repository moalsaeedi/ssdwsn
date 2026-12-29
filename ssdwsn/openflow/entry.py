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

import re
from ssdwsn.util.constants import Constants as ct
from ssdwsn.openflow.window import Window
from ssdwsn.openflow.stat import Stat, resolve_mode, is_legacy_mode, is_enhanced_mode
from ssdwsn.openflow.action import AbstractAction, Action
from itertools import groupby

__all__ = ["Entry", "expire_flow_entries", "select_flow_match",
           "insert_flow_entry", "resolve_mode", "is_legacy_mode",
           "is_enhanced_mode"]

class Entry(object):
    """Flow Table Entry"""
    def __init__(self, entry:bytearray=None, windows:list=None, actions:list=None, **params):
        """Initiate a flow table entry (rule)

        Args:
            entry (bytearray, optional): array of bytes contains the match, action, stats of an entry. Defaults to None.
            windows (list, optional): first part of an entry for matching an arriving packet (can be one or more matching windows). Defaults to None.
            actions (list, optional): second part of an entry for performing instructions (can be one or more actions). Defaults to None.
        """
        self.windows = []
        self.actions = []
        # Explicit priority (enhanced matching; not on the wire, so a
        # decoded entry defaults to 0 and specificity decides). Higher
        # priority wins; see select_flow_match().
        self.priority = int(params.get("priority", 0))
        # the third part of an entry which contains the entry's statistics
        self.stats = Stat()
        if entry:
            i = 0        
            nWindows = entry[i]
            i += 1       
            for _ in range(nWindows):
                self.windows.append(Window(entry[i:i+ct.W_SIZE]))
                i += ct.W_SIZE
            while i < (len(entry) - ct.ST_SIZE - 1):                
                # FlowEntry is [no. of windows]+[windows[]]+[size+Action+size+Action+..]+[stats[]]
                size = entry[i]
                i += 1
                self.actions.append(AbstractAction.build(entry[i:i+size]))    
                i += size
            if i < len(entry): 
                self.stats = Stat(entry[i:-1])
            else: self.stats = Stat()
            
        elif windows is not None or actions is not None:
            self.windows = list(windows) if windows else []
            self.actions = list(actions) if actions else []
            self.stats = Stat()
    
    @staticmethod
    def fromString(val:str):
        val = val.upper().strip()
        res = Entry()

        strWindows = val[val.find('(')+1:val.find(')')].strip().split('&&')
        for w in strWindows:
            res.addWindow(Window.fromString(w))            
        
        strActions = val[val.find('{')+1:val.find('}')].strip().split(';')
        for a in strActions:
            res.addAction(AbstractAction.build(a))
        
        strStats = val[val.find('[')+1:val.find(']')].strip()
        res.addStats(Stat.fromString(strStats))
        
        return res
    
    @staticmethod
    def getEntryWCKey(entry):
        """translate an entry matching windows to wildcard index"""
        src, dst, typ = '.*', '.*', '.*'
        for window in entry.getWindows():                 
            if window.getLhs() == ct.SRC_INDEX:
                src = 'src:'+str(window.getRhs())
            if window.getLhs() == ct.DST_INDEX:
                dst = 'dst:'+str(window.getRhs())
            if window.getLhs() == ct.TYP_INDEX:
                typ = 'typ:'+str(window.getRhs())
        key = [src, dst, typ]
        return ''.join(str(x) for x, _ in groupby(key))

    @staticmethod
    def getEntryExactKey(entry):
        """Anchored src/dst/typ key (enhanced index; no prefix matching).

        Unlike the legacy wildcard key, ``src:1`` here cannot match
        source 12: all three fields are present and the pattern is
        anchored at both ends. Windows beyond src/dst/typ equality are
        not in the key; they are evaluated by Entry.matches().
        """
        src, dst, typ = ".*", ".*", ".*"
        for window in entry.getWindows():
            if window.getOperator() != ct.EQUAL:
                continue
            if window.getLhsOperandType() != ct.PACKET:
                continue
            if window.getLhs() == ct.SRC_INDEX:
                src = "src:" + str(window.getRhs())
            elif window.getLhs() == ct.DST_INDEX:
                dst = "dst:" + str(window.getRhs())
            elif window.getLhs() == ct.TYP_INDEX:
                typ = "typ:" + str(window.getRhs())
        parts = []
        for label, value in (("src", src), ("dst", dst), ("typ", typ)):
            parts.append(value if value != ".*" else label + ":.*")
        return "".join(parts) + r"\Z"

    def toByteArray(self):
        target = bytearray()
        
        target.append(len(self.windows))
        
        for fw in self.windows:
            target.extend(fw.toByteArray())
            
        for a in self.actions:
            target.append(len(a.action))
            target.extend(a.toByteArray())
            
        if self.stats: 
            target.extend(self.stats.toByteArray())

        return target
        
    def getWindows(self):
        return self.windows
    
    def setWindows(self, windows:list):
        self.windows = windows

    def addWindow(self, window:Window):
        self.windows.append(window)
    
    def getActions(self):
        return self.actions

    def setActions(self, actions:list):
        self.actions = actions
            
    def addAction(self, action:AbstractAction):
        self.actions.append(action)

    def getStats(self):
        # Let Stat.restoreIdle() know this is a DROP rule so enhanced
        # mode does not renew its suppression window on every match.
        self.stats._is_drop = self.is_drop()
        return self.stats

    def setStats(self, stats:Stat):
        self.stats = stats
        self.stats._is_drop = self.is_drop()

    def addStats(self, stats:Stat):
        self.setStats(stats)

    # --- Enhanced matching / expiry -------------------------------------
    def is_drop(self) -> bool:
        for action in self.actions:
            try:
                if action.getTypeName() == Action.DROP.name:
                    return True
            except Exception:
                continue
        return False

    def getPriority(self):
        return self.priority

    def setPriority(self, priority:int):
        self.priority = int(priority)
        return self

    def specificity(self):
        # Deterministic specificity tuple (higher = narrower match).
        scores = [w.specificity() for w in self.windows]
        return (len(self.windows),
                sum(sc[0] for sc in scores),
                sum(sc[1] for sc in scores),
                sum(sc[2] for sc in scores))

    @staticmethod
    def _packet_event(packet):
        # Legacy event string src:<s>dst:<d>typ:<t>, or None.
        try:
            if isinstance(packet, dict):
                src = packet.get("src", packet.get(ct.SRC_INDEX))
                dst = packet.get("dst", packet.get(ct.DST_INDEX))
                typ = packet.get("typ", packet.get("type", packet.get(ct.TYP_INDEX)))
                if src is None or dst is None or typ is None:
                    return None
                return "src:%sdst:%styp:%s" % (src, dst, typ)
            if hasattr(packet, "getSrc") and hasattr(packet, "getDst"):
                return "src:%sdst:%styp:%s" % (
                    packet.getSrc().intValue(), packet.getDst().intValue(),
                    packet.getType())
            data = Window._packet_bytes(packet)
            if isinstance(data, list) and len(data) > ct.TYP_INDEX:
                src = (data[ct.SRC_INDEX] << 8) | data[ct.SRC_INDEX + 1]
                dst = (data[ct.DST_INDEX] << 8) | data[ct.DST_INDEX + 1]
                return "src:%sdst:%styp:%s" % (src, dst, data[ct.TYP_INDEX])
        except Exception:
            return None
        return None

    def matches(self, packet, status_register=None, mode=None) -> bool:
        # Enhanced: every window evaluated; no windows = explicit wildcard.
        # Legacy: src/dst/typ regex key only, unanchored, others ignored.
        if is_legacy_mode(mode):
            event = self._packet_event(packet)
            if event is None:
                return not self.windows
            return re.match(Entry.getEntryWCKey(self), event) is not None
        return all(w.matches(packet, status_register) for w in self.windows)

    def note_match(self, packet_len:int=0, mode=None):
        # Record a match: restore idle (drop-aware), bump counters.
        self.getStats().restoreIdle(mode=mode)
        self.stats.increasePCounter()
        if packet_len:
            self.stats.increaseBCounter(int(packet_len))

    def tick_idle(self, span_seconds:float, mode=None) -> bool:
        return self.getStats().tick_idle(span_seconds, mode=mode)

    def is_expired(self, mode=None) -> bool:
        return self.getStats().is_expired(mode=mode)
    
    def hashCode(self):
        return hash((tuple(bytes(w.window) for w in self.windows),
                     tuple(bytes(a.action) for a in self.actions),
                     bytes(self.stats.stats)))

    def __eq__(self, other):
        return isinstance(other, Entry) and self.windows == other.windows

    def __ne__(self, other):
        return not (self == other)

    def __lt__(self, other):
        if not isinstance(other, Entry):
            return NotImplemented
        return (self.priority, self.specificity(), str(self)) < \
               (other.priority, other.specificity(), str(other))
            
    def __str__(self) -> str:
        return "IF (%s) {%s} [%s]" %('&&'.join(str(w) for w in self.windows), ';'.join(str(a) for a in self.actions), self.stats)
       


# --- Deterministic flow-table helpers ---------------------------------------
# These are the integration points for Node.runFlowMatch /
# Node.remvExpiredEnties / Node.insertRule. They take the flow table as a
# plain mapping so they are testable without sockets or a running node.

def _table_items(flow_table):
    if hasattr(flow_table, "items"):
        return list(flow_table.items())
    return list(enumerate(flow_table))


def expire_flow_entries(flow_table, span_seconds:float, mode=None):
    """Tick idle countdowns and *actually delete* expired entries.

    Enhanced: every non-permanent entry whose countdown reaches zero is
    removed from ``flow_table`` with ``del flow_table[key]`` (including a
    ``.*`` wildcard key if it is non-permanent; permanent entries never
    expire), so e.g. an expired REPORT-drop rule stops dropping and
    reporting recovers. Returns the removed keys, sorted by ``str(key)``
    for determinism.

    Legacy: countdowns still decrement, as in the original, but nothing
    is ever deleted (the audited ``del value`` defect) and ``[]`` is
    returned. Labelled legacy only.
    """
    legacy = is_legacy_mode(mode)
    removed = []
    for key, entry in sorted(_table_items(flow_table), key=lambda kv: str(kv[0])):
        expired = entry.tick_idle(span_seconds, mode=mode)
        if expired and not legacy:
            removed.append(key)
    for key in removed:
        del flow_table[key]
    return removed


def select_flow_match(flow_table, packet, status_register=None, mode=None,
                      note_match=False):
    """Return ``(key, entry)`` for the winning entry, or ``None``.

    Enhanced: windows are evaluated; the winner is chosen by explicit
    priority, then specificity, then ``str(key)`` (deterministic). If
    nothing matches, ``None`` is returned and the packet-in / REQUEST
    fallback is reachable -- there is no implicit wildcard.

    Legacy: audited behaviour -- src/dst/typ regex wildcard keys, the
    longest key wins, ties keep insertion order. Labelled legacy only.
    """
    items = _table_items(flow_table)
    if is_legacy_mode(mode):
        event = Entry._packet_event(packet)
        if event is None:
            return None
        hits = [(key, entry) for key, entry in items
                if re.match(str(key), event)]
        if not hits:
            return None
        key, entry = max(hits, key=lambda kv: len(str(kv[0])))
    else:
        hits = [(key, entry) for key, entry in items
                if entry.matches(packet, status_register, mode=mode)]
        if not hits:
            return None
        key, entry = sorted(
            hits,
            key=lambda kv: (-kv[1].getPriority(),
                            tuple(-v for v in kv[1].specificity()),
                            str(kv[0])))[0]
    if note_match:
        data = Window._packet_bytes(packet)
        entry.note_match(len(data) if isinstance(data, list) else 0, mode=mode)
    return key, entry


def insert_flow_entry(flow_table, entry, mode=None):
    """Insert ``entry`` into ``flow_table``; return its key.

    Enhanced: keyed by the anchored exact key; a different entry that
    would collide on src/dst/typ (e.g. differing only in another window
    or priority) gets a deterministic ``#2``, ``#3`` ... suffix instead
    of silently overwriting, while re-inserting the same windows
    replaces the old entry. Legacy: original wildcard key, overwriting
    any entry with the same key. Labelled legacy only.
    """
    if is_legacy_mode(mode):
        key = Entry.getEntryWCKey(entry)
        flow_table[key] = entry
        return key
    base = Entry.getEntryExactKey(entry)
    key, suffix = base, 1
    while key in flow_table and flow_table[key].windows != entry.windows:
        suffix += 1
        key = "%s#%d" % (base, suffix)
    flow_table[key] = entry
    return key
