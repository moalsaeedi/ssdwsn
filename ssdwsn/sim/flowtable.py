"""SDN-WISE flow table evaluated with the real window semantics.

Rules are :class:`ssdwsn.openflow.entry.Entry` objects.  A packet matches a
rule when *every* window of the rule matches; among matching rules the most
specific one (most windows) wins, ties are broken by insertion order (first
installed first), as in SDN-WISE.  Windows may refer to packet bytes
(``P.<index>``), the node status register (``R.<index>``) or constants, so new
proposals can install arbitrary match/action rules.
"""

from ssdwsn.util.constants import Constants as ct
from ssdwsn.util.utils import compare, mergeBytes


def operand(packet_bytes, status, size, location, value):
    if location == ct.NULL:
        return 0
    if location == ct.CONST:
        return value
    if location == ct.PACKET:
        src = packet_bytes
    elif location == ct.STATUS:
        src = status
    else:
        return -1
    if size == ct.W_SIZE_0:
        return src[value] if value < len(src) else -1
    if size == ct.W_SIZE_1:
        return mergeBytes(src[value], src[value + 1]) if value + 1 < len(src) else -1
    return -1


def window_matches(window, packet_bytes, status):
    size = window.getSize()
    lhs = operand(packet_bytes, status, size, window.getLhsOperandType(), window.getLhs())
    rhs = operand(packet_bytes, status, size, window.getRhsOperandType(), window.getRhs())
    return compare(window.getOperator(), lhs, rhs)


def windows_key(entry):
    return bytes(b for w in entry.getWindows() for b in w.toByteArray())


class Rule:
    __slots__ = ("entry", "installed", "last_match", "idle_timeout", "matches", "key", "order")

    def __init__(self, entry, now, idle_timeout, order):
        self.entry = entry
        self.installed = now
        self.last_match = now
        self.idle_timeout = idle_timeout   # seconds; 0 / None = permanent
        self.matches = 0
        self.key = windows_key(entry)
        self.order = order

    def expired(self, now, hard=0.0):
        if hard and self.idle_timeout and now - self.installed > hard:
            return True
        return bool(self.idle_timeout) and (now - self.last_match) > self.idle_timeout


class FlowTable:
    def __init__(self, capacity, eviction="none", hard_timeout=0.0):
        self.capacity = capacity
        self.eviction = eviction
        #: lifetime (s) of non-permanent rules since their (re)installation
        self.hard_timeout = hard_timeout
        self.rules = []
        self._order = 0

    def __len__(self):
        return len(self.rules)

    def __iter__(self):
        return iter(self.rules)

    def insert(self, entry, now, idle_timeout):
        """Insert or replace (same windows) a rule. Returns 'inserted',
        'updated', 'evicted' or 'full'."""
        key = windows_key(entry)
        for r in self.rules:
            if r.key == key:
                r.entry = entry
                r.last_match = now
                r.installed = now
                r.idle_timeout = idle_timeout
                return "updated"
        status = "inserted"
        if len(self.rules) >= self.capacity:
            if self.eviction != "lru":
                return "full"
            victims = [r for r in self.rules if r.idle_timeout]
            if not victims:
                return "full"
            self.rules.remove(min(victims, key=lambda r: r.last_match))
            status = "evicted"
        self._order += 1
        self.rules.append(Rule(entry, now, idle_timeout, self._order))
        return status

    def remove_matching_windows(self, entry):
        key = windows_key(entry)
        before = len(self.rules)
        self.rules = [r for r in self.rules if r.key != key]
        return before - len(self.rules)

    def remove_where(self, predicate):
        before = len(self.rules)
        self.rules = [r for r in self.rules if not predicate(r)]
        return before - len(self.rules)

    def lookup(self, packet_bytes, status, now):
        best = None
        hard = self.hard_timeout
        for r in self.rules:
            if r.expired(now, hard):
                continue
            windows = r.entry.getWindows()
            if all(window_matches(w, packet_bytes, status) for w in windows):
                if best is None or len(windows) > len(best.entry.getWindows()):
                    best = r
        if best is not None:
            best.last_match = now
            best.matches += 1
        return best

    def expire(self, now):
        hard = self.hard_timeout
        return self.remove_where(lambda r: r.expired(now, hard))
