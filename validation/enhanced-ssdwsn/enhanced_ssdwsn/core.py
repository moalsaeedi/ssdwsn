"""Trusted, deterministic core implementing SSDWSN S1 defect fixes.

Fresh implementation written from validation/ORIGINAL_SSDWSN_AUDIT.md.
It does NOT import, copy, or execute the original SSDWSN tree.
No sockets, no wall clock: all times are caller-supplied simulated seconds.
"""
from __future__ import annotations
import hashlib, heapq, math, random
from dataclasses import dataclass, field
from enum import Enum

class Mode(str, Enum):
    LEGACY = "legacy"      # reproduces audited defects, for comparison only
    ENHANCED = "enhanced"  # default

@dataclass(frozen=True)
class Config:
    mode: Mode = Mode.ENHANCED  # default documented in README
    max_neighbours_per_report: int = 26
    legacy_cycle_s: float = 5.0
    max_delay_legacy_s: float = 0.200
    side_channel_enabled: bool | None = None  # None -> legacy:on, enhanced:off
    bitrate_bps: float = 250_000.0
    tx_current_ma: float = 17.4
    rx_current_ma: float = 19.7
    idle_current_ma: float = 0.426   # CC2420-class idle listening, explicit
    sleep_current_ma: float = 0.001
    keep_alive_ma: float = 8.0       # legacy only
    aggregation_ttl_s: float = 15.0
    seed: int = 33
    @property
    def side_channel(self) -> bool:
        if self.side_channel_enabled is not None:
            return self.side_channel_enabled
        return self.mode is Mode.LEGACY

# --- 1. Variable reporting / beacon period ---------------------------------
def report_times(interval_s: float, duration_s: float, cfg: Config,
                 start_s: float = 0.0) -> list[float]:
    """Enhanced: period == interval. Legacy: one report per fixed 5 s cycle,
    interval only shifts phase (audited defect, preserved labelled)."""
    if interval_s <= 0: raise ValueError("interval must be > 0")
    out, t = [], start_s
    if cfg.mode is Mode.LEGACY:
        phase = min(interval_s, cfg.legacy_cycle_s)
        t = start_s + phase
        while t <= start_s + duration_s + 1e-9:
            out.append(round(t, 9)); t += cfg.legacy_cycle_s
    else:
        t = start_s + interval_s
        while t <= start_s + duration_s + 1e-9:
            out.append(round(t, 9)); t += interval_s
    return out

# --- 2/7. Flow table: window evaluation + real expiry ----------------------
@dataclass(frozen=True)
class Window:
    field: str; op: str; value: object; value2: object = None
    def matches(self, pkt: dict) -> bool:
        if self.field not in pkt: return False
        x, v = pkt[self.field], self.value
        if self.op == "eq": return x == v
        if self.op == "ne": return x != v
        if self.op == "lt": return x < v
        if self.op == "le": return x <= v
        if self.op == "gt": return x > v
        if self.op == "ge": return x >= v
        if self.op == "in": return x in v
        if self.op == "range": return v <= x <= self.value2
        raise ValueError(f"unknown window op {self.op!r}")

@dataclass
class FlowEntry:
    name: str; action: str; windows: tuple[Window, ...] = ()
    priority: int = 0; idle_timeout_s: float | None = None
    installed_s: float = 0.0; last_match_s: float | None = None
    packets: int = 0; bytes_: int = 0
    def matches(self, pkt: dict, cfg: Config) -> bool:
        if cfg.mode is Mode.LEGACY:
            # Audited behaviour: only src/dst/type eq windows form a key;
            # no windows == wildcard matching everything.
            return all(pkt.get(w.field) == w.value for w in self.windows
                       if w.field in ("src", "dst", "type") and w.op == "eq")
        return all(w.matches(pkt) for w in self.windows)

class FlowTable:
    def __init__(self, cfg: Config, capacity: int = 50):
        self.cfg, self.capacity, self.entries = cfg, capacity, {}
    def add(self, e: FlowEntry):
        if e.name not in self.entries and len(self.entries) >= self.capacity:
            raise OverflowError("flow table full")
        self.entries[e.name] = e
    def expire(self, now_s: float) -> list[str]:
        """Enhanced: actually delete. Legacy: never deletes (defect)."""
        if self.cfg.mode is Mode.LEGACY: return []
        dead = [n for n, e in self.entries.items()
                if e.idle_timeout_s is not None
                and now_s - (e.last_match_s if e.last_match_s is not None
                             else e.installed_s) >= e.idle_timeout_s]
        for n in dead: del self.entries[n]   # not `del value`
        return dead
    def match(self, pkt: dict, now_s: float) -> FlowEntry | None:
        self.expire(now_s)
        hits = [e for e in self.entries.values() if e.matches(pkt, self.cfg)]
        if not hits: return None  # packet-in fallback reachable in enhanced
        # Explicit priority, then specificity, then name for determinism.
        hits.sort(key=lambda e: (e.priority, len(e.windows), e.name))
        best = hits[-1]
        best.last_match_s, best.packets = now_s, best.packets + 1
        best.bytes_ += int(pkt.get("bytes", 0))
        return best

# --- 3. Neighbour pagination ------------------------------------------------
def neighbour_pages(neighbours: list, cfg: Config) -> list[dict]:
    n = cfg.max_neighbours_per_report
    if cfg.mode is Mode.LEGACY and len(neighbours) > n:
        return [{"page": 0, "pages": 1, "total": 0, "neighbours": [],
                 "truncated": True}]  # audited: dense node reports zero
    chunks = [neighbours[i:i+n] for i in range(0, len(neighbours), n)] or [[]]
    return [{"page": i, "pages": len(chunks), "total": len(neighbours),
             "neighbours": c, "truncated": False}
            for i, c in enumerate(chunks)]

def reassemble_neighbours(pages: list[dict]) -> list:
    if sorted(p["page"] for p in pages) != list(range(pages[0]["pages"])):
        raise ValueError("incomplete neighbour pages")
    out = [x for p in sorted(pages, key=lambda p: p["page"])
           for x in p["neighbours"]]
    if len(out) != pages[0]["total"]: raise ValueError("neighbour count mismatch")
    return out

# --- 4. Energy: airtime + radio states --------------------------------------
@dataclass
class Energy:
    cfg: Config; charge_mc: float = 0.0
    by_state_mc: dict = field(default_factory=dict)
    def _add(self, state: str, mc: float):
        self.charge_mc += mc
        self.by_state_mc[state] = self.by_state_mc.get(state, 0.0) + mc
        return mc
    def airtime_s(self, nbytes: int) -> float:
        return nbytes * 8.0 / self.cfg.bitrate_bps
    def tx(self, nbytes: int, sendto_s: float = 0.0) -> float:
        if self.cfg.mode is Mode.LEGACY:  # charged on sendto duration only
            return self._add("tx", self.cfg.tx_current_ma * sendto_s)
        return self._add("tx", self.cfg.tx_current_ma * self.airtime_s(nbytes))
    def rx(self, nbytes: int) -> float:
        if self.cfg.mode is Mode.LEGACY:  # flat fee, size ignored
            return self._add("rx", 19.7)
        return self._add("rx", self.cfg.rx_current_ma * self.airtime_s(nbytes))
    def state(self, state: str, duration_s: float) -> float:
        cur = {"idle": self.cfg.idle_current_ma,
               "sleep": self.cfg.sleep_current_ma,
               "keep_alive": self.cfg.keep_alive_ma}[state]
        return self._add(state, cur * duration_s)
    def dead(self, initial_mc: float) -> bool:
        return self.charge_mc >= initial_mc  # caller must stop forwarding

# --- 5. Side channel: costed, removable -------------------------------------
@dataclass
class SideChannel:
    cfg: Config; messages: int = 0; bytes_: int = 0; cost_mc: float = 0.0
    delay_s: float = 0.0
    def publish(self, nbytes: int, energy: Energy | None = None) -> bool:
        if not self.cfg.side_channel: return False  # removed: use in-band REPORT
        self.messages += 1; self.bytes_ += nbytes
        if self.cfg.mode is Mode.ENHANCED:
            # Costed as if sent over the radio at the configured bitrate.
            self.delay_s += nbytes * 8.0 / self.cfg.bitrate_bps
            self.cost_mc += self.cfg.tx_current_ma * nbytes * 8.0 / self.cfg.bitrate_bps
            if energy is not None: energy.tx(nbytes)
        return True  # legacy: delivered free (defect, labelled)

# --- 6. Delay: no censoring ---------------------------------------------------
@dataclass
class DelayMetrics:
    cfg: Config; samples_s: list = field(default_factory=list); dropped: int = 0
    def record(self, delay_s: float) -> bool:
        if self.cfg.mode is Mode.LEGACY and delay_s > self.cfg.max_delay_legacy_s:
            self.dropped += 1; return False  # censored at 200 ms (defect)
        self.samples_s.append(delay_s); return True
    @property
    def mean_s(self): return sum(self.samples_s)/len(self.samples_s) if self.samples_s else None
    @property
    def max_s(self): return max(self.samples_s) if self.samples_s else None
    def per_flow(self, samples: dict[str, list[float]]) -> dict:
        # Per-flow, never a buffer shared across nodes.
        return {k: {"n": len(v), "mean_s": sum(v)/len(v), "max_s": max(v)}
                for k, v in samples.items() if v}

# --- 8. PPO ratio / action consistency ---------------------------------------
def gaussian_log_prob(action, mean, std) -> float:
    return sum(-0.5*(((a-m)/s)**2) - math.log(s) - 0.5*math.log(2*math.pi)
               for a, m, s in zip(action, mean, std))
def ppo_ratio(stored_action, old_mean, new_mean, std) -> float:
    """Ratio for the SAME executed/stored action under new vs old policy."""
    return math.exp(gaussian_log_prob(stored_action, new_mean, std)
                    - gaussian_log_prob(stored_action, old_mean, std))
def ppo_clipped_objective(ratio: float, advantage: float, clip: float = 0.2):
    return min(ratio*advantage,
               max(1-clip, min(1+clip, ratio))*advantage)
def prepare_actions(actions: list[list[float]], cfg: Config):
    """Enhanced: execute exactly what is stored (identity, clipped to [-1,1]).
    Legacy: MinMax renormalisation across nodes (defect, labelled)."""
    if cfg.mode is Mode.ENHANCED:
        return [[max(-1.0, min(1.0, a)) for a in row] for row in actions]
    if not actions: return []
    cols = list(zip(*actions)); out = [[0.0]*len(actions[0]) for _ in actions]
    for j, col in enumerate(cols):
        lo, hi = min(col), max(col)
        for i, v in enumerate(col):
            out[i][j] = 0.0 if hi == lo else (v-lo)/(hi-lo)
    return out
def bearing_action_to_neighbour(angle_rad: float, neighbours: list[dict]):
    """Full [0,2pi) bearing space; best (not last) eligible neighbour wins."""
    best, best_err = None, None
    for nb in neighbours:
        err = abs((nb["bearing"] - angle_rad + math.pi) % (2*math.pi) - math.pi)
        if best_err is None or err < best_err: best, best_err = nb, err
    return best

# --- 9. Routing: minimise cost, refreshed weights ----------------------------
def link_cost(quality: float, cfg: Config) -> float:
    """Quality in [0,1], higher is better. Enhanced cost inverts it so
    Dijkstra minimisation prefers better links; legacy returns quality
    itself, so minimisation prefers worse links (defect)."""
    q = max(0.0, min(1.0, quality))
    return q if cfg.mode is Mode.LEGACY else 1.0 - q + 1e-6

class Router:
    def __init__(self, cfg: Config): self.cfg, self.adj = cfg, {}
    def set_link(self, a, b, quality: float):  # refreshable, not write-once
        self.adj.setdefault(a, {})[b] = link_cost(quality, self.cfg)
    def route(self, src, dst):
        dist, prev, pq = {src: 0.0}, {}, [(0.0, str(src), src)]
        while pq:
            d, _, u = heapq.heappop(pq)
            if d > dist.get(u, math.inf): continue
            if u == dst: break
            for v, w in self.adj.get(u, {}).items():
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(pq, (nd, str(v), v))
        if dst not in dist: return None, math.inf
        path, u = [dst], dst
        while u != src: u = prev[u]; path.append(u)
        return list(reversed(path)), dist[dst]  # src..dst order

# --- 10. Aggregation delta expiry + timer flush ------------------------------
class Aggregator:
    def __init__(self, cfg: Config):
        self.cfg, self.cache, self.pending = cfg, {}, []
    def offer(self, src, state: dict, now_s: float) -> dict:
        base = self.cache.get(src)
        expired = base is None or (self.cfg.mode is Mode.ENHANCED
                                   and now_s - base[1] >= self.cfg.aggregation_ttl_s)
        if expired:
            rec = {"src": src, "full": True, "fields": dict(state), "ts": now_s}
        else:
            rec = {"src": src, "full": False, "ts": now_s,
                   "fields": {k: v for k, v in state.items() if base[0].get(k) != v}}
        self.cache[src] = (dict(state), now_s); self.pending.append(rec)
        return rec
    def flush_due(self, now_s: float, max_wait_s: float) -> list:
        """Timer flush: pending deltas never withheld indefinitely (enhanced)."""
        if self.cfg.mode is Mode.LEGACY: return []  # size-threshold only (defect)
        due = [r for r in self.pending if now_s - r["ts"] >= max_wait_s]
        self.pending = [r for r in self.pending if r not in due]
        return due
    def reconstruct(self, records: list[dict]) -> dict:
        state: dict = {}
        for r in records:
            if r["full"]: state = dict(r["fields"])
            else: state.update(r["fields"])
        return state
    def expire_cache(self, now_s: float) -> list:
        dead = [s for s, (_, ts) in self.cache.items()
                if now_s - ts >= self.cfg.aggregation_ttl_s]
        for s in dead: del self.cache[s]
        return dead

# --- 11. Seed determinism ------------------------------------------------------
class SeedManager:
    """Per-stream RNGs derived from the master seed. No wall-clock reseeding.
    Same seed -> identical streams; streams are independent per node/purpose."""
    def __init__(self, seed: int): self.seed = int(seed)
    def rng(self, stream: str) -> random.Random:
        digest = hashlib.sha256(f"{self.seed}:{stream}".encode()).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))
    def traffic_intervals(self, node: str, n: int, mean_s: float = 10.0):
        r = self.rng(f"traffic:{node}")
        return [r.expovariate(1.0/mean_s) for _ in range(n)]
