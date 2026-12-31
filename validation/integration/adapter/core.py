"""Adapter mapping typed Track F / Track I interfaces onto the original
SSDWSN classes in the staging copy (``../staging/ssdwsn``).

Scope, by design:
* Uses the original classes that are importable with the standard library
  only: ``Addr``, ``Battery/Dischargable/Chargable``, ``Neighbor``,
  ``Constants``, ``Window/Entry/Stat``, the OpenFlow actions and
  ``ConfigPacket/ConfigProperty``.  These are the wire/state primitives the
  typed actions ultimately become.
* Does NOT instantiate ``Node/Mote/Sink``, ``Controller`` or ``Graph``:
  they import zmq/aiofiles/netifaces/janus/networkx/pandas/torch, bind
  sockets and run wall-clock asyncio workers, so they cannot be exercised
  deterministically here.  Their relevant pure logic (reportWorker period,
  execWriteConfig DRL_ACTION parsing, Graph.addEdge weight, Dijkstra,
  Graph.setupNode sink test) is re-implemented faithfully below, labelled
  as a replica, and equivalence-tested against the typed simulators.
  See INTEGRATION_REPORT.md, mismatches M10-M12.

Nothing here writes outside this directory, touches the original clone,
or performs network I/O.  All functions are deterministic: timestamps that
the original takes from ``time.time()`` are explicit parameters.
"""
from __future__ import annotations

import heapq
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

INTEGRATION_DIR = Path(__file__).resolve().parents[1]
STAGING_DIR = INTEGRATION_DIR / "staging"
PROGRAM_DIR = INTEGRATION_DIR.parents[1]          # ssdwsn-program/
ORIGINAL_DIR = PROGRAM_DIR.parent / "mp-atcnsf" / "ssdwsn"


class AdapterError(ValueError):
    pass


def _ensure_staging_first() -> None:
    p = str(STAGING_DIR)
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
    # Refuse to silently use an already-imported ssdwsn from elsewhere.
    mod = sys.modules.get("ssdwsn")
    if mod is not None and getattr(mod, "__file__", None):
        if not str(Path(mod.__file__).resolve()).startswith(str(STAGING_DIR)):
            raise AdapterError(
                f"ssdwsn already imported from {mod.__file__}, not staging; "
                "start a fresh interpreter")


def load_original() -> SimpleNamespace:
    """Import the staging original classes (stdlib-only subset)."""
    _ensure_staging_first()
    from ssdwsn.data.addr import Addr
    from ssdwsn.data.battery import Battery, Chargable, Dischargable
    from ssdwsn.data.neighbor import Neighbor
    from ssdwsn.openflow.action import (Action, AskAction, DropAction,
                                       ForwardBroadcastAction,
                                       ForwardUnicastAction, MatchAction,
                                       SetAction)
    from ssdwsn.openflow.entry import Entry
    from ssdwsn.openflow.packet import ConfigPacket, ConfigProperty
    from ssdwsn.openflow.stat import Stat
    from ssdwsn.openflow.window import Window
    from ssdwsn.util.constants import Constants as ct
    return SimpleNamespace(
        Addr=Addr, Battery=Battery, Chargable=Chargable,
        Dischargable=Dischargable, Neighbor=Neighbor, Action=Action,
        AskAction=AskAction, DropAction=DropAction,
        ForwardBroadcastAction=ForwardBroadcastAction,
        ForwardUnicastAction=ForwardUnicastAction, MatchAction=MatchAction,
        SetAction=SetAction, Entry=Entry, ConfigPacket=ConfigPacket,
        ConfigProperty=ConfigProperty, Stat=Stat, Window=Window, ct=ct)


OriginalClasses = load_original
O = load_original()
ct = O.ct

LEGACY = "legacy_fixed_5s_phase_shift"
CORRECTED = "corrected_variable_period"


# ---------------------------------------------------------------- ids
@dataclass(frozen=True)
class TypedNode:
    typed_id: str          # Track F/fastsim id, e.g. "1.0.7" (or Track I label)
    net: int
    index: int             # mote index; 0 is the sink in Track F topologies
    pos: tuple
    is_sink: bool = False
    batt_mc: float = 5_000_000.0
    datatype: str = "temperature"
    is_robot: bool = False

    @property
    def wire_addr(self):
        """Original 2-byte Addr. Index is split hi/lo so indices >255
        (500/1000-mote tiers, ids like 1.0.500) remain encodable; for
        index <= 255 this is exactly Addr("0.<index>") as in the archived
        topologies.  The typed id is preserved in the registry, the wire
        id differs above 255 (mismatch M1)."""
        if not 0 <= self.index <= 0xFFFF:
            raise AdapterError(f"index {self.index} exceeds 2-byte Addr")
        return O.Addr(f"{self.index >> 8}.{self.index & 0xFF}")

    @property
    def wire_id(self) -> str:
        return f"{self.net}.{self.wire_addr}"


def parse_typed_id(typed_id: str) -> tuple[int, int]:
    """'1.0.7' -> (net=1, index=7).  Rejects ids the original Addr parser
    would silently mangle: Addr('1.0.7') keeps only the first component
    (addr.py 3-part branch: Addr('1.0.7')=='0.1'), so the net must be stripped here."""
    parts = str(typed_id).split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise AdapterError(f"expected net.hi.lo typed id, got {typed_id!r}")
    net, hi, lo = (int(p) for p in parts)
    if not 0 <= net <= 255:
        raise AdapterError(f"net {net} out of byte range")
    # hi is normally 0; allow hi>0 as index high byte for round-tripping.
    return net, hi * 256 + lo


def wire_id(typed_id: str) -> str:
    net, index = parse_typed_id(typed_id)
    return TypedNode(typed_id, net, index, (0.0, 0.0)).wire_id


def track_i_node_id(kind: str, i: int, n_static: int, net: int = 1) -> str:
    """Track I has no node ids: statics are indices 0..n_static-1, robots
    0..n_robots-1, sink is a bare coordinate.  Assign typed ids in the
    Track F scheme: sink 1.0.0, statics 1.0.1.., robots after statics.
    This is an adapter invention, not present in either codebase (M8)."""
    if kind == "sink":
        idx = 0
    elif kind == "static":
        idx = i + 1
    elif kind == "robot":
        idx = n_static + i + 1
    else:
        raise AdapterError(kind)
    return f"{net}.0.{idx}"


@dataclass
class NodeRegistry:
    nodes: dict = field(default_factory=dict)   # typed_id -> TypedNode

    def add(self, node: TypedNode) -> TypedNode:
        if node.typed_id in self.nodes:
            raise AdapterError(f"duplicate typed id {node.typed_id}")
        clash = [n.typed_id for n in self.nodes.values()
                 if n.wire_id == node.wire_id]
        if clash:
            raise AdapterError(f"wire id {node.wire_id} clash {clash}")
        self.nodes[node.typed_id] = node
        return node

    @property
    def sink(self) -> TypedNode:
        sinks = [n for n in self.nodes.values() if n.is_sink]
        if len(sinks) != 1:
            raise AdapterError(f"expected exactly one sink, got {len(sinks)}")
        return sinks[0]

    def by_wire_id(self, wid: str) -> TypedNode:
        for n in self.nodes.values():
            if n.wire_id == wid:
                return n
        raise AdapterError(f"unknown wire id {wid}")


# ---------------------------------------------------------------- topology
class TopologyAdapter:
    """fastsim Topology / Track I World -> original neighbour tables,
    Graph.setupNode attribute dicts and archived topo-JSON shape."""

    def __init__(self, registry: NodeRegistry, ant_range: float = 100.0):
        self.reg = registry
        self.ant_range = float(ant_range)
        self.adjacency = self._adjacency()
        self.distances = self._sink_distances()

    @classmethod
    def from_fastsim(cls, topo, ant_range: float = 100.0):
        reg = NodeRegistry()
        for spec in topo.nodes:
            net, index = parse_typed_id(spec.node_id)
            reg.add(TypedNode(spec.node_id, net, index, tuple(spec.pos),
                              bool(spec.is_sink), float(spec.batt),
                              getattr(spec, "datatype", "temperature")))
        return cls(reg, ant_range)

    @classmethod
    def from_track_i_world(cls, world, ant_range: float = 42.0):
        """Track I RADIO_R=42 m (not the original sixlowpan 100 m, M8);
        sink coordinate becomes a sink node, robots become motes."""
        cfg = world.cfg
        reg = NodeRegistry()
        reg.add(TypedNode(track_i_node_id("sink", 0, cfg.n_static), 1, 0,
                          tuple(world.sink), True, float(ct.MAX_LEVEL)))
        for i, pos in enumerate(world.pos):
            tid = track_i_node_id("static", i, cfg.n_static)
            net, index = parse_typed_id(tid)
            reg.add(TypedNode(tid, net, index, tuple(pos), False,
                              float(world.batt[i])))
        for i, pos in enumerate(world.rpos):
            tid = track_i_node_id("robot", i, cfg.n_static)
            net, index = parse_typed_id(tid)
            reg.add(TypedNode(tid, net, index, tuple(pos), False,
                              float(world.rbatt[i]), is_robot=True))
        return cls(reg, ant_range)

    def _adjacency(self) -> dict:
        """Unit disk, <= range: identical rule to fastsim
        Topology.adjacency and Node.initNeighborTable/isInRange."""
        nodes = list(self.reg.nodes.values())
        adj = {n.typed_id: [] for n in nodes}
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                d = math.dist(a.pos, b.pos)
                if d <= self.ant_range:
                    adj[a.typed_id].append((b.typed_id, d))
                    adj[b.typed_id].append((a.typed_id, d))
        for v in adj.values():
            v.sort()
        return adj

    def _sink_distances(self) -> dict:
        dist = {self.reg.sink.typed_id: 0}
        frontier = [self.reg.sink.typed_id]
        while frontier:
            nxt = []
            for u in frontier:
                for v, _ in self.adjacency[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        nxt.append(v)
            frontier = nxt
        return dist

    def neighbor_table(self, typed_id: str) -> dict:
        """Original Node.neighborTable shape: {wire_id: Neighbor}.
        RSSI: original derives it from a propagation model (prop.py)
        via mapRSSI; fastsim/Track I have no RSSI, so a deterministic
        distance-linear surrogate in [RSSI_MIN, RSSI_MAX] is used and
        flagged (M4).  Port: BASE_NODE_PORT + index (archived topo)."""
        out = {}
        for nid, d in self.adjacency[typed_id]:
            n = self.reg.nodes[nid]
            frac = 1.0 - min(d / self.ant_range, 1.0) if self.ant_range else 0.0
            rssi = int(ct.RSSI_MIN + frac * (ct.RSSI_MAX - ct.RSSI_MIN))
            out[n.wire_id] = O.Neighbor(
                d, n.wire_addr, rssi, ct.BASE_NODE_PORT + n.index,
                self.distances.get(nid, ct.DIST_MAX + 1))
        return out

    def graph_node_attrs(self, typed_id: str, lastupdate: float = 0.0) -> dict:
        """Replica of Graph.addNode+setupNode fields (no networkx).
        Note the original sink test: issink iff batt == MAX_LEVEL, so a
        typed sink with any other battery is misclassified (M3), and a
        mote charged to MAX_LEVEL would be taken for a sink."""
        n = self.reg.nodes[typed_id]
        return {
            "id": n.wire_id, "net": n.net, "pos": n.pos,
            "x": n.pos[0], "y": n.pos[1], "z": 0.0,
            "color": "red" if n.is_sink else "blue",
            "intftype": "sixlowpan", "datatype": n.datatype,
            "batt": n.batt_mc, "port": ct.BASE_NODE_PORT + n.index,
            "antrange": self.ant_range,
            "distance": self.distances.get(typed_id, ct.DIST_MAX + 1),
            "denisty": len(self.adjacency[typed_id]),
            "issink": n.batt_mc == ct.MAX_LEVEL,
            "active": True, "lastupdate": lastupdate,
            "rptti": float(ct.RP_TTI), "betti": float(ct.BE_TTI),
            "delay": 0.0, "throughput": 0.0,
        }

    def to_ssdwsn_topo_json(self) -> dict:
        """Archived outputs/topo/sim_topo<N>.json shape (nodes+nodeids),
        the file Node.initNeighborTable reads.  ``addr`` is the 2-byte
        wire address, ``id`` the wire id (differs from typed id >255)."""
        nodes, ids = [], []
        for n in sorted(self.reg.nodes.values(), key=lambda x: x.index):
            a = self.graph_node_attrs(n.typed_id)
            nodes.append({
                "id": n.wire_id, "addr": str(n.wire_addr), "net": n.net,
                "pos": [n.pos[0], n.pos[1]], "issink": n.is_sink,
                "batt": int(n.batt_mc), "datatype": n.datatype,
                "intftype": "sixlowpan", "antrange": int(self.ant_range),
                "distance": a["distance"], "denisty": a["denisty"],
                "port": n.index, "color": a["color"],
                "typed_id": n.typed_id, "is_robot": n.is_robot,
            })
            ids.append(n.wire_id)
        return {"nodes": nodes, "nodeids": ids,
                "settings": {"ant_range": self.ant_range,
                             "source": "typed-adapter"}}


# ---------------------------------------------------------------- energy
class EnergyAdapter:
    """Wraps original Battery objects; exposes typed (float mC) view.

    Legacy charges, exactly as battery.py: tx 17.4*t, rx flat 19.7 per
    packet (duration ignored), keep-alive 8*t, clamp at 0, getLevel()
    truncates to int.  Chargable (sink) never discharges and ignores any
    initial level.  Dischargable(0) is falsy and becomes MAX_LEVEL (M2).
    """

    def __init__(self, node: TypedNode):
        self.node = node
        self.init_mc = float(node.batt_mc)
        if node.is_sink:
            self.battery = O.Chargable()
        else:
            # Guard the falsy-zero bug explicitly rather than inherit it.
            self.battery = O.Dischargable(int(node.batt_mc) if node.batt_mc else 1)
            if not node.batt_mc:
                self.battery.setLevel(0)

    @property
    def level_mc(self) -> float:
        return float(self.battery.level)

    @property
    def batt_frac(self) -> float:
        return self.level_mc / self.init_mc if self.init_mc else 0.0

    @property
    def alive(self) -> bool:
        return self.node.is_sink or self.level_mc > 0

    def charge_tx(self, seconds: float) -> float:
        before = self.level_mc
        self.battery.transmitRadio(seconds)
        return before - self.level_mc

    def charge_rx_legacy(self, seconds: float = 0.0) -> float:
        before = self.level_mc
        self.battery.receivedRadio(seconds)   # duration ignored by original
        return before - self.level_mc

    def charge_rx_corrected(self, seconds: float) -> float:
        """19.7*t: what receivedRadio's commented-out line intended.
        NOT equivalent to legacy except at t=1 s (M5)."""
        before = self.level_mc
        self.battery.setLevel(self.level_mc - ct.RADIO_RX * seconds)
        return before - self.level_mc

    def charge_keep_alive(self, seconds: float) -> float:
        before = self.level_mc
        self.battery.keepAlive(seconds)
        return before - self.level_mc

    def charge_write(self) -> float:
        """Track F WRITE_ENERGY_MC = 19.7, i.e. one legacy rx charge."""
        return self.charge_rx_legacy(0.0)


# ---------------------------------------------------------------- reporting
def reporting_period_ms(rptti_ms: float, semantics: str) -> float:
    """Node.reportWorker: sleep(rptti) then sleep(MAX_RP_TTI-rptti).
    Legacy period is therefore 5000 ms for 0<=rptti<=5000 (phase only)
    and rptti itself above 5000 (negative sleep is a no-op).  Corrected
    semantics (fastsim) make rptti the true period.  Track I instead
    uses a global tti with period max(1, tti/1000*3.33) s (M6)."""
    if semantics == CORRECTED:
        return float(rptti_ms)
    if semantics != LEGACY:
        raise AdapterError(semantics)
    return float(ct.MAX_RP_TTI) if rptti_ms <= ct.MAX_RP_TTI else float(rptti_ms)


class ReportingAdapter:
    def __init__(self, semantics: str = LEGACY):
        if semantics not in (LEGACY, CORRECTED):
            raise AdapterError(semantics)
        self.semantics = semantics
        self.rptti_ms = float(ct.RP_TTI)

    def set_interval(self, requested_ms: float, ctrl_name: str = "MP-ATCNSF-ctrl",
                     elapsed_ms: float = 0.0) -> dict:
        """Simulate the DRL_RT branch of Node.execWriteConfig: only
        ATCP/MP-ATCNSF controllers may change rptti; the stored value is
        abs(elapsed + requested), minus MAX_RP_TTI once if above it.
        Requests outside [MIN_RP_TTI, MAX_RP_TTI] (Track F allows
        100..60000) are therefore wrapped, not honoured (M6)."""
        if ctrl_name not in ("ATCP-ctrl", "MP-ATCNSF-ctrl"):
            return {"applied": False, "rptti_ms": self.rptti_ms,
                    "period_ms": reporting_period_ms(self.rptti_ms, self.semantics),
                    "reason": f"{ctrl_name} cannot set rptti (node gate)"}
        value = abs(elapsed_ms + requested_ms)
        wrapped = value > ct.MAX_RP_TTI
        if wrapped:
            value -= ct.MAX_RP_TTI
        self.rptti_ms = float(value)
        return {"applied": True, "rptti_ms": self.rptti_ms, "wrapped": wrapped,
                "period_ms": reporting_period_ms(self.rptti_ms, self.semantics)}


# ---------------------------------------------------------------- routing
def _edge_weight(rssi: float, delay: float, throughput: float,
                 distance: float, bandwidth: float = 250.0) -> float:
    """Replica of Graph.addEdge weight: mean link-quality score in
    roughly [0,1], HIGHER is better.  app/routing.Dijkstra nevertheless
    minimises the sum, preferring worse links (M7)."""
    return ((rssi / ct.RSSI_MAX) + (1 - delay / ct.MAX_DELAY)
            + (throughput / bandwidth)
            + (1 - ((distance + 1) / (ct.DIST_MAX + 1)))) / 4


class RoutingAdapter:
    def __init__(self, topo: TopologyAdapter):
        self.topo = topo

    def fastsim_next_hops(self) -> dict:
        """Simulator._install_default_routes: neighbour with smallest
        sink distance, tie-break link distance then id."""
        out = {}
        for nid, st_dist in ((n, self.topo.distances.get(n, 10 ** 9))
                             for n in self.topo.reg.nodes):
            if nid == self.topo.reg.sink.typed_id:
                continue
            cands = [(self.topo.distances.get(v, 10 ** 9), d, v)
                     for v, d in self.topo.adjacency[nid]
                     if self.topo.distances.get(v, 10 ** 9) < st_dist]
            out[nid] = min(cands)[2] if cands else None
        return out

    def original_dijkstra_route(self, src: str, dst: str,
                                attrs: dict | None = None) -> list:
        """Pure-Python replica of app/routing.Dijkstra over Graph edge
        weights (directed edges both ways, as reports create them).
        Returns typed-id path src..dst or [] if unreachable.  Note the
        original getRoute additionally reverses/mangles its result
        (``p.reverse()`` returns None and is stored in the cache), so
        callers there do not reliably receive this path (M7)."""
        attrs = attrs or {n: self.topo.graph_node_attrs(n)
                          for n in self.topo.reg.nodes}
        # rssi surrogate consistent with neighbor_table()
        def weight(u, v, d):
            frac = 1.0 - min(d / self.topo.ant_range, 1.0) if self.topo.ant_range else 0.0
            rssi = ct.RSSI_MIN + frac * (ct.RSSI_MAX - ct.RSSI_MIN)
            a = attrs[v]
            return _edge_weight(rssi, a["delay"], a["throughput"], a["distance"])
        dist = {src: 0.0}
        prev, pq = {}, [(0.0, src)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > dist.get(u, math.inf):
                continue
            if u == dst:
                break
            for v, d in self.topo.adjacency[u]:
                nd = du + weight(u, v, d)
                if nd < dist.get(v, math.inf):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(pq, (nd, v))
        if dst not in dist:
            return []
        path, cur = [dst], dst
        while cur != src:
            cur = prev[cur]
            path.append(cur)
        return path[::-1]

    def reroute_entry(self, node_id: str, next_hop_id: str,
                      ttl: int = 0):
        """Entry exactly as execWriteConfig DRL_NH builds it: window
        P.SRC == node, ForwardUnicast(next_hop), permanent stats.
        ttl is a parameter (original: int(time.time())) for determinism."""
        node, nh = self.topo.reg.nodes[node_id], self.topo.reg.nodes[next_hop_id]
        entry = O.Entry()
        entry.addWindow(O.Window().setOperator(ct.EQUAL).setSize(ct.W_SIZE_1)
                        .setLhsOperandType(ct.PACKET).setLhs(ct.SRC_INDEX)
                        .setRhsOperandType(ct.CONST)
                        .setRhs(node.wire_addr.intValue()))
        entry.addAction(O.ForwardUnicastAction(nxtHop=nh.wire_addr))
        entry.getStats().setTtl(ttl)
        entry.getStats().setPermanent()
        return entry

    @staticmethod
    def entry_next_hop(entry) -> str | None:
        for a in entry.getActions():
            if a.getTypeName() == "FORWARD_U":
                return str(a.getNextHop())
        return None


# ---------------------------------------------------------------- DRL payload
def encode_drl_action(aggregate: bool, next_hop_wire_addr,
                      rptti_ms: float, drop_idle: int | None = None) -> bytearray:
    """Byte layout of app/agent.py DRL_ACTION value:
    [1, aggr][2, nxh_hi, nxh_lo][3, rt_hi, rt_lo]([5, drop_idle]).
    rptti is a 2-byte field: Track F's 60000 ms ceiling fits, but the
    node then wraps it (see ReportingAdapter); >65535 cannot encode."""
    if not 0 <= int(rptti_ms) <= 0xFFFF:
        raise AdapterError(f"rptti {rptti_ms} does not fit DRL_RT 2 bytes")
    val = bytearray()
    val += bytes([ct.DRL_AG_INDEX, 1 if aggregate else 0])
    val += bytes([ct.DRL_NH_INDEX]) + int(next_hop_wire_addr.intValue()).to_bytes(2, "big")
    val += bytes([ct.DRL_RT_INDEX]) + int(rptti_ms).to_bytes(2, "big")
    if drop_idle is not None:
        if not 0 <= int(drop_idle) <= 255:
            raise AdapterError("drop idle is 1 byte")
        val += bytes([ct.DRL_DR_INDEX, int(drop_idle)])
    return val


def decode_drl_action(val: bytes, ctrl_name: str = "MP-ATCNSF-ctrl",
                      elapsed_ms: float = 0.0) -> dict:
    """Replica of Node.execWriteConfig DRL_ACTION parsing, including its
    controller-name gate on aggregate/rptti (next-hop and drop are not
    gated) and its positional (not tag-searching) parsing."""
    out = {"aggregate": None, "next_hop": None, "rptti_ms": None,
           "drop_idle": None, "gated": []}
    gated = ctrl_name not in ("ATCP-ctrl", "MP-ATCNSF-ctrl")
    idx = 0
    if idx < len(val) and val[idx] == ct.DRL_AG_INDEX:
        if gated:
            out["gated"].append("aggregate")
        else:
            out["aggregate"] = bool(val[idx + 1])
        idx += ct.DRL_AG_LEN + 1
    if idx < len(val) and val[idx] == ct.DRL_NH_INDEX:
        out["next_hop"] = str(O.Addr(bytearray(val[idx + 1:idx + 3])))
        idx += ct.DRL_NH_LEN + 1
    if idx < len(val) and val[idx] == ct.DRL_RT_INDEX:
        raw = int.from_bytes(val[idx + 1:idx + 3], "big")
        if gated:
            out["gated"].append("rptti")
        else:
            v = abs(elapsed_ms + raw)
            out["rptti_ms"] = v - ct.MAX_RP_TTI if v > ct.MAX_RP_TTI else v
        idx += ct.DRL_RT_LEN + 1
    if idx < len(val) and val[idx] == ct.DRL_DR_INDEX:
        out["drop_idle"] = val[idx + 1]
    return out


# ---------------------------------------------------------------- controller actions
@dataclass
class TranslatedAction:
    kind: str
    node_id: str
    status: str            # exact | partial | no_equivalent | noop
    config_packet: object = None   # original ConfigPacket or None
    entry: object = None           # original Entry or None
    payload: bytes = b""
    notes: str = ""


class ControllerActionAdapter:
    """Track F TypedAction (duck-typed: .kind/.node_id/...) and Track I
    act_* calls -> original ConfigPacket/Entry objects.  Building the
    packet is where equivalence ends: delivery in the original is via
    Controller.sendNetworkPacket over ZMQ to a sink proxy, with a path;
    there is no acknowledgement, guardrail, evidence check, budget or
    rollback in the original (M9)."""

    def __init__(self, topo: TopologyAdapter, semantics: str = LEGACY,
                 ctrl_name: str = "MP-ATCNSF-ctrl"):
        self.topo = topo
        self.semantics = semantics
        self.ctrl_name = ctrl_name
        self.routing = RoutingAdapter(topo)
        self.reporting = {n: ReportingAdapter(semantics)
                          for n in topo.reg.nodes}
        self.aggregate = {n: False for n in topo.reg.nodes}
        self.next_hop = self.routing.fastsim_next_hops()
        self.quarantined = {n: False for n in topo.reg.nodes}

    def _config(self, node_id: str, prop, val: bytes, path_ids=None):
        sink, node = self.topo.reg.sink, self.topo.reg.nodes[node_id]
        path = [self.topo.reg.nodes[p].wire_addr for p in (path_ids or [node_id])]
        return O.ConfigPacket(net=node.net, src=sink.wire_addr,
                              dst=node.wire_addr, write=prop,
                              val=bytearray(val), path=path)

    def _drl_packet(self, node_id: str, path_ids=None) -> TranslatedAction:
        node = self.topo.reg.nodes[node_id]
        nh_id = self.next_hop.get(node_id) or node_id
        payload = encode_drl_action(
            self.aggregate[node_id], self.topo.reg.nodes[nh_id].wire_addr,
            self.reporting[node_id].rptti_ms)
        return TranslatedAction(
            "drl_action", node_id, "partial",
            self._config(node_id, O.ConfigProperty.DRL_ACTION, payload, path_ids),
            payload=bytes(payload),
            notes="aggregate+rptti gated on ATCP/MP-ATCNSF ctrl name at node")

    def translate(self, action, path_ids=None) -> TranslatedAction:
        kind, nid = action.kind, action.node_id
        if nid and nid not in self.topo.reg.nodes and kind not in ("abstain", "rollback"):
            raise AdapterError(f"unknown node {nid}")
        if kind == "abstain":
            return TranslatedAction(kind, nid, "noop", notes="no packet sent")
        if kind == "reroute_flow":
            if action.next_hop not in self.topo.reg.nodes:
                raise AdapterError(f"unknown next_hop {action.next_hop}")
            self.next_hop[nid] = action.next_hop
            entry = self.routing.reroute_entry(nid, action.next_hop)
            pkt = self._config(nid, O.ConfigProperty.ADD_RULE,
                               bytes(entry.toByteArray()), path_ids)
            return TranslatedAction(kind, nid, "exact", pkt, entry,
                                    bytes(entry.toByteArray()),
                                    "ADD_RULE Entry SRC==node -> FORWARD_U; "
                                    "matches all packet types from node, "
                                    "not only reports/data to sink")
        if kind == "set_reporting_interval":
            res = self.reporting[nid].set_interval(action.report_tti_ms,
                                                   self.ctrl_name)
            t = self._drl_packet(nid, path_ids)
            t.kind, t.notes = kind, f"via DRL_ACTION; {res}"
            if not res["applied"] or res.get("wrapped"):
                t.status = "partial"
            return t
        if kind == "toggle_aggregation":
            self.aggregate[nid] = bool(action.aggregate)
            pkt = self._config(nid, O.ConfigProperty.IS_AGGR,
                               bytes([1 if action.aggregate else 0]), path_ids)
            return TranslatedAction(
                kind, nid, "partial", pkt, payload=bytes([bool(action.aggregate)]),
                notes="Node.isAggr aggregates REPORT packets only, "
                      "cache-size triggered; fastsim v2 suppression/"
                      "batching and Track I epoch suppression differ (M6)")
        if kind in ("quarantine_node", "release_quarantine"):
            on = kind == "quarantine_node"
            self.quarantined[nid] = on
            if on:
                entry = self._drop_report_entry(nid)
                pkt = self._config(nid, O.ConfigProperty.ADD_RULE,
                                   bytes(entry.toByteArray()), path_ids)
                return TranslatedAction(
                    kind, nid, "partial", pkt, entry,
                    bytes(entry.toByteArray()),
                    "nearest original: DropAction on DST=sink,SRC=node,"
                    "TYP=REPORT (DRL_DR). Data/forwarding/beacons still "
                    "flow; node still relays for others (M9)")
            key = Entry_key(self._drop_report_entry(nid))
            pkt = self._config(nid, O.ConfigProperty.REM_RULE,
                               key.encode(), path_ids)
            return TranslatedAction(kind, nid, "partial", pkt,
                                    payload=key.encode(),
                                    notes=f"REM_RULE key {key!r}; original "
                                          "removes every flow-table key "
                                          "matching it as a regex")
        if kind == "request_telemetry_refresh":
            # Nearest: read DIST/MY_ADDRESS config. It does not clear
            # stale/conflicting telemetry; no such state exists (M9).
            sink, node = self.topo.reg.sink, self.topo.reg.nodes[nid]
            pkt = O.ConfigPacket(net=node.net, src=sink.wire_addr,
                                 dst=node.wire_addr,
                                 read=O.ConfigProperty.DIST,
                                 path=[node.wire_addr])
            return TranslatedAction(kind, nid, "no_equivalent", pkt,
                                    notes="read DIST only; evidence/freshness "
                                          "state has no original counterpart")
        if kind == "rollback":
            return TranslatedAction(
                kind, nid, "no_equivalent",
                notes="no snapshot/rollback in original; RESET config "
                      "exists but reinitialises the node, it does not "
                      "restore prior rules/reporting/aggregation")
        raise AdapterError(f"unknown action kind {kind!r}")

    def _drop_report_entry(self, node_id: str, idle: int = ct.RL_IDLE):
        node, sink = self.topo.reg.nodes[node_id], self.topo.reg.sink
        entry = O.Entry()
        entry.addWindow(O.Window().setOperator(ct.EQUAL).setSize(ct.W_SIZE_1)
                        .setLhsOperandType(ct.PACKET).setLhs(ct.DST_INDEX)
                        .setRhsOperandType(ct.CONST)
                        .setRhs(sink.wire_addr.intValue()))
        entry.addWindow(O.Window().setOperator(ct.EQUAL).setSize(ct.W_SIZE_1)
                        .setLhsOperandType(ct.PACKET).setLhs(ct.SRC_INDEX)
                        .setRhsOperandType(ct.CONST)
                        .setRhs(node.wire_addr.intValue()))
        entry.addWindow(O.Window.fromString(f"P.TYP == {ct.REPORT}"))
        entry.addAction(O.DropAction())
        entry.getStats().setTtl(0)
        entry.getStats().setIdle(idle)
        return entry

    # Track I act_* surface (index-based; see track_i_node_id) --------
    def track_i(self, name: str, index: int = 0, value=None,
                n_static: int = 0) -> TranslatedAction:
        from types import SimpleNamespace as NS
        if name == "act_move":
            return TranslatedAction(
                name, track_i_node_id("robot", index, n_static),
                "no_equivalent",
                notes="original motes/sinks are static processes; position "
                      "is reported (pos) but no motion/propulsion/collision "
                      "model exists. Graph.updatePosition only edits the "
                      "controller view (M8)")
        if name == "act_reroute":
            nid = track_i_node_id("static", index, n_static)
            nh = self.next_hop.get(nid)
            if nh is None:
                return TranslatedAction(name, nid, "no_equivalent",
                                        notes="no neighbour closer to sink")
            return self.translate(NS(kind="reroute_flow", node_id=nid,
                                     next_hop=nh))
        if name == "act_aggregation":
            nid = track_i_node_id("static", index, n_static)
            return self.translate(NS(kind="toggle_aggregation", node_id=nid,
                                     aggregate=bool(value)))
        if name == "act_reporting":
            # Track I: one global tti. Original: per-node rptti, so this
            # fans out to every mote; return the first packet and count.
            results = [self.translate(NS(kind="set_reporting_interval",
                                         node_id=n, report_tti_ms=float(value)))
                       for n in self.topo.reg.nodes
                       if not self.topo.reg.nodes[n].is_sink]
            first = results[0]
            first.notes += f"; global Track I tti fanned out to {len(results)} motes"
            return first
        if name == "act_quarantine":
            nid = track_i_node_id("static", index, n_static)
            return self.translate(NS(kind="quarantine_node", node_id=nid))
        if name == "act_refresh":
            return TranslatedAction(name, "", "no_equivalent",
                                    notes="no telemetry-staleness state; "
                                          "see request_telemetry_refresh")
        raise AdapterError(name)


def Entry_key(entry) -> str:
    return O.Entry.getEntryWCKey(entry)


# ---------------------------------------------------------------- mismatches
@dataclass(frozen=True)
class Mismatch:
    id: str
    area: str
    severity: str      # blocker | semantic | cosmetic
    summary: str


MISMATCHES = [
    Mismatch("M1", "topology/ids", "semantic",
             "Typed ids 1.0.i with i>255 (500/1000-mote tiers) do not fit "
             "the 2-byte Addr; adapter re-encodes index hi/lo, so wire id "
             "!= typed id. Addr('1.0.7') itself silently becomes '0.1' (net byte only)."),
    Mismatch("M2", "energy", "semantic",
             "Battery level is int-truncated on read; Dischargable(0) "
             "becomes MAX_LEVEL (falsy check); Chargable sink ignores "
             "initial level and never discharges (Track I robots do)."),
    Mismatch("M3", "topology", "semantic",
             "Graph.setupNode decides issink by batt==MAX_LEVEL, not by "
             "role; typed sink battery must be exactly 9,000,000 mC."),
    Mismatch("M4", "topology", "semantic",
             "No RSSI/link-quality in fastsim or Track I; original "
             "Neighbor/Graph edges carry propagation-model RSSI. Adapter "
             "uses a distance-linear surrogate, so edge weights differ."),
    Mismatch("M5", "energy", "semantic",
             "Legacy rx charge is flat 19.7 mC/packet regardless of "
             "duration; corrected 19.7*t differs except t=1s. Tx charge "
             "in node code is timed around sendto, not airtime."),
    Mismatch("M6", "reporting/aggregation", "semantic",
             "Legacy rptti is phase only (5 s period), DRL_RT wraps "
             "requests >5000 ms and is gated on controller name; Track F "
             "allows 100..60000 ms per node, Track I one global tti with "
             "3.33x epoch factor. Aggregation: original isAggr merges "
             "report packets when cache fills; fastsim v2/Track I use "
             "suppression fractions and freshness costs."),
    Mismatch("M7", "routing", "semantic",
             "Original Dijkstra minimises Graph edge weight although "
             "weight is a higher-is-better quality score; fastsim picks "
             "min sink-distance neighbour. Routes diverge in general. "
             "Dijkstra.getRoute also stores p.reverse() (None) in cache."),
    Mismatch("M8", "track-i", "blocker",
             "No robots, motion, propulsion, collision, coverage tasks, "
             "localisation drift or stuck state in original; radio range "
             "42 m vs sixlowpan 100 m; field/sink geometry differs. "
             "act_move has no equivalent."),
    Mismatch("M9", "controller actions", "blocker",
             "No guardrails, evidence check, budgets, abstention "
             "accounting, telemetry refresh, quarantine (only report "
             "DropAction), snapshot/rollback, or action acknowledgement "
             "in original. Config delivery is fire-and-forget via sink."),
    Mismatch("M10", "runtime", "blocker",
             "Node/Controller/Graph need zmq/aiofiles/netifaces/janus/"
             "networkx/pandas/torch, sockets, mac802154_hwsim and "
             "wall-clock asyncio; not runnable deterministically in this "
             "environment. Adapter replicas cover their pure logic only."),
    Mismatch("M11", "faults", "semantic",
             "Typed faults (link loss, partition, faulty telemetry, "
             "hotspot drain, rule corruption, stuck robot, drift) have "
             "no injection API in original; nearest are node death by "
             "battery exhaustion and manual rule removal."),
    Mismatch("M12", "state/telemetry", "semantic",
             "fastsim telemetry fields (alive, batt_frac, next_hop, "
             "distance, quarantined, stale/conflict fields) vs Graph "
             "state vector (batt, delay, throughput, distance, denisty, "
             "tx/rx/dr counters, betti, rptti...): overlapping but not "
             "identical; delay/throughput have no typed counterpart."),
]
