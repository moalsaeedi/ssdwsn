"""SDN controller framework for the simulator: plug-in API for new proposals.

A controller only knows what the data plane *reports* (REPORT / AGGR packets),
so its view can be stale or incomplete exactly like a real SDN controller, and
everything it does on the network (installing rules, tuning node parameters)
travels in-band as real CONFIG / OPEN_PATH packets that cost airtime and energy
and can be lost.

Writing a new proposal
----------------------
Subclass :class:`Controller` and register it::

    from ssdwsn.sim import Controller, register_controller

    @register_controller("my-proposal")
    class MyProposal(Controller):
        def link_cost(self, u, v):               # routing metric
            return 1.0 / max(self.view.prr(u, v), 0.05)

        def on_interval(self):                   # periodic control (e.g. a DRL agent)
            for n in self.view.sensor_nodes():
                self.api.set_report_interval(n, 10.0)

Override points (all optional):
  * ``link_cost(u, v)`` cost of the directed link u -> v (default 1 = hop count)
  * ``compute_route(src, dst)`` full route as a list of node indices
  * ``on_request(node, packet)`` reactive flow setup after a table miss
  * ``on_report(node)`` called after the view was updated from a report
  * ``on_interval()`` called every ``control_interval`` seconds
  * ``on_start()`` / ``on_node_lost(node)``
"""

import heapq
import math

from ssdwsn.data.addr import Addr
from ssdwsn.openflow.entry import Entry
from ssdwsn.openflow.packet import (AggrPacket, ConfigPacket, ConfigProperty, DataPacket,
                                    OpenPathPacket, ReportPacket, RequestPacket)
from ssdwsn.sim.node import NO_ROUTE, byte_to_rssi, dst_rule
from ssdwsn.sim.radio import packet_error_rate
from ssdwsn.util.constants import Constants as ct

CONTROLLERS = {}


def register_controller(name):
    """Class decorator: make a controller available by name (CLI/config)."""
    def deco(cls):
        cls.name = name
        CONTROLLERS[name] = cls
        return cls
    return deco


def get_controller(name):
    try:
        return CONTROLLERS[name]
    except KeyError:
        raise KeyError("unknown controller %r; registered: %s" % (name, ", ".join(sorted(CONTROLLERS))))


# --------------------------------------------------------------------------
class NodeView:
    __slots__ = ("idx", "addr", "hops", "energy_j", "initial_energy_j", "pos", "last_report",
                 "is_sink", "reports", "report_interval", "origin", "joined")

    def __init__(self, idx, addr, is_sink=False, origin=0):
        self.idx = idx
        self.addr = addr
        self.hops = 0 if is_sink else NO_ROUTE
        self.energy_j = math.inf if is_sink else None
        self.initial_energy_j = None
        self.pos = None
        self.last_report = None
        self.is_sink = is_sink
        self.reports = 0
        self.report_interval = None
        #: control domain whose sinks delivered the latest report (see ControlPlaneConfig)
        self.origin = origin
        #: when the node's reports started to reach this controller (None: they do not)
        self.joined = None

    @property
    def energy_fraction(self):
        if self.is_sink or self.energy_j is None or not self.initial_energy_j:
            return 1.0
        return max(0.0, min(1.0, self.energy_j / self.initial_energy_j))


class NetworkView:
    """The controller's global view, built from received reports only.

    ``links[u][v]`` is the RSSI (dBm) at which ``v`` hears ``u`` (from v's report).
    With several control domains, a view also holds what peers sent over the
    east-west link; ``NodeView.origin`` says which domain each node came from.
    """

    #: bytes of one node in an east-west update: as in a REPORT, plus 4 for the time
    SYNC_ENTRY_BYTES, SYNC_NEIGHBOUR_BYTES = 17, 3

    def __init__(self, network, assume_symmetric=True, domain=0):
        self._net = network
        self.domain = domain
        self.assume_symmetric = assume_symmetric
        self.nodes = {}
        self.links = {}   # links[u][v]: v hears u
        self.heard = {}   # heard[v][u]: same values, indexed by the receiver
        self.version = 0
        radio = network.cfg.radio
        self.noise_floor = radio.noise_floor_dbm
        self.sensitivity = radio.rx_sensitivity_dbm
        #: uncertainty (dB) of a reported RSSI w.r.t. the power of a future frame:
        #: per-frame fading plus ~2 dB estimation error of the EWMA'd beacon RSSI
        self.link_sigma_db = math.sqrt(radio.fading_std_db ** 2 + 2.0 ** 2)
        home = getattr(network, "home_domain", {})
        for s in network.sinks:
            self.nodes[s] = NodeView(s, network.addr_of(s), True, home.get(s, 0))

    @property
    def now(self):
        return self._net.sim.now

    def node(self, idx):
        return self.nodes.get(idx)

    def sinks(self):
        return [i for i, n in self.nodes.items() if n.is_sink]

    def sensor_nodes(self):
        return [i for i, n in self.nodes.items() if not n.is_sink]

    def rssi(self, u, v):
        r = self.links.get(u, {}).get(v)
        if r is None and self.assume_symmetric:
            r = self.links.get(v, {}).get(u)
        return r

    def prr(self, u, v, nbytes=50):
        """Packet reception ratio of u -> v predicted from the reported RSSI.

        P(frame power >= sensitivity) * (1 - PER(SNR)), the frame power being
        Gaussian (in dB) around the reported RSSI with ``link_sigma_db``.  The
        first factor penalises links that are only a few dB above sensitivity,
        which the steep 802.15.4 PER curve alone would consider perfect.
        """
        r = self.rssi(u, v)
        if r is None:
            return 0.0
        above = 0.5 * (1.0 + math.erf((r - self.sensitivity) / (self.link_sigma_db * math.sqrt(2.0))))
        return above * (1.0 - packet_error_rate(r - self.noise_floor, nbytes))

    def etx(self, u, v):
        """Expected transmissions on u -> v (data + ACK)."""
        f = self.prr(u, v)
        b = self.prr(v, u, 16)
        return 1.0 / max(f * b, 1e-3)

    def successors(self, u):
        out = self.links.get(u, {}).keys()
        if self.assume_symmetric:
            return out | self.heard.get(u, {}).keys()
        return out

    def update_from_report(self, src_idx, rp):
        nv = self.nodes.get(src_idx)
        if nv is None:
            nv = NodeView(src_idx, rp.getSrc())
            self.nodes[src_idx] = nv
        if nv.last_report is not None:
            nv.report_interval = self.now - nv.last_report
        nv.last_report = self.now
        nv.reports += 1
        nv.hops = rp.getDistance()
        batt = rp.getBattery()
        if not nv.is_sink:
            nv.energy_j = batt / 1000.0
            if nv.initial_energy_j is None or nv.energy_j > nv.initial_energy_j:
                nv.initial_energy_j = nv.energy_j
        pos = rp.getPosition()
        nv.pos = (pos[0], pos[1])
        if nv.joined is None or nv.origin != self.domain:
            nv.joined = self.now
        nv.origin = self.domain
        heard = {}
        for ng in rp.getNeighbors():
            u = self._net.idx_of(ng["addr"])
            if u is None or u == src_idx:
                continue
            heard[u] = byte_to_rssi(ng["rssi"])
        return self._set_heard(src_idx, heard)

    def _set_heard(self, src_idx, heard):
        """Replace what ``src_idx`` hears; True if its set of neighbours changed."""
        for u in heard:
            if u not in self.nodes:
                self.nodes[u] = NodeView(u, self._net.addr_of(u), self._net.nodes[u].is_sink, self.domain)
        changed = False
        old = self.heard.get(src_idx, {})
        if set(old) != set(heard):
            changed = True
        # links that src_idx no longer hears
        for u in old:
            if u not in heard:
                self.links.get(u, {}).pop(src_idx, None)
        for u, r in heard.items():
            self.links.setdefault(u, {})[src_idx] = r
        self.heard[src_idx] = heard
        if changed:
            self.version += 1
        return changed

    def own_nodes(self):
        """This controller's region: the sensor nodes whose latest report reached it
        (not those it only knows from peers or as someone's neighbour)."""
        return [i for i, nv in self.nodes.items()
                if not nv.is_sink and nv.origin == self.domain and nv.last_report is not None]

    # -- east-west exchange between control domains --------------------------------
    def export(self, since):
        """Entries for the nodes this domain heard directly with a report after ``since``."""
        out = []
        for i, nv in self.nodes.items():
            if nv.is_sink or nv.origin != self.domain or nv.last_report is None or nv.last_report <= since:
                continue
            out.append({"idx": i, "hops": nv.hops, "energy_j": nv.energy_j, "initial_energy_j": nv.initial_energy_j,
                        "pos": nv.pos, "last_report": nv.last_report, "report_interval": nv.report_interval,
                        "origin": nv.origin, "heard": dict(self.heard.get(i, {}))})
        return out

    @classmethod
    def entry_bytes(cls, entries):
        return sum(cls.SYNC_ENTRY_BYTES + cls.SYNC_NEIGHBOUR_BYTES * len(e["heard"]) for e in entries)

    def merge(self, entries):
        """Take the peer's entries that are newer than ours; returns the nodes updated."""
        updated = []
        for e in entries:
            i = e["idx"]
            nv = self.nodes.get(i)
            if nv is not None and (nv.is_sink or (nv.last_report is not None and nv.last_report >= e["last_report"])):
                continue
            if nv is None:
                nv = self.nodes[i] = NodeView(i, self._net.addr_of(i))
            nv.hops, nv.energy_j, nv.initial_energy_j = e["hops"], e["energy_j"], e["initial_energy_j"]
            nv.pos, nv.last_report, nv.report_interval = e["pos"], e["last_report"], e["report_interval"]
            nv.origin, nv.joined = e["origin"], None
            self._set_heard(i, e["heard"])
            updated.append(i)
        return updated

    def remove_node(self, idx):
        for v in self.links.pop(idx, {}):
            self.heard.get(v, {}).pop(idx, None)
        for u in self.heard.pop(idx, {}):
            self.links.get(u, {}).pop(idx, None)
        nv = self.nodes.get(idx)
        if nv is not None and not nv.is_sink:
            del self.nodes[idx]
        self.version += 1

    def shortest_path(self, src, dst, cost):
        """Dijkstra from src to dst on the view with ``cost(u, v)`` (>0)."""
        if src == dst:
            return [src]
        dist = {src: 0.0}
        prev = {}
        heap = [(0.0, src)]
        done = set()
        while heap:
            d, u = heapq.heappop(heap)
            if u in done:
                continue
            if u == dst:
                break
            done.add(u)
            for v in self.successors(u):
                if v in done:
                    continue
                c = cost(u, v)
                if c is None or c == math.inf:
                    continue
                nd = d + c
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        if dst not in dist:
            return None
        path = [dst]
        while path[-1] != src:
            path.append(prev[path[-1]])
        path.reverse()
        return path

    def downstream_path(self, node, sinks=None):
        """Min-ETX control path sink -> node (for source-routed control packets),
        from one of ``sinks`` (default: every sink in the view).

        Unit (hop-count) costs would systematically pick the longest, weakest
        links, on which source-routed CONFIG / OPEN_PATH packets get lost.
        """
        best, best_cost = None, math.inf
        for s in (self.sinks() if sinks is None else sinks):
            p = self.shortest_path(s, node, self.etx)
            if p is None:
                continue
            c = sum(self.etx(a, b) for a, b in zip(p, p[1:]))
            if c < best_cost:
                best, best_cost = p, c
        return best


# --------------------------------------------------------------------------
class ControllerAPI:
    """In-band actions available to a controller. Every call sends real packets."""

    MAX_PATH = 40

    def __init__(self, network, controller=None):
        self._net = network
        self._ctrl = controller
        self.p = network.cfg.protocol
        #: routes installed with install_path: (first, last) -> [n0, ..., dst]
        self.routes = {}

    @property
    def now(self):
        return self._net.sim.now

    @property
    def ctrl(self):
        return self._ctrl if self._ctrl is not None else self._net.controller

    def _owner(self, node):
        """Control domain responsible for ``node``: its sink's, or where its latest report arrived."""
        net = self._net
        if node in net.sink_domain:
            return net.sink_domain[node]
        nv = self.ctrl.view.node(node)
        return nv.origin if nv is not None else self.ctrl.domain

    def _send_config(self, node, prop, value, delegated=False):
        ctrl = self.ctrl
        owner = self._owner(node)
        if owner != ctrl.domain and not delegated and self._net.delegate(ctrl.domain, owner, node, prop, value):
            return True             # the peer that owns the node sends it, through its own sinks
        if node in self._net.sinks and self._net.sink_domain[node] == ctrl.domain and prop == ConfigProperty.ADD_RULE:
            self._net.nodes[node].install(Entry(bytearray(value)))
            return True
        path = ctrl.view.downstream_path(node, ctrl.connected_sinks())
        if path is None or len(path) > self.MAX_PATH:
            self._net.metrics.event("config_unroutable")
            return False
        sink = path[0]
        addrs = [self._net.addr_of(i) for i in path]
        cp = ConfigPacket(net=self.p.net_id, src=self._net.addr_of(sink), dst=addrs[-1],
                          write=prop, val=bytearray(value), path=addrs)
        cp.setTtl(self.p.ttl)
        cp.setTS(self.now)
        self._net.metrics.event("config_sent")
        self._net.from_controller(cp, sink, path, ctrl.domain)
        return True

    def install_rule(self, node, entry):
        """Install an :class:`~ssdwsn.openflow.entry.Entry` in ``node``'s flow table."""
        if node in self._net.sinks and self._net.sink_domain[node] == self.ctrl.domain:
            self._net.nodes[node].install(entry)
            return True
        return self._send_config(node, ConfigProperty.ADD_RULE, entry.toByteArray())

    def remove_rule(self, node, entry=None):
        """Remove rules with the same windows as ``entry`` (all temporary rules if None)."""
        val = entry.toByteArray() if entry is not None else bytearray()
        return self._send_config(node, ConfigProperty.REM_RULE, val)

    #: the CONFIG packet carries a period as 16 bits of milliseconds
    MIN_PERIOD_S, MAX_PERIOD_S = 0.05, 65.535

    @classmethod
    def _period_ms(cls, what, seconds):
        if not cls.MIN_PERIOD_S <= seconds <= cls.MAX_PERIOD_S:
            raise ValueError("%s %g s cannot be sent: a CONFIG packet carries %g to %g s "
                             "(16 bits of milliseconds)" % (what, seconds, cls.MIN_PERIOD_S, cls.MAX_PERIOD_S))
        return int(round(seconds * 1000)).to_bytes(2, "big")

    def set_report_interval(self, node, seconds):
        return self._send_config(node, ConfigProperty.RP_TTI, self._period_ms("report interval", seconds))

    def set_beacon_interval(self, node, seconds):
        return self._send_config(node, ConfigProperty.BE_TTI, self._period_ms("beacon interval", seconds))

    def set_aggregator(self, node, enabled=True):
        return self._send_config(node, ConfigProperty.IS_AGGR, bytes([1 if enabled else 0]))

    def install_path(self, path, idle_timeout=None, method="auto"):
        """Install forwarding rules for a route ``path`` = [n0, n1, ..., dst].

        * ``open_path`` (used automatically when the route ends at a sink): one
          SDN-WISE OPEN_PATH packet travels sink -> n0 and installs at every hop the
          rules towards the sink and towards n0.
        * ``config``: one ADD_RULE CONFIG packet per hop (works for any route).
        """
        if not path or len(path) < 2:
            return False
        self.routes[(path[0], path[-1])] = list(path)
        idle = self.p.rule_idle_timeout if idle_timeout is None else idle_timeout
        sinks = self.ctrl.connected_sinks()
        if method == "auto":
            method = "open_path" if (path[-1] in sinks and len(path) <= self.MAX_PATH) else "config"
        if method == "open_path":
            if path[-1] not in sinks:
                raise ValueError("open_path requires a route that ends at a sink of this controller")
            rev = list(reversed(path))
            addrs = [self._net.addr_of(i) for i in rev]
            op = OpenPathPacket(net=self.p.net_id, src=addrs[0], dst=addrs[1], path=addrs)
            op.setTtl(self.p.ttl)
            op.setTS(self.now)
            self._net.metrics.event("open_path_sent")
            self._net.from_controller(op, rev[0], rev, self.ctrl.domain)
            return True
        dst = self._net.addr_of(path[-1])
        for u, v in zip(path[:-1], path[1:]):
            self.install_rule(u, dst_rule(dst, self._net.addr_of(v), idle))
        return True

    def make_rule(self, dst, next_hop, idle_timeout=None):
        """Helper: Entry ``IF (P.DST == dst) {FORWARD_U next_hop}``."""
        idle = self.p.rule_idle_timeout if idle_timeout is None else idle_timeout
        return dst_rule(self._net.addr_of(dst), self._net.addr_of(next_hop), idle)

    def oracle(self):
        """Ground-truth network object. For debugging and *upper-bound* baselines
        only: a real controller cannot see this."""
        return self._net


# --------------------------------------------------------------------------
class Controller:
    """Base controller: reactive shortest-path flow setup on the reported view."""

    name = "base"
    #: seconds between on_interval() calls (None disables)
    control_interval = None
    #: assume radio links are symmetric when only one direction was reported
    assume_symmetric = True
    #: re-route installed paths as soon as a report shows one of their links
    #: gone (proactive repair; the SDN-WISE baseline only reacts to table
    #: misses, so a busy flow keeps a bad route until its rules expire).
    #: Set per run with controller_params, e.g. {"link-quality": {"repair_paths": true}}
    repair_paths = False

    #: parameters a supervisor may change during a run: name -> bool, or (low, high) for numbers
    TUNABLE = {"repair_paths": bool}
    #: settings a supervisor may apply to every node of the controller's region
    REGION_SETTINGS = ("report_interval", "beacon_interval", "aggregator")
    #: seconds between the CONFIG packets of one region-wide setting (avoids a burst)
    region_spacing = 0.05

    def __init__(self, **params):
        # a parameter must override a class attribute, so a misspelt name in
        # controller_params raises instead of silently running the default
        unknown = sorted(k for k in params if k.startswith("_") or not hasattr(type(self), k))
        if unknown:
            raise TypeError("%s: unknown controller parameter(s) %s; declare them as class attributes"
                            % (type(self).__name__, ", ".join(unknown)))
        self.params = params
        for k, v in params.items():
            setattr(self, k, v)
        self.api = None
        self.view = None
        self.sim = None
        self.rng = None
        self._reassembly = {}
        self.requests_handled = 0
        self.reports_received = 0
        self.nodes_lost = 0
        self.region_settings = {}   # prop -> value, set by a supervisor
        self._region_applied = {}   # node -> {prop: value} sent to it

    # -- wiring (done by the Network) ---------------------------------------
    #: index of this controller's control domain (0 with a single controller)
    domain = 0

    def attach(self, network, domain=0):
        self.domain = domain
        self.sim = network.sim
        self.rng = network.sim.rng("controller" if domain == 0 else "controller%d" % domain)
        self.view = NetworkView(network, self.assume_symmetric, domain)
        self.api = ControllerAPI(network, self)
        self._net = network
        if self.control_interval:
            self.sim.schedule(self.control_interval, self._interval_timer)
        self._view_timeout_reports = 3.5
        self.sim.schedule(network.cfg.protocol.report_interval, self._housekeeping)
        self.on_start()

    def _housekeeping(self):
        """Forget nodes that stopped reporting (dead or disconnected)."""
        now = self.sim.now
        base = self._net.cfg.protocol.report_interval
        for idx, nv in list(self.view.nodes.items()):
            if nv.is_sink or nv.last_report is None:
                continue
            expected = max(base, nv.report_interval or base)
            if now - nv.last_report > self._view_timeout_reports * expected:
                self.view.remove_node(idx)
                self.nodes_lost += 1
                self.on_node_lost(idx)
        self.sim.schedule(base, self._housekeeping)

    def _interval_timer(self):
        self.on_interval()
        if self.control_interval:
            self.sim.schedule(self.control_interval, self._interval_timer)

    # -- packet-in from the sinks --------------------------------------------
    def packet_in(self, packet, sink_idx):
        t = packet.getType()
        if t == ct.REPORT:
            self._handle_report(ReportPacket(bytearray(packet.toByteArray())))
        elif t == ct.AGGR:
            ap = AggrPacket(bytearray(packet.toByteArray()))
            payload = bytes(ap.getAggrPayload())
            i = 0
            while i < len(payload):
                size = payload[i]
                entry = payload[i + 1:i + 1 + size]
                i += 1 + size
                if len(entry) < 2:
                    break
                rp = ReportPacket(net=ap.getNet(), src=Addr(bytearray(entry[:2])), dst=ap.getDst(),
                                  distance=0, battery=0, pos=(0, 0), intfType=0, sensorType=0, port=0)
                rp.setPayload(bytearray(entry[2:]))
                self._handle_report(rp)
        elif t == ct.REQUEST:
            rq = RequestPacket(bytearray(packet.toByteArray()))
            missed = self._reassemble(rq)
            if missed is not None:
                node = self._net.idx_of(rq.getSrc())
                if node is not None:
                    self.requests_handled += 1
                    self.on_request(node, missed)

    def _handle_report(self, rp):
        idx = self._net.idx_of(rp.getSrc())
        if idx is None:
            return
        self.view.update_from_report(idx, rp)
        self.reports_received += 1
        if self.region_settings:
            self._apply_region(idx)
        self.on_report(idx)
        if self.repair_paths:
            self._repair_routes(idx)

    def _repair_routes(self, node):
        """Re-route every installed path that uses a link of ``node`` that is
        no longer in the view."""
        for key, path in list(self.api.routes.items()):
            if node not in path:
                continue
            k = path.index(node)
            hops = []
            if k + 1 < len(path):
                hops.append((node, path[k + 1]))
            if k > 0:
                hops.append((path[k - 1], node))
            if all(self.view.rssi(u, v) is not None for u, v in hops):
                continue
            route = self.compute_route(path[0], path[-1])
            self._net.metrics.event("route_repair")
            if route is None or len(route) < 2:
                del self.api.routes[key]
                continue
            if route != path:
                self.api.install_path(route)

    def _reassemble(self, rq):
        total = rq.getTotal()
        if total <= 1:
            return DataPacket(bytearray(rq.getReqPayload()))
        key = (rq.getSrc().intValue(), rq.getId())
        parts = self._reassembly.setdefault(key, {})
        parts[rq.getPart()] = rq
        if len(parts) < total:
            return None
        del self._reassembly[key]
        data = bytearray()
        for k in sorted(parts):
            data += parts[k].getReqPayload()
        return DataPacket(data)

    # -- policies set by a supervisor ------------------------------------------
    def set_tunable(self, param, value):
        """Change a TUNABLE parameter; returns None, or the reason it was refused."""
        kind = self.TUNABLE.get(param)
        if kind is None:
            return "not a tunable parameter of %s (tunable: %s)" % (self.name, ", ".join(sorted(self.TUNABLE)) or "none")
        if kind is bool:
            if not isinstance(value, bool):
                return "%s must be true or false" % param
        else:
            lo, hi = kind
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
                return "%s must be a number in [%g, %g]" % (param, lo, hi)
        if getattr(self, param) == value:
            return "no change"
        setattr(self, param, value)
        return None

    def set_region(self, prop, value):
        """Apply a setting to every node of this controller's region, now and to
        nodes that report later. CONFIG packets are spaced by ``region_spacing``."""
        if prop not in self.REGION_SETTINGS:
            return "unknown region setting %r" % prop
        if prop == "aggregator":
            if not isinstance(value, bool):
                return "aggregator must be true or false"
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not (
                ControllerAPI.MIN_PERIOD_S <= value <= ControllerAPI.MAX_PERIOD_S):
            return "%s must be in [%g, %g] s" % (prop, ControllerAPI.MIN_PERIOD_S, ControllerAPI.MAX_PERIOD_S)
        if self.region_settings.get(prop) == value:
            return "no change"
        self.region_settings[prop] = value
        for k, node in enumerate(sorted(self.view.own_nodes())):
            self.sim.schedule(k * self.region_spacing, self._apply_region, node)
        return None

    def _apply_region(self, node):
        nv = self.view.node(node)
        if nv is None or nv.is_sink or nv.origin != self.domain or nv.last_report is None:
            return
        done = self._region_applied.setdefault(node, {})
        send = {"report_interval": self.api.set_report_interval, "beacon_interval": self.api.set_beacon_interval,
                "aggregator": self.api.set_aggregator}
        for prop, value in self.region_settings.items():
            if done.get(prop) != value and send[prop](node, value):
                done[prop] = value

    def connected_sinks(self):
        """The sinks this controller serves now (they change on failover)."""
        return [s for s in self._net.sinks if self._net.sink_domain[s] == self.domain]

    # -- override points --------------------------------------------------------
    def on_start(self):
        pass

    def on_sync(self, peer, nodes):
        """An east-west update from controller ``peer`` refreshed ``nodes`` in the view."""

    def on_report(self, node):
        pass

    def on_interval(self):
        pass

    def on_node_lost(self, node):
        pass

    def link_cost(self, u, v):
        return 1.0

    def compute_route(self, src, dst):
        return self.view.shortest_path(src, dst, self.link_cost)

    def extra_metrics(self):
        """Numbers this controller adds to the run summary (e.g. its own counters)."""
        return {}

    def on_request(self, node, packet):
        """A node had no rule for ``packet`` (the missed DATA packet)."""
        dst = self._net.idx_of(packet.getDst())
        if dst is None:
            return
        route = self.compute_route(node, dst)
        if route is None or len(route) < 2:
            self._net.metrics.event("route_not_found")
            return
        self.api.install_path(route)


# --------------------------------------------------------------------------
# baseline controllers
# --------------------------------------------------------------------------
@register_controller("shortest-path")
class ShortestPathController(Controller):
    """Minimum hop count (classic SDN-WISE Dijkstra with unit weights)."""


@register_controller("link-quality")
class LinkQualityController(Controller):
    """Minimum ETX, ETX predicted from the reported RSSI with the 802.15.4 PER model."""

    def link_cost(self, u, v):
        return self.view.etx(u, v)


@register_controller("energy-aware")
class EnergyAwareController(Controller):
    """ETX weighted by the residual energy of the forwarding node.

    cost(u, v) = ETX(u, v) * (1 / e_v) ** alpha   where e_v is v's residual
    energy fraction; sinks are mains powered (e = 1).
    """

    alpha = 2.0
    TUNABLE = dict(Controller.TUNABLE, alpha=(0.0, 10.0))

    def link_cost(self, u, v):
        nv = self.view.node(v)
        e = nv.energy_fraction if nv is not None else 1.0
        return self.view.etx(u, v) * (1.0 / max(e, 0.01)) ** self.alpha


@register_controller("ssdwsn-weighted")
class SSDWSNWeightedController(Controller):
    """Port of the SSDWSN emulator's link weight (Graph.addEdge) with the
    corrected cost transform cost = 2 - w, w = mean(rssi/255, energy, 1-hops/dmax)."""

    def link_cost(self, u, v):
        from ssdwsn.sim.node import rssi_to_byte
        r = self.view.rssi(u, v)
        if r is None:
            return math.inf
        nv = self.view.node(v)
        hops = nv.hops if nv is not None else NO_ROUTE
        e = nv.energy_fraction if nv is not None else 1.0
        w = (rssi_to_byte(r) / ct.RSSI_MAX + e + (1.0 - (min(hops, ct.DIST_MAX) + 1) / (ct.DIST_MAX + 1))) / 3.0
        return 2.0 - min(max(w, 0.0), 1.0)


@register_controller("adaptive-report")
class AdaptiveReportController(LinkQualityController):
    """Example of a *parameter-tuning* proposal: ETX routing plus a periodic
    control loop that doubles the report interval of nodes whose reported
    neighbourhood did not change since the last control round, and halves it
    when it changed (fewer control packets in stable networks)."""

    control_interval = 30.0
    min_interval = 5.0
    max_interval = 60.0
    TUNABLE = dict(Controller.TUNABLE, min_interval=(5.0, 65.0), max_interval=(5.0, 65.0))

    def on_start(self):
        self._changed = set()
        self._last_heard = {}
        self._intervals = {}

    def on_report(self, node):
        heard = frozenset(self.view.heard.get(node, {}))
        if self._last_heard.get(node) != heard:
            self._changed.add(node)
            self._last_heard[node] = heard

    def on_interval(self):
        base = self._net.cfg.protocol.report_interval
        for n in self.view.sensor_nodes():
            if n not in self._last_heard:
                continue
            cur = self._intervals.get(n, base)
            if n in self._changed:
                new = max(self.min_interval, cur / 2)
            else:
                new = min(self.max_interval, cur * 2)
            if new != cur and self.api.set_report_interval(n, new):
                self._intervals[n] = new
        self._changed.clear()
