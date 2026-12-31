"""Assembles a complete simulated SD-WSN from a :class:`SimConfig` and runs it."""

import time as _time
from collections import Counter

from ssdwsn.data.addr import Addr
from ssdwsn.sim import topology as topo
from ssdwsn.sim.channel import Channel
from ssdwsn.sim.config import SimConfig
from ssdwsn.sim.controller import Controller, NetworkView, get_controller
from ssdwsn.sim.engine import Simulator
from ssdwsn.sim.metrics import Metrics
from ssdwsn.sim.node import SimNode, resolve_node_class
from ssdwsn.sim.dynamics import LinkDynamics
from ssdwsn.sim.events import EventScheduler
from ssdwsn.sim.metrics import PACKET_TYPE_NAMES
from ssdwsn.sim.trace import Tracer
from ssdwsn.sim.radio import LinkModel, max_range
from ssdwsn.sim.traffic import TrafficGenerator


class Network:
    """One simulation run.

    >>> net = Network(SimConfig(), "shortest-path", seed=1)
    >>> summary = net.run()
    """

    #: data-plane class used when ``node_class`` is not given; node-side proposals
    #: subclass SimNode and register it (ssdwsn.sim.node.register_node)
    node_class = SimNode

    def __init__(self, cfg=None, controller="shortest-path", seed=None, topology=None, node_class=None,
                 trace=None, supervisor=None):
        self.cfg = (cfg or SimConfig()).validate()
        self.seed = self.cfg.seed if seed is None else seed
        self.sim = Simulator(self.seed)
        self.metrics = Metrics(self.sim, self.cfg.warmup)
        self.metrics.network = self
        self.topology = topology or self._build_topology()
        self.n = self.topology.n
        if self.n > 0xFFFE:
            raise ValueError("at most 65534 nodes are addressable")
        self.sinks = list(self.topology.sinks)
        self._addr = [Addr(i) for i in range(self.n)]
        self._idx = {a.intValue(): i for i, a in enumerate(self._addr)}
        self.links = self._links or LinkModel(self.topology.positions, self.cfg.radio, self.sim,
                                              self.cfg.dynamics)
        self.channel = Channel(self.sim, self.links, self.cfg.radio, self.metrics)
        e = self.cfg.energy
        # node_class: a registered name (with the scenario's node_params) or a SimNode subclass
        self.node_class, self.node_name = resolve_node_class(
            self.node_class if node_class is None else node_class, self.cfg.node_params)
        self.nodes = []
        for i, pos in enumerate(self.topology.positions):
            init = self.topology.energy_j.get(i, e.initial_energy_j) if e.use_topology_energy else e.initial_energy_j
            self.nodes.append(self.node_class(self, i, pos, i in self.sinks, init))
        self.channel.nodes = self.nodes
        self.domains = self._build_domains()
        #: sink -> the control domain it belongs to, and the one serving it now (failover)
        self.home_domain = {s: d for d, group in enumerate(self.domains) for s in group}
        self.sink_domain = dict(self.home_domain)
        self.domain_up = [True] * len(self.domains)
        #: time of the last east-west update sent from domain d to domain e (-1: send everything)
        self._synced = [[-1.0] * len(self.domains) for _ in self.domains]
        if isinstance(controller, str):
            params = self.cfg.controller_params.get(controller, {})
            make = lambda: get_controller(controller)(**params)  # noqa: E731
        elif isinstance(controller, type):
            make = controller
        elif isinstance(controller, Controller):
            first, make = controller, (lambda: type(first)(**first.params))
        else:
            make = None
        self.controllers = [controller if isinstance(controller, Controller) and d == 0 else make()
                            for d in range(len(self.domains))] if make else []
        if not self.controllers or not all(isinstance(c, Controller) for c in self.controllers):
            raise TypeError("controller must be a Controller instance, class or registered name")
        #: the controller of domain 0 (the only one, unless control_plane.domains says otherwise)
        self.controller = self.controllers[0]
        self.supervisor = self._build_supervisor(supervisor)
        self.traffic = TrafficGenerator(self)
        self.dynamics = LinkDynamics(self)
        self.events = EventScheduler(self)
        self.tracer = None
        if trace is not None:
            self.tracer = trace if isinstance(trace, Tracer) else Tracer(trace)
            self.tracer.bind(self.sim)
            self.metrics.tracer = self.tracer
        #: data packets received by each sink (known to the operator, unlike the generated count)
        self.sink_data = Counter()
        self.wall_time = None
        self._started = False

    _links = None

    def _build_domains(self):
        spec = self.cfg.control_plane.domains
        if spec == "single":
            return [list(self.sinks)]
        if spec == "per_sink":
            return [[s] for s in self.sinks]
        groups = [sorted(set(g)) for g in spec]
        flat = [s for g in groups for s in g]
        if sorted(flat) != sorted(self.sinks):
            raise ValueError("control_plane.domains must put every sink %s in exactly one group, got %s"
                             % (self.sinks, spec))
        return groups

    def _build_supervisor(self, sup):
        """``supervisor``: a Supervisor, a registered name, a function obs -> actions,
        or None for the scenario's control_plane.supervisor."""
        from ssdwsn.sim.supervisor import FunctionSupervisor, Supervisor, get_supervisor
        cp = self.cfg.control_plane
        if sup is None:
            sup = cp.supervisor
        if sup is None or isinstance(sup, Supervisor):
            return sup
        if isinstance(sup, str):
            return get_supervisor(sup)(**cp.supervisor_params)
        if callable(sup):
            return FunctionSupervisor(sup)
        raise TypeError("supervisor must be a Supervisor, a registered name or a function")

    def _build_topology(self):
        t = self.cfg.topology
        if t.type != "random" or not t.require_connected:
            return topo.build(self.cfg, self.sim, self.cfg.energy.voltage)
        # draw random deployments until every node can reach a sink
        for _ in range(100):
            tp = topo.build(self.cfg, self.sim, self.cfg.energy.voltage)
            links = LinkModel(tp.positions, self.cfg.radio, self.sim, self.cfg.dynamics)
            nbrs = {i: [j for j in links.neighbors_ground_truth(i)
                        if links.rx_power(j, i) >= self.cfg.radio.rx_sensitivity_dbm] for i in range(tp.n)}
            if len(topo.connected_to_sink(tp, nbrs)) == tp.n:
                self._links = links
                return tp
        raise RuntimeError("could not draw a connected random topology; increase density or range "
                           "(nominal range %.1f m)" % max_range(self.cfg.radio))

    # -- addressing -------------------------------------------------------
    def addr_of(self, idx):
        return self._addr[idx]

    def idx_of(self, addr):
        return self._idx.get(addr.intValue())

    # -- sink <-> controller out-of-band link ------------------------------
    @property
    def controller_up(self):
        """False while any controller is down (scenario event "controller_outage")."""
        return all(self.domain_up)

    @controller_up.setter
    def controller_up(self, up):
        for d in range(len(self.domain_up)):
            self.set_domain_up(d, up)

    def to_controller(self, packet, sink_idx):
        d = self.sink_domain[sink_idx]
        if not self.domain_up[d]:
            self.metrics.event("controller_outage_drop")
            return
        delay = self.cfg.protocol.controller_link_delay + self.cfg.protocol.controller_processing_delay
        self.sim.schedule(delay, self._packet_in, packet, sink_idx, d)

    def _packet_in(self, packet, sink_idx, domain=0):
        if not self.domain_up[domain]:
            self.metrics.event("controller_outage_drop")
            return
        if self.tracer is not None:
            self.tracer.write("ctrl_in", node=sink_idx, type=PACKET_TYPE_NAMES.get(packet.getType(), "other"),
                              src=self.idx_of(packet.getSrc()))
        self.controllers[domain].packet_in(packet, sink_idx)

    def from_controller(self, packet, sink_idx, path, domain=0):
        if not self.domain_up[domain]:
            self.metrics.event("controller_outage_drop")
            return
        if self.sink_domain[sink_idx] != domain:
            raise ValueError("controller %d cannot send through sink %d, which it does not serve"
                             % (domain, sink_idx))
        if self.tracer is not None:
            self.tracer.write("ctrl_out", node=sink_idx, type=PACKET_TYPE_NAMES.get(packet.getType(), "other"),
                              path=list(path) if path else None)
        d = self.cfg.protocol.controller_link_delay
        self.sim.schedule(d, self.nodes[sink_idx].inject_downstream, packet, path)

    # -- several controllers: east-west link, delegation, failover ------------
    def set_domain_up(self, domain, up):
        """Take a controller down or bring it back (with failover, its sinks move)."""
        if self.domain_up[domain] == bool(up):
            return
        self.domain_up[domain] = bool(up)
        cp = self.cfg.control_plane
        if up:
            moved = [s for s, d in self.home_domain.items() if d == domain and self.sink_domain[s] != domain]
            for s in moved:
                self.sink_domain[s] = domain
            if moved:
                self.metrics.event("failback")
            for k in range(len(self.domains)):
                self._synced[k][domain] = self._synced[domain][k] = -1.0   # full resync
        elif cp.failover and len(self.domains) > 1:
            self.sim.schedule(cp.failover_delay, self._failover, domain)

    def _failover(self, domain):
        if self.domain_up[domain]:
            return
        n = len(self.domains)
        live = [(domain + k) % n for k in range(1, n) if self.domain_up[(domain + k) % n]]
        mine = [s for s, d in self.sink_domain.items() if d == domain]
        if not live or not mine:
            return
        for s in mine:
            self.sink_domain[s] = live[0]
        self.metrics.event("failover")
        if self.tracer is not None:
            self.tracer.write("failover", domain=domain, to=live[0], sinks=mine)

    def assign_sink(self, sink, domain):
        """Controller ``domain`` serves ``sink`` and its region from now on; None, or why not."""
        if sink not in self.sink_domain:
            return "not a sink"
        if not self.domain_up[domain]:
            return "controller %d is down" % domain
        if self.sink_domain[sink] == domain and self.home_domain[sink] == domain:
            return "no change"
        self.sink_domain[sink] = self.home_domain[sink] = domain
        self.domains = [[s for s in self.sinks if self.home_domain[s] == d] for d in range(len(self.controllers))]
        self.metrics.event("sink_reassigned")
        if self.tracer is not None:
            self.tracer.write("sink_reassigned", sink=sink, to=domain)
        return None

    def delegate(self, frm, to, node, prop, value):
        """Controller ``frm`` asks peer ``to`` to configure ``node``; False if it cannot."""
        if to == frm or not self.domain_up[to] or not 0 <= to < len(self.controllers):
            return False
        self.metrics.event("east_west_delegations")
        self.metrics.event("east_west_bytes", 8 + len(value))

        def deliver():
            if self.domain_up[to]:
                self.controllers[to].api._send_config(node, prop, value, delegated=True)
        self.sim.schedule(self.cfg.control_plane.sync_delay, deliver)
        return True

    def _sync_timer(self):
        for d, c in enumerate(self.controllers):
            if not self.domain_up[d]:
                continue
            for e in range(len(self.controllers)):
                if e == d:
                    continue
                entries = c.view.export(self._synced[d][e])
                if not entries:
                    continue
                self._synced[d][e] = self.sim.now
                self.metrics.event("east_west_messages")
                self.metrics.event("east_west_bytes", 8 + NetworkView.entry_bytes(entries))
                self.sim.schedule(self.cfg.control_plane.sync_delay, self._sync_deliver, d, e, entries)
        self.sim.schedule(self.cfg.control_plane.sync_interval, self._sync_timer)

    def _sync_deliver(self, frm, to, entries):
        if not self.domain_up[to]:
            self._synced[frm][to] = -1.0        # lost: send everything next time
            return
        ctrl = self.controllers[to]
        updated = ctrl.view.merge(entries)
        if updated:
            ctrl.on_sync(frm, updated)

    # -- life cycle -----------------------------------------------------------
    def on_node_death(self, node):
        battery = [n for n in self.nodes if not n.is_sink]
        dead = sum(1 for n in battery if not n.alive)
        if battery and dead / len(battery) >= self.cfg.stop_dead_fraction:
            self.sim.stop()

    def _energy_timer(self):
        for n in self.nodes:
            if n.alive and not n.is_sink:
                n.check_energy()
        self.sim.schedule(1.0, self._energy_timer)

    def every(self, interval, fn, start=0.0):
        """Call ``fn(network)`` every ``interval`` seconds of simulated time from ``start``.

        A probe is for observing the run (custom metrics, logs, visualisation):
        it must not change state. Probes draw no random numbers, so adding one
        does not change the results.
        """
        interval = float(interval)
        if interval <= 0:
            raise ValueError("probe interval must be > 0")

        def tick():
            fn(self)
            self.sim.schedule(interval, tick)
        self.sim.schedule_at(float(start), tick)

    def _sample_timer(self):
        self.metrics.sample()
        self.sim.schedule(self.cfg.sample_interval, self._sample_timer)

    def _install_static_routes(self):
        """BFS from the sinks over links usable in both directions (mean power
        above sensitivity and the parent-selection threshold)."""
        from collections import deque
        thr = max(self.cfg.protocol.rssi_threshold_dbm, self.cfg.radio.rx_sensitivity_dbm)
        hops = {s: 0 for s in self.sinks}
        q = deque(self.sinks)
        while q:
            u = q.popleft()
            for v in sorted(self.links.audible(u)):
                if v in hops or self.links.rx_power(u, v) < thr or self.links.rx_power(v, u) < thr:
                    continue
                nd = self.nodes[v]
                nd.parent, nd.hops, nd.sink = u, hops[u] + 1, self.nodes[u].sink
                nd.static_parent = True
                nd._static_route = (nd.parent, nd.hops, nd.sink)
                hops[v] = hops[u] + 1
                q.append(v)

    def start(self):
        if self._started:
            return
        self._started = True
        self.dynamics.start()
        if self.cfg.protocol.static_routes:
            self._install_static_routes()
        for d, c in enumerate(self.controllers):
            c.attach(self, d)
        n = len(self.controllers)
        if n > 1 and self.cfg.control_plane.sync_interval > 0:
            self.sim.schedule(self.cfg.control_plane.sync_interval, self._sync_timer)
        if self.supervisor is not None:
            self.supervisor.attach(self)
        for n in self.nodes:
            n.start()
        self.traffic.start()
        self.events.start()
        self.sim.schedule(1.0, self._energy_timer)
        if self.cfg.warmup > 0:
            self.sim.schedule_at(self.cfg.warmup, self.metrics.start_measurement)
        else:
            self.metrics.start_measurement()
        if self.cfg.sample_interval:
            self.sim.schedule(self.cfg.sample_interval, self._sample_timer)

    def run(self, until=None):
        """Run to ``until`` (default: cfg.sim_time) and return the metrics summary."""
        t0 = _time.perf_counter()
        self.start()
        try:
            self.sim.run(self.cfg.sim_time if until is None else until)
        finally:
            if self.tracer is not None:
                self.tracer.flush()
        self.wall_time = _time.perf_counter() - t0
        return self.summary()

    def summary(self):
        s = self.metrics.summary()
        for c in self.controllers:
            for k, v in c.extra_metrics().items():
                s[k] = s.get(k, 0) + v if isinstance(v, (int, float)) else v
        if self.supervisor is not None:
            s.update(self.supervisor.extra_metrics())
            s["supervisor"] = self.supervisor.name
        if len(self.controllers) > 1:
            ev = self.metrics.events
            s["control_domains"] = len(self.controllers)
            for k in ("east_west_messages", "east_west_bytes", "east_west_delegations", "failover", "failback"):
                s[k] = ev.get(k, 0)
        s["controller"] = self.controller.name
        s["node"] = self.node_name
        s["seed"] = self.seed
        s["events"] = self.sim.events_processed
        if self.wall_time is not None:
            s["wall_time_s"] = round(self.wall_time, 3)
        return s
