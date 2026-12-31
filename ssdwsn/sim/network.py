"""Assembles a complete simulated SD-WSN from a :class:`SimConfig` and runs it."""

import time as _time

from ssdwsn.data.addr import Addr
from ssdwsn.sim import topology as topo
from ssdwsn.sim.channel import Channel
from ssdwsn.sim.config import SimConfig
from ssdwsn.sim.controller import Controller, get_controller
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
                 trace=None):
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
        if isinstance(controller, str):
            params = self.cfg.controller_params.get(controller, {})
            controller = get_controller(controller)(**params)
        elif isinstance(controller, type):
            controller = controller()
        if not isinstance(controller, Controller):
            raise TypeError("controller must be a Controller instance, class or registered name")
        self.controller = controller
        self.traffic = TrafficGenerator(self)
        self.dynamics = LinkDynamics(self)
        self.events = EventScheduler(self)
        self.tracer = None
        if trace is not None:
            self.tracer = trace if isinstance(trace, Tracer) else Tracer(trace)
            self.tracer.bind(self.sim)
            self.metrics.tracer = self.tracer
        self.wall_time = None
        self._started = False

    _links = None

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
    #: False during a scenario "controller_outage": packets to and from the
    #: controller are lost
    controller_up = True

    def to_controller(self, packet, sink_idx):
        if not self.controller_up:
            self.metrics.event("controller_outage_drop")
            return
        d = self.cfg.protocol.controller_link_delay + self.cfg.protocol.controller_processing_delay
        self.sim.schedule(d, self._packet_in, packet, sink_idx)

    def _packet_in(self, packet, sink_idx):
        if not self.controller_up:
            self.metrics.event("controller_outage_drop")
            return
        if self.tracer is not None:
            self.tracer.write("ctrl_in", node=sink_idx, type=PACKET_TYPE_NAMES.get(packet.getType(), "other"),
                              src=self.idx_of(packet.getSrc()))
        self.controller.packet_in(packet, sink_idx)

    def from_controller(self, packet, sink_idx, path):
        if not self.controller_up:
            self.metrics.event("controller_outage_drop")
            return
        if self.tracer is not None:
            self.tracer.write("ctrl_out", node=sink_idx, type=PACKET_TYPE_NAMES.get(packet.getType(), "other"),
                              path=list(path) if path else None)
        d = self.cfg.protocol.controller_link_delay
        self.sim.schedule(d, self.nodes[sink_idx].inject_downstream, packet, path)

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
        self.controller.attach(self)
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
        s.update(self.controller.extra_metrics())
        s["controller"] = self.controller.name
        s["node"] = self.node_name
        s["seed"] = self.seed
        s["events"] = self.sim.events_processed
        if self.wall_time is not None:
            s["wall_time_s"] = round(self.wall_time, 3)
        return s
