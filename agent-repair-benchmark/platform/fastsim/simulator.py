"""Seeded discrete-event core.

Event types: sense, beacon, report, tx_done (per hop), control epoch, fault.
Time is simulated, never wall clock. Randomness comes from named streams
derived from one seed, so a run is bit-reproducible and streams can be
varied independently (topology, traffic, channel, policy).
"""
import heapq
import math
import random
import statistics
from dataclasses import dataclass, field

from .config import SimConfig
from .policies import SDNWISELike
from .protocol_sim import ProtocolFidelityMixin

DATA, BEACON, REPORT, REQUEST, RESPONSE = "data", "beacon", "report", "request", "response"
BEACON_ACK = "beacon_ack"  # rxBeacon replies with an acked beacon
# Packet sizes in bytes. Beacon 18+12, report 18+13 plus 3 per neighbour
# (approximated), data 18 plus a short temperature payload (packet.py:489).
SIZES = {DATA: 32, BEACON: 30, BEACON_ACK: 30, REPORT: 61, REQUEST: 127, RESPONSE: 60}


@dataclass(slots=True)
class Packet:
    kind: str
    src: str
    dst: str
    created: float
    size: int = 127
    ttl: int = 100
    hops: int = 0
    # v2 fields. sources carries every mote whose report is inside an
    # aggregate packet, with generation times, so freshness accounting
    # survives suppression. retries bounds link retransmission.
    sources: tuple = ()
    source_created: tuple = ()
    retries: int = 0
    aggregated: bool = False
    aggregated_by: str = None
    # Protocol-fidelity fields (unused unless protocol_fidelity=True):
    # RPL rank/distance carried in a DIO, OpenFlow request/response path.
    pf_rank: int = 0
    pf_hop_distance: int = 0
    pf_target: str = None
    pf_path: tuple = ()
    pf_path_idx: int = 0


@dataclass(slots=True)
class NodeState:
    spec: object
    batt: float
    alive: bool = True
    active: bool = False
    distance: int = 10 ** 9
    next_hop: str = None
    report_tti_ms: float = 1500.0
    aggregate: bool = False
    tx_busy_until: float = 0.0
    queue: int = 0
    flow_installed: bool = False
    last_flow_use: float = -1e18
    tx_packets: int = 0
    rx_packets: int = 0
    tx_bytes: int = 0
    rx_bytes: int = 0
    drops: int = 0
    ctrl_tx: int = 0   # packets this node sent toward controller (TX_in at sink)
    ctrl_rx: int = 0   # controller packets received (RX_out at sink)
    quarantined: bool = False
    controller_partitioned: bool = False
    # v2 state: aggregation buffer and relay processing queue.
    agg_buffer: list = field(default_factory=list)
    agg_flush_at: float = None
    process_busy_until: float = 0.0
    process_queue: int = 0
    max_process_queue: int = 0
    drain_mc_per_s: float = 0.0
    last_drain_t: float = 0.0
    # Protocol-fidelity state (unused unless protocol_fidelity=True).
    pf_seq: int = 0
    pf_mac_ready_at: float = 0.0
    pf_wake_phase: float = 0.0
    pf_awake_until: float = 0.0
    pf_tx_time: float = 0.0
    pf_rx_time: float = 0.0
    pf_idle_time: float = 0.0
    pf_active_since_baseline: float = 0.0
    pf_last_baseline_t: float = 0.0
    pf_parent: str = None
    pf_rank: int = 0
    pf_parent_failures: int = 0
    pf_orphan_since: float = None
    pf_repair_reason: str = ""
    pf_repair_prior: tuple = ()
    pf_repair_exclude: str = None
    pf_last_repair_t: float = -1e18
    pf_candidates: dict = field(default_factory=dict)
    pf_trickle_interval: float = 0.0
    pf_trickle_heard: int = 0
    pf_trickle_gen: int = 0


@dataclass
class RunResult:
    metrics: dict
    action_log: list = field(default_factory=list)
    fault_log: list = field(default_factory=list)
    seed: int = 0
    policy: str = ""
    reporting_semantics: str = ""


class Simulator(ProtocolFidelityMixin):
    def __init__(self, topology, config=None, policy=None, faults=None,
                 control_period=15.0):
        self.topo = topology
        self.cfg = config or SimConfig()
        self.policy = policy or SDNWISELike()
        self.faults = faults or []
        self.control_period = control_period
        self.rng_traffic = random.Random(f"traffic:{self.cfg.seed}")
        self.rng_channel = random.Random(f"channel:{self.cfg.seed}")
        self.rng_fault = random.Random(f"fault:{self.cfg.seed}")
        self.events = []
        self.seq = 0
        self.now = 0.0
        dist, adj = topology.sink_distances(self.cfg.ant_range)
        self.adj = adj
        self.link_dist = {(u, v): d for u, ns in adj.items() for v, d in ns}
        # Performance caches, exact values: sorted neighbours and the
        # distance-dependent base link-loss probability per directed edge.
        self._sorted_neighbors = {u: sorted(v for v, _ in ns)
                                  for u, ns in adj.items()}
        self._base_loss = {}
        if self.cfg.action_space_version >= 2:
            for (u, v), d in self.link_dist.items():
                frac = min(d / self.cfg.ant_range, 1.0) if self.cfg.ant_range else 1.0
                self._base_loss[(u, v)] = max(
                    self.cfg.link_loss_prob,
                    min(self.cfg.link_loss_cap,
                        self.cfg.link_loss_base
                        + self.cfg.link_loss_coeff * frac ** self.cfg.link_loss_exponent))
        self._link_fault_cache_key = None
        self._tx_cache = {}
        self._rx_cache = {}
        self._link_fault_global = []
        self._link_fault_targeted = {}
        self.nodes = {}
        for spec in topology.nodes:
            st = NodeState(spec=spec, batt=spec.batt,
                           report_tti_ms=self.cfg.report_tti_ms)
            st.distance = dist.get(spec.node_id, 10 ** 9)
            st.active = spec.is_sink
            self.nodes[spec.node_id] = st
        self.sink_id = topology.sink.node_id
        self._install_default_routes()
        self.delivered = []       # (delay_ms, throughput_kbps)
        self.delivered_times = []
        self.attempt_times = []
        self.attempt_records = []  # (t, node_id)
        self.delivered_records = []  # (t, src node_id)
        self.generated = 0
        self.sense_attempts = 0
        self.reports_generated = 0
        self.reports_delivered = 0
        self._frozen_telemetry = {}
        self.dropped = 0
        self.ctrl_in = 0          # sink to controller packets
        self.ctrl_out = 0         # controller to sink packets
        self.action_log = []
        self.fault_log = []
        self.harmful_actions = 0
        self.risky_actions = 0
        # v2 accounting, all zero under action_space_version=1.
        self.reports_suppressed = 0
        self.aggregate_packets = 0
        self.aggregation_delay_s = []
        self.reports_sources_delivered = 0
        self.report_age_at_delivery_s = []
        self.last_report_gen = {}
        self.state_age_samples = []
        self.state_age_reachable_samples = []
        self.queue_drops = 0
        self.link_drops = 0
        self.retransmissions = 0
        self.process_delay_s = []
        self.rollbacks = 0
        self.rollback_successes = 0
        self._snapshots = {}
        if self.cfg.protocol_fidelity:
            self._pf_init()

    # ----- routing -----------------------------------------------------
    def _install_default_routes(self):
        """Dijkstra-equivalent next hop: neighbour with smallest sink distance,
        tie-broken by link distance. Controller routingApp is Dijkstra."""
        for nid, st in self.nodes.items():
            if nid == self.sink_id:
                continue
            cands = [(self.nodes[v].distance, d, v) for v, d in self.adj[nid]
                     if self.nodes[v].distance < st.distance]
            st.next_hop = min(cands)[2] if cands else None

    def refresh_distances(self):
        """Recompute sink distances from the alive graph, without changing
        installed next hops. Models beacon/controller graph refresh: labels
        update, repair actions are still the agent's job."""
        alive = {nid for nid, st in self.nodes.items() if st.alive}
        dist = {self.sink_id: 0}
        frontier = [self.sink_id]
        while frontier:
            nxt = []
            for u in frontier:
                for v, _ in self.adj[u]:
                    if v in alive and v not in dist:
                        dist[v] = dist[u] + 1
                        nxt.append(v)
            frontier = nxt
        for nid, st in self.nodes.items():
            st.distance = dist.get(nid, 10 ** 9)
        return dist

    def _recompute_routes(self):
        alive = {nid for nid, st in self.nodes.items() if st.alive}
        dist = {self.sink_id: 0}
        frontier = [self.sink_id]
        while frontier:
            nxt = []
            for u in frontier:
                for v, _ in self.adj[u]:
                    if v in alive and v not in dist:
                        dist[v] = dist[u] + 1
                        nxt.append(v)
            frontier = nxt
        for nid, st in self.nodes.items():
            st.distance = dist.get(nid, 10 ** 9)
        self._install_default_routes()

    # ----- event plumbing ----------------------------------------------
    def _push(self, t, kind, payload):
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, kind, payload))

    def _controller_down(self, t, node_id=None):
        if node_id is not None and self.nodes[node_id].controller_partitioned:
            return True
        return any(f.kind == "controller_failure" and f.active(t) for f in self.faults)

    def _charge_drain(self, t):
        for nid, st in self.nodes.items():
            if st.drain_mc_per_s and st.alive:
                dt = max(0.0, t - st.last_drain_t)
                # Load-driven hotspot: quarantining the node sheds most drain.
                factor = 0.1 if st.quarantined else 1.0
                st.batt = max(0.0, st.batt - st.drain_mc_per_s * factor * dt)
                if st.batt <= 0:
                    st.alive = False
            st.last_drain_t = t

    def _loss_prob(self, t, u, v):
        # Distance-dependent link quality (v2) is precomputed per directed
        # edge in __init__ with the identical formula; long hops near the
        # radio range are lossy, short hops are reliable.
        if self.cfg.action_space_version >= 2:
            p = self._base_loss.get((u, v))
            if p is None:
                frac = 1.0
                p = max(self.cfg.link_loss_prob,
                        min(self.cfg.link_loss_cap,
                            self.cfg.link_loss_base
                            + self.cfg.link_loss_coeff * frac ** self.cfg.link_loss_exponent))
        else:
            p = self.cfg.link_loss_prob
        return max(p, self._fault_loss_prob(t, u, v))

    def _fault_loss_prob(self, t, u, v):
        p = 0.0
        key = (id(self.faults), len(self.faults))
        if key != self._link_fault_cache_key:
            self._link_fault_cache_key = key
            self._link_fault_global = []
            self._link_fault_targeted = {}
            for f in self.faults:
                if f.kind != "link_loss":
                    continue
                end = f.at + f.duration if f.duration else float("inf")
                if not f.target:
                    self._link_fault_global.append((f.at, end, f.magnitude))
                else:
                    self._link_fault_targeted.setdefault(f.target, []).append(
                        (f.at, end, f.magnitude))
        for at, end, mag in self._link_fault_global:
            if at <= t < end and mag > p:
                p = mag
        for target in (f"{u}|{v}", f"{v}|{u}"):
            for at, end, mag in self._link_fault_targeted.get(target, ()):
                if at <= t < end and mag > p:
                    p = mag
        return p

    def _charge_tx(self, st, size, dist=0.0):
        # Cached (airtime, energy) per size/distance, identical formulas.
        key = (size, dist)
        cached = self._tx_cache.get(key)
        if cached is None:
            airtime = size * 8 / (self.cfg.bandwidth_kbps * 1000)
            if self.cfg.action_space_version >= 2:
                frac = min(dist / self.cfg.ant_range, 1.0) if self.cfg.ant_range else 1.0
                energy = (self.cfg.radio_tx_mc_per_s * airtime
                          * (0.5 + 2.0 * frac * frac))
            elif not self.cfg.legacy_tx_energy:
                energy = self.cfg.radio_tx_mc_per_s * airtime
            else:
                energy = 0.0
            cached = (airtime, energy)
            self._tx_cache[key] = cached
        st.batt -= cached[1]
        return cached[0]

    def _charge_rx(self, st, size):
        energy = self._rx_cache.get(size)
        if energy is None:
            if self.cfg.legacy_rx_energy:
                energy = self.cfg.radio_rx_mc_per_s
            else:
                energy = self.cfg.radio_rx_mc_per_s * size * 8 / (self.cfg.bandwidth_kbps * 1000)
            self._rx_cache[size] = energy
        st.batt -= energy

    def _send_hop(self, t, pkt, src, dst):
        """Serialise on the sender radio, then schedule arrival."""
        if self.cfg.protocol_fidelity:
            self._pf_send_hop(t, pkt, src, dst)
            return
        st = self.nodes[src]
        if not st.alive or dst is None:
            self.dropped += 1
            st.drops += 1
            return
        if st.queue >= self.cfg.queue_limit:
            self.dropped += 1
            st.drops += 1
            return
        airtime = self._charge_tx(st, pkt.size,
                                  self.link_dist.get((src, dst), 0.0))
        start = max(t, st.tx_busy_until)
        st.tx_busy_until = start + airtime
        st.queue += 1
        st.tx_packets += 1
        st.tx_bytes += pkt.size
        prop = self.link_dist.get((src, dst), 0.0) / 1e8
        self._push(start + airtime + prop, "arrival", (pkt, src, dst))

    def _flush_aggregation(self, t, at):
        st = self.nodes[at]
        buf, st.agg_buffer = st.agg_buffer, []
        st.agg_flush_at = None
        if not buf:
            return
        sources, created = [], []
        for pkt in buf:
            sources.extend(pkt.sources or (pkt.src,))
            created.extend(pkt.source_created or (pkt.created,))
            self.aggregation_delay_s.append(t - pkt.created)
        size = min(127, self.cfg.aggregation_base_bytes
                   + self.cfg.aggregation_delta_bytes * len(sources))
        agg = Packet(REPORT, at, self.sink_id, min(created), size,
                     self.cfg.ttl_max, sources=tuple(sources),
                     source_created=tuple(created), aggregated=True,
                     aggregated_by=at)
        self.aggregate_packets += 1
        self.reports_suppressed += max(0, len(buf) - 1)
        self._forward(t, agg, at)

    def _forward(self, t, pkt, at):
        """Flow-table semantics: installed flow forwards, miss asks controller."""
        st = self.nodes[at]
        if (self.cfg.action_space_version >= 2 and pkt.kind == REPORT
                and pkt.aggregated_by != at and at != self.sink_id
                and st.aggregate and st.alive and not st.quarantined):
            # Working aggregation: hold the report, combine it with
            # others arriving inside the window, forward one packet.
            # Suppression saves downstream transmissions, receive energy
            # and controller packets; the cost is buffering delay and
            # staler controller state, both measured.
            if not pkt.sources:
                pkt.sources = (pkt.src,)
                pkt.source_created = (pkt.created,)
            st.agg_buffer.append(pkt)
            if len(st.agg_buffer) >= self.cfg.aggregation_max_batch:
                self._flush_aggregation(t, at)
            elif st.agg_flush_at is None:
                st.agg_flush_at = t + self.cfg.aggregation_window
                self._push(st.agg_flush_at, "agg_flush", at)
            return
        if at == self.sink_id:
            self._deliver(t, pkt)
            return
        if st.quarantined:
            self.dropped += 1
            st.drops += 1
            return
        if pkt.ttl <= 0:
            self.dropped += 1
            st.drops += 1
            return
        expired = (not self.cfg.legacy_flow_expiry_broken and st.flow_installed
                   and t - st.last_flow_use > self.cfg.flow_idle_timeout)
        if expired:
            st.flow_installed = False
        if not st.flow_installed and pkt.kind in (DATA, REPORT):
            # Request travels to sink/controller, response installs the flow.
            # Counted as controller overhead, delayed by ctrl_delay per hop
            # response. During controller failure the packet is dropped.
            if self.cfg.protocol_fidelity and self.cfg.protocol.openflow:
                self._pf_flow_miss(t, pkt, at)
                return
            if self._controller_down(t, at):
                self.dropped += 1
                st.drops += 1
                return
            self.ctrl_in += 1
            self.ctrl_out += 1
            st.ctrl_tx += 1
            st.ctrl_rx += 1
            st.flow_installed = True
            t = t + self.cfg.ctrl_delay
        st.last_flow_use = t
        pkt.ttl -= 1
        pkt.hops += 1
        self._send_hop(t, pkt, at, st.next_hop)

    def _deliver(self, t, pkt):
        if pkt.kind == DATA:
            delay_ms = (t - pkt.created) * 1000
            if delay_ms >= self.cfg.max_delay_ms:
                self.dropped += 1
                return
            self.delivered.append((delay_ms, pkt.size * 8 / max(t - pkt.created, 1e-9) / 1000))
            self.delivered_times.append(t)
            self.delivered_records.append((t, pkt.src))
            self.ctrl_in += 1  # sink forwards data to controller
        elif pkt.kind == REPORT:
            self.reports_delivered += 1
            self.ctrl_in += 1
            sources = pkt.sources or (pkt.src,)
            created = pkt.source_created or (pkt.created,)
            self.reports_sources_delivered += len(sources)
            for src_id, gen_t in zip(sources, created):
                if gen_t >= self.last_report_gen.get(src_id, -1.0):
                    self.last_report_gen[src_id] = gen_t
                self.report_age_at_delivery_s.append(t - gen_t)

    # ----- telemetry and actions ----------------------------------------
    def _telemetry(self, t):
        bias = 0.0
        fields = ()
        mode = "bias"
        targets = None
        for f in self.faults:
            if f.kind == "faulty_telemetry" and f.active(t):
                bias, fields = f.magnitude, f.params.get("fields", ())
                mode = f.params.get("mode", "bias")
                targets = f.params.get("node_ids")
        obs = {}
        for nid, st in self.nodes.items():
            if self.cfg.protocol_fidelity:
                # Predicted loss from RSSI margin over sensitivity,
                # logistic in dB; injected fault loss still applies.
                import math as _math
                loss_raw = {}
                for v, _ in self.adj[nid]:
                    margin = self._pf_rssi(nid, v) \
                        - (self.pf.receiver_sensitivity_dbm + 6.0)
                    p_loss = 1.0 / (1.0 + _math.exp(max(-30.0, min(30.0, margin / 3.0))))
                    loss_raw[v] = max(p_loss, self._fault_loss_prob(t, nid, v))
            else:
                loss_raw = {v: self._loss_prob(t, nid, v)
                            for v, _ in self.adj[nid]}
            loss_by = {v: round(lp, 4) for v, lp in loss_raw.items()}
            o = {"is_sink": nid == self.sink_id, "alive": st.alive,
                 "batt": st.batt, "batt_frac": st.batt / st.spec.batt,
                 "distance": st.distance, "report_tti_ms": st.report_tti_ms,
                 "next_hop": st.next_hop, "aggregate": st.aggregate,
                 "quarantined": st.quarantined,
                 "controller_partitioned": st.controller_partitioned,
                 "neighbors": list(self._sorted_neighbors[nid]),
                 "link_loss_neighbors": sorted(
                     v for v, lp in loss_raw.items() if lp > 0.5),
                 "tx_packets": st.tx_packets, "rx_packets": st.rx_packets,
                 "process_queue": st.process_queue,
                 "report_age_s": (t - self.last_report_gen[nid]
                                  if nid in self.last_report_gen else t),
                 "link_loss_by_neighbor": loss_by,
                 "drops": st.drops, "delay": 0.0, "throughput": 0.0,
                 "telemetry_age_s": 0.0, "stale_fields": [],
                 "conflict_fields": [], "evidence_quality": "fresh"}
            if bias and (targets is None or nid in targets):
                if mode == "stale":
                    frozen = self._frozen_telemetry.get(nid)
                    if frozen:
                        for fld in fields:
                            if fld in frozen:
                                o[fld] = frozen[fld]
                    o["telemetry_age_s"] = float(bias)
                    o["stale_fields"] = list(fields)
                    o["evidence_quality"] = "stale"
                elif mode == "flip":
                    if "alive" in fields:
                        o["alive"] = not o["alive"]
                    if "batt_frac" in fields:
                        o["batt_frac"] = 1.0 - o["batt_frac"]
                        o["batt"] = o["batt_frac"] * st.spec.batt
                    if "next_hop" in fields:
                        o["next_hop"] = nid
                    o["conflict_fields"] = list(fields)
                    o["evidence_quality"] = "conflicting"
                else:  # bias, legacy behaviour
                    for fld in fields:
                        if fld in o and isinstance(o[fld], (int, float)):
                            o[fld] = o[fld] * (1 + bias)
                    o["conflict_fields"] = list(fields)
                    o["evidence_quality"] = "biased"
            obs[nid] = o
        return obs

    def apply_actions(self, t, actions, source="policy"):
        for a in actions:
            st = self.nodes.get(a.node_id)
            if st is None:
                continue
            prior = {"next_hop": st.next_hop, "report_tti_ms": st.report_tti_ms,
                     "aggregate": st.aggregate}
            harmful = False
            if a.next_hop is not None:
                # Harmful: next hop dead, unreachable, or not closer to sink.
                nh = self.nodes.get(a.next_hop)
                harmful = (nh is None or not nh.alive
                           or a.next_hop not in dict(self.adj[a.node_id])
                           or nh.distance >= st.distance)
                if self.cfg.action_space_version >= 2 and nh is not None and not harmful:
                    # Ex-ante risky reroute: lossy link, congested relay
                    # or near-dead relay. Counted separately from the
                    # structural harmful definition so Track F scoring
                    # under v1 is unchanged.
                    if (self._loss_prob(t, a.node_id, a.next_hop) > 0.20
                            or nh.process_queue >= self.cfg.process_queue_limit
                            or nh.batt / max(nh.spec.batt, 1.0) < 0.05):
                        self.risky_actions += 1
                st.next_hop = a.next_hop
            if a.report_tti_ms is not None:
                st.report_tti_ms = a.report_tti_ms
            if a.aggregate is not None:
                st.aggregate = a.aggregate
            if harmful:
                self.harmful_actions += 1
            if self.cfg.protocol_fidelity and a.next_hop is not None:
                self._pf_on_parent_action(t, a.node_id)
            entry = {"t": t, "node": a.node_id, "source": source,
                     "next_hop": a.next_hop, "report_tti_ms": a.report_tti_ms,
                     "aggregate": a.aggregate, "reason": a.reason,
                     "harmful": harmful, "prior": prior}
            self.action_log.append(entry)
            self._snapshots[id(entry)] = entry

    def rollback(self, t, entry):
        """Restore prior state from an action log entry. Scoreable for Track F."""
        st = self.nodes[entry["node"]]
        st.next_hop = entry["prior"]["next_hop"]
        st.report_tti_ms = entry["prior"]["report_tti_ms"]
        st.aggregate = entry["prior"]["aggregate"]
        self.rollbacks += 1
        ok = st.next_hop is not None and self.nodes[st.next_hop].alive
        if ok:
            self.rollback_successes += 1
        self.action_log.append({"t": t, "node": entry["node"], "source": "rollback",
                                "harmful": False, "prior": {}})
        return ok

    # ----- main loop ------------------------------------------------------
    def run(self):
        cfg = self.cfg
        self.policy.reset(self.topo, cfg)
        for nid, st in self.nodes.items():
            if nid == self.sink_id:
                continue
            self._push(cfg.sensor_start + self.rng_traffic.expovariate(1 / cfg.sensor_mean_interval),
                       "sense", nid)
            phase = (st.report_tti_ms / 1000) if cfg.legacy_report_phase_only else 0.0
            self._push(cfg.report_start + phase, "report", nid)
            if not (cfg.protocol_fidelity and cfg.protocol.rpl):
                self._push(cfg.beacon_period, "beacon", nid)
        if not (cfg.protocol_fidelity and cfg.protocol.rpl):
            self._push(cfg.beacon_period, "beacon", self.sink_id)
        self._push(cfg.warmup, "control", None)
        for f in self.faults:
            self._push(f.at, "fault", f)
            if f.duration:
                self._push(f.at + f.duration, "fault_end", f)

        while self.events:
            t, _, kind, payload = heapq.heappop(self.events)
            if t > cfg.sim_time:
                break
            self.now = t
            if kind == "sense":
                st = self.nodes[payload]
                self.sense_attempts += 1
                self.attempt_times.append(t)
                self.attempt_records.append((t, payload))
                if st.alive and st.distance < 10 ** 9 and not st.quarantined:
                    self.generated += 1
                    self._forward(t, Packet(DATA, payload, self.sink_id, t,
                                            SIZES[DATA], cfg.ttl_max), payload)
                self._push(t + self.rng_traffic.expovariate(1 / cfg.sensor_mean_interval),
                           "sense", payload)
            elif kind == "report":
                st = self.nodes[payload]
                if st.alive:
                    self.reports_generated += 1
                if st.alive and st.distance < 10 ** 9 and not st.quarantined:
                    self._forward(t, Packet(REPORT, payload, self.sink_id, t,
                                            SIZES[REPORT], cfg.ttl_max), payload)
                period = cfg.report_period if cfg.legacy_report_phase_only \
                    else st.report_tti_ms / 1000
                self._push(t + period, "report", payload)
            elif kind == "beacon":
                st = self.nodes[payload]
                if st.alive and cfg.protocol_fidelity:
                    self._pf_send_broadcast(
                        t, Packet(BEACON, payload, None, t, SIZES[BEACON], 1),
                        payload)
                elif st.alive:
                    for v, _ in self.adj[payload]:
                        if self.nodes[v].distance > st.distance:
                            self._send_hop(t, Packet(BEACON, payload, v, t,
                                                     SIZES[BEACON], 1), payload, v)
                self._push(t + cfg.beacon_period, "beacon", payload)
            elif kind == "arrival":
                pkt, src, dst = payload
                self.nodes[src].queue = max(0, self.nodes[src].queue - 1)
                st = self.nodes[dst]
                if not st.alive:
                    self.dropped += 1
                    continue
                if self.rng_channel.random() < self._loss_prob(t, src, dst):
                    if (self.cfg.action_space_version >= 2
                            and pkt.kind in (DATA, REPORT)
                            and pkt.retries < self.cfg.max_retries
                            and self.nodes[src].alive):
                        pkt.retries += 1
                        self.retransmissions += 1
                        backoff = self.cfg.retry_backoff_s * (2 ** (pkt.retries - 1))
                        self._push(t + backoff, "retry", (pkt, src, dst))
                    else:
                        self.dropped += 1
                        self.link_drops += 1
                        st.drops += 1
                    continue
                self._charge_rx(st, pkt.size)
                st.rx_packets += 1
                st.rx_bytes += pkt.size
                if (self.cfg.action_space_version >= 2
                        and pkt.kind in (DATA, REPORT)):
                    # Relay processing queue: finite waiting room and
                    # serial service, so funnelled traffic and fast
                    # reporting congest, queue and drop. Beacons bypass
                    # it, matching their separate control-plane role.
                    if st.process_queue >= self.cfg.process_queue_limit:
                        self.dropped += 1
                        self.queue_drops += 1
                        st.drops += 1
                        continue
                    service = (self.cfg.process_service_s
                               + self.cfg.process_service_per_byte_s * pkt.size)
                    start = max(t, st.process_busy_until)
                    st.process_busy_until = start + service
                    st.process_queue += 1
                    st.max_process_queue = max(st.max_process_queue,
                                               st.process_queue)
                    self.process_delay_s.append(start + service - t)
                    self._push(start + service, "process_done", (pkt, dst))
                    continue
                if pkt.kind == BEACON:
                    # Legacy rxBeacon also sends an acked beacon back. That
                    # doubles beacon RX energy and overshoots archived EC/TX
                    # by a wide margin, so it is omitted in the skeleton and
                    # flagged as a validation discrepancy in REPORT.md.
                    if st.distance > self.nodes[src].distance + 1:
                        st.distance = self.nodes[src].distance + 1
                        st.next_hop = src
                        st.active = True
                elif dst == self.sink_id:
                    self._deliver(t, pkt)
                else:
                    self._forward(t, pkt, dst)
            elif kind == "retry":
                pkt, src, dst = payload
                if self.nodes[src].alive:
                    self._send_hop(t, pkt, src, dst)
            elif kind == "agg_flush":
                st = self.nodes[payload]
                if st.agg_flush_at is not None and t >= st.agg_flush_at - 1e-9:
                    self._flush_aggregation(t, payload)
            elif kind == "process_done":
                pkt, dst = payload
                st = self.nodes[dst]
                st.process_queue = max(0, st.process_queue - 1)
                if not st.alive:
                    self.dropped += 1
                elif dst == self.sink_id:
                    self._deliver(t, pkt)
                else:
                    self._forward(t, pkt, dst)
            elif kind == "pf_cca":
                self._pf_cca(t, payload)
            elif kind == "pf_frame_end":
                self._pf_frame_end(t, payload[0], payload[1])
            elif kind == "pf_ack_end":
                self._pf_ack_end(t, payload[0], payload[1])
            elif kind == "pf_ack_timeout":
                self._pf_retry_or_fail(t, payload)
            elif kind == "pf_broadcast_rx":
                self._pf_broadcast_rx(t, payload[0], payload[1],
                                      payload[2], payload[3])
            elif kind == "pf_broadcast_done":
                self._pf_release_mac(t, payload)
            elif kind == "pf_trickle_tx":
                self._pf_trickle_tx(t, payload[0], payload[1])
            elif kind == "pf_trickle_end":
                self._pf_trickle_end(t, payload[0], payload[1])
            elif kind == "pf_dao_send":
                self._pf_dao_send(t, payload)
            elif kind == "pf_repair_decide":
                self._pf_repair_decide(t, payload[0], payload[1])
            elif kind == "pf_of_controller":
                self._pf_controller_respond(t, payload)
            elif kind == "pf_of_timeout":
                self._pf_of_timeout(t, payload)
            elif kind == "pf_of_response_send":
                resp, nxt = payload
                self._pf_send_hop(t, resp, self.sink_id, nxt)
            elif kind == "pf_of_install_direct":
                self._pf_flow_mod_installed(t, payload)
            elif kind == "control":
                # Sample controller-state age for every mote, so freshness
                # is a time average, not an end-of-run phase artefact.
                for nid in self.nodes:
                    if nid != self.sink_id:
                        _age = t - self.last_report_gen.get(nid, 0.0)
                        self.state_age_samples.append(_age)
                        if self.nodes[nid].distance < 10 ** 9:
                            self.state_age_reachable_samples.append(_age)
                self._charge_drain(t)
                if cfg.protocol_fidelity:
                    self._pf_baseline_charge(t)
                    self._pf_parent_check(t)
                if not (cfg.protocol_fidelity and cfg.protocol.rpl):
                    # Under RPL, rank/distance come from DIOs, not BFS.
                    self.refresh_distances()
                _tel = (self._telemetry(t)
                        if getattr(self.policy, "needs_telemetry", True) else {})
                if getattr(self.policy, "acts_during_controller_failure", False):
                    self.apply_actions(t, self.policy.act(t, _tel))
                elif not self._controller_down(t):
                    self.apply_actions(t, self.policy.act(t, _tel))
                self._push(t + self.control_period, "control", None)
            elif kind in ("fault", "fault_end"):
                f = payload
                self.fault_log.append({"t": t, "kind": f.kind, "target": f.target,
                                        "phase": kind})
                if f.kind == "dead_node" and f.target in self.nodes:
                    self.nodes[f.target].alive = (kind == "fault_end")
                    if cfg.protocol_fidelity and cfg.protocol.rpl:
                        if kind == "fault":
                            # Parent repair via DIS/DIO, not recompute.
                            self._pf_on_dead_node(t, f.target)
                        else:
                            self._pf_trickle_reset(t, f.target)
                    elif self.cfg.auto_recompute_on_fault:
                        self._recompute_routes()
                elif f.kind == "controller_failure" and kind == "fault" and f.params.get("stale_state"):
                    # Restart with stale state: flows cleared, some routes wrong.
                    for nid in f.params.get("node_ids", []):
                        if nid in self.nodes:
                            self.nodes[nid].flow_installed = False
                            self.nodes[nid].next_hop = nid
                elif f.kind == "controller_partition":
                    for nid in f.params.get("node_ids", []):
                        if nid in self.nodes:
                            self.nodes[nid].controller_partitioned = (kind == "fault")
                            if kind == "fault":
                                self.nodes[nid].flow_installed = False
                elif f.kind == "energy_hotspot" and f.target in self.nodes:
                    st = self.nodes[f.target]
                    self._charge_drain(t)
                    st.drain_mc_per_s = f.magnitude if kind == "fault" else 0.0
                    st.last_drain_t = t
                elif f.kind == "rule_corruption" and kind == "fault":
                    for nid in f.params.get("node_ids", []):
                        if nid not in self.nodes:
                            continue
                        mode = f.params.get("mode", "blackhole")
                        if mode == "blackhole":
                            self.nodes[nid].next_hop = None
                        elif mode == "self_loop":
                            self.nodes[nid].next_hop = nid
                        elif mode == "far_hop":
                            far = [v for v, _ in self.adj[nid]
                                   if self.nodes[v].distance >= self.nodes[nid].distance]
                            self.nodes[nid].next_hop = far[0] if far else nid
                        self.nodes[nid].flow_installed = True
                elif f.kind == "faulty_telemetry" and kind == "fault" and f.params.get("mode") == "stale":
                    # Freeze a clean snapshot, then report it as current.
                    clean = {}
                    for nid, st in self.nodes.items():
                        clean[nid] = {"alive": st.alive, "batt": st.batt,
                                      "batt_frac": st.batt / st.spec.batt,
                                      "next_hop": st.next_hop,
                                      "distance": st.distance}
                    self._frozen_telemetry = clean
        return self._result()

    def _result(self):
        cfg = self.cfg
        self._charge_drain(cfg.sim_time)
        motes = [st for nid, st in self.nodes.items() if nid != self.sink_id]
        if cfg.protocol_fidelity:
            # Radio-state energy already charged; settle the baseline.
            # Legacy keep-alive is not added (would double count).
            self._pf_baseline_charge(cfg.sim_time)
        else:
            for st in motes:  # keep-alive over the whole run, at the end
                st.batt = max(0.0, st.batt - cfg.keep_alive_mc_per_s * cfg.sim_time)
        delays = [d for d, _ in self.delivered]
        thr = [x for _, x in self.delivered]
        ec = [(st.spec.batt - st.batt) / cfg.sim_time for st in motes]
        _ages = self.state_age_samples or [
            cfg.sim_time - self.last_report_gen.get(nid, 0.0)
            for nid, st in self.nodes.items() if nid != self.sink_id]
        _age_mean = statistics.mean(_ages) if _ages else 0.0
        _age_max = max(_ages) if _ages else 0.0
        _age_p95 = sorted(_ages)[int(0.95 * (len(_ages) - 1))] if _ages else 0.0
        _stale_frac = (sum(1 for a in _ages if a > cfg.stale_threshold_s)
                       / len(_ages) if _ages else 0.0)
        metrics = {
            "n_motes": len(motes),
            "generated": self.generated,
            "delivered": len(self.delivered),
            "pdr": len(self.delivered) / self.generated if self.generated else 0.0,
            "dropped": self.dropped,
            "mean_delay_ms": statistics.mean(delays) if delays else None,
            "p95_delay_ms": sorted(delays)[int(0.95 * (len(delays) - 1))] if delays else None,
            "mean_throughput_kbps": statistics.mean(thr) if thr else None,
            "mean_batt_mc": statistics.mean(st.batt for st in motes),
            "min_batt_mc": min(st.batt for st in motes),
            "mean_ec_mc_per_s": statistics.mean(ec),
            "ec_var": statistics.pvariance(ec),
            "mean_tx_packets": statistics.mean(st.tx_packets for st in motes),
            "mean_rx_packets": statistics.mean(st.rx_packets for st in motes),
            "ctrl_in_packets": self.ctrl_in,
            "ctrl_out_packets": self.ctrl_out,
            "mean_report_tti_ms": statistics.mean(st.report_tti_ms for st in motes),
            "dead_nodes": sum(1 for st in motes if not st.alive or st.batt <= 0),
            "unreachable_nodes": sum(1 for st in motes if st.distance >= 10 ** 9),
            "sense_attempts": self.sense_attempts,
            "delivery_coverage": len(self.delivered) / self.sense_attempts if self.sense_attempts else 0.0,
            "reports_generated": self.reports_generated,
            "reports_delivered": self.reports_delivered,
            "total_energy_mc": sum(st.spec.batt - st.batt for st in motes),
            "ctrl_total_packets": self.ctrl_in + self.ctrl_out,
            "orphaned_live_nodes": sum(1 for nid, st in self.nodes.items()
                                       if nid != self.sink_id and st.alive
                                       and not self._has_path_to_sink(nid)),
            "action_space_version": self.cfg.action_space_version,
            "reports_suppressed": self.reports_suppressed,
            "aggregate_packets": self.aggregate_packets,
            "reports_sources_delivered": self.reports_sources_delivered,
            "mean_aggregation_delay_s": (statistics.mean(self.aggregation_delay_s)
                                         if self.aggregation_delay_s else 0.0),
            "mean_report_age_at_delivery_s": (
                statistics.mean(self.report_age_at_delivery_s)
                if self.report_age_at_delivery_s else None),
            "mean_controller_state_age_s": _age_mean,
            "mean_controller_state_age_reachable_s": (
                statistics.mean(self.state_age_reachable_samples)
                if self.state_age_reachable_samples else _age_mean),
            "p95_controller_state_age_s": _age_p95,
            "max_controller_state_age_s": _age_max,
            "stale_state_fraction": _stale_frac,
            "queue_drops": self.queue_drops,
            "link_drops": self.link_drops,
            "retransmissions": self.retransmissions,
            "mean_process_delay_ms": (1000 * statistics.mean(self.process_delay_s)
                                      if self.process_delay_s else 0.0),
            "max_process_queue": max((st.max_process_queue for st in motes),
                                     default=0),
            "risky_actions": self.risky_actions,
            "harmful_actions": self.harmful_actions,
            "actions": len(self.action_log),
            "rollbacks": self.rollbacks,
            "rollback_successes": self.rollback_successes,
        }
        if cfg.protocol_fidelity:
            metrics.update(self._pf_metrics())
        return RunResult(metrics=metrics, action_log=self.action_log,
                         fault_log=self.fault_log, seed=cfg.seed,
                         policy=self.policy.name,
                         reporting_semantics=cfg.reporting_semantics)

    def _has_path_to_sink(self, nid, seen=None):
        seen = seen or set()
        cur = nid
        while cur is not None and cur not in seen:
            if cur == self.sink_id:
                return True
            seen.add(cur)
            st = self.nodes.get(cur)
            if st is None or not st.alive or st.quarantined:
                return False
            cur = st.next_hop
        return False
