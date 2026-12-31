"""SDN-WISE style sensor node (data plane) for the discrete-event simulator.

Each node runs:
  * neighbour discovery with periodic BEACONs (hop-count gradient to the sinks),
  * a *control channel* on the beacon tree: REPORT / REQUEST / AGGR packets are
    forwarded to the parent towards the sink, the sink relays them to the
    controller over an out-of-band link,
  * source-routed downstream control (CONFIG, OPEN_PATH) from the controller,
  * a flow table that governs DATA forwarding; a table miss buffers the packet
    and sends a REQUEST to the controller (reactive flow setup),
  * optional report aggregation (enabled per node by the controller).

All packets are the real SDN-WISE byte formats from :mod:`ssdwsn.openflow`, so
packet sizes, overhead and airtime are exact.
"""

import math
from collections import deque

from ssdwsn.data.addr import Addr
from ssdwsn.openflow.action import Action
from ssdwsn.openflow.entry import Entry
from ssdwsn.openflow.packet import (AggrPacket, BeaconPacket, ConfigPacket, ConfigProperty,
                                    DataPacket, OpenPathPacket, Packet, ReportPacket,
                                    RequestPacket, ResponsePacket)
from ssdwsn.openflow.window import Window
from ssdwsn.openflow.action import ForwardUnicastAction
from ssdwsn.sim.channel import BROADCAST
from ssdwsn.sim.energy import LISTEN, OFF, EnergyModel
from ssdwsn.sim.flowtable import FlowTable
from ssdwsn.sim.mac import LplMac, Mac
from ssdwsn.util.constants import Constants as ct

NO_ROUTE = 255
UPSTREAM_TYPES = (ct.REPORT, ct.REQUEST, ct.AGGR)
AGGR_CAPACITY = ct.DFLT_PAYLOAD_LEN - ct.AGGR_HDR_LEN
#: largest PSDU of IEEE 802.15.4 (aMaxPHYPacketSize): MAC header + SDN-WISE packet + FCS
MAX_PSDU_BYTES = 127


def rssi_to_byte(dbm):
    """SSDWSN RSSI encoding: [-100, 0] dBm -> [RSSI_MIN, RSSI_MAX]."""
    dbm = min(0.0, max(-100.0, dbm))
    return int(round(ct.RSSI_MIN + (dbm + 100.0) / 100.0 * (ct.RSSI_MAX - ct.RSSI_MIN)))


def byte_to_rssi(b):
    return (b - ct.RSSI_MIN) / float(ct.RSSI_MAX - ct.RSSI_MIN) * 100.0 - 100.0


def dst_rule(dst_addr, next_hop_addr, idle_s):
    """Entry: IF (P.DST == dst) {FORWARD_U next_hop}."""
    e = Entry()
    e.addWindow(Window().setOperator(ct.EQUAL).setSize(ct.W_SIZE_1)
                .setLhsOperandType(ct.PACKET).setLhs(ct.DST_INDEX)
                .setRhsOperandType(ct.CONST).setRhs(dst_addr.intValue()))
    e.addAction(ForwardUnicastAction(nxtHop=next_hop_addr))
    set_idle(e, idle_s)
    return e


def _aggregate_entries(ap):
    """Number of reports in an AGGR packet (entries are [length][source + report payload])."""
    payload = bytes(ap.getAggrPayload())
    i = n = 0
    while i < len(payload):
        i += 1 + payload[i]
        n += 1
    return n


def set_idle(entry, idle_s):
    if not idle_s:
        entry.getStats().setPermanent()
    else:
        entry.getStats().setIdle(int(min(254, max(1, round(idle_s)))))
    return entry


def idle_of(entry):
    st = entry.getStats()
    return 0 if st.isPermanent() else st.getIdle()


class Neighbor:
    __slots__ = ("idx", "addr", "rssi", "last_heard", "hops", "sink", "energy_mj", "beacons", "failures")

    def __init__(self, idx, addr):
        self.idx = idx
        self.addr = addr
        self.rssi = None
        self.last_heard = 0.0
        self.hops = NO_ROUTE
        self.sink = None
        self.energy_mj = 0
        self.beacons = 0
        self.failures = 0


class _Report:
    """Light-weight object accepted by ReportPacket.setNeighbors()."""

    def __init__(self, addr, rssi_byte):
        self._a = addr
        self._r = rssi_byte

    def getAddr(self):
        return self._a

    def getRssi(self):
        return self._r


class SimNode:
    """SDN-WISE data plane: hop-count beacon tree, reports, flow table, reactive flow set-up.

    Registered as ``sdn-wise``. Subclass it and register the subclass with :func:`register_node` to
    evaluate a node-side proposal (parent selection, aggregation, link
    estimation, ...). Class attributes are the parameters that a scenario's
    ``node_params`` can set.
    """

    def __init__(self, network, idx, position, is_sink, initial_energy_j):
        cfg = network.cfg
        self.net = network
        self.cfg = cfg
        self.p = cfg.protocol
        self.sim = network.sim
        self.metrics = network.metrics
        self.idx = idx
        self.addr = network.addr_of(idx)
        self.position = position
        self.is_sink = is_sink
        self.alive = True
        lpl = cfg.mac.duty_cycle == "lpl"
        self.energy = EnergyModel(cfg.energy, initial_energy_j, mains=is_sink, duty_cycled_mac=lpl)
        self.epoch = 0
        self.request_id = 0
        self.rng = self.sim.rng("node:%d" % idx)
        self.parent_changes = 0
        #: data packets of other nodes this node has handled (forwarded or dropped)
        self.forwarded = 0
        self._reset_state()

    def _reset_state(self):
        """Volatile state (lost on a reboot): MAC, flow table, neighbours, timers."""
        cfg = self.cfg
        mac_cls = LplMac if cfg.mac.duty_cycle == "lpl" else Mac
        self.radio_on = True
        self.mac = mac_cls(self, self.sim, self.net.channel, cfg.mac, cfg.radio, self.metrics)
        self.flow_table = FlowTable(self.p.flow_table_size, getattr(self.p, "flow_table_eviction", "none"),
                                    getattr(self.p, "rule_hard_timeout", 0.0))
        self.status = bytearray(256)
        self.neighbors = {}
        self.hops = 0 if self.is_sink else NO_ROUTE
        self.parent = None
        self.sink = self.idx if self.is_sink else None
        self.report_interval = self.p.report_interval
        self.beacon_interval = self.p.beacon_interval
        self.is_aggregator = False
        self._aggr = []
        self._aggr_timer = None
        self.pending = {}
        self.last_request = {}
        if self.static_parent and getattr(self, "_static_route", None):
            self.parent, self.hops, self.sink = self._static_route

    # ------------------------------------------------------------------
    # life cycle
    # ------------------------------------------------------------------
    def start(self):
        p = self.p
        if p.timer_phase == "sync":
            b0 = p.beacon_start if p.beacon_start is not None else 0.0
            r0 = p.report_start if p.report_start is not None else self.beacon_interval
        else:
            if p.beacon_start is None:
                b0 = self.rng.uniform(0, 0.5 if self.is_sink else self.beacon_interval)
            else:
                b0 = p.beacon_start + self.rng.uniform(0, self.beacon_interval)
            if p.report_start is None:
                r0 = self.rng.uniform(0.5, 1.0) * self.report_interval + self.beacon_interval
            else:
                r0 = p.report_start + self.rng.uniform(0, self.report_interval)
        e = self.epoch
        self.sim.schedule(b0, self._beacon_timer, e)
        if not self.is_sink:
            self.sim.schedule(r0, self._report_timer, e)
        self.sim.schedule(self.beacon_interval, self._maintenance_timer, e)
        self.mac.start()

    def _jitter(self, t):
        j = self.p.jitter
        return t * (1.0 + self.rng.uniform(-j, j)) if j else t

    def consume_check(self):
        """Called before any transmission: die if the battery is empty."""
        if self.energy.depleted(self.sim.now):
            self.die()
            return False
        return True

    def check_energy(self):
        if self.alive and self.energy.depleted(self.sim.now):
            self.die()

    def die(self):
        if not self.alive:
            return
        self.alive = False
        now = self.sim.now
        self.energy.set_state(OFF, now)
        for frame in self.mac.flush():
            self._account_lost(frame, "node_dead")
        for q in self.pending.values():
            for _, uid, _ in q:
                self.metrics.on_drop(uid, "node_dead", self.idx)
        self.pending.clear()
        self.net.channel.node_died(self.idx)
        self.metrics.on_death(self.idx)
        self.net.on_node_death(self)

    def fail(self, reason="node_failed"):
        """Crash (hardware/software fault): the node stops and loses its RAM
        (flow table, neighbours, queues) but keeps its battery. ``recover()``
        reboots it. Not counted as an energy death."""
        if not self.alive:
            return False
        self.alive = False
        self.failed = True
        self.epoch += 1
        now = self.sim.now
        self.energy.set_state(OFF, now)
        for frame in self.mac.flush():
            self._account_lost(frame, reason)
        for q in self.pending.values():
            for _, uid, _ in q:
                self.metrics.on_drop(uid, reason, self.idx)
        self.pending.clear()
        self._aggr = []
        self.net.channel.node_died(self.idx)
        self.metrics.event("node_failed")
        return True

    def recover(self):
        """Reboot a failed node (cold start: it rediscovers its neighbours)."""
        if self.alive or not self.failed or self.energy.depleted(self.sim.now):
            return False
        self.failed = False
        self.alive = True
        self.energy.set_state(LISTEN, self.sim.now)
        self._reset_state()
        self.start()
        self.metrics.event("node_recovered")
        return True

    def _attack_drops(self, is_data):
        """Misbehaviour of a compromised forwarder (events: attack)."""
        a = self.attack
        if not is_data and not a.get("control", False):
            return False
        prob = 1.0 if a["type"] in ("blackhole", "sinkhole") else float(a.get("drop_probability", 0.5))
        if prob >= 1.0:
            return True
        if self._attack_rng is None:
            self._attack_rng = self.sim.rng("attack:%d" % self.idx)
        return self._attack_rng.random() < prob

    # ------------------------------------------------------------------
    # timers
    # ------------------------------------------------------------------
    def _beacon_timer(self, epoch=0):
        if not self.alive or epoch != self.epoch:
            return
        fanout = self.p.beacon_mode == "fanout"
        if self.is_sink or self.parent is not None:
            sink_addr = self.net.addr_of(self.sink)
        elif fanout:
            # not yet attached: broadcast a hello so neighbours learn about us
            sink_addr = Addr(ct.BROADCAST_ADDR)
        else:
            sink_addr = None
        if sink_addr is not None:
            dist = min(self.hops, NO_ROUTE)
            if self.attack is not None and self.attack["type"] == "sinkhole" and self.parent is not None:
                dist = 0            # lie: "I am a sink"
            b = BeaconPacket(net=self.p.net_id, src=self.addr, dst=sink_addr, distance=dist,
                             battery=self._energy_field(), pos=self._pos_field(), intfType=0,
                             sensorType=0, port=self.idx & 0xFFFF)
            b.setTS(self.sim.now)
            targets = None
            if fanout and self.parent is not None or fanout and self.is_sink:
                targets = [k for k, n in self.neighbors.items() if n.hops >= self.hops or n.hops >= NO_ROUTE - 1]
            if targets:
                for k in targets:
                    self._mac_send(BeaconPacket(bytearray(b.toByteArray())), k, None)
            else:
                b.setNxh(Addr(ct.BROADCAST_ADDR))
                self._mac_send(b, BROADCAST, None)
        self.sim.schedule(self._jitter(self.beacon_interval), self._beacon_timer, epoch)

    def _report_timer(self, epoch=0):
        if not self.alive or epoch != self.epoch:
            return
        self.metrics.on_report_generated()
        if self.parent is not None:
            rp = self.make_report()
            if self.is_aggregator:
                self._aggregate(rp)
            else:
                self.send_up(rp)
        self.sim.schedule(self._jitter(self.report_interval), self._report_timer, epoch)

    def _maintenance_timer(self, epoch=0):
        if not self.alive or epoch != self.epoch:
            return
        now = self.sim.now
        timeout = self.p.neighbor_timeout_beacons * max(self.beacon_interval, self.p.beacon_interval)
        stale = [k for k, n in self.neighbors.items() if now - n.last_heard > timeout]
        for k in stale:
            del self.neighbors[k]
        if stale:
            self._select_parent()
        self.flow_table.expire(now)
        self.sim.schedule(self.beacon_interval, self._maintenance_timer, epoch)

    # ------------------------------------------------------------------
    # packet construction helpers
    # ------------------------------------------------------------------
    def _energy_field(self):
        r = self.energy.residual(self.sim.now)
        return 0xFFFFFFFF if math.isinf(r) else int(min(0xFFFFFFFE, r * 1000.0))  # mJ

    def _pos_field(self):
        return (int(max(0, min(65535, round(self.position[0])))),
                int(max(0, min(65535, round(self.position[1])))))

    def make_report(self):
        sink_addr = self.net.addr_of(self.sink)
        rp = ReportPacket(net=self.p.net_id, src=self.addr, dst=sink_addr, distance=min(self.hops, NO_ROUTE),
                          battery=self._energy_field(), pos=self._pos_field(), intfType=0, sensorType=0,
                          port=self.idx & 0xFFFF)
        thr = self.p.rssi_threshold_dbm
        best = sorted((n for n in self.neighbors.values() if n.rssi is not None and n.rssi >= thr),
                      key=lambda n: -n.rssi)[:int(ct.MAX_NEIG)]
        rp.setNeighbors({n.idx: _Report(n.addr, rssi_to_byte(n.rssi)) for n in best})
        rp.setTS(self.sim.now)
        return rp

    # ------------------------------------------------------------------
    # transmission
    # ------------------------------------------------------------------
    def _mac_send(self, packet, dst_idx, uid):
        if not self.alive:
            return False
        if dst_idx != BROADCAST:
            packet.setNxh(self.net.addr_of(dst_idx))
        packet.setPrh(self.addr)
        if packet.getLen() + self.cfg.radio.mac_overhead_bytes > MAX_PSDU_BYTES:
            # an 802.15.4 radio cannot send a frame this long (SDN-WISE has no fragmentation)
            if uid is not None:
                self.metrics.on_drop(uid, "frame_too_long", self.idx)
            else:
                self.metrics.on_control_drop("frame_too_long")
            return False
        ok = self.mac.send(packet, dst_idx, {"uid": uid, "type": packet.getType()})
        if not ok:
            if uid is not None:
                self.metrics.on_drop(uid, "queue_overflow", self.idx)
            else:
                self.metrics.on_control_drop("queue_overflow")
        return ok

    def forward(self, packet, next_idx, uid=None):
        packet.decrementTtl()
        if packet.getTtl() == 0:
            if uid is not None:
                self.metrics.on_drop(uid, "ttl_expired", self.idx)
            else:
                self.metrics.on_control_drop("ttl_expired")
            return False
        return self._mac_send(packet, next_idx, uid)

    def send_up(self, packet):
        """Control channel towards the sink/controller (REPORT, REQUEST, AGGR)."""
        if self.is_sink:
            self.net.to_controller(packet, self.idx)
            return True
        if self.parent is None:
            self.metrics.on_control_drop("no_parent")
            return False
        packet.setDst(self.net.addr_of(self.sink))
        return self.forward(packet, self.parent)

    def on_mac_sent(self, frame, ok, reason):
        if ok:
            n = self.neighbors.get(frame.dst)
            if n is not None:
                n.failures = 0
            return
        self.metrics.on_mac_failure(frame, reason)
        self._account_lost(frame, reason)
        if reason == "retries_exceeded":
            n = self.neighbors.get(frame.dst)
            if n is not None:
                n.failures += 1
                if n.failures >= 3:
                    # link considered broken until the next beacon from it
                    del self.neighbors[frame.dst]
                    if frame.dst == self.parent:
                        self._select_parent()

    def _account_lost(self, frame, reason):
        if frame.kind != "data":
            return
        uid = frame.meta.get("uid")
        if uid is not None:
            self.metrics.on_drop(uid, reason, self.idx)
        elif frame.dst != BROADCAST:
            self.metrics.on_control_drop(reason)

    # ------------------------------------------------------------------
    # reception
    # ------------------------------------------------------------------
    #: set True in a subclass/instance to receive frames addressed to other
    #: nodes in on_overhear() (e.g. for passive link estimation proposals)
    overhears = False
    #: False while the radio sleeps (duty-cycled MAC): no reception is possible
    radio_on = True
    #: True when the parent is fixed (protocol.static_routes)
    static_parent = False
    #: crashed by a scenario event (see fail/recover)
    failed = False
    #: misbehaviour installed by a scenario "attack" event:
    #: {"type": blackhole | selective_forwarding | sinkhole, "drop_probability": p, "control": bool}
    attack = None
    _attack_rng = None

    def on_overhear(self, frame, rssi):
        pass

    def on_mac_receive(self, raw_packet, src_idx, rssi, frame):
        if not self.alive:
            return
        data = bytes(raw_packet.toByteArray())
        ptype = data[ct.TYP_INDEX]
        if data[ct.NET_INDEX] & 0x7F != self.p.net_id:
            return
        if ptype == ct.BEACON:
            self._rx_beacon(BeaconPacket(bytearray(data)), src_idx, rssi)
            return
        if ptype == ct.DATA:
            p = DataPacket(bytearray(data))
            self.route_data(p, self._uid(p))
        elif ptype in UPSTREAM_TYPES:
            self._rx_upstream(data, ptype)
        elif ptype == ct.CONFIG:
            self._rx_config(ConfigPacket(bytearray(data)))
        elif ptype == ct.OPEN_PATH:
            self._rx_open_path(OpenPathPacket(bytearray(data)))
        elif ptype == ct.RESPONSE:
            p = ResponsePacket(bytearray(data))
            if p.getDst() == self.addr:
                self.install(p.getRule())
            else:
                self.route_data(p, None)

    @staticmethod
    def _uid(packet):
        pl = packet.getPayload()
        return int.from_bytes(pl[0:4], "big") if len(pl) >= 4 else None

    # -- neighbour discovery -------------------------------------------
    def _rx_beacon(self, b, src_idx, rssi):
        now = self.sim.now
        n = self.neighbors.get(src_idx)
        if n is None:
            n = Neighbor(src_idx, b.getSrc())
            self.neighbors[src_idx] = n
        a = self.p.rssi_ewma_alpha
        n.rssi = rssi if n.rssi is None else (1 - a) * n.rssi + a * rssi
        n.last_heard = now
        n.hops = b.getDistance()
        n.sink = self.net.idx_of(b.getDst())
        n.energy_mj = b.getBattery()
        n.beacons += 1
        n.failures = 0
        if not self.is_sink:
            self._select_parent()

    def _select_parent(self):
        """Hop-count gradient with hysteresis.

        Only neighbours strictly closer to a sink than this node are eligible; the
        current parent is kept unless a strictly shorter path appears.  A parent
        whose advertised distance grows to >= ours is dropped, which breaks
        transient routing loops instead of counting to infinity.
        """
        if self.is_sink or self.static_parent:
            return
        thr = self.p.rssi_threshold_dbm
        limit = self.hops if self.hops < NO_ROUTE else NO_ROUTE - 1

        def usable(n):
            return (n.rssi is not None and n.rssi >= thr and n.sink is not None
                    and n.hops < NO_ROUTE - 1 and n.hops < limit)

        cur = self.neighbors.get(self.parent) if self.parent is not None else None
        if cur is not None and not usable(cur):
            cur = None
        best = min((n for n in self.neighbors.values() if usable(n)),
                   key=lambda n: (n.hops, -n.rssi), default=None)
        if cur is not None and best is not None and best.hops >= cur.hops:
            best = cur
        old = self.parent
        if best is None:
            self.parent = None
            self.hops = NO_ROUTE
        else:
            self.parent = best.idx
            self.hops = best.hops + 1
            self.sink = best.sink
        if old != self.parent:
            self.parent_changes += 1

    # -- data plane --------------------------------------------------------
    def generate(self, dst_idx, uid, payload_bytes):
        """Application layer: create a DATA packet towards ``dst_idx``."""
        if dst_idx is None:
            dst_idx = self.sink
        payload = uid.to_bytes(4, "big") + bytes(max(0, payload_bytes - 4))
        dst_addr = self.net.addr_of(dst_idx) if dst_idx is not None else Addr(ct.BROADCAST_ADDR)
        p = DataPacket(net=self.p.net_id, src=self.addr, dst=dst_addr, payload=bytearray(payload))
        p.setTtl(self.p.ttl)
        p.setTS(self.sim.now)
        self.metrics.on_generated(uid, self.idx, dst_idx)
        if dst_idx is None:
            self.metrics.on_drop(uid, "no_route", self.idx)
            return
        self.route_data(p, uid)

    def route_data(self, p, uid):
        if p.getDst() == self.addr:
            if p.getType() == ct.DATA:
                self.metrics.on_delivered(uid, self.p.ttl - p.getTtl(), max(0, p.getPayloadSize()))
                if self.is_sink:
                    self.net.sink_data[self.idx] += 1     # what the application behind the sink sees
            return
        if p.getSrc() != self.addr and p.getType() == ct.DATA:
            self.forwarded += 1
        if self.attack is not None and p.getSrc() != self.addr and self._attack_drops(p.getType() == ct.DATA):
            self.metrics.on_drop(uid, "attack", self.idx)
            self.metrics.event("attack_drop")
            return
        rule = self.flow_table.lookup(p.toIntArray(), self.status, self.sim.now)
        if rule is not None:
            self._apply(rule, p, uid)
            return
        dst_idx = self.net.idx_of(p.getDst())
        if (self.p.default_route_to_sink and self.parent is not None and dst_idx is not None
                and self.net.nodes[dst_idx].is_sink):
            self.forward(p, self.parent, uid)
            return
        self._table_miss(p, uid)

    def _apply(self, rule, p, uid):
        for action in rule.entry.getActions():
            t = action.getType()
            if t == Action.FORWARD_U.value:
                nh = self.net.idx_of(action.getNextHop())
                if nh is None or nh == self.idx:
                    self.metrics.on_drop(uid, "invalid_next_hop", self.idx)
                    return
                self.forward(p, nh, uid)
                return
            if t == Action.FORWARD_B.value:
                self.forward(p, BROADCAST, uid)
                return
            if t == Action.DROP.value:
                self.metrics.on_drop(uid, "rule_drop", self.idx)
                return
            if t == Action.ASK.value:
                self._table_miss(p, uid)
                return
            if t == Action.SET.value:
                self._set_action(action, p)
            if t == Action.MATCH.value:
                self.route_data(p, uid)
                return

    def _set_action(self, action, p):
        from ssdwsn.sim.flowtable import operand
        data = p.toIntArray()
        lhs = operand(data, self.status, ct.W_SIZE_0, action.getLhsOperandType(), action.getLhs())
        rhs = operand(data, self.status, ct.W_SIZE_0, action.getRhsOperandType(), action.getRhs())
        ops = {ct.ADD: lambda a, b: a + b, ct.SUB: lambda a, b: a - b, ct.MUL: lambda a, b: a * b,
               ct.DIV: lambda a, b: a // b if b else 0, ct.MOD: lambda a, b: a % b if b else 0,
               ct.AND: lambda a, b: a & b, ct.OR: lambda a, b: a | b, ct.XOR: lambda a, b: a ^ b}
        res = ops.get(action.getOperator(), lambda a, b: a)(lhs, rhs) & 0xFF
        if action.getResLocation() == ct.PACKET:
            if action.getRes() < len(p.data):
                p.data[action.getRes()] = res
        else:
            self.status[action.getRes() % len(self.status)] = res

    def _table_miss(self, p, uid):
        now = self.sim.now
        key = p.getDst().intValue()
        q = self.pending.setdefault(key, deque())
        if len(q) >= self.p.pending_buffer_size:
            self.metrics.on_drop(uid, "pending_full", self.idx)
            return
        q.append((p, uid, now))
        self.sim.schedule(self.p.pending_timeout, self._pending_timeout, key)
        if now - self.last_request.get(key, -math.inf) >= self.p.request_holdoff:
            self.last_request[key] = now
            self._send_request(p)

    def _send_request(self, p):
        if self.parent is None and not self.is_sink:
            return
        self.request_id = (self.request_id + 1) % 256
        sink_addr = self.net.addr_of(self.sink)
        for rq in RequestPacket.createReqPacket(self.p.net_id, self.addr, sink_addr, self.request_id,
                                                bytearray(p.toByteArray())):
            rq.setTS(self.sim.now)
            self.metrics.event("request_sent")
            self.send_up(rq)

    def _pending_timeout(self, key):
        q = self.pending.get(key)
        if not q:
            return
        now = self.sim.now
        while q and now - q[0][2] >= self.p.pending_timeout - 1e-9:
            _, uid, _ = q.popleft()
            self.metrics.on_drop(uid, "no_rule" if (self.parent is not None or self.is_sink) else "no_route", self.idx)
        if not q:
            del self.pending[key]

    def _flush_pending(self):
        for key in list(self.pending):
            q = self.pending[key]
            if not q:
                del self.pending[key]
                continue
            if self.flow_table.lookup(q[0][0].toIntArray(), self.status, self.sim.now) is None:
                continue
            del self.pending[key]
            for p, uid, _ in q:
                self.route_data(p, uid)

    def install(self, entry):
        res = self.flow_table.insert(entry, self.sim.now, idle_of(entry))
        if res == "full":
            self.metrics.event("table_full")
        else:
            self.metrics.event("rule_installed")
            self._flush_pending()
        return res

    # -- control channel -----------------------------------------------------
    def _rx_upstream(self, data, ptype):
        if self.is_sink:
            pk = Packet(bytearray(data))
            if ptype == ct.REPORT:
                self.metrics.on_report_delivered(self.sim.now - pk.getTS())
            elif ptype == ct.AGGR:
                self.metrics.on_aggregate_delivered(_aggregate_entries(AggrPacket(bytearray(data))),
                                                    self.sim.now - pk.getTS())
            self.net.to_controller(pk, self.idx)
            return
        if self.attack is not None and self._attack_drops(False):
            self.metrics.on_control_drop("attack")
            self.metrics.event("attack_drop")
            return
        if ptype == ct.REPORT and self.is_aggregator:
            self._aggregate(ReportPacket(bytearray(data)))
            return
        self.send_up(Packet(bytearray(data)))

    def _aggregate(self, report):
        entry = bytes(report.getSrc().getArray()) + bytes(report.getPayload())
        size = 1 + len(entry)
        used = sum(1 + len(e) for e in self._aggr)
        # the aggregate must also fit in one 802.15.4 frame
        capacity = min(AGGR_CAPACITY, MAX_PSDU_BYTES - self.cfg.radio.mac_overhead_bytes
                       - ct.DFLT_HDR_LEN - ct.AGGR_HDR_LEN)
        if used + size > capacity:
            self._flush_aggr()
        self._aggr.append(entry)
        if self._aggr_timer is None:
            self._aggr_timer = self.sim.schedule(self.p.aggregation_timeout, self._flush_aggr)

    def _flush_aggr(self):
        if self._aggr_timer is not None:
            self._aggr_timer.cancel()
            self._aggr_timer = None
        if not self._aggr or not self.alive:
            self._aggr = []
            return
        payload = bytearray()
        for e in self._aggr:
            payload += bytes([len(e)]) + e
        self._aggr = []
        ap = AggrPacket(net=self.p.net_id, src=self.addr, dst=self.net.addr_of(self.sink),
                        aggrType=ct.REPORT, aggrPayload=payload)
        ap.setTS(self.sim.now)
        self.metrics.event("aggregate_sent")
        self.send_up(ap)

    def inject_downstream(self, packet, path_idx):
        """Sink only: send a source-routed packet from the controller."""
        if not self.alive:
            return
        ptype = packet.getType()
        if ptype == ct.CONFIG:
            self._rx_config(packet)
        elif ptype == ct.OPEN_PATH:
            self._rx_open_path(packet)

    def _path_next(self, path):
        for i, a in enumerate(path):
            if a == self.addr:
                return i
        return None

    def _rx_config(self, cp):
        if cp.getDst() == self.addr:
            self._exec_config(cp)
            return
        path = cp.getPath()
        i = self._path_next(path)
        if i is None or i + 1 >= len(path):
            self.metrics.on_control_drop("not_on_path")
            return
        nxt = self.net.idx_of(path[i + 1])
        if nxt is None:
            self.metrics.on_control_drop("invalid_next_hop")
            return
        self.forward(cp, nxt)

    def _exec_config(self, cp):
        if not cp.isWrite():
            return
        conf = cp.getConfigId()
        val = bytes(cp.getParams())
        if conf == ConfigProperty.ADD_RULE.getValue():
            self.install(Entry(bytearray(val)))
        elif conf == ConfigProperty.REM_RULE.getValue():
            e = Entry(bytearray(val)) if val else Entry()
            if e.getWindows():
                self.flow_table.remove_matching_windows(e)
            else:
                self.flow_table.remove_where(lambda r: bool(r.idle_timeout))
        elif conf == ConfigProperty.RP_TTI.getValue():
            self.report_interval = max(0.05, int.from_bytes(val[:2], "big") / 1000.0)
        elif conf == ConfigProperty.BE_TTI.getValue():
            self.beacon_interval = max(0.05, int.from_bytes(val[:2], "big") / 1000.0)
        elif conf == ConfigProperty.IS_AGGR.getValue():
            on = bool(val[0]) if val else False
            if self.is_aggregator and not on:
                self._flush_aggr()
            self.is_aggregator = on and not self.is_sink
        elif conf == ConfigProperty.RESET.getValue():
            self.flow_table.remove_where(lambda r: True)
        self.metrics.event("config_executed")

    def _rx_open_path(self, op):
        path = op.getPath()
        i = self._path_next(path)
        if i is None:
            self.metrics.on_control_drop("not_on_path")
            return
        idle = self.p.rule_idle_timeout
        if i > 0:
            self.install(dst_rule(path[0], path[i - 1], idle))
        if i < len(path) - 1:
            self.install(dst_rule(path[-1], path[i + 1], idle))
            nxt = self.net.idx_of(path[i + 1])
            if nxt is not None:
                op.setDst(path[i + 1])
                self.forward(op, nxt)


# --------------------------------------------------------------------------
# registry of data-plane classes (node-side proposals)

NODES = {}


def register_node(name):
    """Class decorator: make a :class:`SimNode` subclass available by name, so
    that scenarios (``"nodes": [...]``) and the CLI (``--nodes``) can select it."""
    def deco(cls):
        if not (isinstance(cls, type) and issubclass(cls, SimNode)):
            raise TypeError("register_node(%r): %r is not a SimNode subclass" % (name, cls))
        cls.name = name
        NODES[name] = cls
        return cls
    return deco


def get_node_class(name):
    try:
        return NODES[name]
    except KeyError:
        raise KeyError("unknown node class %r; registered: %s" % (name, ", ".join(sorted(NODES))))


def resolve_node_class(spec, node_params=None):
    """Return ``(class, name)`` for a registered name or a SimNode subclass.

    For a name, the scenario's ``node_params[name]`` override class attributes
    of a subclass made for this run; a parameter must already be a class
    attribute, so a misspelt name raises instead of silently running the default.
    """
    if isinstance(spec, str):
        cls = get_node_class(spec)
        params = (node_params or {}).get(spec) or {}
        if params:
            unknown = sorted(k for k in params if k.startswith("_") or not hasattr(cls, k))
            if unknown:
                raise TypeError("%s: unknown node parameter(s) %s; declare them as class attributes"
                                % (cls.__name__, ", ".join(unknown)))
            cls = type(cls.__name__, (cls,), dict(params, name=spec))
        return cls, spec
    if isinstance(spec, type) and issubclass(spec, SimNode):
        return spec, spec.__dict__.get("name") or spec.__name__
    raise TypeError("node class must be a SimNode subclass or a registered name, got %r" % (spec,))


register_node("sdn-wise")(SimNode)
