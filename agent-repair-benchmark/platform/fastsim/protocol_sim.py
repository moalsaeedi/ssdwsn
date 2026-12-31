"""Protocol-fidelity simulation behaviour, as a Simulator mixin.

Only invoked when ``SimConfig.protocol_fidelity`` is True.  The default
v1/v2 paths in simulator.py never call into this module, draw from its
RNG streams, or gain its metrics keys, which is what preserves existing
results bit-for-bit.

Model summary (parameters and sources in protocol.py):

* Each hop transfer is fragmented per 6LoWPAN, then each fragment goes
  through unslotted IEEE 802.15.4 CSMA/CA: random backoff in unit
  backoff periods, CCA against transmissions audible at the sender
  (received power above the CCA threshold), BE/NB escalation and channel
  access failure.  Hidden terminals therefore collide at the receiver
  even though CCA was clear at the sender.
* Reception is decided at frame end from sensitivity and SINR against
  every overlapping transmission (capture when SINR clears the
  threshold), plus half-duplex and duty-cycle wake-window checks.
* Unicast frames request an ACK sent after aTurnaroundTime; a missing or
  collided ACK triggers retransmission up to aMaxFrameRetries, with
  duplicate suppression at the receiver.  Broadcast frames are unacked.
* Duty cycling is ContikiMAC-style: phase-locked unicast defers to the
  receiver wake instant, other unicast and broadcast strobe repeated
  copies (modelled as channel occupancy plus copy-count TX energy).
  The sink is always on (mains-powered border router assumption).
* RPL replaces the legacy 5 s beacon with Trickle DIO broadcasts, DAO
  propagation toward the root with DAO-ACKs, and DIS-solicited parent
  repair when a parent dies or repeatedly fails at the MAC.  Automatic
  repair honours ``auto_recompute_on_fault``: with it False, control
  traffic still runs but parent changes remain the agent's job.
* OpenFlow flow misses are asynchronous: a packet-in request travels
  hop by hop to the sink, the wired controller round trip is charged in
  bytes and latency, and a flow-mod response travels the reverse path
  before the buffered packet is forwarded.
* Energy is integrated from radio state times (TX/RX/CCA/ACK/strobe
  active time plus idle-listening or channel-check/sleep baseline) at
  CC2420 datasheet currents.  The legacy keep-alive charge is not added
  on top in this mode, to avoid double counting.
"""
import math
import random
import statistics
from collections import deque
from dataclasses import dataclass, field

from . import protocol as proto

DIO, DIS, DAO, DAO_ACK = "dio", "dis", "dao", "dao_ack"
BROADCAST_KINDS = ("beacon", DIO, DIS)


@dataclass(slots=True)
class _TxRecord:
    start: float
    end: float
    src: str
    dst: str
    wire_bytes: int
    kind: str
    transfer_id: int
    strobe: bool = False


@dataclass(slots=True)
class _Transfer:
    transfer_id: int
    pkt: object
    src: str
    dst: str                 # None for broadcast
    broadcast: bool
    plan: object
    frag_idx: int = 0
    attempts: int = 0        # retransmissions already used, this fragment
    csma_nb: int = 0
    be: int = 3
    seq: int = 0
    received_frags: set = field(default_factory=set)   # unicast reassembly
    strobe_record: object = None
    duty_wake: float = None


class ProtocolFidelityMixin:
    # ----- setup ---------------------------------------------------------
    def _pf_init(self):
        cfg = self.cfg
        pc = cfg.protocol
        self.pf = pc
        # Separate named streams: pf draws never perturb traffic/channel.
        self.rng_mac = random.Random(f"mac:{cfg.seed}")
        self.rng_rpl = random.Random(f"rpl:{cfg.seed}")
        self.pf_counters = {}
        self.pf_channel = []          # _TxRecord, in start order
        self.pf_mac_queues = {nid: deque() for nid in self.nodes}
        self.pf_mac_active = {nid: None for nid in self.nodes}
        self.pf_transfer_seq = 0
        self.pf_seen = {nid: set() for nid in self.nodes}
        self.pf_pending_flow = {}     # node -> {"buffered": [...], "since": t}
        self.pf_of_latencies = []
        self.pf_repair_latencies = []
        self.pf_deferral_s = []
        self._pf_dist_cache = {}
        self._pf_shadow_db = {}
        if pc.shadowing_sigma_db > 0:
            # Pre-drawn in sorted order so the stream is independent of
            # event order; static for the run (slow fading).
            rng_shadow = random.Random(f"shadow:{cfg.seed}")
            for a in sorted(self.nodes):
                for b in sorted(self.nodes):
                    if a != b:
                        self._pf_shadow_db[(a, b)] = rng_shadow.gauss(
                            0.0, pc.shadowing_sigma_db)
        for nid, st in self.nodes.items():
            st.pf_wake_phase = self.rng_mac.uniform(0.0, pc.wake_interval_s)
            st.pf_parent = st.next_hop
            st.pf_rank = proto.rank_of(st.distance, pc)
            st.pf_trickle_interval = proto.trickle_imin_s(pc)
        if pc.rpl:
            for nid, st in self.nodes.items():
                self._pf_trickle_start(0.0, nid, proto.trickle_imin_s(pc))
                if nid != self.sink_id and st.next_hop is not None:
                    # Initial DAO after DODAG join, jittered by hop depth.
                    at = 0.5 + 0.1 * min(st.distance, 20) \
                        + self.rng_rpl.uniform(0.0, 0.5)
                    self._push(at, "pf_dao_send", nid)

    def _pf_count(self, name, inc=1):
        self.pf_counters[name] = self.pf_counters.get(name, 0) + inc

    # ----- geometry / channel ---------------------------------------------
    def _pf_distance(self, a, b):
        key = (a, b)
        d = self._pf_dist_cache.get(key)
        if d is None:
            d = math.dist(self.nodes[a].spec.pos, self.nodes[b].spec.pos)
            self._pf_dist_cache[key] = d
            self._pf_dist_cache[(b, a)] = d
        return d

    def _pf_rssi(self, a, b):
        return proto.rssi_dbm(self._pf_distance(a, b), self.pf) \
            + self._pf_shadow_db.get((a, b), 0.0)

    def _pf_overlapping(self, start, end, exclude_transfer=None):
        out = []
        for rec in reversed(self.pf_channel):
            # Records are appended in near-start order (ACK records are
            # appended one turnaround early); 1 s of slack is far beyond
            # any inversion, frame, or strobe duration.
            if rec.start < start - 1.0 and rec.end < start:
                break
            if rec.end <= start or rec.start >= end:
                continue
            if exclude_transfer is not None \
                    and rec.transfer_id == exclude_transfer:
                continue
            out.append(rec)
        return out

    def _pf_prune_channel(self, t):
        if len(self.pf_channel) > 2000:
            keep = max(0.5, 2.0 * self.pf.wake_interval_s)
            self.pf_channel = [r for r in self.pf_channel
                               if r.end > t - keep]

    def _pf_channel_busy(self, t, node):
        """CCA: energy above threshold at the sender during the CCA window."""
        for rec in self._pf_overlapping(t, t + proto.CCA_S):
            if rec.src == node:
                continue
            if self._pf_rssi(rec.src, node) > self.pf.cca_threshold_dbm:
                return True
        return False

    def _pf_reception(self, start, end, src, dst, transfer_id):
        """(received, reason) for a frame interval at a receiver."""
        dst_st = self.nodes[dst]
        if not dst_st.alive:
            return False, "dead"
        # Half duplex: receiver was transmitting during the frame.
        for rec in self._pf_overlapping(start, end, transfer_id):
            if rec.src == dst:
                return False, "half_duplex"
        if not self._pf_awake(dst, start):
            return False, "duty_missed"
        desired = self._pf_rssi(src, dst)
        interferers = [self._pf_rssi(rec.src, dst)
                       for rec in self._pf_overlapping(start, end, transfer_id)
                       if rec.src != src]
        received, collided = proto.frame_received(desired, interferers, self.pf)
        if received and interferers:
            self._pf_count("pf_captures")
        if not received:
            if desired < self.pf.receiver_sensitivity_dbm:
                return False, "sensitivity"
            return False, "collision" if collided else "sinr"
        return True, "ok"

    def _pf_awake(self, nid, t):
        pc = self.pf
        if not pc.duty_cycling or nid == self.sink_id:
            return True
        st = self.nodes[nid]
        if t <= st.pf_awake_until:
            return True
        offset = (t - st.pf_wake_phase) % pc.wake_interval_s
        return offset <= pc.rx_wake_window_s

    # ----- energy -----------------------------------------------------------
    def _pf_charge_active(self, st, kind, duration):
        if duration <= 0:
            return
        pc = self.pf
        current = pc.tx_current if kind == "tx" else pc.rx_current_ma
        st.batt = max(0.0, st.batt - current * duration)
        if kind == "tx":
            st.pf_tx_time += duration
        else:
            st.pf_rx_time += duration
        st.pf_active_since_baseline += duration
        if st.batt <= 0:
            st.alive = False

    def _pf_baseline_charge(self, t):
        """Idle-listening / channel-check+sleep charge up to time t,
        excluding time already charged as active TX/RX."""
        baseline = proto.baseline_current_ma(self.pf)
        for st in self.nodes.values():
            dt = max(0.0, t - st.pf_last_baseline_t)
            idle_dt = max(0.0, dt - min(st.pf_active_since_baseline, dt))
            if st.alive or st.batt > 0:
                st.batt = max(0.0, st.batt - baseline * idle_dt)
                st.pf_idle_time += idle_dt
                if st.batt <= 0:
                    st.alive = False
            st.pf_active_since_baseline = 0.0
            st.pf_last_baseline_t = t

    # ----- MAC queue / CSMA ---------------------------------------------------
    def _pf_send_hop(self, t, pkt, src, dst):
        self._pf_enqueue(t, pkt, src, dst, broadcast=False)

    def _pf_send_broadcast(self, t, pkt, src):
        self._pf_enqueue(t, pkt, src, None, broadcast=True)

    def _pf_enqueue(self, t, pkt, src, dst, broadcast):
        pc = self.pf
        st = self.nodes[src]
        if not st.alive or (not broadcast and dst is None):
            self.dropped += 1
            st.drops += 1
            self._pf_transfer_failed(t, pkt, src, dst, "no_route")
            return
        queued = len(self.pf_mac_queues[src]) \
            + (1 if self.pf_mac_active[src] is not None else 0)
        if queued >= pc.mac_queue_limit:
            self.dropped += 1
            st.drops += 1
            self._pf_count("pf_mac_queue_drops")
            self._pf_transfer_failed(t, pkt, src, dst, "mac_queue_full")
            return
        try:
            plan = proto.plan_frames(pkt.size, pc)
        except ValueError:
            self.dropped += 1
            st.drops += 1
            self._pf_count("pf_oversize_drops")
            self._pf_transfer_failed(t, pkt, src, dst, "oversize")
            return
        self.pf_transfer_seq += 1
        transfer = _Transfer(self.pf_transfer_seq, pkt, src, dst, broadcast,
                             plan, be=pc.mac_min_be)
        if len(plan.fragments) > 1:
            self._pf_count("pf_fragmented_packets")
            self._pf_count("pf_fragments", len(plan.fragments))
        self.pf_mac_queues[src].append(transfer)
        st.queue = queued + 1
        self._pf_mac_start_next(t, src)

    def _pf_mac_start_next(self, t, node):
        if self.pf_mac_active[node] is not None:
            return
        queue = self.pf_mac_queues[node]
        if not queue:
            self.nodes[node].queue = 0
            return
        transfer = queue.popleft()
        self.pf_mac_active[node] = transfer
        self.nodes[node].queue = len(queue) + 1
        start = max(t, self.nodes[node].pf_mac_ready_at)
        pc = self.pf
        # Duty cycling, unicast: defer (phase lock) or strobe to wake-up.
        if pc.duty_cycling and not transfer.broadcast \
                and transfer.dst != self.sink_id:
            dst_st = self.nodes[transfer.dst]
            wake = proto.next_wake_time(start, dst_st.pf_wake_phase,
                                        pc.wake_interval_s)
            if not self._pf_awake(transfer.dst, start) and wake > start:
                transfer.duty_wake = wake
                if pc.phase_lock:
                    self._pf_count("pf_duty_deferrals")
                    self.pf_deferral_s.append(wake - start)
                    start = wake
                else:
                    self._pf_strobe(t, transfer, start, wake)
                    start = wake
        self._pf_schedule_csma(start, transfer)

    def _pf_strobe(self, t, transfer, start, until):
        """Repeated-copy strobing: channel occupancy + copy TX energy.
        The final copy is the real frame, sent at ``until``."""
        pc = self.pf
        frag = transfer.plan.fragments[transfer.frag_idx]
        airtime = proto.airtime_s(frag.wire_bytes, self.cfg.bandwidth_kbps)
        cycle = airtime + proto.TURNAROUND_S + proto.airtime_s(
            proto.ACK_WIRE_BYTES, self.cfg.bandwidth_kbps)
        copies = max(1, math.ceil((until - start) / cycle))
        self._pf_count("pf_strobe_copies", copies)
        self._pf_charge_active(self.nodes[transfer.src], "tx",
                               min(until - start, copies * airtime))
        rec = _TxRecord(start, until, transfer.src, transfer.dst,
                        frag.wire_bytes, transfer.pkt.kind,
                        transfer.transfer_id, strobe=True)
        transfer.strobe_record = rec
        self.pf_channel.append(rec)
        self._pf_prune_channel(t)

    def _pf_schedule_csma(self, t, transfer):
        transfer.csma_nb = 0
        transfer.be = self.pf.mac_min_be
        backoff = proto.csma_backoff_s(self.rng_mac, transfer.be)
        if backoff > 0:
            self._pf_count("pf_csma_backoffs")
        self._push(t + backoff, "pf_cca", transfer)

    def _pf_cca(self, t, transfer):
        src_st = self.nodes[transfer.src]
        if not src_st.alive:
            self._pf_finish_transfer(t, transfer, ok=False, reason="dead")
            return
        self._pf_charge_active(src_st, "rx", proto.CCA_S)
        self._pf_count("pf_cca_checks")
        if self._pf_channel_busy(t, transfer.src):
            self._pf_count("pf_cca_busy")
            transfer.csma_nb += 1
            transfer.be = min(transfer.be + 1, self.pf.mac_max_be)
            if transfer.csma_nb > self.pf.mac_max_csma_backoffs:
                self._pf_count("pf_channel_access_failures")
                self._pf_finish_transfer(t, transfer, ok=False,
                                         reason="channel_access")
                return
            backoff = proto.csma_backoff_s(self.rng_mac, transfer.be)
            self._pf_count("pf_csma_backoffs")
            self._push(t + proto.CCA_S + backoff, "pf_cca", transfer)
            return
        self._pf_transmit(t + proto.CCA_S, transfer)

    def _pf_transmit(self, t, transfer):
        pc = self.pf
        if pc.duty_cycling and not transfer.broadcast \
                and transfer.dst != self.sink_id \
                and not self._pf_awake(transfer.dst, t):
            # CSMA delay outlasted the wake window: wait for next wake
            # instead of transmitting to a sleeping radio.
            dst_st = self.nodes[transfer.dst]
            wake = proto.next_wake_time(t, dst_st.pf_wake_phase,
                                        pc.wake_interval_s)
            transfer.duty_wake = wake
            self._pf_count("pf_duty_deferrals")
            self.pf_deferral_s.append(wake - t)
            self._pf_schedule_csma(wake, transfer)
            return
        frag = transfer.plan.fragments[transfer.frag_idx]
        src_st = self.nodes[transfer.src]
        src_st.pf_seq = (src_st.pf_seq + 1) % 256
        transfer.seq = src_st.pf_seq
        airtime = proto.airtime_s(frag.wire_bytes, self.cfg.bandwidth_kbps)
        end = t + airtime
        rec = _TxRecord(t, end, transfer.src, transfer.dst,
                        frag.wire_bytes, transfer.pkt.kind,
                        transfer.transfer_id)
        self.pf_channel.append(rec)
        self._pf_prune_channel(t)
        self._pf_charge_active(src_st, "tx", airtime)
        src_st.tx_packets += 1
        src_st.tx_bytes += frag.wire_bytes
        self._pf_count("pf_frames_tx")
        self._pf_count("pf_wire_bytes_tx", frag.wire_bytes)
        self._pf_count("pf_datagram_bytes_tx", frag.payload_bytes)
        # Overhearing neighbours decode at least the header before the
        # address filter drops the frame (always-on or awake nodes only).
        header_airtime = proto.airtime_s(
            proto.PHY_OVERHEAD_BYTES + pc.mac_header_bytes,
            self.cfg.bandwidth_kbps)
        for v, _ in self.adj[transfer.src]:
            if v != transfer.dst and self._pf_awake(v, t) \
                    and self._pf_rssi(transfer.src, v) \
                    >= pc.receiver_sensitivity_dbm:
                self._pf_charge_active(self.nodes[v], "rx",
                                       min(airtime, header_airtime))
                self._pf_count("pf_overheard_frames")
        if transfer.broadcast and pc.duty_cycling:
            # Broadcast strobing for one wake interval; each neighbour
            # receives the copy that lands in its wake window.
            until = t + pc.wake_interval_s
            self._pf_strobe(t, transfer, t, until)
            for v, _ in self.adj[transfer.src]:
                wake = proto.next_wake_time(
                    t, self.nodes[v].pf_wake_phase, pc.wake_interval_s)
                self._push(wake + airtime, "pf_broadcast_rx",
                           (transfer, v, wake, wake + airtime))
            self._push(until, "pf_broadcast_done", transfer)
            return
        self._push(end, "pf_frame_end", (transfer, rec))

    def _pf_frame_end(self, t, transfer, rec):
        pc = self.pf
        frag = transfer.plan.fragments[transfer.frag_idx]
        airtime = rec.end - rec.start
        if transfer.broadcast:
            for v, _ in self.adj[transfer.src]:
                received, reason = self._pf_reception(
                    rec.start, rec.end, transfer.src, v,
                    transfer.transfer_id)
                if received:
                    self._pf_broadcast_received(t, transfer, v, airtime)
                else:
                    self._pf_count(f"pf_broadcast_missed_{reason}")
            self._pf_release_mac(t, transfer)
            return
        dst = transfer.dst
        received, reason = self._pf_reception(
            rec.start, rec.end, transfer.src, dst, transfer.transfer_id)
        if received and pc.extra_frame_loss_prob > 0 \
                and self.rng_mac.random() < pc.extra_frame_loss_prob:
            received, reason = False, "extra_loss"
        if received:
            fault_loss = self._fault_loss_prob(t, transfer.src, dst)
            if fault_loss > 0 and self.rng_mac.random() < fault_loss:
                received, reason = False, "fault_loss"
        if not received:
            if reason in ("collision", "sinr", "half_duplex"):
                dst_st = self.nodes[dst]
                dst_st.pf_awake_until = max(
                    dst_st.pf_awake_until, t + pc.rx_wake_window_s)
            self._pf_count(f"pf_frame_losses_{reason}")
            if reason == "collision":
                self._pf_count("pf_collisions")
            # Sender listens for an ACK that will not come.
            self._pf_charge_active(self.nodes[transfer.src], "rx",
                                   proto.ACK_WAIT_S)
            self._push(rec.end + proto.ACK_WAIT_S, "pf_ack_timeout", transfer)
            return
        dst_st = self.nodes[dst]
        dst_st.pf_awake_until = max(dst_st.pf_awake_until,
                                    t + pc.rx_wake_window_s)
        key = (transfer.transfer_id, transfer.frag_idx)
        duplicate = key in self.pf_seen[dst]
        if duplicate:
            self._pf_count("pf_duplicates_suppressed")
        else:
            self.pf_seen[dst].add(key)
            transfer.received_frags.add(transfer.frag_idx)
            self._pf_charge_active(dst_st, "rx", airtime)
            dst_st.rx_packets += 1
            dst_st.rx_bytes += frag.wire_bytes
            self._pf_count("pf_frames_rx")
        if pc.ack_requested:
            ack_start = t + proto.TURNAROUND_S
            ack_airtime = proto.airtime_s(proto.ACK_WIRE_BYTES,
                                          self.cfg.bandwidth_kbps)
            ack_rec = _TxRecord(ack_start, ack_start + ack_airtime, dst,
                                transfer.src, proto.ACK_WIRE_BYTES, "ack",
                                transfer.transfer_id)
            self.pf_channel.append(ack_rec)
            self._pf_charge_active(dst_st, "tx", ack_airtime)
            self._pf_charge_active(self.nodes[transfer.src], "rx",
                                   proto.TURNAROUND_S + ack_airtime)
            self._pf_count("pf_ack_tx")
            self._push(ack_start + ack_airtime, "pf_ack_end",
                       (transfer, ack_rec))
        else:
            self._pf_fragment_done(t, transfer)

    def _pf_ack_end(self, t, transfer, ack_rec):
        received, reason = self._pf_reception(
            ack_rec.start, ack_rec.end, ack_rec.src, ack_rec.dst,
            transfer.transfer_id)
        # The ACK sender is awake by construction and the original sender
        # is listening, so duty/half-duplex reasons do not apply here.
        if not received and reason in ("duty_missed", "half_duplex"):
            received = True
        if received:
            self._pf_fragment_done(t, transfer)
        else:
            self._pf_count("pf_ack_lost")
            self._pf_retry_or_fail(t, transfer)

    def _pf_fragment_done(self, t, transfer):
        transfer.frag_idx += 1
        transfer.attempts = 0
        if transfer.frag_idx < len(transfer.plan.fragments):
            self._pf_schedule_csma(t + proto.LIFS_S, transfer)
            return
        pkt, src, dst = transfer.pkt, transfer.src, transfer.dst
        self._pf_release_mac(t, transfer)
        if dst is not None:
            self.nodes[src].pf_parent_failures = 0 \
                if dst == self.nodes[src].pf_parent else \
                self.nodes[src].pf_parent_failures
            self._pf_hop_arrived(t, pkt, src, dst)

    def _pf_retry_or_fail(self, t, transfer):
        if transfer.attempts < self.pf.mac_max_frame_retries:
            transfer.attempts += 1
            self.retransmissions += 1
            self._pf_count("pf_mac_retries")
            self._pf_schedule_csma(t + proto.LIFS_S, transfer)
            return
        self._pf_count("pf_mac_retry_exhausted")
        if transfer.received_frags and \
                len(transfer.received_frags) < len(transfer.plan.fragments):
            self._pf_count("pf_reassembly_failures")
        self._pf_finish_transfer(t, transfer, ok=False, reason="retries")

    def _pf_release_mac(self, t, transfer):
        node = transfer.src
        if self.pf_mac_active[node] is transfer:
            self.pf_mac_active[node] = None
        frag = transfer.plan.fragments[min(transfer.frag_idx,
                                           len(transfer.plan.fragments) - 1)]
        ifs = proto.LIFS_S if frag.wire_bytes > 18 else proto.SIFS_S
        self.nodes[node].pf_mac_ready_at = t + ifs
        self._pf_mac_start_next(t, node)

    def _pf_finish_transfer(self, t, transfer, ok, reason):
        pkt, src, dst = transfer.pkt, transfer.src, transfer.dst
        self._pf_release_mac(t, transfer)
        if not ok and not transfer.broadcast:
            self.dropped += 1
            self.nodes[src].drops += 1
            self.link_drops += 1
            self._pf_transfer_failed(t, pkt, src, dst, reason)

    def _pf_transfer_failed(self, t, pkt, src, dst, reason):
        """Consequences of a hop that will never arrive."""
        src_st = self.nodes[src]
        if pkt.kind in ("data", "report", DAO) and dst is not None \
                and dst == src_st.pf_parent:
            src_st.pf_parent_failures += 1
            if src_st.pf_parent_failures >= self.pf.parent_failure_threshold:
                self._pf_trigger_repair(t, src, "parent_mac_failures")
        if pkt.kind == "request":
            self._pf_flow_request_failed(t, pkt.pf_target)
        elif pkt.kind == "response":
            self._pf_flow_request_failed(t, pkt.pf_target)

    # ----- broadcast reception ------------------------------------------------
    def _pf_broadcast_rx(self, t, transfer, receiver, start, end):
        received, reason = self._pf_reception(
            start, end, transfer.src, receiver, transfer.transfer_id)
        if received:
            frag = transfer.plan.fragments[0]
            airtime = proto.airtime_s(frag.wire_bytes,
                                      self.cfg.bandwidth_kbps)
            self._pf_broadcast_received(t, transfer, receiver, airtime)
        else:
            self._pf_count(f"pf_broadcast_missed_{reason}")

    def _pf_broadcast_received(self, t, transfer, receiver, airtime):
        st = self.nodes[receiver]
        frag = transfer.plan.fragments[0]
        self._pf_charge_active(st, "rx", airtime)
        st.rx_packets += 1
        st.rx_bytes += frag.wire_bytes
        self._pf_count("pf_frames_rx")
        st.pf_awake_until = max(st.pf_awake_until,
                                t + self.pf.rx_wake_window_s)
        self._pf_hop_arrived(t, transfer.pkt, transfer.src, receiver,
                             broadcast=True)

    # ----- hop arrival / packet handling ---------------------------------------
    def _pf_hop_arrived(self, t, pkt, src, dst, broadcast=False):
        st = self.nodes[dst]
        if pkt.kind in (DAO, "request", "response"):
            # Control packets bypass _forward, so enforce TTL here:
            # a parent cycle must not circulate them forever.
            pkt.ttl -= 1
            if pkt.ttl <= 0:
                self._pf_count("pf_ttl_drops")
                self.dropped += 1
                if pkt.kind in ("request", "response"):
                    self._pf_flow_request_failed(t, pkt.pf_target)
                return
        if pkt.kind == "beacon":
            if st.distance > self.nodes[src].distance + 1:
                st.distance = self.nodes[src].distance + 1
                st.next_hop = src
                st.pf_parent = src
                st.active = True
            return
        if pkt.kind == DIO:
            self._pf_dio_received(t, pkt, src, dst)
            return
        if pkt.kind == DIS:
            self._pf_count("pf_dis_rx")
            # Multicast DIS resets the Trickle timer (RFC 6550 8.3.1).
            self._pf_trickle_reset(t, dst)
            return
        if pkt.kind == DAO:
            self._pf_count("pf_dao_rx")
            if self.pf.dao_ack_requested:
                ack = self._pf_control_packet(DAO_ACK, dst, src,
                                              self.pf.dao_ack_bytes)
                self._pf_count("pf_dao_ack_tx")
                self._pf_send_hop(t, ack, dst, src)
            if dst != self.sink_id and st.next_hop is not None:
                if dst in pkt.pf_path:
                    self._pf_count("pf_routing_loops_detected")
                    return
                fwd = self._pf_control_packet(DAO, pkt.src, self.sink_id,
                                              self.pf.dao_bytes)
                fwd.ttl = pkt.ttl  # already decremented; never refresh TTL
                fwd.pf_path = pkt.pf_path + (dst,)
                self._pf_count("pf_dao_tx")
                self._pf_send_hop(t, fwd, dst, st.next_hop)
            return
        if pkt.kind == DAO_ACK:
            self._pf_count("pf_dao_ack_rx")
            return
        if pkt.kind == "request":
            if dst == self.sink_id:
                self._pf_packet_in_at_controller(t, pkt)
            else:
                if dst in pkt.pf_path:
                    self._pf_count("pf_routing_loops_detected")
                    self._pf_flow_request_failed(t, pkt.pf_target)
                    return
                pkt.pf_path = pkt.pf_path + (dst,)
                if st.next_hop is None:
                    self._pf_flow_request_failed(t, pkt.pf_target)
                else:
                    self._pf_send_hop(t, pkt, dst, st.next_hop)
            return
        if pkt.kind == "response":
            if dst == pkt.pf_target:
                self._pf_flow_mod_installed(t, pkt)
            else:
                pkt.pf_path_idx += 1
                idx = pkt.pf_path_idx
                nxt = pkt.pf_path[idx] if idx < len(pkt.pf_path) else None
                if nxt is None:
                    self._pf_flow_request_failed(t, pkt.pf_target)
                else:
                    self._pf_send_hop(t, pkt, dst, nxt)
            return
        # data / report: same relay processing queue semantics as v2.
        if self.cfg.action_space_version >= 2:
            if st.process_queue >= self.cfg.process_queue_limit:
                self.dropped += 1
                self.queue_drops += 1
                st.drops += 1
                return
            service = (self.cfg.process_service_s
                       + self.cfg.process_service_per_byte_s * pkt.size)
            start = max(t, st.process_busy_until)
            st.process_busy_until = start + service
            st.process_queue += 1
            st.max_process_queue = max(st.max_process_queue, st.process_queue)
            self.process_delay_s.append(start + service - t)
            self._push(start + service, "process_done", (pkt, dst))
            return
        if dst == self.sink_id:
            self._deliver(t, pkt)
        else:
            self._forward(t, pkt, dst)

    def _pf_control_packet(self, kind, src, dst, size):
        from .simulator import Packet
        pkt = Packet(kind, src, dst, self.now, size, self.cfg.ttl_max)
        return pkt

    # ----- RPL ------------------------------------------------------------------
    def _pf_trickle_start(self, t, nid, interval):
        st = self.nodes[nid]
        st.pf_trickle_interval = interval
        st.pf_trickle_heard = 0
        st.pf_trickle_gen += 1
        gen = st.pf_trickle_gen
        # RFC 6206: transmit at a random point in [I/2, I).
        tx_at = t + interval / 2.0 + self.rng_rpl.uniform(0.0, interval / 2.0)
        self._push(tx_at, "pf_trickle_tx", (nid, gen))
        self._push(t + interval, "pf_trickle_end", (nid, gen))

    def _pf_trickle_reset(self, t, nid):
        st = self.nodes[nid]
        imin = proto.trickle_imin_s(self.pf)
        if st.pf_trickle_interval > imin:
            self._pf_count("pf_trickle_resets")
            self._pf_trickle_start(t, nid, imin)

    def _pf_trickle_tx(self, t, nid, gen):
        st = self.nodes[nid]
        if gen != st.pf_trickle_gen or not st.alive:
            return
        k = self.pf.dio_redundancy_k
        if k == 0 or st.pf_trickle_heard < k:
            pkt = self._pf_control_packet(DIO, nid, None, self.pf.dio_bytes)
            pkt.pf_rank = st.pf_rank
            pkt.pf_hop_distance = st.distance
            self._pf_count("pf_dio_tx")
            self._pf_send_broadcast(t, pkt, nid)
        else:
            self._pf_count("pf_dio_suppressed")

    def _pf_trickle_end(self, t, nid, gen):
        st = self.nodes[nid]
        if gen != st.pf_trickle_gen:
            return
        interval = min(st.pf_trickle_interval * 2.0,
                       proto.trickle_imax_s(self.pf))
        self._pf_trickle_start(t, nid, interval)

    def _pf_dio_received(self, t, pkt, src, dst):
        st = self.nodes[dst]
        self._pf_count("pf_dio_rx")
        st.pf_trickle_heard += 1
        st.pf_candidates[src] = (pkt.pf_rank, pkt.pf_hop_distance, t)
        if src == st.pf_parent and pkt.pf_rank >= 0xFFFF \
                and dst != self.sink_id:
            self._pf_trigger_repair(t, dst, "parent_infinite_rank")
        elif st.pf_orphan_since is not None:
            pass  # repair decision event will use the candidate table

    def _pf_dao_send(self, t, nid):
        st = self.nodes[nid]
        if nid == self.sink_id or st.next_hop is None or not st.alive:
            return
        pkt = self._pf_control_packet(DAO, nid, self.sink_id,
                                      self.pf.dao_bytes)
        self._pf_count("pf_dao_tx")
        self._pf_send_hop(t, pkt, nid, st.next_hop)

    def _pf_trigger_repair(self, t, nid, reason):
        pc = self.pf
        if not pc.rpl or nid == self.sink_id:
            return
        st = self.nodes[nid]
        if not self.cfg.auto_recompute_on_fault:
            # Control traffic runs, but repair is the agent's job.
            self._pf_count("pf_repair_suppressed_no_auto_recompute")
            return
        if st.pf_orphan_since is not None:
            return
        if reason == "parent_mac_failures" and \
                t - st.pf_last_repair_t < pc.rpl_repair_cooldown_s:
            self._pf_count("pf_repair_suppressed_cooldown")
            st.pf_parent_failures = 0
            return
        if reason == "parent_mac_failures" and st.pf_parent is not None \
                and self.nodes[st.pf_parent].alive:
            # Parent still heard via DIO recently and no strictly better
            # candidate is known: burst MAC losses alone do not orphan
            # the node (DIS/DIO storms cost more than they repair).
            heard = st.pf_candidates.get(st.pf_parent)
            freshness = min(120.0, max(30.0, 2.0 * st.pf_trickle_interval))
            better = any(rank + pc.min_hop_rank_increase < st.pf_rank
                         for v, (rank, hops, heard_t)
                         in st.pf_candidates.items()
                         if v != st.pf_parent and rank < 0xFFFF
                         and self.nodes[v].alive)
            if heard is not None and t - heard[2] < freshness and not better:
                self._pf_count("pf_repair_suppressed_parent_heard")
                st.pf_parent_failures = 0
                return
        st.pf_orphan_since = t
        st.pf_repair_reason = reason
        st.pf_repair_prior = (st.pf_parent, st.distance, st.pf_rank)
        st.pf_repair_exclude = st.pf_parent \
            if reason == "parent_mac_failures" else None
        if reason != "parent_mac_failures":
            # Poison only when the parent is actually gone.  During
            # MAC-failure exploration the node keeps forwarding via its
            # parent and keeps advertising its rank, so children do not
            # cascade into orphanhood.
            st.distance = 10 ** 9
            st.pf_rank = 0xFFFF
        self._pf_count("pf_parent_repairs_started")
        self._pf_send_dis(t, nid)
        self._push(t + pc.rpl_repair_window_s, "pf_repair_decide", (nid, 0))
        self._pf_trickle_reset(t, nid)

    def _pf_send_dis(self, t, nid):
        pkt = self._pf_control_packet(DIS, nid, None, self.pf.dis_bytes)
        self._pf_count("pf_dis_tx")
        self._pf_send_broadcast(t, pkt, nid)

    def _pf_repair_decide(self, t, nid, attempt):
        st = self.nodes[nid]
        if st.pf_orphan_since is None or not st.alive:
            return
        freshness = max(60.0, 2.0 * st.pf_trickle_interval)
        prior_rank = st.pf_repair_prior[2] if st.pf_repair_prior else 0xFFFF
        cands = [(rank, self._pf_distance(nid, v), v, hops)
                 for v, (rank, hops, heard_t) in st.pf_candidates.items()
                 if rank < 0xFFFF and self.nodes[v].alive
                 and v != nid and v != st.pf_repair_exclude
                 # A descendant's rank exceeds this node's prior rank;
                 # choosing it would create a parent cycle.  For MAC-
                 # failure repair (parent alive), additionally require
                 # a strictly better rank than the current parent:
                 # hysteresis against burst-loss-driven parent flapping.
                 and (rank < prior_rank
                      # Equal-rank sibling only on DIO evidence heard
                      # after orphaning; a stale equal rank may be a
                      # fellow orphan and would form a parent cycle.
                      or (rank == prior_rank
                          and heard_t >= (st.pf_orphan_since or 0.0)))
                 and (st.pf_repair_exclude is None
                      or rank + self.pf.min_hop_rank_increase < prior_rank)
                 and t - heard_t < freshness]
        # Also consider neighbours never heard from directly only via DIO;
        # without a DIO there is no rank evidence, so keep soliciting.
        if not cands:
            prior_parent = st.pf_repair_prior[0] if st.pf_repair_prior else None
            if st.pf_repair_exclude is not None and prior_parent is not None \
                    and self.nodes[prior_parent].alive and attempt >= 2:
                _, dist, rank = st.pf_repair_prior
                st.distance, st.pf_rank = dist, rank
                st.pf_orphan_since = None
                st.pf_parent_failures = 0
                st.pf_last_repair_t = t
                self._pf_count("pf_parent_repairs_no_better_parent")
                return
            if attempt < 40:
                if attempt in (8, 20):
                    self._pf_send_dis(t, nid)
                self._push(t + self.pf.rpl_repair_window_s,
                           "pf_repair_decide", (nid, attempt + 1))
            else:
                self._pf_count("pf_parent_repairs_failed")
                st.pf_orphan_since = None
                st.pf_last_repair_t = t
                if st.pf_repair_prior and st.pf_repair_prior[0] is not None \
                        and self.nodes[st.pf_repair_prior[0]].alive:
                    _, dist, rank = st.pf_repair_prior
                    st.distance, st.pf_rank = dist, rank
            return
        rank, _, parent, hops = min(cands)
        latency = t - st.pf_orphan_since
        self.pf_repair_latencies.append(latency)
        st.pf_orphan_since = None
        st.pf_parent = parent
        st.next_hop = parent
        st.distance = hops + 1
        st.pf_rank = rank + self.pf.min_hop_rank_increase
        st.pf_parent_failures = 0
        st.pf_last_repair_t = t
        st.flow_installed = False
        self._pf_count("pf_parent_repairs")
        self._pf_dao_send(t, nid)
        self._pf_trickle_reset(t, nid)

    def _pf_parent_check(self, t):
        if not self.pf.rpl:
            return
        for nid, st in self.nodes.items():
            if nid == self.sink_id or not st.alive:
                continue
            parent = st.pf_parent
            if parent is None or not self.nodes[parent].alive:
                # After a failed repair, wait out the cooldown before
                # soliciting again instead of DIS-storming every epoch.
                if t - st.pf_last_repair_t >= self.pf.rpl_repair_cooldown_s \
                        or st.pf_last_repair_t < 0:
                    self._pf_trigger_repair(t, nid, "parent_dead")

    def _pf_on_dead_node(self, t, dead_id):
        if not self.pf.rpl:
            return
        for nid, st in self.nodes.items():
            if st.pf_parent == dead_id and nid != dead_id:
                self._pf_trigger_repair(t, nid, "parent_dead")

    def _pf_on_parent_action(self, t, nid):
        st = self.nodes[nid]
        if st.next_hop != st.pf_parent:
            st.pf_parent = st.next_hop
            if self.pf.rpl:
                self._pf_dao_send(t, nid)
                self._pf_trickle_reset(t, nid)

    # ----- OpenFlow ---------------------------------------------------------------
    def _pf_flow_miss(self, t, pkt, at):
        """Async packet-in.  Returns True if the packet was buffered."""
        st = self.nodes[at]
        if self._controller_down(t, at):
            self.dropped += 1
            st.drops += 1
            return True
        pending = self.pf_pending_flow.get(at)
        if pending is not None:
            pending["buffered"].append(pkt)
            self._pf_count("pf_of_buffered_packets")
            return True
        pc = self.pf
        packet_in = proto.openflow_packet_in_bytes(pkt.size, pc)
        self.pf_pending_flow[at] = {"buffered": [pkt], "since": t,
                                    "packet_in_bytes": packet_in}
        self._push(t + pc.controller_timeout_s, "pf_of_timeout", at)
        from .simulator import Packet
        req = Packet("request", at, self.sink_id, t, packet_in,
                     self.cfg.ttl_max)
        req.pf_target = at
        req.pf_path = (at,)
        if at == self.sink_id:
            self._pf_packet_in_at_controller(t, req)
        elif st.next_hop is None:
            self._pf_flow_request_failed(t, at)
        else:
            self._pf_send_hop(t, req, at, st.next_hop)
        return True

    def _pf_packet_in_at_controller(self, t, pkt):
        pc = self.pf
        self.ctrl_in += 1
        self._pf_count("pf_of_packet_ins")
        self._pf_count("pf_of_packet_in_bytes", pkt.size)
        if pkt.pf_target in self.nodes:
            self.nodes[pkt.pf_target].ctrl_tx += 1
        serial = pkt.size * 8 / pc.controller_link_bps
        ready = t + serial + pc.controller_one_way_s + pc.controller_process_s
        self._push(ready, "pf_of_controller", pkt)

    def _pf_controller_respond(self, t, req):
        pc = self.pf
        target = req.pf_target
        if target not in self.pf_pending_flow:
            return  # already timed out / failed
        if self._controller_down(t, target):
            self._pf_flow_request_failed(t, target)
            return
        flow_mod = proto.openflow_flow_mod_bytes(pc)
        self.ctrl_out += 1
        self._pf_count("pf_of_flow_mods")
        self._pf_count("pf_of_flow_mod_bytes", flow_mod)
        if target in self.nodes:
            self.nodes[target].ctrl_rx += 1
        from .simulator import Packet
        resp = Packet("response", self.sink_id, target, t, flow_mod,
                      self.cfg.ttl_max)
        resp.pf_target = target
        # Reverse of the request path, starting at the sink.
        resp.pf_path = (self.sink_id,) + tuple(reversed(req.pf_path))
        resp.pf_path_idx = 1
        serial = flow_mod * 8 / pc.controller_link_bps
        send_at = t + serial + pc.controller_one_way_s
        if target == self.sink_id:
            self._push(send_at, "pf_of_install_direct", resp)
        else:
            nxt = resp.pf_path[1]
            self._push(send_at, "pf_of_response_send", (resp, nxt))

    def _pf_flow_mod_installed(self, t, resp):
        target = resp.pf_target
        pending = self.pf_pending_flow.pop(target, None)
        st = self.nodes[target]
        st.flow_installed = True
        st.last_flow_use = t
        if pending is None:
            return
        self.pf_of_latencies.append(t - pending["since"])
        for pkt in pending["buffered"]:
            self._forward(t, pkt, target)

    def _pf_flow_request_failed(self, t, target):
        pending = self.pf_pending_flow.pop(target, None)
        if pending is None:
            return
        self._pf_count("pf_of_request_failures")
        for pkt in pending["buffered"]:
            self.dropped += 1
            self.nodes[target].drops += 1

    def _pf_of_timeout(self, t, target):
        if target in self.pf_pending_flow:
            self._pf_count("pf_of_timeouts")
            self._pf_flow_request_failed(t, target)

    # ----- metrics ------------------------------------------------------------------
    def _pf_metrics(self):
        pc = self.pf
        motes = [st for nid, st in self.nodes.items() if nid != self.sink_id]
        c = dict(self.pf_counters)
        wire = c.get("pf_wire_bytes_tx", 0)
        datagram = c.get("pf_datagram_bytes_tx", 0)
        mean_tx_t = statistics.mean(st.pf_tx_time for st in motes) if motes else 0.0
        mean_rx_t = statistics.mean(st.pf_rx_time for st in motes) if motes else 0.0
        mean_idle_t = statistics.mean(st.pf_idle_time for st in motes) if motes else 0.0
        total_charge = sum(st.spec.batt - st.batt for st in motes)
        metrics = {
            "protocol_fidelity": 1,
            "pf_frames_tx": c.get("pf_frames_tx", 0),
            "pf_frames_rx": c.get("pf_frames_rx", 0),
            "pf_wire_bytes_tx": wire,
            "pf_datagram_bytes_tx": datagram,
            "pf_overhead_ratio": (wire / datagram) if datagram else 0.0,
            "pf_fragmented_packets": c.get("pf_fragmented_packets", 0),
            "pf_fragments": c.get("pf_fragments", 0),
            "pf_reassembly_failures": c.get("pf_reassembly_failures", 0),
            "pf_oversize_drops": c.get("pf_oversize_drops", 0),
            "pf_mac_queue_drops": c.get("pf_mac_queue_drops", 0),
            "pf_cca_checks": c.get("pf_cca_checks", 0),
            "pf_cca_busy": c.get("pf_cca_busy", 0),
            "pf_csma_backoffs": c.get("pf_csma_backoffs", 0),
            "pf_channel_access_failures": c.get("pf_channel_access_failures", 0),
            "pf_collisions": c.get("pf_collisions", 0),
            "pf_captures": c.get("pf_captures", 0),
            "pf_sensitivity_losses": c.get("pf_frame_losses_sensitivity", 0),
            "pf_sinr_losses": c.get("pf_frame_losses_sinr", 0),
            "pf_half_duplex_losses": c.get("pf_frame_losses_half_duplex", 0),
            "pf_duty_missed_frames": c.get("pf_frame_losses_duty_missed", 0),
            "pf_ack_tx": c.get("pf_ack_tx", 0),
            "pf_ack_lost": c.get("pf_ack_lost", 0),
            "pf_mac_retries": c.get("pf_mac_retries", 0),
            "pf_mac_retry_exhausted": c.get("pf_mac_retry_exhausted", 0),
            "pf_duplicates_suppressed": c.get("pf_duplicates_suppressed", 0),
            "pf_overheard_frames": c.get("pf_overheard_frames", 0),
            "pf_duty_deferrals": c.get("pf_duty_deferrals", 0),
            "pf_mean_duty_deferral_s": (statistics.mean(self.pf_deferral_s)
                                        if self.pf_deferral_s else 0.0),
            "pf_strobe_copies": c.get("pf_strobe_copies", 0),
            "pf_dio_tx": c.get("pf_dio_tx", 0),
            "pf_dio_rx": c.get("pf_dio_rx", 0),
            "pf_dio_suppressed": c.get("pf_dio_suppressed", 0),
            "pf_dis_tx": c.get("pf_dis_tx", 0),
            "pf_dao_tx": c.get("pf_dao_tx", 0),
            "pf_dao_ack_tx": c.get("pf_dao_ack_tx", 0),
            "pf_trickle_resets": c.get("pf_trickle_resets", 0),
            "pf_parent_repairs": c.get("pf_parent_repairs", 0),
            "pf_parent_repairs_failed": c.get("pf_parent_repairs_failed", 0),
            "pf_parent_repairs_no_better_parent": c.get("pf_parent_repairs_no_better_parent", 0),
            "pf_ttl_drops": c.get("pf_ttl_drops", 0),
            "pf_routing_loops_detected": c.get("pf_routing_loops_detected", 0),
            "pf_mean_repair_latency_s": (
                statistics.mean(self.pf_repair_latencies)
                if self.pf_repair_latencies else 0.0),
            "pf_of_packet_ins": c.get("pf_of_packet_ins", 0),
            "pf_of_flow_mods": c.get("pf_of_flow_mods", 0),
            "pf_of_packet_in_bytes": c.get("pf_of_packet_in_bytes", 0),
            "pf_of_flow_mod_bytes": c.get("pf_of_flow_mod_bytes", 0),
            "pf_of_timeouts": c.get("pf_of_timeouts", 0),
            "pf_of_request_failures": c.get("pf_of_request_failures", 0),
            "pf_mean_of_latency_s": (statistics.mean(self.pf_of_latencies)
                                     if self.pf_of_latencies else 0.0),
            "pf_mean_radio_tx_time_s": mean_tx_t,
            "pf_mean_radio_rx_time_s": mean_rx_t,
            "pf_mean_radio_idle_sleep_time_s": mean_idle_t,
            # Radio-on fraction: active TX/RX plus idle listening when
            # always on, or the channel-check fraction of baseline time
            # when duty cycling (baseline time is mostly sleep then).
            "pf_mean_radio_duty_cycle": (
                (mean_tx_t + mean_rx_t
                 + (proto.duty_cycle_fraction(pc) * mean_idle_t
                    if pc.duty_cycling else mean_idle_t))
                / self.cfg.sim_time if self.cfg.sim_time else 0.0),
            "pf_mean_energy_mj": (total_charge / len(motes)
                                  * pc.supply_voltage_v) if motes else 0.0,
        }
        return metrics
