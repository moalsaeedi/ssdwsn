"""Shared wireless medium with SINR-based reception and interference.

Every transmission adds its received power to all nodes that can sense it.  A
receiver whose radio is on and idle locks onto the first frame above its
sensitivity.  The frame is decoded at its end with a probability given by the
IEEE 802.15.4 O-QPSK bit error rate:

* ``reception_model = "chunked"`` (default, as ns-3 lr-wpan): the SINR is
  evaluated on every interval of constant interference and the success
  probability is the product over intervals of ``(1 - BER(SINR_k)) ** bits_k``;
* ``"max"``: one SINR computed with the maximum interference seen during the
  frame (pessimistic).

A frame whose signal-to-interference ratio falls below the co-channel rejection
threshold is lost regardless of the BER curve.  Hidden terminals, collisions,
half-duplex operation and fading therefore emerge from the model instead of
being configured as fixed loss rates.
"""

import math

from ssdwsn.sim.energy import LISTEN, RX, TX
from ssdwsn.sim.radio import airtime, ber, dbm_to_mw, mw_to_dbm, packet_error_rate

BROADCAST = -1


class Frame:
    """A MAC frame on the air."""

    __slots__ = ("src", "dst", "kind", "packet", "nbytes", "seq", "meta", "retries")

    def __init__(self, src, dst, kind, packet, nbytes, seq=0, meta=None):
        self.src = src          # node index of the transmitter
        self.dst = dst          # node index of the MAC receiver or BROADCAST
        self.kind = kind        # "data" (any SDN-WISE packet) or "ack"
        self.packet = packet    # ssdwsn.openflow.packet.Packet (None for ACKs)
        self.nbytes = nbytes    # PSDU size in bytes (MAC header + payload + FCS)
        self.seq = seq
        self.meta = meta if meta is not None else {}
        self.retries = 0


class _Reception:
    """A frame a receiver is locked onto.

    Interference is tracked piecewise: every time the aggregate interference at
    the receiver changes, the interval that just ended is closed and its
    contribution ``bits * ln(1 - BER(SINR))`` is added to ``log_ok``.
    """

    __slots__ = ("tx", "power_dbm", "power_mw", "max_interf_mw", "aborted",
                 "cur_interf_mw", "seg_start", "log_ok", "chunked")

    def __init__(self, tx, power_dbm, now, interf_mw, chunked):
        self.tx = tx
        self.power_dbm = power_dbm
        self.power_mw = dbm_to_mw(power_dbm)
        interf_mw = max(0.0, interf_mw)
        self.max_interf_mw = interf_mw
        self.cur_interf_mw = interf_mw
        self.seg_start = now
        self.log_ok = 0.0
        self.chunked = chunked
        self.aborted = False

    def interference_changed(self, now, interf_mw, ch):
        interf_mw = max(0.0, interf_mw)
        if interf_mw > self.max_interf_mw:
            self.max_interf_mw = interf_mw
        if self.chunked:
            self._close(now, ch)
        self.cur_interf_mw = interf_mw

    def _close(self, now, ch):
        dur = now - self.seg_start
        if dur > 0.0:
            sinr_db = self.power_dbm - mw_to_dbm(ch.noise_mw + self.cur_interf_mw)
            b = ber(sinr_db)
            if b > 0.0:
                self.log_ok += dur * ch.payload_bit_rate(self.tx.frame) * math.log1p(-b) \
                    if b < 0.5 else -math.inf
        self.seg_start = now

    def success_probability(self, now, ch):
        frame = self.tx.frame
        if self.max_interf_mw <= 0.0 or not self.chunked:
            sinr_db = self.power_dbm - mw_to_dbm(ch.noise_mw + self.max_interf_mw)
            return 1.0 - packet_error_rate(sinr_db, frame.nbytes)
        self._close(now, ch)
        return math.exp(self.log_ok) if self.log_ok > -700 else 0.0


class _Transmission:
    __slots__ = ("frame", "start", "end", "powers")

    def __init__(self, frame, start, end):
        self.frame = frame
        self.start = start
        self.end = end
        self.powers = {}  # receiver index -> received power (mW)


class Channel:
    def __init__(self, sim, links, radio_cfg, stats):
        self.sim = sim
        self.links = links
        self.cfg = radio_cfg
        self.stats = stats
        self.noise_mw = dbm_to_mw(radio_cfg.noise_floor_dbm)
        self.sensitivity = radio_cfg.rx_sensitivity_dbm
        self.ccr_db = radio_cfg.co_channel_rejection_db
        self.chunked = radio_cfg.reception_model == "chunked"
        # error-model bits are the PSDU bits (as packet_error_rate), spread over
        # the whole airtime including the PHY header
        self._psdu_fraction = {}
        self.nodes = []                 # set by the network
        n = links.n
        self.signal_mw = [0.0] * n      # aggregate power sensed by each node
        self.active = [dict() for _ in range(n)]   # node -> {tx: mW}
        self.locked = [None] * n        # node -> _Reception
        self.transmitting = [None] * n  # node -> _Transmission
        self._rng = sim.rng("channel")

    def payload_bit_rate(self, frame):
        f = self._psdu_fraction.get(frame.nbytes)
        if f is None:
            f = self._psdu_fraction[frame.nbytes] = frame.nbytes / float(frame.nbytes + self.cfg.phy_header_bytes)
        return self.cfg.bitrate_bps * f

    # ------------------------------------------------------------------
    def sensed_dbm(self, j):
        return mw_to_dbm(self.signal_mw[j])

    def is_busy(self, j, threshold_dbm):
        return self.sensed_dbm(j) >= threshold_dbm

    def receiving(self, j):
        return self.locked[j] is not None

    def transmit(self, frame):
        """Put ``frame`` on the air now. Returns its airtime (s)."""
        i = frame.src
        dur = airtime(frame.nbytes, self.cfg)
        tx = _Transmission(frame, self.sim.now, self.sim.now + dur)
        self.transmitting[i] = tx
        node_i = self.nodes[i]
        node_i.energy.set_state(TX, self.sim.now)
        # half duplex: transmitting aborts an ongoing reception at the sender
        rec = self.locked[i]
        if rec is not None:
            rec.aborted = True
        self.stats.on_transmission(frame, dur)
        nodes = self.nodes
        for j, mean in self.links.audible(i).items():
            nj = nodes[j]
            if not nj.alive:
                continue
            p_dbm = self.links.sample(mean)
            p_mw = dbm_to_mw(p_dbm)
            tx.powers[j] = p_mw
            self.active[j][tx] = p_mw
            self.signal_mw[j] += p_mw
            rec = self.locked[j]
            now = self.sim.now
            if rec is None:
                if self.transmitting[j] is None and p_dbm >= self.sensitivity and nj.radio_on:
                    rec = _Reception(tx, p_dbm, now, self.signal_mw[j] - p_mw, self.chunked)
                    self.locked[j] = rec
                    nj.energy.set_state(RX, now)
            else:
                rec.interference_changed(now, self.signal_mw[j] - rec.power_mw, self)
                if self.cfg.capture and p_mw > 10 * rec.power_mw and p_dbm >= self.sensitivity:
                    # strong late frame captures the receiver
                    rec.aborted = True
                    if rec.tx.frame.dst in (j, BROADCAST):
                        self.stats.on_collision(rec.tx.frame, j)
                    rec = _Reception(tx, p_dbm, now, self.signal_mw[j] - p_mw, self.chunked)
                    self.locked[j] = rec
        self.sim.schedule(dur, self._end, tx)
        return dur

    def _end(self, tx):
        frame = tx.frame
        i = frame.src
        now = self.sim.now
        self.transmitting[i] = None
        node_i = self.nodes[i]
        if node_i.alive:
            node_i.energy.set_state(RX if self.locked[i] is not None else LISTEN, now)
        deliveries = []
        ended = []
        for j, p_mw in tx.powers.items():
            self.active[j].pop(tx, None)
            self.signal_mw[j] -= p_mw
            if self.signal_mw[j] < 1e-15:
                self.signal_mw[j] = 0.0
            rec = self.locked[j]
            if rec is not None and rec.tx is not tx:
                # an interferer of j's current reception ended
                rec.interference_changed(now, self.signal_mw[j] - rec.power_mw, self)
                continue
            if rec is not None and rec.tx is tx:
                self.locked[j] = None
                nj = self.nodes[j]
                if nj.alive and self.transmitting[j] is None:
                    nj.energy.set_state(LISTEN, now)
                if rec.aborted or not nj.alive:
                    continue
                ended.append(j)
                if frame.dst != j and frame.dst != BROADCAST and not nj.overhears:
                    continue  # energy was spent receiving it; the MAC would discard it
                if rec.max_interf_mw > 0.0 and self.ccr_db is not None and \
                        rec.power_dbm - mw_to_dbm(rec.max_interf_mw) < self.ccr_db:
                    if frame.dst == j or frame.dst == BROADCAST:
                        self.stats.on_collision(frame, j)
                    continue
                p_ok = rec.success_probability(now, self)
                if p_ok < 1.0 and self._rng.random() >= p_ok:
                    # only losses at the intended receiver(s) are counted
                    if frame.dst == j or frame.dst == BROADCAST:
                        if rec.max_interf_mw > self.noise_mw:
                            self.stats.on_collision(frame, j)
                        else:
                            self.stats.on_corruption(frame, j)
                    continue
                deliveries.append((j, rec.power_dbm))
        # notify the transmitter's MAC first, then the receivers
        node_i.mac.on_tx_end(frame)
        for j, rssi in deliveries:
            nj = self.nodes[j]
            if nj.alive:
                nj.mac.on_frame(frame, rssi)
        if ended:
            ok = {j for j, _ in deliveries}
            for j in ended:
                nj = self.nodes[j]
                if nj.alive:
                    # frames addressed elsewhere count as decoded (header read)
                    nj.mac.on_rx_end(j in ok or (frame.dst != j and frame.dst != BROADCAST
                                                 and not nj.overhears))

    def external_interference(self, powers_mw, on):
        """Add (``on``) or remove a non-802.15.4 interferer (e.g. a jammer):
        ``powers_mw`` maps node index -> received power. It raises the sensed
        energy (CCA) and the interference of ongoing receptions."""
        now = self.sim.now
        sign = 1.0 if on else -1.0
        for j, p in powers_mw.items():
            self.signal_mw[j] += sign * p
            if self.signal_mw[j] < 1e-15:
                self.signal_mw[j] = 0.0
            rec = self.locked[j]
            if rec is not None:
                rec.interference_changed(now, self.signal_mw[j] - rec.power_mw, self)

    def node_died(self, j):
        rec = self.locked[j]
        if rec is not None:
            rec.aborted = True
            self.locked[j] = None
