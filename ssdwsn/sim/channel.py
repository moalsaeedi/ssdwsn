"""Shared wireless medium with SINR-based reception and interference.

Every transmission adds its received power to all nodes that can sense it.
A receiver that is idle locks onto the first frame above its sensitivity; the
frame is decoded at the end with probability ``1 - PER(SINR)`` where the
interference term is the *maximum* aggregate interference power observed during
the frame (a conservative but standard approximation).  Hidden terminals,
collisions, half-duplex operation and fading therefore emerge from the model
instead of being configured as fixed loss rates.
"""

from ssdwsn.sim.energy import LISTEN, RX, TX
from ssdwsn.sim.radio import airtime, dbm_to_mw, mw_to_dbm, packet_error_rate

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
    __slots__ = ("tx", "power_dbm", "power_mw", "max_interf_mw", "aborted")

    def __init__(self, tx, power_dbm):
        self.tx = tx
        self.power_dbm = power_dbm
        self.power_mw = dbm_to_mw(power_dbm)
        self.max_interf_mw = 0.0
        self.aborted = False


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
        self.nodes = []                 # set by the network
        n = links.n
        self.signal_mw = [0.0] * n      # aggregate power sensed by each node
        self.active = [dict() for _ in range(n)]   # node -> {tx: mW}
        self.locked = [None] * n        # node -> _Reception
        self.transmitting = [None] * n  # node -> _Transmission
        self._rng = sim.rng("channel")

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
            if rec is None:
                if self.transmitting[j] is None and p_dbm >= self.sensitivity:
                    rec = _Reception(tx, p_dbm)
                    rec.max_interf_mw = max(0.0, self.signal_mw[j] - p_mw)
                    self.locked[j] = rec
                    nj.energy.set_state(RX, self.sim.now)
            else:
                interf = self.signal_mw[j] - rec.power_mw
                if interf > rec.max_interf_mw:
                    rec.max_interf_mw = interf
                if self.cfg.capture and p_mw > 10 * rec.power_mw and p_dbm >= self.sensitivity:
                    # strong late frame captures the receiver
                    rec.aborted = True
                    if rec.tx.frame.dst in (j, BROADCAST):
                        self.stats.on_collision(rec.tx.frame, j)
                    rec = _Reception(tx, p_dbm)
                    rec.max_interf_mw = max(0.0, self.signal_mw[j] - p_mw)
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
        for j, p_mw in tx.powers.items():
            self.active[j].pop(tx, None)
            self.signal_mw[j] -= p_mw
            if self.signal_mw[j] < 1e-15:
                self.signal_mw[j] = 0.0
            rec = self.locked[j]
            if rec is not None and rec.tx is tx:
                self.locked[j] = None
                nj = self.nodes[j]
                if nj.alive and self.transmitting[j] is None:
                    nj.energy.set_state(LISTEN, now)
                if rec.aborted or not nj.alive:
                    continue
                if frame.dst != j and frame.dst != BROADCAST and not nj.overhears:
                    continue  # energy was spent receiving it; the MAC would discard it
                if rec.max_interf_mw > 0.0 and self.ccr_db is not None and \
                        rec.power_dbm - mw_to_dbm(rec.max_interf_mw) < self.ccr_db:
                    if frame.dst == j or frame.dst == BROADCAST:
                        self.stats.on_collision(frame, j)
                    continue
                sinr_db = rec.power_dbm - mw_to_dbm(self.noise_mw + rec.max_interf_mw)
                per = packet_error_rate(sinr_db, frame.nbytes)
                if per > 0.0 and self._rng.random() < per:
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

    def node_died(self, j):
        rec = self.locked[j]
        if rec is not None:
            rec.aborted = True
            self.locked[j] = None
