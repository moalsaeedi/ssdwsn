"""IEEE 802.15.4 unslotted CSMA/CA MAC with acknowledgements and retransmissions."""

from collections import deque

from ssdwsn.sim.channel import BROADCAST, Frame
from ssdwsn.sim.radio import airtime


class Mac:
    """Per-node MAC.

    Upper layer interface:
      * ``send(packet, dst, meta)`` queue an SDN-WISE packet for ``dst``
        (node index or ``BROADCAST``); returns False if the queue is full.
      * the node implements ``on_mac_receive(packet, src, rssi)`` and
        ``on_mac_sent(frame, ok, reason)``.
    """

    def __init__(self, node, sim, channel, mac_cfg, radio_cfg, stats):
        self.node = node
        self.idx = node.idx
        self.sim = sim
        self.ch = channel
        self.cfg = mac_cfg
        self.radio = radio_cfg
        self.stats = stats
        self.rng = sim.rng("mac:%d" % node.idx)
        self.queue = deque()
        self.current = None
        self.state = "idle"
        self.nb = 0
        self.be = mac_cfg.min_be
        self.seq = 0
        self.ack_timer = None
        self.last_seq_from = {}
        self.sending_ack = False
        self.max_queue_seen = 0
        self.ifs_until = 0.0

    # ------------------------------------------------------------------
    def send(self, packet, dst, meta=None):
        if len(self.queue) >= self.cfg.queue_size:
            return False
        self.seq = (self.seq + 1) & 0xFF
        nbytes = packet.getLen() + self.radio.mac_overhead_bytes
        frame = Frame(self.idx, dst, "data", packet, nbytes, self.seq, meta)
        self.queue.append(frame)
        if len(self.queue) > self.max_queue_seen:
            self.max_queue_seen = len(self.queue)
        if self.state == "idle":
            self._next()
        return True

    def flush(self):
        """Drop everything (node death). Returns the dropped frames."""
        dropped = list(self.queue)
        if self.current is not None:
            dropped.insert(0, self.current)
        self.queue.clear()
        self.current = None
        self.state = "dead"
        if self.ack_timer is not None:
            self.ack_timer.cancel()
        return dropped

    # ------------------------------------------------------------------
    def _next(self):
        if not self.node.alive:
            return
        if not self.queue:
            self.state = "idle"
            self.current = None
            return
        self.current = self.queue.popleft()
        wait = self.ifs_until - self.sim.now
        if wait > 0:
            self.state = "ifs"
            self.sim.schedule(wait, self._start_csma)
        else:
            self._start_csma()

    def _set_ifs(self, nbytes):
        if self.cfg.use_ifs:
            ifs = self.cfg.sifs_s if nbytes <= self.cfg.max_sifs_frame_bytes else self.cfg.lifs_s
            self.ifs_until = max(self.ifs_until, self.sim.now + ifs)

    def _start_csma(self):
        if not self.node.alive or self.current is None:
            return
        self.nb = 0
        self.be = self.cfg.min_be
        self._backoff()

    def _backoff(self):
        self.state = "backoff"
        slots = self.rng.randint(0, (1 << self.be) - 1)
        self.sim.schedule(slots * self.cfg.unit_backoff_s, self._cca_start)

    def _cca_start(self):
        if not self.node.alive or self.state != "backoff":
            return
        wait = self.ifs_until - self.sim.now
        if wait > 1e-12:
            # still sending an ACK / inside the inter-frame spacing
            self.sim.schedule(wait, self._cca_start)
            return
        self.state = "cca"
        self.sim.schedule(self.cfg.cca_duration_s, self._cca_end)

    def _cca_end(self):
        if not self.node.alive or self.state != "cca":
            return
        busy = (self.ch.is_busy(self.idx, self.radio.cca_threshold_dbm)
                or self.ch.transmitting[self.idx] is not None)
        if busy:
            self.stats.on_cca_busy(self.idx)
            self.nb += 1
            self.be = min(self.be + 1, self.cfg.max_be)
            if self.nb > self.cfg.max_csma_backoffs:
                self._finish(False, "channel_access_failure")
                return
            self._backoff()
            return
        self.state = "turnaround"
        self.sim.schedule(self.cfg.turnaround_s, self._transmit)

    def _transmit(self):
        if not self.node.alive or self.state != "turnaround":
            return
        if self.ch.transmitting[self.idx] is not None:
            # an ACK is being sent right now: retry the CCA later
            self._backoff()
            return
        if not self.node.consume_check():
            return
        self.state = "tx"
        self.ch.transmit(self.current)

    def on_tx_end(self, frame):
        if frame.kind == "ack":
            self.sending_ack = False
            self._set_ifs(frame.nbytes)
            return
        if not self.node.alive or frame is not self.current:
            return
        if frame.dst == BROADCAST or not self.cfg.use_acks:
            self._set_ifs(frame.nbytes)
            self._finish(True, None)
            return
        self.state = "wait_ack"
        self.ack_timer = self.sim.schedule(self.cfg.ack_wait_s, self._ack_timeout, frame)

    def _ack_timeout(self, frame):
        if self.state != "wait_ack" or frame is not self.current:
            return
        frame.retries += 1
        self.stats.on_retransmission(frame)
        self._set_ifs(frame.nbytes)
        if frame.retries > self.cfg.max_frame_retries:
            self._finish(False, "retries_exceeded")
            return
        wait = self.ifs_until - self.sim.now
        if wait > 0:
            self.state = "ifs"
            self.sim.schedule(wait, self._start_csma)
        else:
            self._start_csma()

    def _finish(self, ok, reason):
        frame = self.current
        self.current = None
        self.state = "idle"
        if frame is not None:
            self.node.on_mac_sent(frame, ok, reason)
        self._next()

    # ------------------------------------------------------------------
    def on_frame(self, frame, rssi):
        """A frame was decoded by the PHY."""
        if frame.kind == "ack":
            if (self.state == "wait_ack" and self.current is not None
                    and frame.dst == self.idx and frame.seq == self.current.seq
                    and frame.src == self.current.dst):
                self.ack_timer.cancel()
                self._set_ifs(self.current.nbytes)
                self._finish(True, None)
            return
        if frame.dst != BROADCAST and frame.dst != self.idx:
            self.node.on_overhear(frame, rssi)
            return
        if frame.dst == self.idx and self.cfg.use_acks:
            self._send_ack(frame)
            # duplicate (our previous ACK was lost)
            if self.last_seq_from.get(frame.src) == frame.seq:
                self.stats.on_duplicate(frame)
                return
            self.last_seq_from[frame.src] = frame.seq
        self.node.on_mac_receive(frame.packet, frame.src, rssi, frame)

    def _send_ack(self, frame):
        if self.ch.transmitting[self.idx] is not None:
            return
        ack = Frame(self.idx, frame.src, "ack", None, self.radio.ack_bytes, frame.seq)
        self.sending_ack = True
        if self.cfg.use_ifs:
            # the MAC is busy until the ACK and its SIFS are over
            self.ifs_until = max(self.ifs_until, self.sim.now + self.cfg.turnaround_s
                                 + airtime(ack.nbytes, self.radio) + self.cfg.sifs_s)
        self.sim.schedule(self.cfg.turnaround_s, self._tx_ack, ack)

    def _tx_ack(self, ack):
        if not self.node.alive or self.ch.transmitting[self.idx] is not None:
            self.sending_ack = False
            return
        self.ch.transmit(ack)
