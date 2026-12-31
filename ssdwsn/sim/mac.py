"""IEEE 802.15.4 unslotted CSMA/CA MAC with acknowledgements and retransmissions."""

import math
from collections import deque

from ssdwsn.sim.channel import BROADCAST, Frame
from ssdwsn.sim.energy import LISTEN, SLEEP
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
        self.retired = False

    @property
    def up(self):
        """The node is alive and this MAC instance is still its MAC."""
        return self.node.alive and not self.retired

    def start(self):
        """Called once when the node starts (duty-cycled MACs schedule wake-ups)."""

    def on_rx_end(self, ok):
        """The radio stopped receiving a frame; ``ok`` = it was decoded."""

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
        self.retired = True
        if self.ack_timer is not None:
            self.ack_timer.cancel()
        return dropped

    # ------------------------------------------------------------------
    def _next(self):
        if not self.up:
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
        if not self.up or self.current is None:
            return
        self.nb = 0
        self.be = self.cfg.min_be
        self._backoff()

    def _backoff(self):
        self.state = "backoff"
        slots = self.rng.randint(0, (1 << self.be) - 1)
        self.sim.schedule(slots * self.cfg.unit_backoff_s, self._cca_start)

    def _cca_start(self):
        if not self.up or self.state != "backoff":
            return
        wait = self.ifs_until - self.sim.now
        if wait > 1e-12:
            # still sending an ACK / inside the inter-frame spacing
            self.sim.schedule(wait, self._cca_start)
            return
        self.state = "cca"
        self.sim.schedule(self.cfg.cca_duration_s, self._cca_end)

    def _cca_end(self):
        if not self.up or self.state != "cca":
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
        if not self.up or self.state != "turnaround":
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
        if not self.up or frame is not self.current:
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
        if not self.up or self.ch.transmitting[self.idx] is not None:
            self.sending_ack = False
            return
        self.ch.transmit(ack)


class LplMac(Mac):
    """ContikiMAC-style low-power listening on top of the CSMA/CA MAC.

    * Radio duty cycling: every ``wakeup_interval_s`` (local clock, with
      per-node drift) the radio turns on for ``lpl_cca_count`` clear channel
      assessments ``lpl_cca_gap_s`` apart (radio off in between). If energy is
      detected the node stays awake for up to ``lpl_detect_timeout_s`` to
      receive the next copy of the frame, otherwise it sleeps again. After a
      frame has been received (and acknowledged) the radio goes back to sleep.
    * Strobing: after CSMA/CA, a unicast frame is sent repeatedly, listening
      for the ACK between copies, for up to one wake-up interval; a broadcast
      is repeated for the full interval. A strobe that ends without an ACK
      counts as one retransmission and starts a new CSMA/CA attempt.
    * Phase lock: the start time of the copy that was acknowledged gives the
      receiver's wake-up phase; later frames to that neighbour start
      ``lpl_phase_guard_s`` before its predicted wake-up. Clock drift makes the
      prediction go stale; a strobe that fails forgets the phase.
    * Mains-powered sinks keep their radio on (``lpl_sink_always_on``); senders
      do not phase-wait for them.

    The inter-copy interval (``lpl_ack_detect_s``/``lpl_broadcast_gap_s``) is
    shorter than the CCA gap and frames are longer than the CCA span, which is
    the ContikiMAC condition for two CCAs never to miss a strobe.
    """

    ACK_DETECT_S = 0.0004

    def __init__(self, node, sim, channel, mac_cfg, radio_cfg, stats):
        super().__init__(node, sim, channel, mac_cfg, radio_cfg, stats)
        self.lrng = sim.rng("lpl:%d" % node.idx)
        self.always_on = node.is_sink and mac_cfg.lpl_sink_always_on
        drift = mac_cfg.lpl_clock_drift_ppm * 1e-6
        self.clock_rate = 1.0 + self.lrng.uniform(-drift, drift)
        self.period = mac_cfg.wakeup_interval_s * self.clock_rate
        self.awake_until = 0.0
        self.strobe_end = None
        self._copy_start = 0.0
        self._cca_round = 0
        self._tx_cca_left = 0
        self.phase = {}
        self.last_bcast_from = {}
        n = max(1, mac_cfg.lpl_tx_cca_count)
        # time from the start of the pre-strobe CCAs to the first copy
        self._pre_tx_time = (n * mac_cfg.cca_duration_s + (n - 1) * mac_cfg.lpl_cca_gap_s
                             + mac_cfg.turnaround_s)
        thr = mac_cfg.lpl_cca_threshold_dbm
        self.cca_thr = radio_cfg.rx_sensitivity_dbm if thr is None else thr
        node.radio_on = True

    def start(self):
        if self.always_on:
            return
        self._radio_off()
        self.sim.schedule(self.lrng.uniform(0.0, self.period), self._wake)

    # -- radio state -----------------------------------------------------
    def _radio_on(self):
        if not self.node.radio_on and self.up:
            self.node.radio_on = True
            self.node.energy.set_state(LISTEN, self.sim.now)

    def _radio_off(self):
        if self.node.radio_on and self.up:
            self.node.radio_on = False
            self.node.energy.set_state(SLEEP, self.sim.now)

    def _maybe_sleep(self):
        if self.always_on or not self.up or not self.node.radio_on:
            return
        now = self.sim.now
        if now < self.awake_until - 1e-12:
            self.sim.schedule(self.awake_until - now, self._maybe_sleep)
            return
        if (self.state not in ("idle", "phase_wait", "backoff_wait") or self.sending_ack
                or self.ch.locked[self.idx] is not None
                or self.ch.transmitting[self.idx] is not None):
            return
        self._radio_off()

    # -- periodic channel check ------------------------------------------
    def _wake(self):
        if not self.up:
            return
        self.sim.schedule(self.period, self._wake)
        self._cca_round = 0
        if self.node.radio_on:
            return          # already awake (sending, receiving or waiting)
        self._radio_on()
        self.sim.schedule(self.cfg.cca_duration_s, self._wake_cca)

    def _wake_cca(self):
        if not self.up:
            return
        if (self.ch.locked[self.idx] is not None
                or self.ch.is_busy(self.idx, self.cca_thr)):
            self.awake_until = max(self.awake_until, self.sim.now + self.cfg.lpl_detect_timeout_s)
            self.sim.schedule(self.cfg.lpl_detect_timeout_s, self._maybe_sleep)
            return
        self._cca_round += 1
        if self._cca_round < self.cfg.lpl_cca_count:
            self._maybe_sleep()
            self.sim.schedule(self.cfg.lpl_cca_gap_s, self._next_cca)
            return
        self._maybe_sleep()

    def _next_cca(self):
        if not self.up:
            return
        self._radio_on()
        self.sim.schedule(self.cfg.cca_duration_s, self._wake_cca)

    def on_rx_end(self, ok):
        """The radio finished receiving a frame (decoded or not)."""
        now = self.sim.now
        if ok:
            self.awake_until = now
        else:
            # keep listening for the next copy of the strobe
            self.awake_until = max(self.awake_until, now + self.cfg.lpl_detect_timeout_s)
        self._maybe_sleep()

    # -- sending ---------------------------------------------------------
    def _phase_start(self, frame):
        if not self.cfg.lpl_phase_lock or frame.dst == BROADCAST:
            return 0.0
        dst_mac = self.node.net.nodes[frame.dst].mac
        if getattr(dst_mac, "always_on", False):
            return 0.0
        ref = self.phase.get(frame.dst)
        if ref is None:
            return 0.0
        now = self.sim.now
        lead = self.cfg.lpl_phase_guard_s + self._pre_tx_time
        k = math.ceil((now + lead - ref) / self.period)
        return ref + k * self.period - lead

    def _next(self):
        if not self.up:
            return
        if not self.queue:
            self.state = "idle"
            self.current = None
            self._maybe_sleep()
            return
        self.current = self.queue.popleft()
        self.strobe_end = None
        start = max(self.ifs_until, self._phase_start(self.current))
        if start > self.sim.now + 1e-12:
            self.state = "phase_wait"
            self.sim.schedule(start - self.sim.now, self._begin_send)
            self._maybe_sleep()
        else:
            self._begin_send()

    def _begin_send(self):
        if not self.up or self.current is None:
            return
        self._radio_on()
        self.nb = 0
        self._check_channel()

    def _check_channel(self):
        # Contiki sends at once and backs off (by wake-up intervals) only after
        # a busy channel or a failed strobe: no 802.15.4 slot backoff here
        self.state = "cca"
        self._tx_cca_left = 0
        self.sim.schedule(self.cfg.cca_duration_s, self._cca_end)

    def _cca_end(self):
        if not self.up or self.state != "cca":
            return
        if self._tx_cca_left <= 0:
            self._tx_cca_left = self.cfg.lpl_tx_cca_count
        busy = (self.ch.is_busy(self.idx, self.cca_thr)
                or self.ch.transmitting[self.idx] is not None
                or self.ch.locked[self.idx] is not None)
        if not busy:
            self._tx_cca_left -= 1
            if self._tx_cca_left > 0:
                # ContikiMAC: keep checking for longer than a strobe gap
                self.sim.schedule(self.cfg.lpl_cca_gap_s, self._cca_again)
                return
        self._tx_cca_left = 0
        if busy:
            self.stats.on_cca_busy(self.idx)
            self.nb += 1
            if self.nb > self.cfg.max_csma_backoffs:
                self._finish(False, "channel_access_failure")
                return
            self._lpl_backoff(self.nb, self._check_channel)
            return
        self.state = "turnaround"
        self.sim.schedule(self.cfg.turnaround_s, self._transmit)

    def _cca_again(self):
        if not self.up or self.state != "cca":
            return
        self.sim.schedule(self.cfg.cca_duration_s, self._cca_end)

    def _transmit(self):
        if not self.up or self.state != "turnaround":
            return
        if self.ch.transmitting[self.idx] is not None:
            self._backoff()
            return
        if not self.node.consume_check():
            return
        frame = self.current
        self.strobe_end = (self.sim.now + self.cfg.wakeup_interval_s
                           + airtime(frame.nbytes, self.radio) + self.cfg.ack_wait_s)
        self._send_copy()

    def _send_copy(self):
        self.state = "tx"
        self._copy_start = self.sim.now
        self.ch.transmit(self.current)

    def _strobe_next(self):
        if not self.up or self.current is None or self.state != "strobe":
            return
        if self.ch.transmitting[self.idx] is not None or self.sending_ack:
            self.sim.schedule(self.cfg.turnaround_s, self._strobe_next)
            return
        if not self.node.consume_check():
            return
        self._send_copy()

    def on_tx_end(self, frame):
        if frame.kind == "ack":
            self.sending_ack = False
            self._set_ifs(frame.nbytes)
            self._maybe_sleep()
            return
        if not self.up or frame is not self.current:
            return
        if frame.dst == BROADCAST or not self.cfg.use_acks:
            gap = self.cfg.lpl_broadcast_gap_s
            if self.sim.now + gap < self.strobe_end:
                self.state = "strobe"
                self.sim.schedule(gap, self._strobe_next)
            else:
                self._set_ifs(frame.nbytes)
                self._finish(True, None)
            return
        self.state = "wait_ack"
        self.ack_timer = self.sim.schedule(self.ACK_DETECT_S, self._ack_timeout, frame)

    def _ack_timeout(self, frame):
        if self.state != "wait_ack" or frame is not self.current:
            return
        rec = self.ch.locked[self.idx]
        if rec is not None and rec.tx.frame.kind == "ack":
            # an ACK is arriving: wait for it to finish
            self.ack_timer = self.sim.schedule(max(rec.tx.end - self.sim.now, 0.0) + 1e-9,
                                               self._ack_timeout, frame)
            return
        if self.sim.now < self.strobe_end:
            self.state = "strobe"
            self._strobe_next()
            return
        # a whole strobe without an ACK
        self.strobe_end = None
        self.phase.pop(frame.dst, None)
        frame.retries += 1
        self.stats.on_retransmission(frame)
        self._set_ifs(frame.nbytes)
        if frame.retries > self.cfg.max_frame_retries:
            self._finish(False, "retries_exceeded")
            return
        self.state = "backoff_wait"
        self._lpl_backoff(frame.retries, self._begin_send)

    def _lpl_backoff(self, n, then):
        """Contiki CSMA over an RDC layer: wait T + U(0, k*T), k = min(n, 3),
        T = wake-up interval; the radio may sleep meanwhile."""
        T = self.cfg.wakeup_interval_s
        k = min(n, 3)
        if self.state == "cca":
            self.state = "backoff_wait"
        self.sim.schedule(T + self.lrng.uniform(0.0, k * T), self._resume, then)
        self._maybe_sleep()

    def _resume(self, then):
        if not self.up or self.current is None or self.state != "backoff_wait":
            return
        self._radio_on()
        then()

    # -- receiving -------------------------------------------------------
    def on_frame(self, frame, rssi):
        if frame.kind == "ack":
            if (self.state == "wait_ack" and self.current is not None and frame.dst == self.idx
                    and frame.seq == self.current.seq and frame.src == self.current.dst):
                self.phase[frame.src] = self._copy_start
            super().on_frame(frame, rssi)
            return
        if frame.dst == BROADCAST:
            if self.last_bcast_from.get(frame.src) == frame.seq:
                self.stats.on_duplicate(frame)
                return
            self.last_bcast_from[frame.src] = frame.seq
        super().on_frame(frame, rssi)

    def _tx_ack(self, ack):
        super()._tx_ack(ack)
        if not self.sending_ack:
            self._maybe_sleep()

    def flush(self):
        dropped = super().flush()
        self.node.radio_on = False
        return dropped
