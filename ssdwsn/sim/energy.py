"""Radio/MCU energy accounting by integration of time spent in each radio state."""

import math

TX, RX, LISTEN, SLEEP, OFF = "tx", "rx", "listen", "sleep", "off"


class EnergyModel:
    """Tracks the energy consumed by one node.

    The radio is in one of: ``tx`` (sending a frame), ``rx`` (locked on an
    incoming frame), ``listen`` (idle listening), ``sleep`` (radio off and
    MCU in power-save, used by the duty-cycled MAC) or ``off`` (node dead).
    Without a duty-cycled MAC, ``listen`` is scaled by ``listen_duty_cycle``.  Energy = V * I(state) * dt, integrated lazily at every
    state change.
    """

    def __init__(self, cfg, initial_j, mains=False, duty_cycled_mac=False):
        self.cfg = cfg
        self.mains = mains
        self.initial = math.inf if mains else float(initial_j)
        v = cfg.voltage
        # a duty-cycled MAC switches the radio itself: listening is full power
        d = 1.0 if duty_cycled_mac else cfg.listen_duty_cycle
        listen_ma = d * cfg.rx_current_ma + (1.0 - d) * cfg.sleep_current_ma
        mcu = cfg.mcu_current_ma if cfg.count_mcu else 0.0
        # W = V * A
        self._power = {
            TX: v * (cfg.tx_current_ma + mcu) * 1e-3,
            RX: v * (cfg.rx_current_ma + mcu) * 1e-3,
            LISTEN: v * (listen_ma + mcu) * 1e-3,
            SLEEP: v * (cfg.sleep_current_ma + (cfg.mcu_sleep_current_ma if cfg.count_mcu else 0.0)) * 1e-3,
            OFF: 0.0,
        }
        self.state = LISTEN
        self.since = 0.0
        self.consumed = 0.0
        self.by_state = {TX: 0.0, RX: 0.0, LISTEN: 0.0, SLEEP: 0.0}
        self.time_in = {TX: 0.0, RX: 0.0, LISTEN: 0.0, SLEEP: 0.0}

    def _integrate(self, now):
        dt = now - self.since
        if dt > 0 and self.state != OFF:
            e = self._power[self.state] * dt
            self.consumed += e
            self.by_state[self.state] += e
            self.time_in[self.state] += dt
        self.since = now

    def set_state(self, state, now):
        self._integrate(now)
        self.state = state

    def update(self, now):
        self._integrate(now)

    def residual(self, now=None):
        if now is not None:
            self._integrate(now)
        if self.mains:
            return math.inf
        return max(0.0, self.initial - self.consumed)

    def depleted(self, now):
        return (not self.mains) and self.residual(now) <= 0.0

    def fraction(self, now=None):
        if self.mains:
            return 1.0
        return self.residual(now) / self.initial if self.initial > 0 else 0.0

    def time_to_empty(self, now):
        """Seconds until depletion at the current power draw (inf for mains)."""
        if self.mains or self.state == OFF:
            return math.inf
        p = self._power[self.state]
        return self.residual(now) / p if p > 0 else math.inf

    @property
    def radio_on_time(self):
        return self.time_in[TX] + self.time_in[RX] + self.time_in[LISTEN]

    @property
    def communication(self):
        """Energy spent sending + receiving frames (excludes idle listening)."""
        return self.by_state[TX] + self.by_state[RX]
