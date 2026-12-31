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
        #: stored energy (J); harvesting refills it up to ``capacity``
        self.level = self.initial
        cap = getattr(cfg, "battery_capacity_j", None)
        self.capacity = self.initial if cap is None or mains else max(float(cap), 0.0)
        self.harvested = 0.0
        hp = getattr(cfg, "harvest_power_mw", 0.0)
        self._harvest_w = 0.0 if mains else hp * 1e-3
        self._solar = getattr(cfg, "harvest_profile", "constant") == "solar"
        self._omega = 2.0 * math.pi / getattr(cfg, "harvest_period_s", 86400.0)
        self._phase = getattr(cfg, "harvest_phase_s", 0.0)
        self.by_state = {TX: 0.0, RX: 0.0, LISTEN: 0.0, SLEEP: 0.0}
        self.time_in = {TX: 0.0, RX: 0.0, LISTEN: 0.0, SLEEP: 0.0}

    def _solar_integral(self, t):
        """Integral of max(0, sin(omega (t + phase))) dt from 0 to t."""
        x0 = self._omega * self._phase
        def F(x):
            n = math.floor(x / (2.0 * math.pi))
            r = x - 2.0 * math.pi * n
            return 2.0 * n + (1.0 - math.cos(min(r, math.pi)))
        return (F(self._omega * t + x0) - F(x0)) / self._omega

    def harvest(self, t0, t1):
        """Energy (J) harvested between t0 and t1."""
        if self._harvest_w <= 0.0 or t1 <= t0:
            return 0.0
        if self._solar:
            return self._harvest_w * (self._solar_integral(t1) - self._solar_integral(t0))
        return self._harvest_w * (t1 - t0)

    def _integrate(self, now):
        dt = now - self.since
        if dt > 0:
            e = 0.0
            if self.state != OFF:
                e = self._power[self.state] * dt
                self.consumed += e
                self.by_state[self.state] += e
                self.time_in[self.state] += dt
            if not self.mains:
                h = self.harvest(self.since, now)
                if h:
                    self.harvested += h
                self.level = min(self.capacity, self.level - e + h)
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
        return max(0.0, self.level)

    def depleted(self, now):
        return (not self.mains) and self.residual(now) <= 0.0

    def fraction(self, now=None):
        if self.mains:
            return 1.0
        return self.residual(now) / self.capacity if self.capacity > 0 else 0.0

    def time_to_empty(self, now):
        """Seconds until depletion at the current power draw (inf for mains)."""
        if self.mains or self.state == OFF:
            return math.inf
        p = self._power[self.state] - (self._harvest_w if not self._solar else 0.0)
        return self.residual(now) / p if p > 0 else math.inf

    @property
    def radio_on_time(self):
        return self.time_in[TX] + self.time_in[RX] + self.time_in[LISTEN]

    @property
    def communication(self):
        """Energy spent sending + receiving frames (excludes idle listening)."""
        return self.by_state[TX] + self.by_state[RX]
