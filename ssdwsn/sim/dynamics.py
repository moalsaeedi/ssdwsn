"""Time-varying links and node mobility.

Two processes change the mean power of a link during a run:

* **Temporal shadowing**: environment changes (people, doors, vegetation)
  add a term ``x(t)`` per link, identical in both directions. It is a
  Gauss-Markov process:
  ``x(t+dt) = rho x(t) + sqrt(1-rho^2) sigma N(0,1)``, where
  ``rho = exp(-dt / coherence_time_s)``. It is stationary with std ``sigma``
  and its autocorrelation is ``exp(-lag / coherence)``.
* **Mobility**: nodes move by random waypoint. When an endpoint moves, the
  path loss follows the new distance. The location-dependent (static)
  shadowing of the link decorrelates with the distance moved, following
  Gudmundson: ``s' = rho_d s + sqrt(1-rho_d^2) sigma_s N(0,1)``, where
  ``rho_d = exp(-moved / decorrelation_distance_m)``.

Links are re-evaluated every ``dynamics.update_interval_s``. Frames already
on the air keep the power they started with.
"""

import math


class LinkDynamics:
    def __init__(self, network):
        self.net = network
        self.cfg = network.cfg.dynamics
        self.radio = network.cfg.radio
        self.sim = network.sim
        self.links = network.links
        d = self.cfg
        self.mobile = []
        self.enabled = d.shadowing_std_db > 0 or d.mobility != "none"
        self.link_changes = 0
        if not self.enabled:
            return
        self.links.dynamic_apply = self._apply
        self.rng = self.sim.rng("dynamics")
        self.mrng = self.sim.rng("mobility")
        self.temporal = {}                    # (i, j) -> x
        if d.mobility != "none":
            if d.mobile_nodes:
                self.mobile = sorted(set(int(i) for i in d.mobile_nodes))
                bad = [i for i in self.mobile if not 0 <= i < network.n]
                if bad:
                    raise ValueError("dynamics.mobile_nodes out of range: %s" % bad)
            else:
                battery = [i for i in range(network.n) if i not in network.sinks]
                k = int(round(d.mobile_fraction * len(battery)))
                self.mobile = sorted(self.mrng.sample(battery, k))
        pos = network.topology.positions
        if d.area is not None:
            self.area = tuple(float(v) for v in d.area)
        else:
            xs = [p[0] for p in pos]
            ys = [p[1] for p in pos]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            if x1 - x0 < 1.0:
                x1 = x0 + 1.0
            if y1 - y0 < 1.0:
                y1 = y0 + 1.0
            self.area = (x0, y0, x1, y1)
        self._wp = {}                         # mobile node -> [target, speed, pause_until]
        self.moved = {}                       # node -> distance travelled in the last step
        self.odometer = {i: 0.0 for i in self.mobile}

    # ------------------------------------------------------------------
    def start(self):
        if not self.enabled:
            return
        sigma = self.cfg.shadowing_std_db
        for key in self.links.tracked:
            self.temporal[key] = self.rng.gauss(0.0, sigma) if sigma > 0 else 0.0
        for i in self.mobile:
            self._wp[i] = [self._waypoint(), self._speed(), 0.0]
        self._apply(self.links.tracked.keys())
        self.sim.schedule(self.cfg.update_interval_s, self._tick)

    def _waypoint(self):
        x0, y0, x1, y1 = self.area
        return (self.mrng.uniform(x0, x1), self.mrng.uniform(y0, y1))

    def _speed(self):
        return self.mrng.uniform(self.cfg.speed_min_mps, self.cfg.speed_max_mps)

    # ------------------------------------------------------------------
    def _tick(self):
        dt = self.cfg.update_interval_s
        now = self.sim.now
        self.moved = {}
        for i in self.mobile:
            node = self.net.nodes[i]
            if not node.alive:
                continue
            self._move(i, dt, now)
        sigma = self.cfg.shadowing_std_db
        if sigma > 0:
            rho = math.exp(-dt / self.cfg.coherence_time_s)
            k = math.sqrt(1.0 - rho * rho) * sigma
            g = self.rng.gauss
            t = self.temporal
            for key in t:
                t[key] = rho * t[key] + k * g(0.0, 1.0)
            changed = self.links.tracked.keys()
        else:
            moved = self.moved
            changed = [key for key in self.links.tracked if key[0] in moved or key[1] in moved]
        if self.moved and self.links.static_shadowing:
            self._decorrelate()
        self._apply(changed)
        self.sim.schedule(dt, self._tick)

    def _move(self, i, dt, now):
        wp = self._wp[i]
        target, speed, pause_until = wp
        if now < pause_until:
            return
        pos = self.net.topology.positions
        x, y = pos[i]
        budget = speed * dt
        if now - dt < pause_until:
            budget = speed * (now - pause_until)
        travelled = 0.0
        while budget > 1e-9:
            dx, dy = target[0] - x, target[1] - y
            dist = math.hypot(dx, dy)
            if dist <= budget:
                x, y = target
                travelled += dist
                budget -= dist
                wp[0], wp[1] = self._waypoint(), self._speed()
                wp[2] = now + self.cfg.pause_s
                target, speed = wp[0], wp[1]
                if self.cfg.pause_s > 0:
                    break
            else:
                x += dx / dist * budget
                y += dy / dist * budget
                travelled += budget
                budget = 0.0
        if travelled > 0:
            pos[i] = (x, y)
            self.net.nodes[i].position = (x, y)
            self.moved[i] = travelled
            self.odometer[i] += travelled

    def _decorrelate(self):
        sigma = self.radio.shadowing_std_db
        dcorr = self.cfg.decorrelation_distance_m
        g = self.rng.gauss
        moved = self.moved
        for (i, j), s in self.links.tracked.items():
            m = moved.get(i, 0.0) + moved.get(j, 0.0)
            if m <= 0.0:
                continue
            rho = math.exp(-m / dcorr) if dcorr > 0 else 0.0
            k = math.sqrt(1.0 - rho * rho) * sigma
            s[0] = rho * s[0] + k * g(0.0, 1.0)
            s[1] = s[0] if self.radio.symmetric_shadowing else rho * s[1] + k * g(0.0, 1.0)

    def _apply(self, keys):
        links = self.links
        pos = self.net.topology.positions
        temporal = self.temporal
        power = links.power
        sens = self.radio.rx_sensitivity_dbm
        for key in list(keys):
            i, j = key
            s_ij, s_ji = links.tracked[key]
            x = temporal.get(key, 0.0)
            was = power[i].get(j, -math.inf) >= sens
            xi, yi = pos[i]
            xj, yj = pos[j]
            links.set_pair(i, j, math.hypot(xi - xj, yi - yj), s_ij + x, s_ji + x)
            now_up = power[i].get(j, -math.inf) >= sens
            if was != now_up:
                self.link_changes += 1
