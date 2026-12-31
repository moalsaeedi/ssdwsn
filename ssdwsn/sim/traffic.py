"""Application traffic generators.

Arrival times are drawn from a dedicated random stream per source node, so all
compared controllers see exactly the same offered load for a given seed.
"""


class TrafficGenerator:
    def __init__(self, network):
        self.net = network
        self.cfg = network.cfg.traffic
        self.sim = network.sim
        self._uid = 0
        self.sources = []

    def start(self):
        cfg = self.cfg
        if cfg.model == "none":
            return
        start = self.net.cfg.warmup if cfg.start is None else cfg.start
        pick = self.sim.rng("traffic:sources")
        candidates = [n.idx for n in self.net.nodes if not n.is_sink]
        k = int(round(cfg.source_fraction * len(candidates)))
        self.sources = sorted(pick.sample(candidates, k)) if k < len(candidates) else candidates
        for idx in self.sources:
            rng = self.sim.rng("traffic:%d" % idx)
            # random phase so that periodic sources are not synchronised
            first = start + rng.uniform(0, cfg.interval)
            self.sim.schedule_at(first, self._fire, idx, rng)

    def _next_gap(self, rng):
        cfg = self.cfg
        if cfg.model == "poisson":
            return rng.expovariate(1.0 / cfg.interval)
        if cfg.model == "burst":
            return rng.expovariate(1.0 / (cfg.interval * cfg.burst_size))
        j = self.net.cfg.protocol.jitter
        return cfg.interval * (1.0 + rng.uniform(-j, j))

    def _destination(self, idx, rng):
        cfg = self.cfg
        node = self.net.nodes[idx]
        if cfg.destination == "sink":
            return node.sink
        if cfg.destination == "target":
            return self.net.topology.targets.get(idx, node.sink)
        others = [n.idx for n in self.net.nodes if n.idx != idx and not n.is_sink]
        return rng.choice(others) if others else node.sink

    def _fire(self, idx, rng):
        node = self.net.nodes[idx]
        if not node.alive:
            if node.failed:
                # a crashed sensor generates nothing but resumes after recovery
                self.sim.schedule(self._next_gap(rng), self._fire, idx, rng)
            return
        count = self.cfg.burst_size if self.cfg.model == "burst" else 1
        for _ in range(count):
            self._uid += 1
            node.generate(self._destination(idx, rng), self._uid, self.cfg.payload_bytes)
        self.sim.schedule(self._next_gap(rng), self._fire, idx, rng)
