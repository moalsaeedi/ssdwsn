"""Template for a new routing proposal.

Run it against the built-in baselines on the same seeds:

    python -m ssdwsn.sim run -c examples/scenarios/grid49.json \
        --plugin examples/my_controller.py \
        --controllers link-quality energy-aware load-balanced --seeds 1 2 3 4 5 -j 4 \
        -o results/load-balanced

The proposal below ("load-balanced") routes on ETX plus a penalty for relays
that already carry many controller-installed flows and have little energy left.
It also re-plans the routes of the busiest relays periodically.  Everything it
knows comes from REPORT packets, and everything it does is sent in-band.
"""

from collections import Counter

from ssdwsn.sim import register_controller
from ssdwsn.sim.controller import LinkQualityController


@register_controller("load-balanced")
class LoadBalancedController(LinkQualityController):
    """ETX + relay load and residual energy penalty, with periodic re-planning."""

    # parameters can be overridden from the scenario file:
    #   "controller_params": {"load-balanced": {"beta": 0.5}}
    beta = 0.3            # weight of the relay-load penalty
    gamma = 1.0           # weight of the energy penalty
    control_interval = 60.0

    def on_start(self):
        self.routes = {}          # src -> installed route
        self.load = Counter()     # relay -> number of routes through it

    def link_cost(self, u, v):
        nv = self.view.node(v)
        energy = nv.energy_fraction if nv is not None else 1.0
        return self.view.etx(u, v) * (1.0 + self.beta * self.load[v]) * (1.0 + self.gamma * (1.0 - energy))

    def _account(self, src, route):
        old = self.routes.pop(src, None)
        if old:
            for r in old[1:-1]:
                self.load[r] -= 1
        if route:
            self.routes[src] = route
            for r in route[1:-1]:
                self.load[r] += 1

    def on_request(self, node, packet):
        dst = self._net.idx_of(packet.getDst())
        if dst is None:
            return
        route = self.compute_route(node, dst)
        if route and len(route) >= 2:
            self._account(node, route)
            self.api.install_path(route)

    def on_node_lost(self, node):
        for src, route in list(self.routes.items()):
            if node in route:
                self._account(src, None)

    def on_interval(self):
        # re-plan the routes crossing the most loaded relay
        if not self.load:
            return
        relay, n = self.load.most_common(1)[0]
        if n < 3:
            return
        for src, route in list(self.routes.items()):
            if relay in route[1:-1]:
                self._account(src, None)
                new = self.compute_route(src, route[-1])
                if new and len(new) >= 2:
                    self._account(src, new)
                    self.api.install_path(new)
