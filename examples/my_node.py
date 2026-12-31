"""Template for a node-side (data-plane) proposal.

Compare it with the SDN-WISE data plane on the same seeds:

    python -m ssdwsn.sim run -c examples/scenarios/dynamic_links.json \
        --plugin examples/my_node.py \
        --controllers link-quality --nodes sdn-wise etx-parent -j 4

The proposal below ("etx-parent") changes how a node chooses its parent on the
beacon tree. That tree carries every REPORT and REQUEST to the controller.

* SDN-WISE takes the neighbour with the fewest hops to a sink (the strongest
  one among equals). It drops a neighbour only after three frames in a row
  have failed, or when its beacons stop.
* Here each node measures its links: a moving average of the transmissions
  each frame needed (the ETX), with a penalty for a frame that exhausted its
  retries. The parent is the neighbour with the lowest hops + ETX, and a
  failed frame to the parent triggers a new choice at once.

Only neighbours closer to a sink than the node itself are eligible, which
keeps the tree loop-free. Everything it uses is what a real node knows: the
beacons it heard and the outcome of its own transmissions.
"""

from ssdwsn.sim import SimNode, register_node
from ssdwsn.sim.channel import BROADCAST
from ssdwsn.sim.node import NO_ROUTE


@register_node("etx-parent")
class EtxParentNode(SimNode):
    """Parent with the lowest hops + measured link ETX; leaves a failing parent at once."""

    # parameters can be overridden from the scenario file:
    #   "node_params": {"etx-parent": {"switch_margin": 1.0}}
    alpha = 0.7              # weight of the previous estimate in the moving average
    failure_penalty = 8.0    # ETX sample of a frame that exhausted its retries
    switch_margin = 0.5      # change parent only if the cost drops by more than this

    def _reset_state(self):
        super()._reset_state()          # volatile state: lost on a reboot
        self.link_etx = {}              # neighbour -> moving average of transmissions per frame

    def on_mac_sent(self, frame, ok, reason):
        if frame.kind == "data" and frame.dst != BROADCAST and (ok or reason == "retries_exceeded"):
            sample = frame.retries + 1.0 if ok else self.failure_penalty
            old = self.link_etx.get(frame.dst)
            self.link_etx[frame.dst] = sample if old is None else self.alpha * old + (1.0 - self.alpha) * sample
        super().on_mac_sent(frame, ok, reason)
        if not ok and frame.dst == self.parent:
            self._select_parent()

    def _select_parent(self):
        if self.is_sink or self.static_parent:
            return
        thr = self.p.rssi_threshold_dbm
        limit = self.hops if self.hops < NO_ROUTE else NO_ROUTE - 1

        def usable(n):          # as in SimNode: heard, above the threshold, closer to a sink
            return (n.rssi is not None and n.rssi >= thr and n.sink is not None
                    and n.hops < NO_ROUTE - 1 and n.hops < limit)

        def cost(n):            # links not used yet count as perfect
            return n.hops + self.link_etx.get(n.idx, 1.0)

        best = min((n for n in self.neighbors.values() if usable(n)), key=cost, default=None)
        cur = self.neighbors.get(self.parent) if self.parent is not None else None
        if cur is not None and usable(cur) and best is not None and cost(best) > cost(cur) - self.switch_margin:
            best = cur          # hysteresis: keep the parent unless another one is clearly better
        old = self.parent
        if best is None:
            self.parent, self.hops = None, NO_ROUTE
        else:
            self.parent, self.hops, self.sink = best.idx, best.hops + 1, best.sink
        if old != self.parent:
            self.parent_changes += 1
