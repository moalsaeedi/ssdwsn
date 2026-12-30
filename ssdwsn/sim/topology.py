"""Topology generators and loader for SSDWSN topology files.

A topology is a :class:`Topology` with node positions (m), the indices of the
sink nodes, and optional per-node attributes (traffic target, initial energy).
Node 0..k-1 are not necessarily sinks; use ``topology.sinks``.
"""

import json
import math
from collections import deque


class Topology:
    def __init__(self, positions, sinks, targets=None, energy_j=None, labels=None):
        self.positions = [tuple(map(float, p[:2])) for p in positions]
        self.sinks = sorted(set(sinks))
        self.targets = targets or {}
        self.energy_j = energy_j or {}
        self.labels = labels or {}
        if not self.sinks:
            raise ValueError("a topology needs at least one sink")

    @property
    def n(self):
        return len(self.positions)

    def to_dict(self):
        return {"positions": self.positions, "sinks": self.sinks,
                "targets": self.targets, "energy_j": self.energy_j, "labels": self.labels}


def grid(n, spacing, sinks=1, sink_position="center"):
    cols = int(math.ceil(math.sqrt(n)))
    positions = [((k % cols) * spacing, (k // cols) * spacing) for k in range(n)]
    return Topology(positions, _place_sinks(positions, sinks, sink_position))


def random_uniform(n, width, height, rng, sinks=1, sink_position="center"):
    positions = [(rng.uniform(0, width), rng.uniform(0, height)) for _ in range(n)]
    return Topology(positions, _place_sinks(positions, sinks, sink_position, width, height))


def _place_sinks(positions, k, where, width=None, height=None):
    xs = [p[0] for p in positions]
    ys = [p[1] for p in positions]
    w = width if width is not None else max(xs)
    h = height if height is not None else max(ys)
    if where == "corner":
        anchors = [(0, 0), (w, h), (w, 0), (0, h)]
    else:
        anchors = [(w / 2, h / 2), (w / 4, h / 4), (3 * w / 4, 3 * h / 4), (w / 4, 3 * h / 4), (3 * w / 4, h / 4)]
    chosen = []
    for a in anchors[:max(1, k)]:
        best = min((i for i in range(len(positions)) if i not in chosen),
                   key=lambda i: (positions[i][0] - a[0]) ** 2 + (positions[i][1] - a[1]) ** 2)
        chosen.append(best)
    return chosen


def load_ssdwsn(path, scale=1.0, voltage=3.0):
    """Load a topology saved by the SSDWSN web UI (outputs/topo/*.json).

    Uses ``pos`` (m), ``issink``, ``target`` and ``batt`` (mC) of every node.
    """
    with open(path) as f:
        data = json.load(f)
    nodes = data["nodes"]
    ids = [nd["id"] for nd in nodes]
    index = {nid: i for i, nid in enumerate(ids)}
    positions, sinks, targets, energy, labels = [], [], {}, {}, {}
    for i, nd in enumerate(nodes):
        x, y = nd["pos"][0], nd["pos"][1]
        positions.append((float(x) * scale, float(y) * scale))
        labels[i] = nd["id"]
        if nd.get("issink"):
            sinks.append(i)
        tgt = nd.get("target")
        if tgt and tgt in index and index[tgt] != i:
            targets[i] = index[tgt]
        if "batt" in nd and not nd.get("issink"):
            # battery level is stored in milli-coulomb
            energy[i] = float(nd["batt"]) / 1000.0 * voltage
    return Topology(positions, sinks, targets, energy, labels)


def connected_to_sink(topology, neighbors):
    """Return the set of nodes that can reach a sink in the ``neighbors`` graph."""
    seen = set(topology.sinks)
    q = deque(topology.sinks)
    rev = {}
    for u, vs in neighbors.items():
        for v in vs:
            rev.setdefault(v, set()).add(u)
    while q:
        v = q.popleft()
        for u in rev.get(v, ()):
            if u not in seen:
                seen.add(u)
                q.append(u)
    return seen


def build(cfg, sim, voltage=3.0):
    t = cfg.topology
    if t.type == "grid":
        return grid(t.nodes, t.spacing, t.sinks, t.sink_position)
    if t.type == "random":
        rng = sim.rng("topology")
        return random_uniform(t.nodes, t.width, t.height, rng, t.sinks, t.sink_position)
    if t.type == "file":
        return load_ssdwsn(t.path, t.position_scale, voltage)
    raise ValueError("unknown topology type %r" % t.type)
