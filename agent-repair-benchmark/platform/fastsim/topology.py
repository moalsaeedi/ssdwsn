import json
import math
import random
from dataclasses import dataclass, field


@dataclass
class NodeSpec:
    node_id: str
    pos: tuple
    is_sink: bool = False
    batt: float = 5_000_000.0
    datatype: str = "temperature"


@dataclass
class Topology:
    nodes: list
    settings: dict = field(default_factory=dict)
    source: str = ""

    @property
    def sink(self):
        return next(n for n in self.nodes if n.is_sink)

    def adjacency(self, ant_range):
        """Undirected unit-disk neighbours, matching Node.isInRange (<= range)."""
        adj = {n.node_id: [] for n in self.nodes}
        for i, a in enumerate(self.nodes):
            for b in self.nodes[i + 1:]:
                d = math.dist(a.pos, b.pos)
                if d <= ant_range:
                    adj[a.node_id].append((b.node_id, d))
                    adj[b.node_id].append((a.node_id, d))
        return adj

    def sink_distances(self, ant_range):
        """BFS hop distance to sink, the fixed point of beacon discovery."""
        adj = self.adjacency(ant_range)
        dist = {self.sink.node_id: 0}
        frontier = [self.sink.node_id]
        while frontier:
            nxt = []
            for u in frontier:
                for v, _ in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        nxt.append(v)
            frontier = nxt
        return dist, adj


def load_ssdwsn_topology(path):
    """Load an archived outputs/topo/sim_topo<N>.json file unchanged."""
    with open(path) as f:
        data = json.load(f)
    nodes = [NodeSpec(node_id=n["id"], pos=(float(n["pos"][0]), float(n["pos"][1])),
                      is_sink=bool(n["issink"]), batt=float(n["batt"]),
                      datatype=n.get("datatype", "temperature"))
             for n in data["nodes"]]
    return Topology(nodes=nodes, settings=data.get("settings", {}), source=str(path))


def random_topology(n_motes, seed, area=None, sink_pos=None, datatype="temperature"):
    """Seeded uniform deployment. Default area scales with n to hold density
    near the archived 100-node topology (roughly 700 x 680 m for 100 motes)."""
    rng = random.Random(f"topo:{seed}:{n_motes}")
    if area is None:
        side = 70.0 * math.sqrt(n_motes)
        area = (side, side)
    sink_pos = sink_pos or (area[0] / 2, area[1] / 2)
    nodes = [NodeSpec("1.0.0", sink_pos, is_sink=True, batt=9_000_000.0)]
    for i in range(1, n_motes + 1):
        nodes.append(NodeSpec(f"1.0.{i}",
                              (rng.uniform(0, area[0]), rng.uniform(0, area[1])),
                              datatype=datatype))
    return Topology(nodes=nodes, settings={"area": area, "seed": seed},
                    source="random_topology")
