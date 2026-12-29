import asyncio
import heapq
import math
import os
from collections import defaultdict, deque
from networkx.algorithms.connectivity import edge_augmentation
from networkx.classes import graph
from networkx.classes.multidigraph import MultiDiGraph
from networkx.generators import directed
import networkx as nx
from ssdwsn.data.addr import Addr
# from ssdwsn.ctrl.networkGraph import dijkstra, shortest_path, Graph


# --- Shared mode convention -------------------------------------------------
# SSDWSN_MODE env var, default "enhanced"; "legacy" reproduces the audited
# defects and must be labelled as legacy in any reported result. Prefer
# ssdwsn.util.mode (created by another worker) but import it defensively so
# this module still works if that file is absent.
def resolve_mode(mode=None):
    """Normalise ``mode`` (str / Enum / Config-like / None) to a string.

    ``None`` means: read the shared convention now (util.mode if present,
    else the SSDWSN_MODE environment variable, default "enhanced").
    """
    if mode is not None:
        value = getattr(mode, "mode", mode)          # Config-like
        value = getattr(value, "value", value)       # Enum-like
        text = str(value).strip().lower()
        if text in ("", "enhanced", "enhance", "new"):
            return "enhanced"
        if text in ("legacy", "original", "old"):
            return "legacy"
        raise ValueError("mode must be 'enhanced' or 'legacy', got %r" % (mode,))
    try:
        from ssdwsn.util.mode import current_mode
        return resolve_mode(current_mode())
    except Exception:
        return resolve_mode(os.environ.get("SSDWSN_MODE", "enhanced"))


def is_legacy_mode(mode=None):
    return resolve_mode(mode) == "legacy"


def _clamp01(value):
    return max(0.0, min(1.0, float(value)))


def link_cost(quality, mode=None):
    """Routing weight for a link-quality score in [0, 1] (higher=better).

    Enhanced: ``cost = 1 - quality`` so Dijkstra minimisation prefers
    better links. Legacy: ``weight = quality`` (the audited inversion --
    minimisation preferred worse links), labelled legacy only.
    """
    q = _clamp01(quality)
    return q if is_legacy_mode(mode) else 1.0 - q


def edge_cost(data, mode=None):
    """Dijkstra cost of one edge's attribute dict.

    Enhanced: ``1 - quality`` when the graph stores ``quality`` (see
    Graph.addEdge/refreshEdgeWeight); otherwise the stored ``weight``
    is already a cost. Legacy: the stored ``weight`` itself, which in
    legacy graphs is the quality score -- minimising it prefers worse
    links (audited defect, labelled legacy only).
    """
    data = data or {}
    if not is_legacy_mode(mode) and data.get("quality") is not None:
        return link_cost(data["quality"], mode)
    weight = data.get("weight", 1.0)
    return float(weight) if weight is not None else 1.0


class Routing:
    
    def __init__(self, graph:nx.MultiDiGraph, ctrlGraphLastModif:int=None,
                 mode=None):
        self.graph = graph
        self.ctrlGraphLastModif = ctrlGraphLastModif
        # None = read SSDWSN_MODE per operation (default enhanced).
        self._mode_override = mode
        self._route_costs = {}
        self.initial = None
        # Computed path Cache dict of calculated route {Addr, list(Addr)}
        self.results = {}
        self.lastSource = ""
        self.lastModification = -1
        
    def getNode(self, id:str):        
        return self.graph.nodes[id]
    
    def setSource(self, src:str):
        self.initial = src
        
    def getResults(self):
        return self.results
                
class Dijkstra(Routing):

    def __init__(self, graph: nx.MultiDiGraph, ctrlGraphLastModif: int = None,
                 mode=None):
        super().__init__(graph, ctrlGraphLastModif, mode=mode)

    def _mode(self, mode=None):
        return resolve_mode(self._mode_override if mode is None else mode)
        
    def dijkstra(self, mode=None):
        """Deterministic Dijkstra from ``self.initial``.

        Minimises edge_cost() (enhanced: 1-quality). Neighbours are
        relaxed in sorted (node, key) order and equal-cost predecessors
        keep the first found, so repeated runs on the same graph give
        identical distances and paths. Returns ``(visited, path)``:
        distance per reached node and predecessor per reached node.
        """
        mode = self._mode(mode)
        visited, path = {}, {}
        if self.initial is None or self.initial not in self.graph:
            return visited, path
        visited[self.initial] = 0.0
        counter = 0
        heap = [(0.0, str(self.initial), counter, self.initial)]
        settled = set()
        while heap:
            dist, _name, _n, node = heapq.heappop(heap)
            if node in settled or dist > visited.get(node, math.inf):
                continue
            settled.add(node)
            edges = []
            for _u, v, key, data in self.graph.edges([node], keys=True, data=True):
                edges.append((str(v), str(key), v, edge_cost(data, mode)))
            for _vname, _key, v, cost in sorted(edges):
                if cost < 0:
                    continue  # Dijkstra requires non-negative costs
                ndist = dist + cost
                if v not in visited or ndist < visited[v]:
                    visited[v] = ndist
                    path[v] = node
                    counter += 1
                    heapq.heappush(heap, (ndist, str(v), counter, v))
        return visited, path

    def shortest_path(self, origin, destination, mode=None):
        """``(cost, [origin, ..., destination])`` in src..dst order.

        Unreachable or unknown endpoints give ``(inf, [])`` instead of
        raising, and origin == destination gives ``(0.0, [origin])``.
        """
        if origin == destination:
            return 0.0, [origin]
        if origin not in self.graph or destination not in self.graph:
            return math.inf, []
        self.setSource(origin)
        visited, paths = self.dijkstra(mode=mode)
        if destination not in visited:
            return math.inf, []
        full_path = [destination]
        while full_path[-1] != origin:
            full_path.append(paths[full_path[-1]])
        full_path.reverse()
        return visited[destination], full_path

    @staticmethod
    def _node_addr(node_id):
        """Addr for a graph node id ``<net>.<a>.<b>`` (best effort)."""
        text = str(node_id)
        addr_text = text.split(".", 1)[1] if text.count(".") >= 2 else text
        try:
            return Addr(addr_text)
        except Exception:
            return node_id

    def getRoute(self, src, dst, mode=None):
        """``(cost, route)`` with route as Addr list, dst..src order.

        Order is unchanged from the original (callers reverse it); use
        shortest_path() for src..dst node ids. The cache now stores the
        route and its cost (the original stored ``p.reverse()``, i.e.
        None, so the cache never hit) and is invalidated when the source,
        the controller graph modification counter, or the mode changes.
        Unknown/unreachable endpoints give ``(inf, [])``.
        """
        mode = self._mode(mode)
        if src == dst:
            return 0, []
        if src not in self.graph or dst not in self.graph:
            return math.inf, []
        cache_key = "%s-%s-%s" % (src, dst, mode)
        if (self.lastSource != src
                or self.lastModification != self.ctrlGraphLastModif):
            self.results.clear()
            self._route_costs.clear()
            self.setSource(src)
            self.lastSource = src
            self.lastModification = self.ctrlGraphLastModif
        elif cache_key in self.results:
            return self._route_costs[cache_key], list(self.results[cache_key])
        cost, path = self.shortest_path(src, dst, mode=mode)
        if not path:
            return math.inf, []
        route = [self._node_addr(node) for node in reversed(path)]
        self.results[cache_key] = list(route)
        self._route_costs[cache_key] = cost
        return cost, route

##test
if __name__ == '__main__':
    import time

    graph = nx.MultiDiGraph()
    for node in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
        graph.add_node(node)

    graph.add_edge('A', 'B', key="A-B", weight=10)
    graph.add_edge('A', 'C', key="A-C", weight=20)
    graph.add_edge('B', 'D', key="B-D", weight=15)
    graph.add_edge('C', 'D', key="C-D", weight=30)
    graph.add_edge('B', 'E', key="B-E", weight=50)
    graph.add_edge('D', 'E', key="D-E", weight=30)
    graph.add_edge('E', 'F', key="E-F", weight=5)
    graph.add_edge('F', 'G', key="F-G", weight=2)

    dj = Dijkstra(graph)
    dj.initial = 'A'
    _, v = dj.dijkstra()
    print(v)
    # cost, p = dj.getRoute('A', 'G')
    allroutes = nx.all_simple_paths(graph, source='A', target='G')
    print(list(allroutes))
    print(nx.to_numpy_matrix(graph))
    # print(p) # output: (25, ['A', 'B', 'D']) 
    # print(graph.edges.data(data=True, keys=True, nbunch='A'))
    # # print(list(graph.edges(['A'])))