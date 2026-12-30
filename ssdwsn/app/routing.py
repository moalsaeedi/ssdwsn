import asyncio
import heapq
from collections import defaultdict, deque
from networkx.algorithms.connectivity import edge_augmentation
from networkx.classes import graph
from networkx.classes.multidigraph import MultiDiGraph
from networkx.generators import directed
import networkx as nx
from ssdwsn.data.addr import Addr
# from ssdwsn.ctrl.networkGraph import dijkstra, shortest_path, Graph

class Routing:
    
    def __init__(self, graph:nx.MultiDiGraph, ctrlGraphLastModif:int=None):
        self.graph = graph
        self.ctrlGraphLastModif = ctrlGraphLastModif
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
    """Shortest path routing on the controller's view.

    Edge attribute ``weight`` (see Graph.addEdge) is a *link goodness* score where a
    HIGHER value is a BETTER link (roughly in [0, 1]). Dijkstra minimises a cost, so
    every edge is converted to ``cost = 2 - clamp(weight, 0, 1)`` which lies in [1, 2]:
    the hop count stays the dominant term and link goodness breaks ties between paths
    of similar length (minimising the raw weight would select the *worst* links).
    """

    def __init__(self, graph: nx.MultiDiGraph, ctrlGraphLastModif: int = None):
        super().__init__(graph, ctrlGraphLastModif)

    @staticmethod
    def edgeCost(weight):
        try:
            w = float(weight)
        except (TypeError, ValueError):
            w = 0.0
        if w != w:  # NaN
            w = 0.0
        return 2.0 - min(max(w, 0.0), 1.0)

    def dijkstra(self):
        visited = {self.initial: 0}
        path = {}
        heap = [(0, self.initial)]
        done = set()
        while heap:
            current_weight, min_node = heapq.heappop(heap)
            if min_node in done:
                continue
            done.add(min_node)
            for edge in self.graph.edges([min_node]):
                key = edge[0]+'-'+edge[1]
                data = self.graph.get_edge_data(edge[0], edge[1])
                if not data:
                    continue
                attrs = data.get(key) or next(iter(data.values()))
                weight = current_weight + self.edgeCost(attrs.get('weight'))
                if edge[1] not in visited or weight < visited[edge[1]]:
                    visited[edge[1]] = weight
                    path[edge[1]] = min_node
                    heapq.heappush(heap, (weight, edge[1]))
        return visited, path

    def shortest_path(self, origin, destination):
        visited, paths = self.dijkstra()
        full_path = deque()
        _destination = paths[destination]

        while _destination != origin:
            full_path.appendleft(_destination)
            _destination = paths[_destination]

        full_path.appendleft(origin)
        full_path.append(destination)

        return visited[destination], list(full_path)

    @staticmethod
    def nodeIdToAddr(nodeId:str):
        """node ids are '<net>.<addr_high>.<addr_low>'"""
        return Addr(nodeId.split('.', 1)[1])

    def getRoute(self, src, dst):
        """Return (cost, route) where route is the list of Addr from dst back to src
        (i.e. the reversed path, as expected by the controller's rule setup)."""
        cost = 0
        p = []
        if src == dst or src not in self.graph or dst not in self.graph:
            return cost, p
        try:
            if self.lastSource != src or self.lastModification != self.ctrlGraphLastModif:
                self.results.clear()
                self.setSource(src)
                self.lastSource = src
                self.lastModification = self.ctrlGraphLastModif
            cached = self.results.get(src+'-'+dst)
            if cached:
                return cached
            cost, path = self.shortest_path(src, dst)
            p = [self.nodeIdToAddr(n) for n in path]
            p.reverse()
            self.results[src+'-'+dst] = (cost, p)
        except KeyError:
            # destination is not reachable in the current view
            return 0, []
        return cost, list(p)
    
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
    print(nx.to_numpy_array(graph))
    # print(p) # output: (25, ['A', 'B', 'D']) 
    # print(graph.edges.data(data=True, keys=True, nbunch='A'))
    # # print(list(graph.edges(['A'])))