#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
 * Copyright (C) 2022 ssdwsn
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

from typing import Dict, Iterable, List, Mapping, Optional

from ssdwsn.data.addr import Addr
from ssdwsn.util.constants import Constants as ct
from ssdwsn.util.mode import Config, get_config

# One REPORT packet carries at most this many neighbours
# (Constants.MAX_NEIG == 26). Dense nodes must paginate; the original
# setNeighborsSize() silently reported zero neighbours above the cap.
MAX_NEIGHBORS_PER_REPORT = int(ct.MAX_NEIG)

class Neighbor:
    """Neigbor Node Information Object"""
    # def __init__(self, addr:Addr=None, rssi:int=None, batt:int=None, port:int=None, color:str=None):
    def __init__(self, dist:float, addr:Addr=None,  rssi:int=None, port:int=None, tosinkdist:int=None):
        """Generate neighbor node information object

        Args:
            addr (Addr, optional): ip address of the neigbor node. Defaults to None.
            rssi (int, optional): received signal strength of the neigbor node. Defaults to None.
            batt (int, optional): battery charging level of the neigbor node. Defaults to None.
            port (int, optional): port address of the neigbor node. Defaults to None.
            tosinkdist (int, optional): Distance (number of hops) to the neariest sink. Defaults to None.
        """
        self.dist = dist
        self.addr = Addr(ct.BROADCAST_ADDR) if addr is None else addr
        self.rssi = int(ct.DEFAULT) if rssi is None else rssi
        self.port = port # tuple (Address, port)
        self.tosinkdist = ct.DIST_MAX + 1 if tosinkdist is None else tosinkdist
        # self.color = color # default is black
    
    def getDist(self):
        return self.dist
        
    def getAddr(self):
        return self.addr
    
    def getRssi(self):
        return self.rssi
    
    def getPort(self):
        return self.port
    
    def getToSinkDist(self):
        return self.tosinkdist

    def __str__(self) -> str:
        return f'Dist: {self.dist} Addr: {self.addr.__str__()} RSSI: {self.rssi} Port: {self.port} ToSinkDist: {self.tosinkdist}'
    # def getColorInt(self):
    #     return getColorInt(self.color)

    # def getColorVal(self):
    #     return self.color


# --- Neighbour report pagination / reassembly -------------------------------
# Pure helpers (no sockets/wall clock): the report path in node.py sends
# one REPORT packet per page; receivers/tests reassemble with these.
# Page dicts carry page/pages/total so completeness is checkable instead
# of silently truncating at 26 neighbours.

def _sorted_items(neighbours):
    """Deterministic (key, value) list for a mapping, else list(items)."""
    if isinstance(neighbours, Mapping):
        return [(k, neighbours[k]) for k in sorted(neighbours, key=str)]
    return list(neighbours)


def neighbor_pages(neighbours, config: Optional[Config] = None,
                   page_size: Optional[int] = None) -> List[Dict]:
    """Split neighbours into report pages of at most 26 entries.

    ``neighbours`` may be a mapping (node neighbour table; pages hold
    ``(key, Neighbor)`` pairs in sorted-key order) or any iterable.
    Enhanced: every neighbour appears exactly once across the pages.
    Legacy: more than 26 neighbours collapse to a single empty,
    ``truncated`` page -- the audited zero-neighbour defect, labelled.
    """
    cfg = get_config(config)
    size = int(page_size) if page_size is not None \
        else int(cfg.max_neighbours_per_report)
    if size <= 0:
        raise ValueError("page_size must be > 0")
    items = _sorted_items(neighbours)
    if cfg.legacy and len(items) > size:
        return [{"page": 0, "pages": 1, "total": 0, "neighbors": [],
                 "neighbours": [], "truncated": True}]
    chunks = [items[i:i + size] for i in range(0, len(items), size)] or [[]]
    return [{"page": i, "pages": len(chunks), "total": len(items),
             "neighbors": chunk, "neighbours": chunk, "truncated": False}
            for i, chunk in enumerate(chunks)]


# British-spelling alias, matching the audit/core terminology.
neighbour_pages = neighbor_pages


def reassemble_neighbors(pages: Iterable[Dict]) -> list:
    """Reassemble pages from :func:`neighbor_pages`, validating that the
    set is complete and the neighbour count matches the declared total.
    Raises ``ValueError`` on missing/duplicate pages or count mismatch,
    so a lost page can never masquerade as a sparse neighbourhood."""
    pages = list(pages)
    if not pages:
        raise ValueError("no neighbour pages to reassemble")
    declared = pages[0]["pages"]
    if sorted(pg["page"] for pg in pages) != list(range(declared)):
        raise ValueError("incomplete neighbour pages: got pages %s of %d"
                         % (sorted(pg["page"] for pg in pages), declared))
    if any(pg["pages"] != declared or pg["total"] != pages[0]["total"]
           for pg in pages):
        raise ValueError("inconsistent neighbour page headers")
    out = []
    for pg in sorted(pages, key=lambda pg: pg["page"]):
        out.extend(pg.get("neighbors", pg.get("neighbours", [])))
    if len(out) != pages[0]["total"]:
        raise ValueError("neighbour count mismatch: reassembled %d, "
                         "declared total %d" % (len(out), pages[0]["total"]))
    return out


reassemble_neighbours = reassemble_neighbors


def paginate_neighbor_table(table: Mapping,
                            config: Optional[Config] = None) -> List[Dict]:
    """Split a node neighbour table into per-REPORT sub-tables, each
    small enough for ``ReportPacket.setNeighbors`` (<=26 entries).
    Legacy dense tables yield one empty sub-table (zero reported)."""
    return [dict(page["neighbors"])
            for page in neighbor_pages(table, config=config)]


paginate_neighbour_table = paginate_neighbor_table


def reassemble_neighbor_table(pages: Iterable[Dict]) -> Dict:
    """Inverse of paginating a neighbour table: merge page dicts (or
    page sub-tables) back into one table, rejecting duplicate keys."""
    pages = list(pages)
    if pages and all(isinstance(pg, Mapping) and "page" in pg
                     for pg in pages):
        items = reassemble_neighbors(pages)
    else:
        items = []
        for sub in pages:
            items.extend(_sorted_items(sub))
    table = {}
    for key, value in items:
        if key in table:
            raise ValueError("duplicate neighbour key %r across pages"
                             % (key,))
        table[key] = value
    return table


reassemble_neighbour_table = reassemble_neighbor_table
