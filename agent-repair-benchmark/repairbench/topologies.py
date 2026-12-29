"""Topology families and the seen / unseen split.

Seen families may be used for tuning, prompt development and RL training.
Unseen families are held out entirely, so generalisation claims are about
a family the agent was never tuned on, not only a new seed.
"""
import math
import random
import sys
from pathlib import Path

_PLATFORM = next((p for p in (Path(__file__).resolve().parents[1] / "platform",
                              Path(__file__).resolve().parents[3] / "platform-fast-simulator")
                  if (p / "fastsim").is_dir()),
                 Path(__file__).resolve().parents[1] / "platform")
if str(_PLATFORM) not in sys.path:
    sys.path.insert(0, str(_PLATFORM))

from fastsim.topology import NodeSpec, Topology, random_topology

SEEN_FAMILIES = ("random_geometric", "grid")
UNSEEN_FAMILIES = ("clustered", "corridor", "sink_edge")
ALL_FAMILIES = SEEN_FAMILIES + UNSEEN_FAMILIES


def validate_split(split, family):
    if split == "seen" and family not in SEEN_FAMILIES:
        raise ValueError(f"family {family!r} is not in the seen split {SEEN_FAMILIES}")
    if split == "unseen" and family not in UNSEEN_FAMILIES:
        raise ValueError(f"family {family!r} is not in the unseen split {UNSEEN_FAMILIES}")
    if split not in ("seen", "unseen"):
        raise ValueError(f"split must be 'seen' or 'unseen', got {split!r}")


def _connected_fraction(topo, ant_range=100.0):
    dist, _ = topo.sink_distances(ant_range)
    motes = [n for n in topo.nodes if not n.is_sink]
    return sum(1 for n in motes if n.node_id in dist) / max(len(motes), 1)


def _build(family, n_motes, seed, area_side_m=None):
    rng = random.Random(f"{family}:{seed}:{n_motes}")
    if family == "random_geometric":
        return random_topology(n_motes, seed=seed)
    if family == "sink_edge":
        side = 55.0 * math.sqrt(n_motes)
        return random_topology(n_motes, seed=seed, area=(side, side),
                               sink_pos=(0.0, side / 2))
    nodes = []
    if family == "grid":
        cols = math.ceil(math.sqrt(n_motes))
        spacing = 60.0
        sink_pos = ((cols - 1) * spacing / 2, (cols - 1) * spacing / 2)
        nodes.append(NodeSpec("1.0.0", sink_pos, is_sink=True, batt=9_000_000.0))
        i = 0
        for r in range(cols):
            for c in range(cols):
                if i >= n_motes:
                    break
                i += 1
                nodes.append(NodeSpec(f"1.0.{i}",
                                      (c * spacing + rng.uniform(-15, 15),
                                       r * spacing + rng.uniform(-15, 15))))
    elif family == "clustered":
        side = area_side_m if area_side_m else 70.0 * math.sqrt(n_motes)
        centres = [(side * 0.25, side * 0.5), (side * 0.75, side * 0.5)]
        nodes.append(NodeSpec("1.0.0", (side / 2, side / 2), is_sink=True,
                              batt=9_000_000.0))
        for i in range(1, n_motes + 1):
            cx, cy = centres[i % 2]
            nodes.append(NodeSpec(f"1.0.{i}",
                                  (rng.gauss(cx, side * 0.13),
                                   rng.gauss(cy, side * 0.13))))
    elif family == "corridor":
        length = 55.0 * n_motes / 2.5
        nodes.append(NodeSpec("1.0.0", (0.0, 0.0), is_sink=True,
                              batt=9_000_000.0))
        for i in range(1, n_motes + 1):
            nodes.append(NodeSpec(f"1.0.{i}",
                                  (rng.uniform(0, length),
                                   rng.gauss(0, 45.0))))
    else:
        raise ValueError(f"unknown topology family {family!r}")
    return Topology(nodes=nodes, settings={"family": family, "seed": seed},
                    source=f"repairbench:{family}")


def make_topology(family, n_motes, seed, min_connected=0.9, area_side_m=None):
    """Deterministic family topology. Retries with derived seeds until at
    least min_connected of motes can reach the sink, so an instance is not
    silently impossible. The attempt count is recorded in settings."""
    if family not in ALL_FAMILIES:
        raise ValueError(f"unknown topology family {family!r}")
    for attempt in range(50):
        topo = _build(family, n_motes, seed + attempt * 100003, area_side_m=area_side_m)
        frac = _connected_fraction(topo)
        if frac >= min_connected:
            topo.settings = dict(topo.settings or {})
            topo.settings.update({"family": family, "seed": seed,
                                  "attempt": attempt,
                                  "area_side_m": area_side_m,
                                  "connected_fraction": frac})
            topo.source = f"repairbench:{family}:seed{seed}"
            return topo
    raise RuntimeError(f"could not build connected {family} topology "
                       f"for n={n_motes} seed={seed}")
