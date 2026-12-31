"""Run time and delivery as the network grows, at a constant node density.

Each size is the random100.json scenario scaled up: the deployment area grows
with the number of nodes so that the density stays that of 100 nodes on
250 m x 250 m, and larger networks get more sinks. One run per size and
period, link-quality controller, seed 1, 300 s simulated (120 s warm-up).

    python examples/scalability.py                       # 100, 250, 500, 1000 nodes; 5 s and 30 s periods
    python examples/scalability.py --nodes 100 250 --periods 5

The results table in docs/SIMULATOR.md ("Scale and run time") was made with
this script.
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ssdwsn.sim import Network, SimConfig

SINKS = {100: 1, 250: 1, 500: 2, 1000: 4}


def config(base, nodes, period):
    side = 250.0 * math.sqrt(nodes / 100.0)
    return base.copy(**{
        "topology.nodes": nodes,
        "topology.sinks": SINKS.get(nodes, max(1, nodes // 250)),
        "topology.width": side,
        "topology.height": side,
        "protocol.report_interval": float(period),
        "protocol.beacon_interval": float(period),
        "sim_time": 300,
        "warmup": 120,
    })


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nodes", type=int, nargs="+", default=[100, 250, 500, 1000])
    ap.add_argument("--periods", type=float, nargs="+", default=[5.0, 30.0],
                    help="beacon and report period(s), s")
    ap.add_argument("--controller", default="link-quality")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    base = SimConfig.from_json(os.path.join(here, "scenarios", "random100.json"))
    print("%6s %6s %8s %10s %7s %11s %8s %10s" % ("nodes", "sinks", "period", "wall (s)", "pdr",
                                                   "report_pdr", "hops", "ctrl/data"))
    for period in args.periods:
        for n in args.nodes:
            cfg = config(base, n, period)
            t = time.time()
            s = Network(cfg, args.controller, seed=args.seed).run()
            wall = time.time() - t
            ratio = s["control_frames"] / max(1, s["data_frames"])
            print("%6d %6d %7.0fs %10.1f %7.3f %11.3f %8.1f %10.1f" % (
                n, cfg.topology.sinks, period, wall, s["pdr"], s["report_pdr"], s["hops_mean"], ratio),
                flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
