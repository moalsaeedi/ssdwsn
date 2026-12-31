"""Cross-check ssdwsn.sim against the ns-3.41 lr-wpan replay in validation/crossval.

Reproduces the ns-3 scenario of validation/crossval/CROSS_VALIDATION.md:
archived 25/50/100-mote topologies, 100 m unit-disk links, 600 s, seeds 5/6/7,
Poisson data (mean 10 s) from 30 s, reports every 5 s from 30 s, beacons every
5 s from 5 s, static BFS routes to the sink (protocol.static_routes, no
reactive flow setup).

Two timing arms as in ns-3: "jitter" (random phase per node, broadcast
beacons) and "sync" (all nodes report and beacon at the same instant, beacons
fanned out as acknowledged unicasts to neighbours that are not closer to the
sink, the SSDWSN emulator's behaviour). Each arm runs with
co-channel rejection disabled (ns-3 lr-wpan has none: equal-power collisions
are decoded with the BER curve alone) and with the simulator's default 3 dB.

    python validation/simulator/run_ns3_crosscheck.py [-j 4] [--sizes 25 50 100]

Writes validation/simulator/results/ns3_crosscheck.json and prints a table.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)

from ssdwsn.sim import Network, SimConfig  # noqa: E402

NS3 = os.path.join(REPO, "validation", "crossval", "results", "ns3_runs.json")
TOPO = os.path.join(REPO, "validation", "crossval", "topologies", "sim_topo%d.json")
SEEDS = [5, 6, 7]
METRICS = ["pdr", "delay_mean_ms", "report_pdr", "report_delay_mean_ms"]
NS3_KEYS = {"pdr": "pdr_data", "delay_mean_ms": "mean_delay_data_ms",
            "report_pdr": "pdr_report", "report_delay_mean_ms": "mean_delay_report_ms"}
NS3_MODE = {"jitter": "jitter-broadcast", "sync": "legacy-sync-fanout"}


def scenario(size, timing, ccr):
    return SimConfig.from_dict({
        "name": "ns3-crosscheck-%d-%s" % (size, timing),
        "sim_time": 600, "warmup": 30, "sample_interval": 0,
        "topology": {"type": "file", "path": TOPO % size, "position_scale": 1.0},
        "radio": {"propagation": "unit_disk", "unit_disk_range_m": 100.0,
                  "shadowing_std_db": 0.0, "fading_std_db": 0.0, "co_channel_rejection_db": ccr,
                  # 802.15.4 MAC (11 B) + 6LoWPAN IPHC/UDP (~14 B): mean on-air frame
                  # ~60 B, as measured in the ns-3 replay (58 B)
                  "mac_overhead_bytes": 25},
        "protocol": {"beacon_interval": 5.0, "report_interval": 5.0, "jitter": 0.0,
                     "timer_phase": "random" if timing == "jitter" else "sync",
                     "beacon_start": 5.0 if timing == "jitter" else 6.5,
                     "report_start": 30.0 if timing == "jitter" else 31.5,
                     "beacon_mode": "broadcast" if timing == "jitter" else "fanout",
                     "default_route_to_sink": True, "static_routes": True},
        "traffic": {"model": "poisson", "interval": 10.0, "payload_bytes": 20, "start": 30.0,
                    "destination": "sink"},
    })


def run_one(args):
    size, timing, ccr, seed = args
    s = Network(scenario(size, timing, ccr), "shortest-path", seed=seed).run()
    return {"size": size, "timing": timing, "ccr_db": ccr, "seed": seed, **{m: s[m] for m in METRICS},
            "collisions": s["collisions"], "retransmissions": s["retransmissions"], "wall_s": s["wall_time_s"]}


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100])
    args = ap.parse_args()
    tasks = [(n, t, c, s) for n in args.sizes for t in ("jitter", "sync") for c in (None, 3.0) for s in SEEDS]
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(run_one, tasks))
    ns3 = json.load(open(NS3))
    table = []
    for n in args.sizes:
        for t in ("jitter", "sync"):
            ref = [r for r in ns3 if r["n_motes"] == n and r["mode"] == NS3_MODE[t]]
            line = {"size": n, "timing": t, "ns3": {m: mean([r[NS3_KEYS[m]] for r in ref]) for m in METRICS}}
            for c in (None, 3.0):
                sel = [r for r in rows if r["size"] == n and r["timing"] == t and r["ccr_db"] == c]
                line["sim_ccr_%s" % ("off" if c is None else "3dB")] = {m: mean([r[m] for r in sel]) for m in METRICS}
            table.append(line)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "ns3_crosscheck.json"), "w") as f:
        json.dump({"runs": rows, "table": table}, f, indent=1)
    hdr = "%-5s %-6s | %-28s | %-28s | %-28s" % ("motes", "timing", "ns-3.41 (PDR, delay ms, report PDR, delay)",
                                              "sim, no CCR (ns-3 equivalent)", "sim, 3 dB CCR (default)")
    print(hdr)
    for line in table:
        cells = []
        for k in ("ns3", "sim_ccr_off", "sim_ccr_3dB"):
            v = line[k]
            cells.append("%.3f %5.1f %.3f %6.1f" % (v["pdr"], v["delay_mean_ms"], v["report_pdr"], v["report_delay_mean_ms"]))
        print("%-5d %-6s | %-28s | %-28s | %-28s" % (line["size"], line["timing"], *cells))


if __name__ == "__main__":
    main()
