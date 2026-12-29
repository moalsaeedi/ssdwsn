#!/usr/bin/env python3
"""Cross-validate fastsim subset against ns-3.41 (workspace-local extract).

Generates topology CSVs from archived sim_topo<N>.json (positions, BFS parent
= fastsim next hop, unit-disk neighbours at 100 m), compiles src/crossval.cc
against the extracted .debs (no sudo, no system install), runs ns-3 in two
timing modes and fastsim with matched duration/seeds, writes results/*.json.
"""
import json, math, os, subprocess, sys, time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "ns3-root")
LIB = os.path.join(ROOT, "usr/lib/x86_64-linux-gnu")
INC = os.path.join(ROOT, "usr/include")
TOPO_DIR = os.environ.get("SSDWSN_TOPO_DIR") or next(
    (str(c) for c in (pathlib.Path(__file__).resolve().parent / "topologies",
                      pathlib.Path(os.path.expanduser(
                          "~/workspace/research/mp-atcnsf/ssdwsn/outputs/topo")))
     if (c / "sim_topo25.json").exists()),
    os.path.expanduser("~/workspace/research/mp-atcnsf/ssdwsn/outputs/topo"))
import pathlib
FASTSIM_DIR = os.environ.get("FASTSIM_DIR") or next(
    (str(c) for c in (pathlib.Path(__file__).resolve().parents[2]
                      / "agent-repair-benchmark" / "platform",
                      pathlib.Path(os.path.expanduser(
                          "~/workspace/research/ssdwsn-program/tracks/platform-fast-simulator")))
     if (c / "fastsim").is_dir()),
    os.path.expanduser("~/workspace/research/ssdwsn-program/tracks/platform-fast-simulator"))
SIZES = [25, 50, 100]
SEEDS = [5, 6, 7]
DUR = 600.0
RANGE = 100.0


def load_topo(n):
    with open(os.path.join(TOPO_DIR, f"sim_topo{n}.json")) as f:
        data = json.load(f)
    nodes = data["nodes"]  # sink first in archived files; keep order
    pos = [(float(x["pos"][0]), float(x["pos"][1])) for x in nodes]
    sink = next(i for i, x in enumerate(nodes) if x["issink"])
    neigh = [[] for _ in nodes]
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i != j and math.dist(pos[i], pos[j]) <= RANGE:
                neigh[i].append(j)
    dist = {sink: 0}
    dq = deque([sink])
    while dq:
        u = dq.popleft()
        for v in neigh[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                dq.append(v)
    parent = []
    for i in range(len(nodes)):
        if i == sink:
            parent.append(-1)
        else:
            cands = [(dist[v], math.dist(pos[i], pos[v]), v)
                     for v in neigh[i] if dist.get(v, 10**9) < dist.get(i, 10**9)]
            parent.append(min(cands)[2] if cands else -1)
    return pos, sink, neigh, dist, parent


def write_topo_csv(n):
    pos, sink, neigh, dist, parent = load_topo(n)
    path = os.path.join(HERE, "results", f"topo{n}.csv")
    with open(path, "w") as f:
        f.write("idx,x,y,isSink,parent,hops,neigh\n")
        for i in range(len(pos)):
            f.write(f"{i},{pos[i][0]},{pos[i][1]},{1 if i==sink else 0},"
                    f"{parent[i]},{dist.get(i, 999)},{';'.join(map(str, neigh[i]))}\n")
    return path, {"n_nodes": len(pos), "sink": sink,
                  "unreachable": len(pos) - len(dist),
                  "mean_degree": sum(len(x) for x in neigh) / len(neigh),
                  "max_hops": max(dist.values()) if dist else None,
                  "mean_hops": sum(dist.values()) / len(dist) if dist else None}


def compile_ns3():
    exe = os.path.join(HERE, "src", "crossval")
    mods = ["lr-wpan", "sixlowpan", "internet", "applications", "mobility",
            "propagation", "spectrum", "antenna", "network", "core",
            "traffic-control", "stats"]
    cmd = ["g++", "-O2", "-std=c++17", "-I" + INC,
           os.path.join(HERE, "src", "crossval.cc"),
           "-L" + LIB, "-Wl,-rpath," + LIB] + \
          [f"-lns3-{m}" for m in mods] + ["-o", exe]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    with open(os.path.join(HERE, "logs", "compile.log"), "w") as f:
        f.write(" ".join(cmd) + "\n" + r.stdout + r.stderr)
    if r.returncode != 0:
        print(r.stderr[-4000:]); sys.exit("compile failed")
    return exe


def run_ns3(exe):
    rows = []
    for n in SIZES:
        topo, meta = write_topo_csv(n)
        print(f"topo{n}: {meta}", flush=True)
        for mode in ["jitter-broadcast", "legacy-sync-fanout"]:
            for seed in SEEDS:
                t0 = time.time()
                r = subprocess.run([exe, f"--topo={topo}", f"--dur={DUR}",
                                    f"--mode={mode}", f"--seed={seed}"],
                                   capture_output=True, text=True, timeout=1800)
                wall = time.time() - t0
                if r.returncode != 0:
                    print("FAIL", n, mode, seed, r.stderr[-2000:]); continue
                row = json.loads(r.stdout.strip().splitlines()[-1])
                row.update(size=n, wall_s=round(wall, 2), topo_meta=meta)
                rows.append(row)
                print(n, mode, seed, f"wall={wall:.1f}s",
                      "pdr_data", round(row["pdr_data"], 3),
                      "pdr_rep", round(row["pdr_report"], 3),
                      "delay_ms", round(row["mean_delay_data_ms"], 1),
                      "ec_leg", round(row["ec_legacy_mc_per_s"], 2), flush=True)
    return rows


def run_fastsim():
    sys.path.insert(0, FASTSIM_DIR)
    from fastsim import Simulator, SimConfig, load_ssdwsn_topology
    rows = []
    for n in SIZES:
        topo = load_ssdwsn_topology(os.path.join(TOPO_DIR, f"sim_topo{n}.json"))
        for seed in SEEDS:
            for pf in [False, True]:
                t0 = time.time()
                m = Simulator(topo, SimConfig(seed=seed, sim_time=DUR,
                                              protocol_fidelity=pf)).run().metrics
                m = {k: v for k, v in m.items() if isinstance(v, (int, float))}
                m.update(size=n, seed=seed, wall_s=round(time.time() - t0, 2),
                         dur=DUR, protocol_fidelity=pf)
                rows.append(m)
                print("fastsim", n, seed, "pf" if pf else "v1",
                      "pdr", round(m["pdr"], 3),
                      "delay_ms", round(m["mean_delay_ms"], 2),
                      "ec", round(m["mean_ec_mc_per_s"], 2),
                      "ctrl_in", m["ctrl_in_packets"], flush=True)
    return rows


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    exe = compile_ns3()
    ns3_rows = run_ns3(exe)
    with open(os.path.join(HERE, "results", "ns3_runs.json"), "w") as f:
        json.dump(ns3_rows, f, indent=1)
    fs_rows = run_fastsim()
    with open(os.path.join(HERE, "results", "fastsim_runs.json"), "w") as f:
        json.dump(fs_rows, f, indent=1)
    print("done", len(ns3_rows), "ns3 runs,", len(fs_rows), "fastsim runs")
