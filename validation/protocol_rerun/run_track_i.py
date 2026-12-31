"""Track I protocol-fidelity cross-replay (29 Dec 2026).

The Track I epoch model has no packets, so policies cannot be rerun
inside fastsim. Instead each epoch episode is replicated exactly
(same World, same policy functions, confirmatory seeds and settings)
while capturing topology snapshots at epochs 35 and 59 (post-fault,
pre-rollback). Each snapshot is replayed as a frozen fastsim
protocol-fidelity topology for 120 s of traffic:

- static motes and robots alive and not quarantined become motes at
  their snapshot positions; dead and quarantined nodes are excluded;
- sink at the field centre, ant_range 42 m (the epoch radio range),
  action_space_version=2, protocol_fidelity=True, default
  ProtocolConfig, no agent (frozen policy state);
- aggregation flags map per static node; reporting semantics map with
  the epoch offered load preserved: legacy period 5 s with phase from
  the epoch report interval, corrected period tti_ms/1000*3.33 s as in
  the epoch model (so co-control 3000 ms maps to a 9.99 s period);
- remaining corrupted-rule nodes map to fastsim quarantine
  (blackhole, no own traffic), which is stronger than the epoch model
  where corruption only removes the node's own delivery;
- link-loss region and unbridged controller partition map to
  per-link loss probability 1 on pairs the epoch model cuts (both
  endpoints inside the link-cut circle; links crossing the partition
  line). A bridged partition maps to no cut, as in the epoch model;
- hotspot drain, faulty telemetry, stuck robot and localisation
  drift have no packet-level mapping; they enter only through the
  snapshot state (deaths, positions) they produced.

Subset: the six pre-stated discriminating conditions, both splits,
both semantics, repeats 0..4 of the confirmatory seed scheme,
decoupled against co-control. That is 120 scenarios per agent, 240
snapshots per agent. Epoch pass, coverage and energy are recomputed
from the replicated episode and checked against the confirmatory
row definition (mean post-fault coverage and PDR at least 0.90, zero
collisions, zero harmful actions).

Protocol-fidelity pass proxy: mean snapshot coverage proxy at least
0.90 and mean snapshot data PDR at least 0.90, with the epoch harm
and collision counts carried over (the replay has no motion, so it
cannot generate new harm). Coverage proxy: fraction of tasks with at
least one covering node (static within 26 m or robot within 26 m)
that delivered at least one data packet in the snapshot window.
"""
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROG = HERE.parents[1]
I_PROTO = next((c for c in (HERE.parents[1] / "swarmsd-wsn",
                            PROG / "tracks" / "I-swarm-robotics" / "prototype")
                if (c / "swarm").is_dir()),
               PROG / "tracks" / "I-swarm-robotics" / "prototype")
PLATFORM = next((c for c in (HERE.parents[1] / "agent-repair-benchmark" / "platform",
                             PROG / "tracks" / "platform-fast-simulator")
                 if (c / "fastsim").is_dir()),
                PROG / "tracks" / "platform-fast-simulator")
sys.path.insert(0, str(I_PROTO))
sys.path.insert(0, str(PLATFORM))

# Confirmatory seed scheme (run_confirmatory.py): base 240000, offset 37.
CONDITIONS = [  # (faults, severity, confirmatory condition index)
    (("node_death",), 3, 1),
    (("link_loss", "node_death"), 2, 13),
    (("node_death", "energy_hotspot"), 3, 11),
    (("localisation_drift", "node_death"), 3, 10),
    (("controller_partition", "stuck_robot"), 3, 8),
    (("faulty_telemetry", "rule_corruption"), 3, 12),
]
SPLITS = ("seen_random_geometric", "unseen_clustered")
SEMS = ("legacy_fixed_5s_phase_shift", "corrected_variable_period")
AGENTS = ("decoupled", "co_control")
REPEATS = 5
SNAP_EPOCHS = (35, 59)
SNAP_SIM_TIME = 130.0
TRAFFIC_START = 10.0


def seed_for(cond_idx, rep, split):
    return 240000 + 37 + cond_idx * 1009 + rep * 101 + \
        (0 if split.startswith("seen") else 500)


class _NoOpPolicy:
    name = "frozen_snapshot"
    needs_telemetry = False
    acts_during_controller_failure = False

    def reset(self, topology, config):
        pass

    def act(self, t, telemetry):
        return []


def run_scenario(args):
    faults, severity, cond_idx, sem, split, rep = args
    from swarm import EpisodeConfig
    from swarm.sim import (EPOCHS, FAULT_EPOCH, RADIO_R, SENSE_R, World,
                           _move_coverage, _network_repair)
    from fastsim import SimConfig, Simulator
    from fastsim.faults import Fault
    from fastsim.topology import NodeSpec, Topology

    seed = seed_for(cond_idx, rep, split)
    out = []
    for agent in AGENTS:
        cfg = EpisodeConfig(agent=agent, faults=faults, severity=severity,
                            semantics=sem, split=split, seed=seed,
                            harder=True, tier="primary_core",
                            guardrail_variant="estimated_graph")
        w = World(cfg)
        snaps = {}
        covs, pdrs = [], []
        for ep in range(EPOCHS):
            if ep == FAULT_EPOCH:
                w.inject()
            if ep >= FAULT_EPOCH and ep % 3 == 0:
                if agent == "decoupled":
                    _move_coverage(w, joint=False)
                    _network_repair(w, joint=False)
                else:
                    _network_repair(w, joint=True)
                    _move_coverage(w, joint=True)
            cov, pdr = w.epoch(ep)
            if ep >= FAULT_EPOCH:
                covs.append(cov)
                pdrs.append(pdr)
            if ep in SNAP_EPOCHS:
                snaps[ep] = {
                    "rpos": list(w.rpos), "alive": list(w.alive),
                    "ralive": list(w.ralive),
                    "quar": list(w.quarantined),
                    "rquar": list(w.rquarantined),
                    "corrupt": sorted(w.corrupt),
                    "agg": list(w.aggregate), "tti": w.report_tti,
                    "link_cut": w.link_cut,
                    "partition_x": w.partition_x,
                    "bridged": bool(getattr(w, "partition_bridged", False)),
                }
        # End-of-episode rollback, as in run_episode: charges return
        # propulsion. Snapshots above are pre-rollback.
        w.rollback()
        mean_cov = sum(covs) / len(covs)
        mean_pdr = sum(pdrs) / len(pdrs)
        epoch = {
            "passed": bool(mean_cov >= 0.90 and mean_pdr >= 0.90
                           and w.collisions == 0 and w.harmful == 0),
            "coverage": round(mean_cov, 4), "pdr": round(mean_pdr, 4),
            "energy_mc": round(w.energy), "propulsion_mc": round(w.propulsion),
            "ctrl_packets": round(w.ctrl_packets),
            "harmful": w.harmful, "collisions": w.collisions,
            "prevented": w.prevented,
        }
        snap_rows = []
        for ep, s in sorted(snaps.items()):
            nodes = [NodeSpec("sink", w.sink, is_sink=True,
                              batt=9_000_000.0)]
            pos = {}
            for i, p in enumerate(w.pos):
                if s["alive"][i] and not s["quar"][i]:
                    nid = f"s{i}"
                    pos[nid] = p
                    nodes.append(NodeSpec(nid, p))
            for i, p in enumerate(s["rpos"]):
                if s["ralive"][i] and not s["rquar"][i]:
                    nid = f"r{i}"
                    pos[nid] = p
                    nodes.append(NodeSpec(nid, p))
            # Epoch offered-load preserving reporting mapping.
            if sem == "legacy_fixed_5s_phase_shift":
                tti_ms = s["tti"]
            else:
                tti_ms = s["tti"] * 3.33
            scfg = SimConfig(seed=seed, sim_time=SNAP_SIM_TIME,
                             warmup=TRAFFIC_START, ant_range=RADIO_R,
                             reporting_semantics=sem,
                             action_space_version=2, protocol_fidelity=True,
                             auto_recompute_on_fault=False,
                             report_tti_ms=tti_ms,
                             sensor_start=TRAFFIC_START,
                             report_start=TRAFFIC_START)
            # Map epoch link cuts to per-link loss probability 1.
            faults_pf = []
            ids = list(pos)
            for a_i, a in enumerate(ids):
                for b in ids[a_i + 1:]:
                    pa, pb = pos[a], pos[b]
                    if math.dist(pa, pb) > RADIO_R:
                        continue
                    cut = False
                    if s["link_cut"]:
                        cx, cy, r = s["link_cut"]
                        if (math.dist(pa, (cx, cy)) < r
                                and math.dist(pb, (cx, cy)) < r):
                            cut = True
                    if (s["partition_x"] is not None and not s["bridged"]
                            and (pa[0] - s["partition_x"])
                            * (pb[0] - s["partition_x"]) < 0):
                        cut = True
                    if cut:
                        faults_pf.append(Fault("link_loss", 0.0, 0.0,
                                               f"{a}|{b}", 1.0))
                        faults_pf.append(Fault("link_loss", 0.0, 0.0,
                                               f"{b}|{a}", 1.0))
            sim = Simulator(Topology(nodes=nodes), scfg,
                            policy=_NoOpPolicy(), faults=faults_pf)
            for nid, st in sim.nodes.items():
                if nid == "sink":
                    continue
                if nid.startswith("s"):
                    i = int(nid[1:])
                    st.aggregate = bool(s["agg"][i])
                    if i in s["corrupt"]:
                        st.quarantined = True
            m = sim.run().metrics
            delivered_src = {nid for t, nid in sim.delivered_records
                             if t >= TRAFFIC_START}
            cov_pf = sum(
                1 for task in w.tasks
                if any(math.dist(p, task) <= SENSE_R and nid in delivered_src
                       for nid, p in pos.items())) / len(w.tasks)
            snap_rows.append({
                "epoch": ep, "n_nodes": len(nodes) - 1,
                "n_corrupt_mapped": len(s["corrupt"]),
                "n_cut_links": len(faults_pf) // 2,
                "pf_pdr": round(m["pdr"], 4),
                "pf_coverage": round(cov_pf, 4),
                "pf_ctrl_packets": m["ctrl_total_packets"],
                "pf_energy_mc": round(m["total_energy_mc"], 1),
                "pf_reports_delivered": m["reports_delivered"],
                "pf_reports_generated": m["reports_generated"],
                "pf_orphaned": m["orphaned_live_nodes"],
                "pf_collisions": m.get("pf_collisions"),
                "pf_mac_retry_exhausted": m.get("pf_mac_retry_exhausted"),
            })
        pf_cov = sum(r["pf_coverage"] for r in snap_rows) / len(snap_rows)
        pf_pdr = sum(r["pf_pdr"] for r in snap_rows) / len(snap_rows)
        pf_energy = sum(r["pf_energy_mc"] for r in snap_rows) / len(snap_rows)
        out.append({
            "agent": agent, "fault": "+".join(faults),
            "severity": severity, "semantics": sem, "split": split,
            "rep": rep, "seed": seed, "epoch": epoch,
            "snapshots": snap_rows,
            "pf_coverage": round(pf_cov, 4), "pf_pdr": round(pf_pdr, 4),
            "pf_energy_mc_per_120s": round(pf_energy, 1),
            "pf_ctrl_packets_per_120s": round(
                sum(r["pf_ctrl_packets"] for r in snap_rows)
                / len(snap_rows), 1),
            "pf_pass_proxy": bool(pf_cov >= 0.90 and pf_pdr >= 0.90
                                  and epoch["collisions"] == 0
                                  and epoch["harmful"] == 0),
        })
    return out


def main():
    tasks = [(faults, sev, idx, sem, split, rep)
             for faults, sev, idx in CONDITIONS
             for sem in SEMS for split in SPLITS
             for rep in range(REPEATS)]
    assert len(tasks) == 120, len(tasks)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, part in enumerate(ex.map(run_scenario, tasks)):
            rows.extend(part)
            if (i + 1) % 20 == 0:
                print(f"scenarios {i + 1}/120 rows={len(rows)} "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)
    out = HERE / "track_i_rows.json"
    out.write_text(json.dumps(
        {"design": {"conditions": [[list(f), s] for f, s, _ in CONDITIONS],
                    "splits": SPLITS, "semantics": SEMS, "agents": AGENTS,
                    "repeats": REPEATS, "snapshot_epochs": SNAP_EPOCHS,
                    "snapshot_sim_time_s": SNAP_SIM_TIME,
                    "traffic_start_s": TRAFFIC_START,
                    "wall_s": round(time.time() - t0, 1)},
         "rows": rows}, indent=1))
    print(f"wrote {out} rows={len(rows)} wall={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
