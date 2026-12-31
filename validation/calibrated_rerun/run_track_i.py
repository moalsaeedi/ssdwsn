"""Track I calibrated protocol-fidelity replay with RPL self-healing
baseline and costly imperfect telemetry (29 Dec 2026).

Epoch episodes replicated as in validation/protocol_rerun/run_track_i.py
(six discriminating conditions, both splits, both semantics,
confirmatory seeds, snapshot at epoch 59 (late, pre-rollback;
previous replay also used epoch 35, dropped here for budget), 120 s frozen
protocol replay per snapshot, same mappings), with three changes:

1. Calibrated protocol preset (common.CALIBRATED_PRESET) instead of
   uncalibrated defaults.
2. RPL self-healing in the replay: auto_recompute_on_fault=True arms
   let DIO/DIS/DAO/Trickle parent repair run during the snapshot
   (MAC-failure and parent-death triggers); False arms suppress it,
   as in the previous replay. Epoch agents: co_control replayed both ways (bridge to the
   previous no-RPL replay), decoupled with RPL on; do_nothing
   (no motion, no network repair)
   replayed with RPL on as the self-healing-only baseline.
3. Costly imperfect telemetry epoch variant (co_control_costly;
   decoupled costly not run, budget): policy perception of corrupt set, hotspot set
   and telemetry-stale flag is delayed one action epoch (30 s),
   estimated robot poses carry extra Gaussian noise (sigma 3 m), a
   telemetry refresh is charged as a poll (2 controller packets per
   alive static node) and fails to clear staleness with p=0.30.
   Replayed with RPL on. Motion targeting still uses the true
   connected graph for uncovered-task computation (World.connected),
   a stated remaining optimism of the epoch layer.

Pass proxy as before: mean snapshot coverage proxy and mean snapshot
data PDR each >= 0.90, epoch harm/collisions carried over.
"""
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROG = HERE.parents[1]
I_PROTO = next((p for p in [PROG / "swarmsd-wsn",
                            PROG / "tracks" / "I-swarm-robotics" / "prototype"]
                if p.exists()), PROG / "swarmsd-wsn")
PLATFORM = next((p for p in [PROG / "agent-repair-benchmark" / "platform",
                             PROG / "tracks" / "platform-fast-simulator"]
                 if p.exists()), PROG / "agent-repair-benchmark" / "platform")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(I_PROTO))
sys.path.insert(0, str(PLATFORM))

from common import CALIBRATED_PRESET, CALIBRATED_PRESET_NAME

CONDITIONS = [
    (("node_death",), 3, 1),
    (("link_loss", "node_death"), 2, 13),
    (("node_death", "energy_hotspot"), 3, 11),
    (("localisation_drift", "node_death"), 3, 10),
    (("controller_partition", "stuck_robot"), 3, 8),
    (("faulty_telemetry", "rule_corruption"), 3, 12),
]
SPLITS = ("seen_random_geometric", "unseen_clustered")
SEMS = ("legacy_fixed_5s_phase_shift", "corrected_variable_period")
REPEATS = 3
SNAP_EPOCHS = (59,)  # late snapshot only, budgeted; epoch metrics full-episode
SNAP_SIM_TIME = 130.0
TRAFFIC_START = 10.0
# epoch agent -> RPL replay variants
AGENT_RPL = {
    "decoupled": (True,),
    "co_control": (False, True),
    "do_nothing": (True,),
    "co_control_costly": (True,),
}
TELEMETRY_I = {"perception_delay_action_epochs": 1,
               "est_pose_noise_sigma_m": 3.0,
               "refresh_poll_ctrl_packets_per_alive_static": 2,
               "refresh_fail_p": 0.30}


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


def _policy_step(w, agent):
    from swarm.sim import _move_coverage, _network_repair
    base = agent.replace("_costly", "")
    if base == "decoupled":
        _move_coverage(w, joint=False)
        _network_repair(w, joint=False)
    elif base == "co_control":
        _network_repair(w, joint=True)
        _move_coverage(w, joint=True)
    # do_nothing: abstain


def run_epoch_episode(agent, faults, severity, sem, split, seed):
    """Replicate epoch episode; return (world, snaps, epoch metrics)."""
    from swarm import EpisodeConfig
    from swarm.sim import EPOCHS, FAULT_EPOCH, World

    costly = agent.endswith("_costly")
    cfg = EpisodeConfig(agent=agent.replace("_costly", ""),
                        faults=faults, severity=severity,
                        semantics=sem, split=split, seed=seed,
                        harder=True, tier="primary_core",
                        guardrail_variant="estimated_graph")
    w = World(cfg)
    rng = random.Random(seed ^ 0x1CE5)
    perceived = {"corrupt": set(), "hotspot": set(),
                 "telemetry_stale": False}
    refresh_polls = 0
    refresh_poll_ctrl = 0
    snaps = {}
    covs, pdrs = [], []
    for ep in range(EPOCHS):
        if ep == FAULT_EPOCH:
            w.inject()
        if ep >= FAULT_EPOCH and ep % 3 == 0:
            if costly:
                true = {"corrupt": set(w.corrupt),
                        "hotspot": set(w.hotspot),
                        "telemetry_stale": w.telemetry_stale}
                perc_corrupt_before = set(perceived["corrupt"])
                w.corrupt = set(perceived["corrupt"])
                w.hotspot = set(perceived["hotspot"])
                w.telemetry_stale = perceived["telemetry_stale"]
                w.est_rpos = [(x + rng.gauss(0, 3.0),
                               y + rng.gauss(0, 3.0))
                              for x, y in w.est_rpos]
                refreshes_before = w.refreshes
                _policy_step(w, agent)
                # Merge action effects back into true state.
                rerouted = perc_corrupt_before - set(w.corrupt)
                true["corrupt"] -= rerouted
                if w.refreshes > refreshes_before:
                    refresh_polls += w.refreshes - refreshes_before
                    alive_static = sum(w.alive)
                    poll = 2 * alive_static * \
                        (w.refreshes - refreshes_before)
                    refresh_poll_ctrl += poll
                    w.ctrl_packets += poll
                    if rng.random() < TELEMETRY_I["refresh_fail_p"]:
                        true["telemetry_stale"] = \
                            true["telemetry_stale"] or \
                            perceived["telemetry_stale"]
                    else:
                        true["telemetry_stale"] = False
                w.corrupt = true["corrupt"]
                w.hotspot = true["hotspot"]
                w.telemetry_stale = true["telemetry_stale"]
                w._update_estimates()
                w._conn_cache = {}
                perceived = {"corrupt": set(w.corrupt),
                             "hotspot": set(w.hotspot),
                             "telemetry_stale": w.telemetry_stale}
            else:
                _policy_step(w, agent)
        cov, pdr = w.epoch(ep)
        if ep >= FAULT_EPOCH:
            covs.append(cov)
            pdrs.append(pdr)
        if ep in SNAP_EPOCHS:
            snaps[ep] = {
                "rpos": list(w.rpos), "alive": list(w.alive),
                "ralive": list(w.ralive), "quar": list(w.quarantined),
                "rquar": list(w.rquarantined),
                "corrupt": sorted(w.corrupt),
                "agg": list(w.aggregate), "tti": w.report_tti,
                "link_cut": w.link_cut,
                "partition_x": w.partition_x,
                "bridged": bool(getattr(w, "partition_bridged", False)),
            }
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
        "refresh_polls": refresh_polls,
        "refresh_poll_ctrl_packets": refresh_poll_ctrl,
    }
    return w, snaps, epoch


def replay_snapshot(w, s, sem, seed, rpl):
    from fastsim import ProtocolConfig, SimConfig, Simulator
    from fastsim.faults import Fault
    from fastsim.topology import NodeSpec, Topology
    from swarm.sim import RADIO_R, SENSE_R

    nodes = [NodeSpec("sink", w.sink, is_sink=True, batt=9_000_000.0)]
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
    tti_ms = s["tti"] if sem == "legacy_fixed_5s_phase_shift" \
        else s["tti"] * 3.33
    scfg = SimConfig(seed=seed, sim_time=SNAP_SIM_TIME,
                     warmup=TRAFFIC_START, ant_range=RADIO_R,
                     reporting_semantics=sem,
                     action_space_version=2, protocol_fidelity=True,
                     auto_recompute_on_fault=rpl,
                     protocol=ProtocolConfig(**CALIBRATED_PRESET),
                     report_tti_ms=tti_ms,
                     sensor_start=TRAFFIC_START,
                     report_start=TRAFFIC_START)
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
        if nid != "sink" and nid.startswith("s"):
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
    return {
        "n_nodes": len(nodes) - 1,
        "pf_pdr": round(m["pdr"], 4),
        "pf_coverage": round(cov_pf, 4),
        "pf_ctrl_packets": m["ctrl_total_packets"],
        "pf_energy_mc": round(m["total_energy_mc"], 1),
        "pf_reports_delivered": m["reports_delivered"],
        "pf_reports_generated": m["reports_generated"],
        "pf_orphaned": m["orphaned_live_nodes"],
        "pf_dio_tx": m.get("pf_dio_tx"),
        "pf_dao_tx": m.get("pf_dao_tx"),
        "pf_dis_tx": m.get("pf_dis_tx"),
        "pf_parent_repairs": m.get("pf_parent_repairs"),
        "pf_parent_repairs_failed": m.get("pf_parent_repairs_failed"),
        "pf_collisions": m.get("pf_collisions"),
    }


def run_scenario(args):
    faults, severity, cond_idx, sem, split, rep = args
    seed = seed_for(cond_idx, rep, split)
    out = []
    for agent, rpl_variants in AGENT_RPL.items():
        w, snaps, epoch = run_epoch_episode(
            agent, faults, severity, sem, split, seed)
        for rpl in rpl_variants:
            snap_rows = []
            for ep, s in sorted(snaps.items()):
                r = replay_snapshot(w, s, sem, seed, rpl)
                r["epoch"] = ep
                snap_rows.append(r)
            pf_cov = sum(r["pf_coverage"] for r in snap_rows) / len(snap_rows)
            pf_pdr = sum(r["pf_pdr"] for r in snap_rows) / len(snap_rows)
            out.append({
                "agent": agent, "rpl_self_healing": rpl,
                "fault": "+".join(faults), "severity": severity,
                "semantics": sem, "split": split, "rep": rep,
                "seed": seed, "epoch": epoch, "snapshots": snap_rows,
                "pf_coverage": round(pf_cov, 4),
                "pf_pdr": round(pf_pdr, 4),
                "pf_energy_mc_per_120s": round(
                    sum(r["pf_energy_mc"] for r in snap_rows)
                    / len(snap_rows), 1),
                "pf_ctrl_packets_per_120s": round(
                    sum(r["pf_ctrl_packets"] for r in snap_rows)
                    / len(snap_rows), 1),
                "pf_parent_repairs_per_120s": round(
                    sum(r["pf_parent_repairs"] or 0 for r in snap_rows)
                    / len(snap_rows), 2),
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
    print(f"scenarios={len(tasks)}", flush=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, part in enumerate(ex.map(run_scenario, tasks)):
            rows.extend(part)
            print(f"scenarios {i + 1}/{len(tasks)} rows={len(rows)} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
            (HERE / "track_i_partial.json").write_text(
                json.dumps({"rows": rows}, indent=1))
    out = HERE / "track_i_rows.json"
    out.write_text(json.dumps(
        {"design": {"conditions": [[list(f), s] for f, s, _ in CONDITIONS],
                    "splits": SPLITS, "semantics": SEMS,
                    "agent_rpl": {k: list(v) for k, v in AGENT_RPL.items()},
                    "repeats": REPEATS, "snapshot_epochs": SNAP_EPOCHS,
                    "snapshot_sim_time_s": SNAP_SIM_TIME,
                    "calibrated_preset_name": CALIBRATED_PRESET_NAME,
                    "calibrated_preset": CALIBRATED_PRESET,
                    "telemetry_i": TELEMETRY_I,
                    "wall_s": round(time.time() - t0, 1)},
         "rows": rows}, indent=1))
    print(f"wrote {out} rows={len(rows)} wall={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
