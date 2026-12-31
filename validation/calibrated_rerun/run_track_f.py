"""Track F calibrated protocol-fidelity rerun with RPL baseline and
costly imperfect telemetry (29 Dec 2026).

Same instance family as validation/protocol_rerun/run_track_f.py:
six core fault families, severities 2 and 3, seen/unseen splits, both
reporting semantics, confirmatory seed blocks (attempts 0..1 here,
2 repeats; trimmed for runtime, see REPEATS), 25 motes, 600 s, guardrails and evidence check on, capped
hotspot scaling, action space v1. All arms run in calibrated
protocol-fidelity mode (common.CALIBRATED_PRESET).

Arms (paired on identical instances):
- do_nothing:      no agent, RPL parent repair suppressed
                   (auto_recompute_on_fault=False), as confirmatory.
- rpl_only:        no agent, RPL self-healing on
                   (auto_recompute_on_fault=True: DIO/DIS/DAO/Trickle
                   parent repair, no agent writes).
- rule_omniscient: rule agent, RPL repair suppressed, free fresh
                   exact telemetry every control epoch (confirmatory
                   observation model, calibrated channel).
- rule_costly:     rule agent, RPL repair suppressed, costly imperfect
                   telemetry (common.TelemetryCache: 30 s delay, 25%
                   per-epoch missingness, battery/link-loss/distance
                   noise; refresh is a charged poll returning next
                   epoch with p=0.70) and estimated-graph guardrail
                   connectivity invariant.
- rule_rpl_costly: rule agent + RPL self-healing + costly telemetry.
                   Agent reroutes sync the RPL parent (DAO + Trickle
                   reset via _pf_on_parent_action), which the
                   environment layer otherwise bypasses.

Success: original criterion against the paired no-fault baseline in
the same calibrated mode (RPL suppressed, do-nothing), final-40%
window coverage >= baseline - 0.05 and orphans <= baseline + 1.
Inert assessed from the do_nothing arm, as in the confirmatory
runner. Executed harm is scored on ground truth in every arm; in
costly arms the guardrail decision uses the estimated graph, so
executed true harm can be nonzero.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROG = HERE.parents[1]
F_PROTO = next((p for p in [PROG / "agent-repair-benchmark",
                            PROG / "tracks" / "F-agent-repair-benchmark" / "prototype"]
                if p.exists()), PROG / "agent-repair-benchmark")
PLATFORM = next((p for p in [PROG / "agent-repair-benchmark" / "platform",
                             PROG / "tracks" / "platform-fast-simulator"]
                 if p.exists()), PROG / "agent-repair-benchmark" / "platform")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(F_PROTO))
sys.path.insert(0, str(PLATFORM))

from common import (CALIBRATED_PRESET, CALIBRATED_PRESET_NAME,
                    TELEMETRY, TelemetryCache)

FAMILIES = ("link_loss", "node_death", "controller_failure_partition",
            "faulty_telemetry", "energy_hotspot", "rule_corruption")
SEMS = ("legacy_fixed_5s_phase_shift", "corrected_variable_period")
SPLITS = (("seen", "random_geometric"), ("unseen", "clustered"))
REPEATS = 2  # trimmed from 3: calibrated always-on rule episodes with reroute loops circulate packets to TTL and cost 10-50x a do-nothing episode
ARMS = {  # arm -> (agent, rpl_self_healing, costly_telemetry)
    "do_nothing": ("do_nothing", False, False),
    "rpl_only": ("do_nothing", True, False),
    "rule_omniscient": ("rule_based", False, False),
    "rule_costly": ("rule_based", False, True),
    "rule_rpl_costly": ("rule_based", True, True),
}


def seed_bases():
    from run_confirmatory import build_cells
    out = {}
    for c in build_cells():
        if c["tier"] == "core" and c["severity"] in (2, 3):
            out[(c["family"], c["severity"], c["split"])] = c["seed_base"]
    return out


class _Adapter:
    """Policy bridge with optional costly telemetry and true-harm scoring."""

    acts_during_controller_failure = True

    def __init__(self, agent, env, sim, costly, seed):
        self.agent = agent
        self.env = env
        self.sim = sim
        self.costly = costly
        self.name = agent.name
        self.needs_telemetry = agent.name != "do_nothing"
        self.cache = TelemetryCache(seed) if costly else None
        self.true_harmful_executed = 0
        self.true_prevented = 0

    def reset(self, topology, config):
        pass

    def _true_harmful(self, action):
        # Ground-truth harm, replicating RepairEnvironment logic with
        # the true-graph connectivity invariant.
        from repairbench.environment import RepairEnvironment
        saved = self.env._would_orphan
        self.env._would_orphan = lambda *a, **k: \
            RepairEnvironment._would_orphan(self.env, *a, **k)
        try:
            return self.env._harmful_if_executed(action)
        finally:
            self.env._would_orphan = saved

    def act(self, t, telemetry):
        from repairbench.environment import ActionResult
        if self.costly:
            obs = self.cache.observe(t, telemetry)
            self.env.estimated_obs = obs
            # Evidence bypass only for polls that actually returned.
            self.env._refreshed = set(self.cache.refreshed_ok)
        elif self.env._refreshed:
            obs = telemetry
            for nid in self.env._refreshed:
                if nid in obs:
                    st = self.sim.nodes[nid]
                    obs[nid].update({
                        "alive": st.alive, "batt": st.batt,
                        "batt_frac": st.batt / st.spec.batt,
                        "next_hop": st.next_hop, "distance": st.distance,
                        "telemetry_age_s": 0.0, "stale_fields": [],
                        "conflict_fields": [], "evidence_quality": "fresh"})
        else:
            obs = telemetry
        actions = self.agent.decide(t, obs, self.env.meta(t))
        results = []
        for action in actions:
            if self.costly and action.kind == "request_telemetry_refresh":
                st = self.sim.nodes.get(action.node_id)
                hops = st.distance if st is not None and \
                    st.distance < 10 ** 8 else 3
                pkts, energy = self.cache.request_refresh(
                    t, action.node_id, hops)
                self.env.ctrl_messages += pkts
                self.sim.ctrl_out += pkts
                if st is not None:
                    st.batt = max(0.0, st.batt - energy)
                self.env.refreshes += 1
                results.append(ActionResult(
                    t, action.kind, action.node_id, "refreshed",
                    "poll charged, returns next epoch if delivered"))
                continue
            true_harm = self._true_harmful(action) \
                if getattr(action, "is_write", False) else False
            r = self.env.apply(t, action)
            if r.status == "executed":
                if true_harm:
                    self.true_harmful_executed += 1
                # Keep RPL parent state in sync with agent reroutes.
                if action.kind == "reroute_flow":
                    self.sim._pf_on_parent_action(t, action.node_id)
            elif true_harm and r.status in ("blocked", "held"):
                self.true_prevented += 1
            results.append(r)
        self.agent.observe_results(results)
        return []


def _make_env(sim, costly):
    from repairbench.environment import GuardrailConfig, RepairEnvironment

    class CalibratedEnv(RepairEnvironment):
        estimated_obs = None

        def _would_orphan(self, node_id, new_next_hop=None,
                          quarantine=None):
            if not costly or self.estimated_obs is None:
                return super()._would_orphan(node_id, new_next_hop,
                                              quarantine)
            # Estimated-graph invariant: connectivity over the
            # agent-visible (stale/noisy) alive/next-hop graph.
            obs = self.estimated_obs
            sink = self.sim.sink_id

            def reachable(override_node=None, override_next=None,
                          quar=None):
                children = {}
                for nid, o in obs.items():
                    if nid == sink or not o.get("alive"):
                        continue
                    if nid == quar or o.get("quarantined"):
                        continue
                    nh = override_next if nid == override_node \
                        else o.get("next_hop")
                    if nh is not None:
                        children.setdefault(nh, []).append(nid)
                seen = {sink}
                frontier = [sink]
                while frontier:
                    nxt = []
                    for u in frontier:
                        for v in children.get(u, []):
                            if v not in seen:
                                seen.add(v)
                                nxt.append(v)
                    frontier = nxt
                return seen

            before = reachable()
            after = reachable(node_id, new_next_hop, quarantine)
            return any(nid != quarantine and nid not in after
                       for nid in before)

    return CalibratedEnv(sim, GuardrailConfig(True, True, max_writes=200))


def run_episode(arm, family, severity, sem, split, topo_family, seed,
                baseline):
    from fastsim import ProtocolConfig, SimConfig, Simulator
    from repairbench.agents import make_agent
    from repairbench.faults import make_fault
    from repairbench.runner import _window_coverage
    from repairbench.topologies import make_topology

    agent_name, rpl, costly = ARMS[arm]
    topo_seed = seed + (0 if split == "seen" else 500000)
    topo = make_topology(topo_family, 25, topo_seed)
    cfg = SimConfig(seed=seed, sim_time=600.0, warmup=120.0,
                    reporting_semantics=sem, action_space_version=1,
                    auto_recompute_on_fault=rpl,
                    protocol_fidelity=True,
                    protocol=ProtocolConfig(**CALIBRATED_PRESET))
    spec = make_fault(family, severity, topo, seed, fault_at=180.0,
                      hotspot_scaling="capped")
    agent = make_agent(agent_name)
    agent.reset(spec)
    sim = Simulator(topo, cfg, faults=list(spec.faults))
    env = _make_env(sim, costly)
    adapter = _Adapter(agent, env, sim, costly, seed)
    sim.policy = adapter
    result = sim.run()
    if env.pre_write_snapshot_id is None:
        env.pre_write_snapshot_id = env.snapshot(600.0, "probe")
    rb = env.rollback(600.0)
    window_cov = _window_coverage(sim, 360.0)
    success = (window_cov >= baseline["window_coverage"] - 0.05
               and result.metrics["orphaned_live_nodes"]
               <= baseline["orphaned_live_nodes"] + 1)
    row = {
        "arm": arm, "agent": agent_name, "rpl_self_healing": rpl,
        "costly_telemetry": costly,
        "fault_family": family, "severity": severity,
        "reporting_semantics": sem, "split": split,
        "topology_family": topo_family, "seed": seed, "n_motes": 25,
        "baseline_window_coverage": round(baseline["window_coverage"], 4),
        "baseline_orphaned": baseline["orphaned_live_nodes"],
        "window_coverage": round(window_cov, 4),
        "delivery_coverage": round(result.metrics["delivery_coverage"], 4),
        "pdr": round(result.metrics["pdr"], 4),
        "success": bool(success),
        "orphaned_live_nodes": result.metrics["orphaned_live_nodes"],
        "dead_nodes": result.metrics["dead_nodes"],
        "total_energy_mc": round(result.metrics["total_energy_mc"], 1),
        "ctrl_total_packets": result.metrics["ctrl_total_packets"],
        "reports_generated": result.metrics["reports_generated"],
        "reports_delivered": result.metrics["reports_delivered"],
        "true_harmful_executed": adapter.true_harmful_executed,
        "true_prevented": adapter.true_prevented,
        "rollback_probe_status": rb.status,
    }
    for k, v in result.metrics.items():
        if k.startswith("pf_"):
            row[k] = round(v, 4) if isinstance(v, float) else v
    row.update(env.summary())
    if adapter.cache is not None:
        row.update(adapter.cache.summary())
    return row


def run_baseline(sem, split, topo_family, seed):
    from fastsim import ProtocolConfig, SimConfig, Simulator
    from repairbench.agents import make_agent
    from repairbench.runner import _window_coverage
    from repairbench.topologies import make_topology

    topo_seed = seed + (0 if split == "seen" else 500000)
    topo = make_topology(topo_family, 25, topo_seed)
    cfg = SimConfig(seed=seed, sim_time=600.0, warmup=120.0,
                    reporting_semantics=sem, action_space_version=1,
                    auto_recompute_on_fault=False,
                    protocol_fidelity=True,
                    protocol=ProtocolConfig(**CALIBRATED_PRESET))
    sim = Simulator(topo, cfg, faults=[])
    env = _make_env(sim, False)
    agent = make_agent("do_nothing")
    agent.reset(None)
    sim.policy = _Adapter(agent, env, sim, False, seed)
    result = sim.run()
    return {"window_coverage": _window_coverage(sim, 360.0),
            "orphaned_live_nodes": result.metrics["orphaned_live_nodes"],
            "pdr": result.metrics["pdr"],
            "ctrl_total_packets": result.metrics["ctrl_total_packets"],
            "total_energy_mc": result.metrics["total_energy_mc"]}


def run_base_cell(args):
    family, severity, split, topo_family, seed_base = args
    from repairbench.faults import assess_inert, make_fault
    from repairbench.topologies import make_topology
    rows = []
    for sem in SEMS:
        for rep in range(REPEATS):
            seed = seed_base + rep
            baseline = run_baseline(sem, split, topo_family, seed)
            inst_rows = {}
            for arm in ARMS:
                row = run_episode(arm, family, severity, sem, split,
                                  topo_family, seed, baseline)
                row["rep"] = rep
                inst_rows[arm] = row
            topo_seed = seed + (0 if split == "seen" else 500000)
            topo = make_topology(topo_family, 25, topo_seed)
            spec = make_fault(family, severity, topo, seed,
                              fault_at=180.0, hotspot_scaling="capped")
            dn = inst_rows["do_nothing"]
            inert = assess_inert(baseline["window_coverage"],
                                 dn["window_coverage"],
                                 baseline["orphaned_live_nodes"],
                                 dn["orphaned_live_nodes"], spec)
            for row in inst_rows.values():
                row["inert"] = inert["inert"]
                row["inert_degradation"] = round(inert["degradation"], 4)
                row["scoring_success"] = None if inert["inert"] \
                    else row["success"]
                rows.append(row)
    return rows


def main():
    bases = seed_bases()
    # Interleave families so checkpointed partial rows cover all
    # fault families early.
    tasks = [(fam, sev, split, topo, bases[(fam, sev, split)])
             for sev in (2, 3) for split, topo in SPLITS
             for fam in FAMILIES]
    assert len(tasks) == 24
    t0 = time.time()
    rows = []
    partial = HERE / "track_f_partial.json"
    if partial.exists():
        rows = json.loads(partial.read_text())["rows"]
        done = {(r["fault_family"], r["severity"], r["split"])
                for r in rows}
        # Only skip cells with the full row count.
        from collections import Counter
        counts = Counter((r["fault_family"], r["severity"], r["split"])
                         for r in rows)
        full = len(SEMS) * REPEATS * len(ARMS)
        done = {k for k, v in counts.items() if v >= full}
        rows = [r for r in rows
                if (r["fault_family"], r["severity"], r["split"]) in done]
        tasks = [t for t in tasks if t[:3] not in done]
        print(f"resuming: {len(rows)} rows, {len(tasks)} cells left",
              flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, part in enumerate(ex.map(run_base_cell, tasks)):
            rows.extend(part)
            print(f"base cell {i + 1}/{len(tasks)} rows={len(rows)} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
            (HERE / "track_f_partial.json").write_text(
                json.dumps({"rows": rows}, indent=1))
    out = HERE / "track_f_rows.json"
    out.write_text(json.dumps(
        {"design": {"families": FAMILIES, "severities": [2, 3],
                    "splits": SPLITS, "semantics": SEMS,
                    "arms": ARMS, "repeats": REPEATS,
                    "calibrated_preset_name": CALIBRATED_PRESET_NAME,
                    "calibrated_preset": CALIBRATED_PRESET,
                    "telemetry": TELEMETRY,
                    "seed_bases": {"|".join(map(str, k)): v
                                   for k, v in bases.items()},
                    "wall_s": round(time.time() - t0, 1)},
         "rows": rows}, indent=1))
    print(f"wrote {out} rows={len(rows)} wall={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
