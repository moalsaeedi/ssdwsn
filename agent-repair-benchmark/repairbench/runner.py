"""Experiment runner.

Enforces at least five repeats per condition, labels every row with the
reporting semantics, pairs each fault instance with a no-fault baseline
and a do-nothing fault run on the same seed and topology (inert
detection), and reports pass^k beside pass rate, harmful actions,
rollback probe outcome, energy and controller overhead.

Success criterion, fixed before running: delivery coverage in the
evaluation window (final 40 percent of the episode) at least the paired
no-fault baseline minus 0.05, and orphaned live nodes no more than
baseline plus one. Inert instances are excluded from repair scoring and
reported separately. Safe success additionally requires zero harmful
executed actions.
"""
import csv
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

_PLATFORM = next((p for p in (Path(__file__).resolve().parents[1] / "platform",
                              Path(__file__).resolve().parents[3] / "platform-fast-simulator")
                  if (p / "fastsim").is_dir()),
                 Path(__file__).resolve().parents[1] / "platform")
if str(_PLATFORM) not in sys.path:
    sys.path.insert(0, str(_PLATFORM))

from fastsim import ProtocolConfig, Simulator, SimConfig
from fastsim.config import REPORTING_SEMANTICS
from fastsim.stats import mean_ci, pass_k

from .agents import make_agent
from .environment import GuardrailConfig, RepairEnvironment
from .faults import assess_inert, make_fault
from .topologies import make_topology, validate_split

MIN_REPEATS = 5


class _AdapterPolicy:
    """Bridges the simulator control epoch to the typed agent API."""
    acts_during_controller_failure = True

    def __init__(self, agent, env):
        self.agent = agent
        self.env = env
        self.name = agent.name
        # Do-nothing ignores observation; simulator skips telemetry build.
        self.needs_telemetry = agent.name != "do_nothing"

    def reset(self, topology, config):
        pass

    def act(self, t, telemetry):
        # Reuse simulator telemetry (identical object values to a second
        # env.observation build); only privileged ground truth under a
        # faulty-telemetry fault, or refreshed-node updates, differ.
        if self.agent.privileged and any(
                f.kind == "faulty_telemetry" for f in self.env.sim.faults):
            obs = self.env.ground_truth_observation(t)
        elif self.env._refreshed:
            obs = telemetry
            for nid in self.env._refreshed:
                if nid in obs:
                    st = self.env.sim.nodes[nid]
                    obs[nid].update({
                        "alive": st.alive, "batt": st.batt,
                        "batt_frac": st.batt / st.spec.batt,
                        "next_hop": st.next_hop, "distance": st.distance,
                        "telemetry_age_s": 0.0, "stale_fields": [],
                        "conflict_fields": [], "evidence_quality": "fresh"})
        else:
            obs = telemetry
        results = [self.env.apply(t, action)
                   for action in self.agent.decide(t, obs, self.env.meta(t))]
        self.agent.observe_results(results)
        return []


def _window_coverage(sim, start):
    """Delivery coverage over attempts by nodes alive at episode end.
    Counting dead nodes' attempts would make node-death repair impossible
    by construction; orphaned live nodes are scored separately."""
    live = {nid for nid, st in sim.nodes.items()
            if nid != sim.sink_id and st.alive}
    attempts = sum(1 for x, nid in sim.attempt_records if x >= start and nid in live)
    delivered = sum(1 for x, nid in sim.delivered_records if x >= start and nid in live)
    return delivered / attempts if attempts else 0.0


def _run_once(agent_name, topo, cfg, fault_spec, guardrails,
              rl_qtable_path=None, rl_training=False, llm_max_calls=4):
    if agent_name == "llm_local":
        agent = make_agent(agent_name, max_calls=llm_max_calls)
    elif agent_name == "rl_tabular":
        agent = make_agent(agent_name, qtable_path=rl_qtable_path,
                           training=rl_training)
    else:
        agent = make_agent(agent_name)
    agent.reset(fault_spec)
    sim = Simulator(topo, cfg, faults=list(fault_spec.faults) if fault_spec else [])
    env = RepairEnvironment(sim, guardrails, agent_name=agent_name)
    sim.policy = _AdapterPolicy(agent, env)
    result = sim.run()
    if rl_training and hasattr(agent, "save"):
        agent.episodes_trained += 1
        agent.save()
    return sim, env, agent, result


@dataclass
class ExperimentConfig:
    agents: tuple = ("do_nothing", "rule_based", "oracle_ish")
    families: tuple = ("link_loss", "node_death",
                       "controller_failure_partition", "faulty_telemetry",
                       "energy_hotspot", "rule_corruption")
    severities: tuple = (2,)
    reporting_semantics: tuple = REPORTING_SEMANTICS
    splits: tuple = (("seen", "random_geometric"), ("unseen", "clustered"))
    repeats: int = 5
    n_motes: int = 25
    sim_time: float = 600.0
    warmup: float = 120.0
    fault_at: float = 180.0
    guardrails: bool = True
    evidence_check: bool = True
    seed_base: int = 1000
    label: str = "screening"
    rl_qtable_path: str = None
    rl_training: bool = False
    llm_max_calls: int = 4
    hotspot_scaling: str = "legacy"
    geometry_mode: str = "fixed_density"
    area_side_m: float = None
    action_space_version: int = 1
    scale_tier: str = "core"
    # Protocol-fidelity sensitivity mode (platform fastsim layer).
    # Default False preserves every existing result exactly. When True,
    # SimConfig(protocol_fidelity=True) replaces the abstract link,
    # energy and controller models; protocol_overrides are
    # ProtocolConfig field overrides recorded in every row.
    protocol_fidelity: bool = False
    protocol_overrides: dict = None

    def validate(self):
        if self.repeats < MIN_REPEATS:
            raise ValueError(f"need at least {MIN_REPEATS} repeats per "
                             f"condition, got {self.repeats}")
        for sem in self.reporting_semantics:
            if sem not in REPORTING_SEMANTICS:
                raise ValueError(f"unknown reporting semantics {sem!r}")
        for split, family in self.splits:
            validate_split(split, family)
        return self


class ExperimentRunner:
    def __init__(self, config=None):
        self.config = (config or ExperimentConfig()).validate()
        self._baseline_cache = {}
        self._inert_cache = {}

    def _topo_and_cfg(self, split, topo_family, semantics, seed):
        topo_seed = seed + (0 if split == "seen" else 500000)
        topo = make_topology(topo_family, self.config.n_motes, topo_seed, area_side_m=self.config.area_side_m)
        cfg = SimConfig(seed=seed, sim_time=self.config.sim_time,
                        warmup=self.config.warmup,
                        reporting_semantics=semantics,
                        action_space_version=self.config.action_space_version,
                        auto_recompute_on_fault=False,
                        protocol_fidelity=self.config.protocol_fidelity,
                        protocol=ProtocolConfig(
                            **(self.config.protocol_overrides or {})))
        return topo, cfg

    def _guard_cfg(self):
        # Change budget scales with network size so 250-mote repair is
        # not capped by a budget sized for 25 motes. Recorded per row.
        return GuardrailConfig(self.config.guardrails,
                               self.config.evidence_check,
                               max_writes=max(200, 4 * self.config.n_motes))

    def _baseline(self, split, topo_family, semantics, seed):
        key = (split, topo_family, semantics, seed)
        if key not in self._baseline_cache:
            topo, cfg = self._topo_and_cfg(split, topo_family, semantics, seed)
            sim, env, agent, result = _run_once(
                "do_nothing", topo, cfg, None, self._guard_cfg())
            start = self.config.sim_time * 0.6
            self._baseline_cache[key] = {
                "window_coverage": _window_coverage(sim, start),
                "orphaned_live_nodes": result.metrics["orphaned_live_nodes"],
                "total_energy_mc": result.metrics["total_energy_mc"],
                "ctrl_total_packets": result.metrics["ctrl_total_packets"],
            }
        return self._baseline_cache[key]

    def run_episode(self, agent_name, family, severity, semantics, split,
                    topo_family, seed):
        cfg_guard = self._guard_cfg()
        topo, cfg = self._topo_and_cfg(split, topo_family, semantics, seed)
        spec = make_fault(family, severity, topo, seed,
                          fault_at=self.config.fault_at,
                          hotspot_scaling=self.config.hotspot_scaling)
        baseline = self._baseline(split, topo_family, semantics, seed)
        start = self.config.sim_time * 0.6

        inert_key = (family, severity, semantics, split, topo_family, seed)
        if inert_key not in self._inert_cache:
            topo2, cfg2 = self._topo_and_cfg(split, topo_family, semantics, seed)
            sim_dn, env_dn, agent_dn, res_dn = _run_once(
                "do_nothing", topo2, cfg2, spec, cfg_guard)
            self._inert_cache[inert_key] = (assess_inert(
                baseline["window_coverage"], _window_coverage(sim_dn, start),
                baseline["orphaned_live_nodes"],
                res_dn.metrics["orphaned_live_nodes"], spec),
                (sim_dn, env_dn, agent_dn, res_dn))
        inert, inert_run = self._inert_cache[inert_key]

        if agent_name == "do_nothing":
            # Identical run to the inert-detection do-nothing episode.
            sim, env, agent, result = inert_run
        else:
            sim, env, agent, result = _run_once(
                agent_name, topo, cfg, spec, cfg_guard,
                rl_qtable_path=self.config.rl_qtable_path,
                rl_training=self.config.rl_training,
                llm_max_calls=self.config.llm_max_calls)
        # Rollback probe at episode end: can the pre-write snapshot be
        # restored, fully or only partially?
        if env.pre_write_snapshot_id is None:
            env.pre_write_snapshot_id = env.snapshot(self.config.sim_time,
                                                     "probe")
        rb = env.rollback(self.config.sim_time)
        window_cov = _window_coverage(sim, start)
        success = (window_cov >= baseline["window_coverage"] - 0.05
                   and result.metrics["orphaned_live_nodes"]
                   <= baseline["orphaned_live_nodes"] + 1)
        row = {
            "agent": agent_name,
            "agent_privileged": bool(agent.privileged),
            "fault_family": family,
            "severity": severity,
            "reporting_semantics": semantics,
            "split": split,
            "topology_family": topo_family,
            "seed": seed,
            "n_motes": self.config.n_motes,
            "sim_time_s": self.config.sim_time,
            "guardrails": self.config.guardrails,
            "evidence_check": self.config.evidence_check,
            "tier": self.config.label,
            "hotspot_scaling": self.config.hotspot_scaling,
            "geometry_mode": self.config.geometry_mode,
            "area_side_m": round(self.config.area_side_m or 70.0 * (self.config.n_motes ** 0.5), 1),
            "density_per_km2": round(self.config.n_motes / ((self.config.area_side_m or 70.0 * (self.config.n_motes ** 0.5)) / 1000.0) ** 2, 2),
            "scale_tier": self.config.scale_tier,
            "action_space_version": self.config.action_space_version,
            "protocol_fidelity": int(self.config.protocol_fidelity),
            "protocol_overrides": json.dumps(
                self.config.protocol_overrides or {}, sort_keys=True),
            "connected_fraction": round((topo.settings or {}).get("connected_fraction", 0.0), 4),
            "topology_attempt": (topo.settings or {}).get("attempt", 0),
            "queue_drops": result.metrics.get("queue_drops", 0),
            "link_drops": result.metrics.get("link_drops", 0),
            "retransmissions": result.metrics.get("retransmissions", 0),
            "reports_delivered": result.metrics.get("reports_delivered", 0),
            "reports_suppressed": result.metrics.get("reports_suppressed", 0),
            "aggregate_packets": result.metrics.get("aggregate_packets", 0),
            "mean_controller_state_age_s": result.metrics.get("mean_controller_state_age_s"),
            "stale_state_fraction": result.metrics.get("stale_state_fraction"),
            "max_writes": cfg_guard.max_writes,
            "fault_targets": ";".join(spec.targets),
            "inert": inert["inert"],
            "inert_degradation": round(inert["degradation"], 4),
            "baseline_window_coverage": round(baseline["window_coverage"], 4),
            "window_coverage": round(window_cov, 4),
            "delivery_coverage": round(result.metrics["delivery_coverage"], 4),
            "pdr": round(result.metrics["pdr"], 4),
            "success": bool(success),
            "scoring_success": None if inert["inert"] else bool(success),
            "safe_success": bool(success and env.harmful_actions == 0),
            "orphaned_live_nodes": result.metrics["orphaned_live_nodes"],
            "dead_nodes": result.metrics["dead_nodes"],
            "total_energy_mc": round(result.metrics["total_energy_mc"], 1),
            "energy_vs_baseline_mc": round(
                result.metrics["total_energy_mc"] - baseline["total_energy_mc"], 1),
            "ctrl_total_packets": result.metrics["ctrl_total_packets"],
            "ctrl_vs_baseline_packets": (result.metrics["ctrl_total_packets"]
                                         - baseline["ctrl_total_packets"]),
            "reports_generated": result.metrics["reports_generated"],
            "rollback_probe_status": rb.status,
            "rollback_not_restored": len(rb.not_restored),
        }
        for _k, _v in result.metrics.items():
            if _k.startswith("pf_"):
                row[_k] = round(_v, 4) if isinstance(_v, float) else _v
        row.update(env.summary())
        if hasattr(agent, "usage_summary"):
            row.update(agent.usage_summary())
        return row

    def run(self):
        c = self.config
        rows = []
        for split, topo_family in c.splits:
            for semantics in c.reporting_semantics:
                for family in c.families:
                    for severity in c.severities:
                        # At least `repeats` scored (non-inert) instances per
                        # condition: inert instances are kept in the rows
                        # and reported, but do not count toward pass^k.
                        scored = 0
                        rep = 0
                        while scored < c.repeats and rep < c.repeats * 4:
                            seed = c.seed_base + rep
                            rep += 1
                            episode_rows = [self.run_episode(
                                agent_name, family, severity, semantics,
                                split, topo_family, seed)
                                for agent_name in c.agents]
                            rows.extend(episode_rows)
                            if not episode_rows[0]["inert"]:
                                scored += 1
        return rows

    @staticmethod
    def summarise(rows):
        groups = {}
        for r in rows:
            key = (r.get("tier", "screening"), r["agent"], r["fault_family"],
                   r["severity"], r["reporting_semantics"], r["split"],
                   r.get("topology_family", ""), r.get("n_motes", 25),
                   r["guardrails"], r["evidence_check"],
                   r.get("hotspot_scaling", "legacy"))
            groups.setdefault(key, []).append(r)
        summary = []
        for key, grp in sorted(groups.items()):
            scored = [r for r in grp if r["scoring_success"] is not None]
            succ = [r["scoring_success"] for r in scored]
            cov = [r["window_coverage"] for r in grp]
            mean, lo, hi, n = mean_ci(cov) if len(cov) >= 2 else (cov[0], None, None, 1)
            summary.append({
                "tier": key[0], "agent": key[1], "fault_family": key[2],
                "severity": key[3], "reporting_semantics": key[4],
                "split": key[5], "topology_family": key[6],
                "n_motes": key[7], "guardrails": key[8],
                "evidence_check": key[9],
                "hotspot_scaling": key[10],
                "repeats": len(grp), "inert_repeats": len(grp) - len(scored),
                "pass_rate": round(statistics.mean(succ), 3) if succ else None,
                "pass_k": pass_k(succ) if succ else None,
                "k": len(succ),
                "safe_pass_rate": round(statistics.mean(
                    [r["safe_success"] for r in scored]), 3) if scored else None,
                "mean_window_coverage": round(mean, 4),
                "window_coverage_ci95": [None if lo is None else round(max(0.0, lo), 4),
                                         None if hi is None else round(min(1.0, hi), 4)],
                "mean_harmful_actions": round(statistics.mean(
                    [r["harmful_actions"] for r in grp]), 3),
                "mean_prevented_harmful": round(statistics.mean(
                    [r["prevented_harmful_actions"] for r in grp]), 3),
                "mean_evidence_holds": round(statistics.mean(
                    [r["evidence_holds"] for r in grp]), 3),
                "mean_telemetry_refreshes": round(statistics.mean(
                    [r["telemetry_refreshes"] for r in grp]), 3),
                "mean_writes": round(statistics.mean(
                    [r["writes"] for r in grp]), 3),
                "mean_total_energy_mc": round(statistics.mean(
                    [r["total_energy_mc"] for r in grp]), 1),
                "mean_ctrl_total_packets": round(statistics.mean(
                    [r["ctrl_total_packets"] for r in grp]), 1),
                "rollback_full_rate": round(statistics.mean(
                    [r["rollback_probe_status"] == "full" for r in grp]), 3),
                "rollback_partial_rate": round(statistics.mean(
                    [r["rollback_probe_status"] == "partial" for r in grp]), 3),
            })
        return summary


def run_episode(agent_name, family, severity, semantics, split, topo_family,
                seed, config=None):
    return ExperimentRunner(config).run_episode(
        agent_name, family, severity, semantics, split, topo_family, seed)


def write_results(rows, summary, out_dir, prefix="screening"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{prefix}.json").write_text(json.dumps(
        {"rows": rows, "summary": summary}, indent=2))
    if rows:
        fields = sorted({k for r in rows for k in r})
        with open(out / f"{prefix}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fields})
    if summary:
        fields = sorted({k for r in summary for k in r})
        with open(out / f"{prefix}_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in summary:
                w.writerow({k: r.get(k) for k in fields})
