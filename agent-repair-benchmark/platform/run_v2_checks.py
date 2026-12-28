"""Action-space v2 discrimination checks.

1. Track D-style planner comparison: the six D profiles, both reporting
   semantics, nominal and high traffic, five paired repeats, scored
   under a stated intent with a freshness constraint. Under v1 these
   profiles tied; under v2 they must separate.
2. Track F core subset under v2: do-nothing against rule-based repair,
   six fault families, severity 2, both semantics, seen split, five
   scored repeats, via the unmodified Track F runner with only the
   SimConfig factory patched to opt into v2.

Writes results/action_space_v2.json and .csv. Local only.
"""
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "F-agent-repair-benchmark" / "prototype"))

from fastsim import (CORRECTED_REPORTING, LEGACY_REPORTING, SimConfig,
                     Simulator)
from fastsim.policies import Action, Policy
from repairbench.topologies import make_topology

PROFILES = (
    ("safe_default", 1500.0, False, "shortest"),
    ("report_slow", 5000.0, False, "shortest"),
    ("report_mid_agg", 3000.0, True, "shortest"),
    ("agg_only", 1500.0, True, "shortest"),
    ("energy_reroute", 3000.0, True, "energy"),
    ("aggressive", 5000.0, True, "energy"),
)


class ProfilePolicy(Policy):
    def __init__(self, tti, aggregate, reroute):
        self.tti, self.aggregate, self.reroute = tti, aggregate, reroute
        self.name = "profile"

    def act(self, t, telemetry):
        actions = []
        for nid, obs in telemetry.items():
            if obs["is_sink"] or not obs["alive"]:
                continue
            next_hop = None
            if self.reroute == "energy":
                cands = [v for v in obs["neighbors"]
                         if telemetry[v]["alive"]
                         and telemetry[v]["distance"] < obs["distance"]]
                if cands:
                    best = max(cands, key=lambda v:
                               telemetry[v]["batt_frac"]
                               - 0.02 * telemetry[v]["distance"])
                    next_hop = best if best != obs["next_hop"] else None
            actions.append(Action(nid, next_hop=next_hop,
                                  report_tti_ms=self.tti,
                                  aggregate=self.aggregate))
        return actions


def intent(metrics):
    """Stated intent: coverage, freshness, energy, controller caps."""
    feasible = (metrics["delivery_coverage"] >= 0.90
                and metrics["mean_controller_state_age_reachable_s"] <= 10.0
                and metrics["total_energy_mc"] / 25 <= 6500
                and metrics["ctrl_total_packets"] / 25 <= 80)
    cost = (metrics["total_energy_mc"] / 25 / 5000
            + metrics["ctrl_total_packets"] / 25 / 100
            + 0.2 * metrics["mean_controller_state_age_reachable_s"]
            + 5 * max(0.0, 0.90 - metrics["delivery_coverage"]))
    return feasible, cost


def planner_rows():
    rows = []
    for semantics in (LEGACY_REPORTING, CORRECTED_REPORTING):
        for interval in (10.0, 2.5):
            for name, tti, agg, reroute in PROFILES:
                for seed in range(5):
                    topo = make_topology("random_geometric", 25, 1000 + seed)
                    cfg = SimConfig(seed=seed, sim_time=300, warmup=45,
                                    sensor_mean_interval=interval,
                                    reporting_semantics=semantics,
                                    action_space_version=2)
                    m = Simulator(topo, cfg,
                                  policy=ProfilePolicy(tti, agg, reroute)
                                  ).run().metrics
                    feasible, cost = intent(m)
                    rows.append({
                        "check": "planner", "profile": name,
                        "reporting_semantics": semantics,
                        "action_space_version": 2,
                        "sensor_mean_interval_s": interval, "seed": seed,
                        "intent_feasible": feasible,
                        "intent_cost": round(cost, 4),
                        **{k: round(v, 4) if isinstance(v, float) else v
                           for k, v in m.items()},
                    })
    return rows


def planner_summary(rows):
    groups = {}
    for r in rows:
        key = (r["reporting_semantics"], r["sensor_mean_interval_s"],
               r["profile"])
        groups.setdefault(key, []).append(r)
    summary = []
    for (sem, interval, profile), grp in sorted(groups.items()):
        def mean(k):
            return round(statistics.mean(g[k] for g in grp), 4)
        summary.append({
            "reporting_semantics": sem, "sensor_mean_interval_s": interval,
            "profile": profile, "repeats": len(grp),
            "feasible_rate": mean("intent_feasible"),
            "intent_cost": mean("intent_cost"),
            "delivery_coverage": mean("delivery_coverage"),
            "mean_delay_ms": mean("mean_delay_ms"),
            "energy_per_mote_mc": round(mean("total_energy_mc") / 25, 1),
            "ctrl_per_mote": round(mean("ctrl_total_packets") / 25, 2),
            "state_age_reachable_s": mean(
                "mean_controller_state_age_reachable_s"),
            "stale_state_fraction": mean("stale_state_fraction"),
            "reports_suppressed": mean("reports_suppressed"),
            "queue_drops": mean("queue_drops"),
            "retransmissions": mean("retransmissions"),
            "risky_actions": mean("risky_actions"),
            "harmful_actions": mean("harmful_actions"),
        })
    return summary


def track_f_rows():
    import repairbench.runner as runner
    original = runner.SimConfig

    def v2_config(**kwargs):
        kwargs["action_space_version"] = 2
        return original(**kwargs)

    runner.SimConfig = v2_config
    try:
        cfg = runner.ExperimentConfig(
            agents=("do_nothing", "rule_based"), severities=(2,),
            splits=(("seen", "random_geometric"),), repeats=5,
            label="action_space_v2_core")
        rows = runner.ExperimentRunner(cfg).run()
        summary = runner.ExperimentRunner.summarise(rows)
    finally:
        runner.SimConfig = original
    for r in rows:
        r["check"] = "track_f_core"
        r["action_space_version"] = 2
    return rows, summary


def main():
    rows = planner_rows()
    summary = planner_summary(rows)
    f_rows, f_summary = track_f_rows()
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    payload = {"planner_rows": rows, "planner_summary": summary,
               "track_f_rows": f_rows, "track_f_summary": f_summary}
    (out / "action_space_v2.json").write_text(json.dumps(payload, indent=2))
    with open(out / "action_space_v2_planner_summary.csv", "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print("PLANNER SUMMARY")
    for s in summary:
        print(s["reporting_semantics"][:6], s["sensor_mean_interval_s"],
              s["profile"], "feas", s["feasible_rate"],
              "cost", s["intent_cost"], "cov", s["delivery_coverage"],
              "E", s["energy_per_mote_mc"], "ctrl", s["ctrl_per_mote"],
              "age", s["state_age_reachable_s"],
              "supp", s["reports_suppressed"], "qd", s["queue_drops"],
              "retry", s["retransmissions"], "risky", s["risky_actions"])
    print("TRACK F CORE SUMMARY")
    for s in f_summary:
        print(s["agent"], s["fault_family"], s["reporting_semantics"][:6],
              "pass", s["pass_rate"], "pass_k", s["pass_k"],
              "cov", s["mean_window_coverage"],
              "harm", s["mean_harmful_actions"],
              "prevented", s["mean_prevented_harmful"])


if __name__ == "__main__":
    main()
