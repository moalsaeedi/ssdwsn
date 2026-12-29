"""Regression tests for action_space_version=2.

Track D showed v1 profiles tie: aggregation was a no-op, rerouting
changed no measured metric, and corrected planners simply discovered
slow reporting. These tests lock in the v2 tradeoffs so that cannot
silently regress. v1 remains the default for existing track results.
"""
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # agent-repair-benchmark/
sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "F-agent-repair-benchmark" / "prototype"))

from fastsim import (CORRECTED_REPORTING, LEGACY_REPORTING, SimConfig,
                     Simulator)
from fastsim.policies import Action, Policy
from repairbench.topologies import make_topology


class Profile(Policy):
    def __init__(self, tti, aggregate, reroute="shortest"):
        self.tti, self.aggregate, self.reroute = tti, aggregate, reroute
        self.name = f"profile_{tti}_{aggregate}_{reroute}"

    def act(self, t, telemetry):
        actions = []
        for nid, obs in telemetry.items():
            if obs["is_sink"] or not obs["alive"]:
                continue
            next_hop = None
            if self.reroute in ("energy", "long"):
                cands = [v for v in obs["neighbors"]
                         if telemetry[v]["alive"]
                         and telemetry[v]["distance"] < obs["distance"]]
                if cands:
                    if self.reroute == "energy":
                        best = max(cands, key=lambda v:
                                   telemetry[v]["batt_frac"]
                                   - 0.02 * telemetry[v]["distance"])
                    else:  # deliberately lossy long hop
                        best = max(cands, key=lambda v:
                                   obs["link_loss_by_neighbor"].get(v, 0.0))
                    next_hop = best if best != obs["next_hop"] else None
            actions.append(Action(nid, next_hop=next_hop,
                                  report_tti_ms=self.tti,
                                  aggregate=self.aggregate))
        return actions


@lru_cache(maxsize=None)
def run(semantics, tti, aggregate, reroute, version=2, interval=10.0):
    """Mean metrics over five paired seeds, the programme repeat floor."""
    rows = []
    for seed in range(5):
        topo = make_topology("random_geometric", 25, 1000 + seed)
        cfg = SimConfig(seed=seed, sim_time=300, warmup=45,
                        sensor_mean_interval=interval,
                        reporting_semantics=semantics,
                        action_space_version=version)
        rows.append(Simulator(topo, cfg,
                              policy=Profile(tti, aggregate, reroute)
                              ).run().metrics)
    return {k: sum(r[k] for r in rows) / len(rows)
            for k in rows[0] if isinstance(rows[0][k], (int, float))}


def test_v1_aggregation_is_noop_and_v2_suppresses():
    v1_off = run(CORRECTED_REPORTING, 3000, False, "shortest", version=1)
    v1_on = run(CORRECTED_REPORTING, 3000, True, "shortest", version=1)
    assert v1_off["reports_suppressed"] == v1_on["reports_suppressed"] == 0
    assert v1_off["ctrl_total_packets"] == v1_on["ctrl_total_packets"]

    off = run(CORRECTED_REPORTING, 3000, False, "shortest")
    on = run(CORRECTED_REPORTING, 3000, True, "shortest")
    assert on["reports_suppressed"] > 500
    assert on["aggregate_packets"] > 0
    assert on["mean_aggregation_delay_s"] > 1.0
    # Suppression buys controller packets and energy, costs freshness.
    assert on["ctrl_total_packets"] < off["ctrl_total_packets"]
    assert on["total_energy_mc"] < off["total_energy_mc"]
    assert on["mean_controller_state_age_reachable_s"] > \
        off["mean_controller_state_age_reachable_s"]


def test_legacy_aggregation_also_suppresses():
    off = run(LEGACY_REPORTING, 3000, False, "shortest")
    on = run(LEGACY_REPORTING, 3000, True, "shortest")
    assert on["reports_suppressed"] > 300
    assert on["ctrl_total_packets"] < off["ctrl_total_packets"]
    assert on["total_energy_mc"] < off["total_energy_mc"]
    assert on["stale_state_fraction"] > off["stale_state_fraction"]


def test_rerouting_changes_energy_delay_and_retries():
    short = run(CORRECTED_REPORTING, 3000, False, "shortest")
    long = run(CORRECTED_REPORTING, 3000, False, "long")
    # Lossy long hops cost retries and controller packets and are
    # flagged risky ex ante.
    assert long["retransmissions"] > short["retransmissions"]
    assert long["ctrl_total_packets"] > short["ctrl_total_packets"]
    assert long["risky_actions"] > 0
    # Energy-aware rerouting trades more retries and risky actions for
    # lower delay, fresher state and better delivery.
    agg_short = run(CORRECTED_REPORTING, 3000, True, "shortest")
    agg_energy = run(CORRECTED_REPORTING, 3000, True, "energy")
    assert agg_energy["mean_delay_ms"] < agg_short["mean_delay_ms"]
    assert agg_energy["delivery_coverage"] > agg_short["delivery_coverage"]
    assert agg_energy["retransmissions"] > agg_short["retransmissions"]
    assert agg_energy["risky_actions"] > agg_short["risky_actions"]


def test_congestion_binds_and_aggregation_relieves_it():
    fast = run(CORRECTED_REPORTING, 1500, False, "shortest")
    slow = run(CORRECTED_REPORTING, 5000, False, "shortest")
    agg = run(CORRECTED_REPORTING, 1500, True, "shortest")
    assert fast["queue_drops"] > slow["queue_drops"]
    assert fast["delivery_coverage"] < slow["delivery_coverage"]
    assert agg["queue_drops"] < fast["queue_drops"]


def test_reporting_interval_trades_freshness_against_cost():
    fast = run(CORRECTED_REPORTING, 1500, False, "shortest")
    slow = run(CORRECTED_REPORTING, 5000, False, "shortest")
    assert slow["mean_controller_state_age_reachable_s"] > \
        fast["mean_controller_state_age_reachable_s"]
    assert slow["ctrl_total_packets"] < fast["ctrl_total_packets"]
    assert slow["total_energy_mc"] < fast["total_energy_mc"]
    # Legacy semantics: tti is phase only, period and counts unchanged.
    leg_fast = run(LEGACY_REPORTING, 1500, False, "shortest")
    leg_slow = run(LEGACY_REPORTING, 5000, False, "shortest")
    assert leg_fast["reports_generated"] == leg_slow["reports_generated"]


def _intent(metrics):
    """Stated intent: coverage, freshness, energy and controller caps."""
    feasible = (metrics["delivery_coverage"] >= 0.90
                and metrics["mean_controller_state_age_reachable_s"] <= 10.0
                and metrics["total_energy_mc"] / 25 <= 6500
                and metrics["ctrl_total_packets"] / 25 <= 80)
    cost = (metrics["total_energy_mc"] / 25 / 5000
            + metrics["ctrl_total_packets"] / 25 / 100
            + 0.2 * metrics["mean_controller_state_age_reachable_s"]
            + 5 * max(0.0, 0.90 - metrics["delivery_coverage"]))
    return feasible, cost


def test_slow_reporting_dominance_is_broken_under_intent():
    safe = run(CORRECTED_REPORTING, 1500, False, "shortest")
    slow = run(CORRECTED_REPORTING, 5000, False, "shortest")
    mid_agg = run(CORRECTED_REPORTING, 3000, True, "shortest")
    energy = run(CORRECTED_REPORTING, 3000, True, "energy")
    # Safe reporting is fresh but infeasible on cost. Slow reporting
    # is feasible but no longer cheapest: aggregation beats it on
    # energy, controller packets and intent cost at similar freshness.
    assert not _intent(safe)[0]
    assert slow["ctrl_total_packets"] > mid_agg["ctrl_total_packets"]
    assert _intent(mid_agg)[0] and _intent(energy)[0]
    assert _intent(mid_agg)[1] < _intent(safe)[1]
    assert _intent(mid_agg)[1] < _intent(slow)[1]


def test_v2_deterministic_labelled_and_version_checked():
    topo = make_topology("random_geometric", 25, 1000)
    cfg = SimConfig(seed=0, sim_time=180, warmup=45,
                    reporting_semantics=CORRECTED_REPORTING,
                    action_space_version=2)
    a = Simulator(topo, cfg, policy=Profile(3000, True)).run()
    topo = make_topology("random_geometric", 25, 1000)
    b = Simulator(topo, cfg, policy=Profile(3000, True)).run()
    assert a.metrics == b.metrics
    assert a.reporting_semantics == CORRECTED_REPORTING
    assert a.metrics["action_space_version"] == 2
    try:
        SimConfig(action_space_version=3)
        raise AssertionError("should have raised")
    except ValueError:
        pass
