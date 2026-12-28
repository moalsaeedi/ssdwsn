"""Policy interface shared by baselines and future tracks.

A policy observes telemetry (possibly faulty) at control epochs and returns
per-node actions: next hop override, report TTI, aggregation flag. Every
action is logged by the simulator with a snapshot of prior state, so a
rollback is a first-class, scoreable operation.
"""
from dataclasses import dataclass


@dataclass
class Action:
    node_id: str
    next_hop: str = None
    report_tti_ms: float = None
    aggregate: bool = None
    reason: str = ""


class Policy:
    name = "base"

    def reset(self, topology, config):
        pass

    def act(self, t, telemetry):
        """telemetry: dict node_id -> dict of observed fields. Return [Action]."""
        return []


class SDNWISELike(Policy):
    """Fixed report TTI, no aggregation, Dijkstra next hop (simulator default).
    Stands in for the archived SDWISE baseline, which has no controller class
    in the current clone (see REPORT.md audit)."""
    name = "sdnwise_like"


class AdaptiveReportHeuristic(Policy):
    """Toy adaptive baseline: lengthen report TTI for low-battery nodes.
    Under legacy semantics this shifts phase only, which the platform makes
    measurable instead of assumed."""
    name = "adaptive_report_heuristic"

    def act(self, t, telemetry):
        actions = []
        for nid, obs in telemetry.items():
            if obs.get("is_sink"):
                continue
            frac = obs.get("batt_frac", 1.0)
            tti = 5000.0 if frac < 0.99 else 1500.0
            if obs.get("report_tti_ms") != tti:
                actions.append(Action(nid, report_tti_ms=tti, reason="battery"))
        return actions
