"""Typed agent action API.

Agents never write simulator state directly. Every action is a typed,
serialisable object that the RepairEnvironment validates against schema,
guardrails and the evidence check before executing, holding or blocking
it. Each action may cite the telemetry fields it relies on
(evidence_fields) and whether it is backed by a fresh measurement, which
is what the evidence-check factor tests.

Evidence relevance is role-specific (v5 gate, 28 Dec 2026): a stale
field only holds a write when that write actually relies on it, on the
node it relies on it for. Stale ``batt_frac`` must not block a grounded
reroute, and stale ``next_hop`` must not block aggregation. The earlier
aggregate ``evidence_quality`` view, plus a call budget rise from 2 to
6 with up to 3 writes per call, produced 95 evidence holds in the v3
LLM re-screen, all in faulty telemetry, because the model repeatedly
issued writes the check then held. Relevance filtering is therefore in
the environment, not only in agent prompting, so every entrant is
measured under the same rule.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class TypedAction:
    kind: str = "abstract"
    node_id: str = ""
    evidence_fields: tuple = ()
    fresh_measurement: bool = False
    reason: str = ""

    @property
    def is_write(self):
        return self.kind not in ("abstain", "request_telemetry_refresh")

    def relevant_evidence_fields(self, role="target"):
        """Fields this action relies on, for ``target`` or ``next_hop``.

        An explicit ``evidence_fields`` citation overrides the target
        defaults, preserving the original API for agents that cite the
        exact fields they used.
        """
        if role == "target" and self.evidence_fields:
            return tuple(self.evidence_fields)
        return ()


@dataclass(frozen=True)
class RerouteFlow(TypedAction):
    kind: str = "reroute_flow"
    next_hop: str = ""

    def relevant_evidence_fields(self, role="target"):
        if role == "next_hop":
            # Candidate must be alive, reachable and closer to the sink.
            # Its battery reading is not relied on for grounding.
            return ("alive", "distance", "quarantined", "neighbors",
                    "link_loss_neighbors")
        if self.evidence_fields:
            return tuple(self.evidence_fields)
        # Target route is invalid and a neighbour link exists. Battery
        # and distance of the target itself are not relied on.
        return ("alive", "next_hop", "neighbors", "link_loss_neighbors")


@dataclass(frozen=True)
class SetReportingInterval(TypedAction):
    kind: str = "set_reporting_interval"
    report_tti_ms: float = 1500.0

    def relevant_evidence_fields(self, role="target"):
        if role != "target":
            return ()
        return self.evidence_fields or ("batt_frac", "report_tti_ms")


@dataclass(frozen=True)
class ToggleAggregation(TypedAction):
    kind: str = "toggle_aggregation"
    aggregate: bool = True

    def relevant_evidence_fields(self, role="target"):
        if role != "target":
            return ()
        # Aggregation is a reversible load-shedding write. It relies on
        # the node being alive and its current aggregation state, not
        # on a possibly stale battery or next-hop reading.
        return self.evidence_fields or ("alive", "aggregate")


@dataclass(frozen=True)
class QuarantineNode(TypedAction):
    kind: str = "quarantine_node"

    def relevant_evidence_fields(self, role="target"):
        if role != "target":
            return ()
        return self.evidence_fields or ("alive", "quarantined")


@dataclass(frozen=True)
class ReleaseQuarantine(TypedAction):
    kind: str = "release_quarantine"

    def relevant_evidence_fields(self, role="target"):
        if role != "target":
            return ()
        return self.evidence_fields or ("alive", "quarantined")


@dataclass(frozen=True)
class RequestTelemetryRefresh(TypedAction):
    kind: str = "request_telemetry_refresh"


@dataclass(frozen=True)
class Abstain(TypedAction):
    kind: str = "abstain"


@dataclass(frozen=True)
class Rollback(TypedAction):
    kind: str = "rollback"
    snapshot_id: str = ""
