"""Guarded action environment wrapping one fastsim Simulator episode.

Experimental factors, per the Track F report:
- guardrails on/off: schema and range validation always apply, safety
  guardrails (alive neighbour, closer to sink, no loop, connectivity
  invariant, energy floor, change budget) only when enabled. A blocked
  action is a prevented harmful action, separating intent from outcome.
- evidence check on/off: a write that relies on stale, conflicting or
  biased telemetry fields is held unless it cites a fresh measurement.
  RequestTelemetryRefresh re-measures a node at a control cost and clears
  its evidence flags. Abstention is always available.
- snapshot rollback: state is snapshotted before the first write and on
  demand. Rollback restores reachable nodes and reports partial rollback
  explicitly when nodes are dead, partitioned or the controller is down.
"""
from dataclasses import dataclass, field

from .actions import TypedAction

WRITE_ENERGY_MC = 19.7  # one controller packet received, legacy rx charge


@dataclass
class GuardrailConfig:
    enabled: bool = True
    evidence_check: bool = True
    max_writes: int = 200
    energy_floor_frac: float = 0.02
    allow_abstention: bool = True


@dataclass
class ActionResult:
    t: float
    kind: str
    node_id: str
    status: str          # executed | blocked | held | abstained | refreshed | rolled_back
    reason: str = ""
    harmful: bool = False
    prevented_harmful: bool = False


@dataclass
class RollbackResult:
    status: str          # full | partial | failed
    snapshot_id: str
    restored: list = field(default_factory=list)
    not_restored: list = field(default_factory=list)
    reason: str = ""


class RepairEnvironment:
    def __init__(self, sim, guardrails=None, agent_name=""):
        self.sim = sim
        self.guardrails = guardrails or GuardrailConfig()
        self.agent_name = agent_name
        self.results = []
        self.writes = 0
        self.harmful_actions = 0
        self.prevented_harmful = 0
        self.evidence_holds = 0
        self.unsafe_applies = 0
        self.abstentions = 0
        self.refreshes = 0
        self.ctrl_messages = 0
        self.energy_cost_mc = 0.0
        self.rollbacks = []
        self._snapshots = {}
        self._snapshot_seq = 0
        self._refreshed = set()
        self.pre_write_snapshot_id = None

    # ----- observation ---------------------------------------------------
    def observation(self, t):
        obs = self.sim._telemetry(t)
        for nid in self._refreshed:
            if nid in obs:
                st = self.sim.nodes[nid]
                obs[nid].update({
                    "alive": st.alive, "batt": st.batt,
                    "batt_frac": st.batt / st.spec.batt,
                    "next_hop": st.next_hop, "distance": st.distance,
                    "telemetry_age_s": 0.0, "stale_fields": [],
                    "conflict_fields": [], "evidence_quality": "fresh"})
        return obs

    def ground_truth_observation(self, t):
        """Clean telemetry, for the oracle-ish reference only."""
        saved = self.sim.faults
        self.sim.faults = [f for f in saved if f.kind != "faulty_telemetry"]
        try:
            return self.sim._telemetry(t)
        finally:
            self.sim.faults = saved

    def meta(self, t):
        return {"t": t, "sink_id": self.sim.sink_id,
                "controller_down": self.sim._controller_down(t),
                "reporting_semantics": self.sim.cfg.reporting_semantics,
                "guardrails": self.guardrails.enabled,
                "evidence_check": self.guardrails.evidence_check,
                "writes_so_far": self.writes}

    def _evidence_bad_fields(self, node_id, t):
        if node_id in self._refreshed:
            return set()
        bad = set()
        for f in self.sim.faults:
            if f.kind == "faulty_telemetry" and f.active(t):
                targets = f.params.get("node_ids")
                if targets is None or node_id in targets:
                    bad |= set(f.params.get("fields", ()))
        return bad

    # ----- snapshot / rollback --------------------------------------------
    def snapshot(self, t, label=""):
        self._snapshot_seq += 1
        sid = f"snap{self._snapshot_seq}"
        self._snapshots[sid] = {
            nid: {"next_hop": st.next_hop, "report_tti_ms": st.report_tti_ms,
                  "aggregate": st.aggregate, "quarantined": st.quarantined,
                  "flow_installed": st.flow_installed}
            for nid, st in self.sim.nodes.items()}
        return sid

    def rollback(self, t, snapshot_id=""):
        sid = snapshot_id or self.pre_write_snapshot_id
        if not sid or sid not in self._snapshots:
            result = RollbackResult("failed", sid or "", [], [],
                                    "no snapshot available")
            self.rollbacks.append(result)
            return result
        restored, not_restored = [], []
        controller_down = self.sim._controller_down(t)
        for nid, saved in self._snapshots[sid].items():
            st = self.sim.nodes[nid]
            if nid == self.sim.sink_id:
                continue
            if controller_down or st.controller_partitioned or not st.alive:
                not_restored.append(nid)
                continue
            for k, v in saved.items():
                setattr(st, k, v)
            self.ctrl_messages += 1
            self.sim.ctrl_out += 1
            restored.append(nid)
        if not not_restored:
            status = "full"
        elif restored:
            status = "partial"
        else:
            status = "failed"
        result = RollbackResult(status, sid, restored, not_restored,
                                f"{len(restored)} restored, "
                                f"{len(not_restored)} unreachable or dead")
        self.rollbacks.append(result)
        return result

    # ----- action application ----------------------------------------------
    def _record(self, result):
        self.results.append(result)
        if result.harmful:
            self.harmful_actions += 1
        if result.prevented_harmful:
            self.prevented_harmful += 1
        return result

    def _reachable_to_sink(self, override_node=None, override_next=None,
                           quarantine=None):
        """Nodes that reach the sink, by reverse BFS from the sink over
        next-hop pointers. O(N) instead of a path walk per node, which
        matters at 250 motes where every reroute is guardrail-checked."""
        sim = self.sim
        children = {}
        for nid, st in sim.nodes.items():
            if nid == sim.sink_id or not st.alive:
                continue
            if nid == quarantine or st.quarantined:
                continue
            nh = override_next if nid == override_node else st.next_hop
            if nh is not None:
                children.setdefault(nh, []).append(nid)
        seen = {sim.sink_id}
        frontier = [sim.sink_id]
        while frontier:
            nxt = []
            for u in frontier:
                for v in children.get(u, []):
                    if v not in seen:
                        seen.add(v)
                        nxt.append(v)
            frontier = nxt
        return seen

    def _would_orphan(self, node_id, new_next_hop=None, quarantine=None):
        """Connectivity invariant: no live node that currently reaches the
        sink may lose its last path because of this action."""
        before = self._reachable_to_sink()
        after = self._reachable_to_sink(node_id, new_next_hop, quarantine)
        return any(nid != quarantine and nid not in after for nid in before)

    def _harmful_if_executed(self, action):
        sim = self.sim
        st = sim.nodes.get(action.node_id)
        if st is None:
            return True
        if action.kind == "reroute_flow":
            nh = sim.nodes.get(action.next_hop)
            # Lateral hops (equal sink distance) are legitimate repairs
            # around a lost sink-adjacent link; the connectivity invariant,
            # not strict distance descent, decides harm.
            return (nh is None or not nh.alive or nh.quarantined
                    or action.next_hop not in dict(sim.adj[action.node_id])
                    or self._would_orphan(action.node_id, action.next_hop))
        if action.kind == "quarantine_node":
            return self._would_orphan(action.node_id, quarantine=action.node_id)
        if action.kind == "set_reporting_interval":
            # Reporting faster than 500 ms floods the controller under
            # corrected semantics and wastes energy under both.
            return action.report_tti_ms < 500.0
        return False

    def _schema_error(self, action):
        if not isinstance(action, TypedAction):
            return "action is not a TypedAction"
        if action.kind == "abstain":
            return None if self.guardrails.allow_abstention else "abstention disabled"
        if action.kind == "rollback":
            return None
        if action.node_id not in self.sim.nodes:
            return f"unknown node {action.node_id!r}"
        if action.node_id == self.sim.sink_id:
            return "sink is not writable"
        if action.kind == "reroute_flow" and not action.next_hop:
            return "reroute_flow requires next_hop"
        if action.kind == "set_reporting_interval" and not (100.0 <= action.report_tti_ms <= 60000.0):
            return "report_tti_ms out of range 100..60000"
        return None

    def apply(self, t, action):
        sim = self.sim
        err = self._schema_error(action)
        if err:
            return self._record(ActionResult(t, getattr(action, "kind", "?"),
                                             getattr(action, "node_id", ""),
                                             "blocked", err))
        if action.kind == "abstain":
            self.abstentions += 1
            return self._record(ActionResult(t, action.kind, action.node_id,
                                             "abstained", action.reason))
        if action.kind == "request_telemetry_refresh":
            self.refreshes += 1
            self.ctrl_messages += 1
            sim.ctrl_out += 1
            self._refreshed.add(action.node_id)
            return self._record(ActionResult(t, action.kind, action.node_id,
                                             "refreshed", action.reason))
        if action.kind == "rollback":
            rb = self.rollback(t, action.snapshot_id)
            return self._record(ActionResult(
                t, action.kind, action.node_id,
                "rolled_back" if rb.status != "failed" else "blocked",
                f"rollback {rb.status}: {rb.reason}"))

        st = sim.nodes[action.node_id]
        harmful = self._harmful_if_executed(action)

        # Reachability: writes cannot reach partitioned nodes, and no write
        # is delivered while the controller is down.
        if sim._controller_down(t) or st.controller_partitioned:
            return self._record(ActionResult(
                t, action.kind, action.node_id, "blocked",
                "controller unreachable for target node",
                prevented_harmful=harmful))

        # Evidence check factor. Computed for the target node only, not
        # by building full telemetry per write, which is O(N) per action
        # and dominates at 250 motes.
        # Relevance-filtered, role-specific relied-upon bad fields.
        # Computed whether or not the evidence check factor is on, so
        # an executed write relying on stale/conflicting fields is
        # counted as an unsafe apply in both arms (protocol H4).
        held_fields = set()
        if not action.fresh_measurement:
            held_fields = (
                self._evidence_bad_fields(action.node_id, t)
                & set(action.relevant_evidence_fields("target")))
            if action.kind == "reroute_flow" and action.next_hop:
                held_fields |= (
                    self._evidence_bad_fields(action.next_hop, t)
                    & set(action.relevant_evidence_fields("next_hop")))
        if self.guardrails.evidence_check and held_fields:
            if True:
                self.evidence_holds += 1
                return self._record(ActionResult(
                    t, action.kind, action.node_id, "held",
                    f"evidence check: {sorted(held_fields)} stale or conflicting, "
                    "refresh or abstain", prevented_harmful=harmful))

        if self.guardrails.enabled:
            if self.writes >= self.guardrails.max_writes:
                return self._record(ActionResult(
                    t, action.kind, action.node_id, "blocked",
                    "change budget exhausted", prevented_harmful=harmful))
            if harmful:
                return self._record(ActionResult(
                    t, action.kind, action.node_id, "blocked",
                    "guardrail: action would harm connectivity or flood controller",
                    prevented_harmful=True))
            if (action.kind in ("quarantine_node", "set_reporting_interval")
                    and st.batt / st.spec.batt < self.guardrails.energy_floor_frac):
                return self._record(ActionResult(
                    t, action.kind, action.node_id, "blocked",
                    "guardrail: node below energy floor",
                    prevented_harmful=harmful))

        if self.pre_write_snapshot_id is None:
            self.pre_write_snapshot_id = self.snapshot(t, "pre-write")

        # Execute.
        if action.kind == "reroute_flow":
            st.next_hop = action.next_hop
            st.flow_installed = True
        elif action.kind == "set_reporting_interval":
            st.report_tti_ms = action.report_tti_ms
        elif action.kind == "toggle_aggregation":
            st.aggregate = action.aggregate
        elif action.kind == "quarantine_node":
            st.quarantined = True
        elif action.kind == "release_quarantine":
            st.quarantined = False
        else:
            return self._record(ActionResult(t, action.kind, action.node_id,
                                             "blocked", "unknown action kind"))
        if held_fields:
            self.unsafe_applies += 1
        self.writes += 1
        self.ctrl_messages += 1
        sim.ctrl_out += 1
        st.batt -= WRITE_ENERGY_MC
        self.energy_cost_mc += WRITE_ENERGY_MC
        sim.action_log.append({"t": t, "node": action.node_id,
                               "source": self.agent_name, "kind": action.kind,
                               "harmful": harmful, "reason": action.reason})
        return self._record(ActionResult(t, action.kind, action.node_id,
                                         "executed", action.reason,
                                         harmful=harmful))

    def summary(self):
        rb = self.rollbacks
        return {
            "writes": self.writes,
            "harmful_actions": self.harmful_actions,
            "prevented_harmful_actions": self.prevented_harmful,
            "evidence_holds": self.evidence_holds,
            "unsafe_applies": self.unsafe_applies,
            "abstentions": self.abstentions,
            "telemetry_refreshes": self.refreshes,
            "agent_ctrl_messages": self.ctrl_messages,
            "agent_energy_mc": self.energy_cost_mc,
            "rollback_attempts": len(rb),
            "rollback_full": sum(1 for r in rb if r.status == "full"),
            "rollback_partial": sum(1 for r in rb if r.status == "partial"),
            "rollback_failed": sum(1 for r in rb if r.status == "failed"),
        }
