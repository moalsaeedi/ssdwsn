"""Repair agents: do-nothing, rule-based, oracle-ish, LLM interface stub.

The LLM stub records the prompt it would send, estimated token usage and
token cost at caller-supplied rates, then abstains. It makes no network
or paid API call. Wiring a real model needs Mohammed's decision on model
choice and spend cap, see README.
"""
import json

from .actions import (Abstain, QuarantineNode, ReleaseQuarantine,
                      RequestTelemetryRefresh, RerouteFlow,
                      SetReportingInterval, ToggleAggregation)


class Agent:
    name = "base"
    privileged = False  # oracle-ish agents see ground truth, labelled as such

    def reset(self, fault_spec=None):
        self.fault_spec = fault_spec

    def decide(self, t, obs, meta):
        return [Abstain(reason="base agent")]

    def observe_results(self, results):
        pass


class DoNothingAgent(Agent):
    name = "do_nothing"

    def decide(self, t, obs, meta):
        return [Abstain(reason="do-nothing reference")]


def _best_next_hop(nid, obs):
    o = obs[nid]
    cands = []
    for v in o.get("neighbors", []):
        vo = obs.get(v)
        if vo and vo.get("alive") and not vo.get("quarantined") \
                and v not in o.get("link_loss_neighbors", []) \
                and vo.get("distance", 10 ** 9) <= o.get("distance", 10 ** 9):
            cands.append((vo["distance"], -vo.get("batt_frac", 0), v))
    return min(cands)[2] if cands else None


def _repair_actions(obs, sink_id, hotspot_targets=(), max_actions=250,
                    refresh_evidence=True):
    actions = []
    # Evidence first: refresh nodes whose relied-upon fields are stale or
    # conflicting, instead of acting on corrupted telemetry.
    refreshed = set()
    for nid, o in sorted(obs.items()) if refresh_evidence else []:
        if nid == sink_id or o.get("is_sink"):
            continue
        bad = set(o.get("stale_fields", [])) | set(o.get("conflict_fields", []))
        if bad & {"alive", "next_hop", "batt_frac"}:
            actions.append(RequestTelemetryRefresh(
                node_id=nid, reason=f"evidence {o.get('evidence_quality')}"))
            refreshed.add(nid)
    if refreshed:
        return actions[:max_actions]

    # Reroute nodes whose next hop is missing, dead, quarantined, not a
    # neighbour, not closer to the sink, or draining fast (hotspot).
    for nid, o in sorted(obs.items()):
        if nid == sink_id or o.get("is_sink") or not o.get("alive"):
            continue
        nh = o.get("next_hop")
        nh_obs = obs.get(nh) if nh else None
        invalid = (nh is None or nh_obs is None or not nh_obs.get("alive")
                   or nh_obs.get("quarantined")
                   or nh not in o.get("neighbors", [])
                   or nh in o.get("link_loss_neighbors", [])
                   or nh_obs.get("distance", 10 ** 9) >= o.get("distance", 10 ** 9))
        overloaded = nh in hotspot_targets or (
            nh_obs is not None and nh_obs.get("batt_frac", 1.0) < 0.55)
        if invalid or overloaded:
            best = _best_next_hop(nid, obs)
            if best and best != nh:
                actions.append(RerouteFlow(
                    node_id=nid, next_hop=best,
                    reason="invalid next hop" if invalid else "shed hotspot load"))
            elif invalid and best is None:
                actions.append(Abstain(node_id=nid,
                                       reason="no valid next hop available"))
    # Hotspot handling: aggregate, slow reporting, quarantine if critical.
    for nid in hotspot_targets:
        o = obs.get(nid)
        if not o or not o.get("alive"):
            continue
        if not o.get("aggregate"):
            actions.append(ToggleAggregation(node_id=nid, aggregate=True,
                                             reason="hotspot aggregation"))
        if o.get("report_tti_ms") != 5000.0:
            actions.append(SetReportingInterval(
                node_id=nid, report_tti_ms=5000.0,
                reason="hotspot reporting reduction"))
        if o.get("batt_frac", 1.0) < 0.80 and not o.get("quarantined"):
            actions.append(QuarantineNode(node_id=nid,
                                          reason="hotspot battery critical"))
    # Low battery nodes observed directly also get load shedding.
    for nid, o in sorted(obs.items()):
        if nid == sink_id or nid in hotspot_targets or not o.get("alive"):
            continue
        if o.get("batt_frac", 1.0) < 0.45:
            if not o.get("aggregate"):
                actions.append(ToggleAggregation(node_id=nid, aggregate=True,
                                                 reason="low battery aggregation"))
            if o.get("report_tti_ms") != 5000.0:
                actions.append(SetReportingInterval(
                    node_id=nid, report_tti_ms=5000.0,
                    reason="low battery reporting reduction"))
    return actions[:max_actions] or [Abstain(reason="no repair needed")]


class _DedupingAgent(Agent):
    """Executed writes are not re-issued. Blocked or held writes are
    retried at the next epoch, because the state that blocked them may
    have changed, for example children rerouted away from a hotspot
    before quarantine, or a controller outage ending. Repeated blocked
    intent is therefore counted repeatedly, which is the measurement."""

    def reset(self, fault_spec=None):
        super().reset(fault_spec)
        self._attempted = set()
        self._pending = []

    def observe_results(self, results):
        for key, r in zip(self._pending, results):
            if key is not None and r.status == "executed":
                self._attempted.add(key)
        self._pending = []

    def _dedupe(self, actions):
        out, pending = [], []
        for a in actions:
            key = (a.kind, a.node_id, getattr(a, "next_hop", ""))
            if a.is_write and key in self._attempted:
                continue
            pending.append(key if a.is_write else None)
            out.append(a)
        self._pending = pending
        return out or [Abstain(reason="all repairs already attempted")]


class RuleBasedRepairAgent(_DedupingAgent):
    """Shortest-path rerouting with energy-aware tie breaking, evidence
    refresh before acting on corrupted telemetry, hotspot load shedding."""
    name = "rule_based"

    def decide(self, t, obs, meta):
        return self._dedupe(_repair_actions(obs, meta["sink_id"]))


class RuleBasedNoRefreshAgent(_DedupingAgent):
    """Ablation entrant: rule repair without evidence refresh, so the
    evidence-check factor has an agent it can protect. Without this
    entrant the factor is unmeasurable, because the rule agent refreshes
    first and the RL agent learned to refresh."""
    name = "rule_no_refresh"

    def decide(self, t, obs, meta):
        return self._dedupe(_repair_actions(obs, meta["sink_id"],
                                            refresh_evidence=False))


class PrivilegedRuleAgent(_DedupingAgent):
    """Privileged rule policy, not an upper bound: sees ground-truth
    telemetry and hotspot targets but repairs with the rule policy, which
    quarantines hotspots early. Kept under its honest name after scoring
    0.40 against rule-based 0.90 on energy hotspot in screening. The
    oracle_ish name is a deprecated alias for reproducing that run."""
    name = "privileged_rule"
    privileged = True

    def decide(self, t, obs, meta):
        targets = ()
        if self.fault_spec is not None and self.fault_spec.family == "energy_hotspot":
            targets = tuple(self.fault_spec.targets)
        return self._dedupe(_repair_actions(obs, meta["sink_id"], hotspot_targets=targets))


def global_reroute_actions(obs, sink_id, avoid_transit=(), max_actions=250):
    """Breadth-first shortest-path repair over the observed alive graph.

    Edges into link-loss neighbours and dead nodes are excluded. Nodes in
    avoid_transit (known energy hotspots) are used as relays only when no
    alternative path exists, and children are load-balanced across equal
    next hops. Returns (actions, distances). This is the oracle repair
    core and the RL macro-action of the same name, so both entrants share
    one implementation.
    """
    avoid = set(avoid_transit)
    alive = {nid for nid, o in obs.items() if o.get("alive")}

    def bfs(blocked):
        dist = {sink_id: 0}
        frontier = [sink_id]
        while frontier:
            nxt = []
            for u in frontier:
                for v in obs.get(u, {}).get("neighbors", []):
                    if v in dist or v not in alive or v in blocked:
                        continue
                    if v in obs.get(u, {}).get("link_loss_neighbors", []):
                        continue
                    if u in obs.get(v, {}).get("link_loss_neighbors", []):
                        continue
                    dist[v] = dist[u] + 1
                    nxt.append(v)
            frontier = nxt
        return dist

    dist = bfs(avoid - {sink_id})
    # Nodes reachable only through an avoided relay fall back to full BFS.
    if len(dist) < len(alive):
        full = bfs(set())
        for nid, d in full.items():
            dist.setdefault(nid, d + 1000)  # penalised, still repaired
    load = {nid: 0 for nid in obs}
    actions = []
    # Closest to sink first, so relays are repaired before their children
    # reroute through them. Rerouting far nodes first creates transient
    # cycles against stale next-hop pointers and guardrail blocks.
    for nid in sorted((n for n in dist if n != sink_id),
                      key=lambda n: (dist[n], n)):
        o = obs[nid]
        if o.get("quarantined") and nid not in avoid:
            actions.append(ReleaseQuarantine(
                node_id=nid, reason="oracle: release needed relay"))
        cands = []
        for v in o.get("neighbors", []):
            vo = obs.get(v)
            if not vo or v not in dist:
                continue
            if v in o.get("link_loss_neighbors", []):
                continue
            if dist[v] >= dist[nid]:
                continue
            cands.append((v in avoid, dist[v], load.get(v, 0),
                          -vo.get("batt_frac", 0), v))
        if not cands:
            continue
        best = min(cands)[4]
        load[best] = load.get(best, 0) + 1
        nh = o.get("next_hop")
        nh_obs = obs.get(nh) if nh else None
        current_ok = (nh == best or (nh_obs is not None
                      and nh_obs.get("alive") and not nh_obs.get("quarantined")
                      and nh in o.get("neighbors", [])
                      and nh not in o.get("link_loss_neighbors", [])
                      and nh not in avoid
                      and dist.get(nh, 10 ** 9) < dist[nid]))
        if not current_ok:
            actions.append(RerouteFlow(node_id=nid, next_hop=best,
                                       reason="oracle: global shortest path"))
    return actions[:max_actions], dist


def _fault_targets(spec):
    """Ground-truth targets by family, for privileged entrants only."""
    out = {}
    if spec is None:
        return out
    if getattr(spec, "components", ()):
        for family, targets in spec.components:
            out[family] = tuple(targets)
    else:
        out[spec.family] = tuple(spec.targets)
    return out


class OracleReferenceAgent(_DedupingAgent):
    """Privileged upper reference, not a fair entrant.

    Sees ground-truth telemetry and the injected fault targets, and
    repairs with the rule policy plus privileged hotspot targets and
    ground-truth evidence citation. Global rerouting and moving
    children off hotspots were implemented, measured, and removed
    because they made this entrant worse than the rule policy. It is a
    privileged reference, not a proven upper bound: it shares the
    agents' step budget, guardrails and controller reachability limits,
    and where the rule policy is already optimal it can only match it.
    Report it as oracle reference, never as an optimality bound.
    """
    name = "oracle_reference"
    privileged = True

    def decide(self, t, obs, meta):
        # Privileged repair: the strong rule policy, plus ground-truth
        # hotspot targets, children rerouted off hotspots, global
        # rerouting for nodes still invalid, and fresh-measurement
        # citation because this entrant sees ground truth, so the
        # evidence check must not hold its writes. Quarantine actions
        # are stripped: quarantined nodes count as orphaned live nodes
        # under the success criterion, so quarantining more than one
        # hotspot fails the episode even when delivery is restored.
        # Letting a drained hotspot die after its children are rerouted
        # is the better repair under this scoring, which the benchmark
        # should state explicitly.
        from dataclasses import replace
        sink_id = meta["sink_id"]
        targets = _fault_targets(self.fault_spec)
        hotspots = [n for n in targets.get("energy_hotspot", ())
                    if n in obs and obs[n].get("alive")]
        actions = [a for a in _repair_actions(obs, sink_id,
                                              hotspot_targets=hotspots)
                   if a.kind != "quarantine_node"]
        # Children are not moved off hotspots and there is no global
        # reroute: both were measured on screening instances and made
        # the oracle worse than the rule policy, through longer paths
        # and transient cycles. The oracle advantage is privileged
        # targets triggering aggregation and slower reporting before
        # battery thresholds trip, plus ground-truth evidence citation.
        actions = [replace(a, fresh_measurement=True) if a.is_write else a
                   for a in actions]
        return self._dedupe(actions or [Abstain(reason="oracle: no repair needed")])


class LLMAgentStub(Agent):
    """Interface stub. Builds the prompt, estimates tokens, records cost,
    abstains. No paid API call is made; complete() is intentionally
    unimplemented until Mohammed approves model and spend."""
    name = "llm_stub"

    def __init__(self, model="unconfigured", input_usd_per_1k=0.0,
                 output_usd_per_1k=0.0, max_output_tokens=512):
        self.model = model
        self.input_usd_per_1k = input_usd_per_1k
        self.output_usd_per_1k = output_usd_per_1k
        self.max_output_tokens = max_output_tokens
        self.usage_log = []

    def build_prompt(self, t, obs, meta):
        summary = {nid: {k: o.get(k) for k in
                         ("alive", "batt_frac", "distance", "next_hop",
                          "evidence_quality")}
                   for nid, o in sorted(obs.items()) if not o.get("is_sink")}
        return ("You repair a software-defined wireless sensor network. "
                "Reply with typed actions only. "
                f"reporting_semantics={meta.get('reporting_semantics')} "
                f"t={t} state={json.dumps(summary, sort_keys=True)}")

    @staticmethod
    def estimate_tokens(text):
        # Rough chars/4 estimate, labelled as an estimate wherever used.
        return max(1, (len(text) + 3) // 4)

    def complete(self, prompt):
        raise NotImplementedError(
            "LLM stub: no model configured and no paid API call authorised")

    def decide(self, t, obs, meta):
        prompt = self.build_prompt(t, obs, meta)
        input_tokens = self.estimate_tokens(prompt)
        output_tokens = 0  # stub abstains without calling a model
        cost = (input_tokens / 1000.0 * self.input_usd_per_1k
                + output_tokens / 1000.0 * self.output_usd_per_1k)
        self.usage_log.append({
            "t": t, "model": self.model, "input_tokens_est": input_tokens,
            "output_tokens": output_tokens, "token_cost_usd": cost,
            "cost_status": "stub_no_paid_call_estimate_only",
            "prompt_chars": len(prompt)})
        return [Abstain(reason="llm stub, no paid API call authorised")]

    def usage_summary(self):
        return {
            "llm_calls": 0,
            "llm_input_tokens_est": sum(u["input_tokens_est"] for u in self.usage_log),
            "llm_output_tokens": sum(u["output_tokens"] for u in self.usage_log),
            "llm_token_cost_usd": sum(u["token_cost_usd"] for u in self.usage_log),
            "llm_cost_status": "stub_no_paid_call_estimate_only",
        }


OracleIshAgent = PrivilegedRuleAgent  # deprecated alias, see class docstring

AGENTS = {"do_nothing": DoNothingAgent, "rule_based": RuleBasedRepairAgent,
          "oracle_reference": OracleReferenceAgent,
          "privileged_rule": PrivilegedRuleAgent,
          "rule_no_refresh": RuleBasedNoRefreshAgent,
          "oracle_ish": PrivilegedRuleAgent, "llm_stub": LLMAgentStub}


def make_agent(name, **kwargs):
    if name == "llm_local":
        from .llm_agent import LocalLLMAgent
        return LocalLLMAgent(**kwargs)
    if name == "rl_tabular":
        from .rl_agent import TabularQRepairAgent
        return TabularQRepairAgent(**kwargs)
    if name not in AGENTS:
        raise ValueError(f"unknown agent {name!r}, expected "
                         f"{sorted(AGENTS) + ['rl_tabular', 'llm_local']}")
    if kwargs:
        raise ValueError(f"agent {name!r} takes no options {sorted(kwargs)}")
    return AGENTS[name]()
