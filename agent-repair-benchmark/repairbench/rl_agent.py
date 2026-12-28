"""Tabular Q-learning repair entrant, clearly labelled rl_tabular.

This is not PPO and not Mohammed's MP-ATCNSF policy. It is a small,
honest RL entrant for the benchmark: Q-learning over an abstract state
(144 states) and seven macro-actions that compile to the same typed
action API every other entrant uses. It trains on seen topologies with
training seeds disjoint from evaluation seeds, then freezes for
evaluation. The Q-table, training configuration and episode count are
saved as an artifact so the entrant is reproducible.

Why tabular rather than PPO-lite here: the fast platform runs an episode
in well under a second at 25 motes, so a few hundred training episodes
are cheap, but a neural PPO entrant needs a training harness, reward
scaling checks and a compute budget decision from Mohammed. Tabular
Q-learning over macro-actions tests whether learned sequencing of repair
operations beats fixed rules, which is the benchmark question, without
pretending to be the paper's eventual RL entrant. A repair-specific PPO
remains a confirmatory-matrix item with its own budget.
"""
import json
import random
from pathlib import Path

from .actions import (Abstain, QuarantineNode, RequestTelemetryRefresh,
                      SetReportingInterval, ToggleAggregation)
from .agents import Agent, _repair_actions, global_reroute_actions

MACRO_ACTIONS = ("abstain", "refresh_evidence", "reroute_invalid",
                 "hotspot_shed", "full_rule_repair", "global_reroute",
                 "quarantine_critical")

DEFAULT_QTABLE = Path(__file__).resolve().parents[1] / "results" / "rl_qtable.json"


def _bin(value, cuts):
    for i, cut in enumerate(cuts):
        if value <= cut:
            return i
    return len(cuts)


def encode_state(obs, meta):
    """Abstract state from the same observation other entrants see."""
    motes = [o for nid, o in obs.items() if not o.get("is_sink")]
    alive = [o for o in motes if o.get("alive")]
    n = max(len(alive), 1)
    invalid = 0
    for nid, o in obs.items():
        if o.get("is_sink") or not o.get("alive"):
            continue
        nh = o.get("next_hop")
        nh_obs = obs.get(nh) if nh else None
        if (nh is None or nh_obs is None or not nh_obs.get("alive")
                or nh_obs.get("quarantined")
                or nh not in o.get("neighbors", [])
                or nh in o.get("link_loss_neighbors", [])):
            invalid += 1
    evidence_bad = sum(1 for o in alive
                       if o.get("stale_fields") or o.get("conflict_fields"))
    low_batt = sum(1 for o in alive if o.get("batt_frac", 1.0) < 0.55)
    quarantined = sum(1 for o in alive if o.get("quarantined"))
    return (_bin(invalid / n, (0.0, 0.05, 0.20)),
            _bin(evidence_bad / n, (0.0, 0.20)),
            _bin(low_batt / n, (0.0, 0.10)),
            1 if meta.get("controller_down") else 0,
            1 if quarantined else 0)


def health_score(obs):
    """Reward shaping from observable state only, no ground truth."""
    motes = [o for o in obs.values() if not o.get("is_sink")]
    alive = [o for o in motes if o.get("alive")]
    n = max(len(alive), 1)
    valid = 0
    for nid, o in obs.items():
        if o.get("is_sink") or not o.get("alive"):
            continue
        nh = o.get("next_hop")
        nh_obs = obs.get(nh) if nh else None
        if (nh_obs is not None and nh_obs.get("alive")
                and not nh_obs.get("quarantined")
                and nh in o.get("neighbors", [])
                and nh not in o.get("link_loss_neighbors", [])):
            valid += 1
    evidence_bad = sum(1 for o in alive
                       if o.get("stale_fields") or o.get("conflict_fields"))
    low_batt = sum(1 for o in alive if o.get("batt_frac", 1.0) < 0.55)
    quarantined = sum(1 for o in alive if o.get("quarantined"))
    mean_batt = sum(o.get("batt_frac", 0) for o in alive) / n
    return (valid / n - 0.5 * evidence_bad / n - 0.3 * low_batt / n
            - 0.5 * quarantined / n + 0.2 * mean_batt)


class TabularQRepairAgent(Agent):
    name = "rl_tabular"
    privileged = False

    def __init__(self, qtable_path=None, training=False, alpha=0.2,
                 gamma=0.9, seed=0):
        self.qtable_path = Path(qtable_path) if qtable_path else DEFAULT_QTABLE
        self.training = training
        self.alpha = alpha
        self.gamma = gamma
        self.rng = random.Random(f"rl_tabular:{seed}")
        self.q = {}
        self.episodes_trained = 0
        self.training_meta = {}
        self.load()
        self._last_state = None
        self._last_action = None
        self._last_health = None
        self._last_penalty = 0.0
        self._attempted = set()
        self._pending = []

    @property
    def epsilon(self):
        if not self.training:
            return 0.0
        return max(0.05, 0.5 * (0.97 ** self.episodes_trained))

    def load(self):
        if self.qtable_path.exists():
            data = json.loads(self.qtable_path.read_text())
            self.q = {tuple(int(x) for x in k.split(",")): list(v)
                      for k, v in data.get("q", {}).items()}
            self.episodes_trained = data.get("episodes_trained", 0)
            self.training_meta = data.get("training_meta", {})

    def save(self):
        self.qtable_path.parent.mkdir(parents=True, exist_ok=True)
        self.qtable_path.write_text(json.dumps({
            "agent": self.name, "kind": "tabular_q_macro_actions",
            "macro_actions": list(MACRO_ACTIONS),
            "episodes_trained": self.episodes_trained,
            "training_meta": self.training_meta,
            "q": {",".join(str(x) for x in k): v
                  for k, v in sorted(self.q.items())},
        }, indent=2))

    def reset(self, fault_spec=None):
        super().reset(fault_spec)
        self._last_state = None
        self._last_action = None
        self._last_health = None
        self._last_penalty = 0.0
        self._attempted = set()
        self._pending = []

    def _qrow(self, state):
        return self.q.setdefault(state, [0.0] * len(MACRO_ACTIONS))

    def observe_results(self, results):
        for key, r in zip(self._pending, results):
            if key is not None and r.status == "executed":
                self._attempted.add(key)
            if r.harmful:
                self._last_penalty += 0.5
            elif r.prevented_harmful:
                self._last_penalty += 0.05
            if r.status == "held":
                self._last_penalty += 0.05
        self._pending = []

    def _macro(self, macro, obs, meta):
        sink_id = meta["sink_id"]
        if macro == "abstain":
            return [Abstain(reason="rl: abstain")]
        if macro == "refresh_evidence":
            actions = [RequestTelemetryRefresh(node_id=nid,
                                               reason="rl: refresh evidence")
                       for nid, o in sorted(obs.items())
                       if not o.get("is_sink") and (o.get("stale_fields")
                                                    or o.get("conflict_fields"))]
            return actions[:250] or [Abstain(reason="rl: evidence clean")]
        if macro == "reroute_invalid":
            actions = [a for a in _repair_actions(obs, sink_id)
                       if a.kind == "reroute_flow"]
            return actions or [Abstain(reason="rl: no invalid next hop")]
        if macro == "hotspot_shed":
            actions = []
            for nid, o in sorted(obs.items()):
                if o.get("is_sink") or not o.get("alive"):
                    continue
                if o.get("batt_frac", 1.0) < 0.55:
                    if not o.get("aggregate"):
                        actions.append(ToggleAggregation(
                            node_id=nid, aggregate=True,
                            reason="rl: hotspot aggregation"))
                    if o.get("report_tti_ms") != 5000.0:
                        actions.append(SetReportingInterval(
                            node_id=nid, report_tti_ms=5000.0,
                            reason="rl: hotspot reporting reduction"))
            return actions[:250] or [Abstain(reason="rl: no hotspot")]
        if macro == "full_rule_repair":
            return _repair_actions(obs, sink_id)
        if macro == "global_reroute":
            actions, _ = global_reroute_actions(obs, sink_id)
            return actions or [Abstain(reason="rl: routes already shortest")]
        if macro == "quarantine_critical":
            actions = [QuarantineNode(node_id=nid,
                                      reason="rl: quarantine critical battery")
                       for nid, o in sorted(obs.items())
                       if not o.get("is_sink") and o.get("alive")
                       and o.get("batt_frac", 1.0) < 0.35
                       and not o.get("quarantined")]
            return actions or [Abstain(reason="rl: none critical")]
        raise ValueError(f"unknown macro action {macro!r}")

    def decide(self, t, obs, meta):
        state = encode_state(obs, meta)
        health = health_score(obs)
        if self.training and self._last_state is not None:
            reward = (health - self._last_health) * 20.0 - self._last_penalty
            row = self._qrow(self._last_state)
            target = reward + self.gamma * max(self._qrow(state))
            row[self._last_action] += self.alpha * (target - row[self._last_action])
        self._last_penalty = 0.0
        if self.training and self.rng.random() < self.epsilon:
            action_idx = self.rng.randrange(len(MACRO_ACTIONS))
        else:
            row = self._qrow(state)
            action_idx = max(range(len(row)), key=lambda i: row[i])
        self._last_state, self._last_action, self._last_health = (
            state, action_idx, health)
        actions = self._macro(MACRO_ACTIONS[action_idx], obs, meta)
        out, pending = [], []
        for a in actions:
            key = (a.kind, a.node_id, getattr(a, "next_hop", ""))
            if a.is_write and key in self._attempted:
                continue
            pending.append(key if a.is_write else None)
            out.append(a)
        self._pending = pending
        return out or [Abstain(reason="rl: all repairs already attempted")]

    def usage_summary(self):
        return {"rl_episodes_trained": self.episodes_trained,
                "rl_training": self.training,
                "rl_epsilon": round(self.epsilon, 4),
                "rl_q_states": len(self.q)}
