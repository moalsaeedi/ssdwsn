import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from repairbench.llm_agent import (ACTION_SCHEMA, MAX_ACTIONS_PER_CALL,
                                   LocalLLMAgent, allowed_tuples,
                                   parse_actions, problem_nodes)


def obs():
    base = {"is_sink": False, "alive": True, "batt_frac": 0.9, "distance": 2,
            "next_hop": "b", "aggregate": False, "report_tti_ms": 1500.0,
            "quarantined": False, "neighbors": ["b", "sink"],
            "link_loss_neighbors": [], "stale_fields": [],
            "conflict_fields": [], "evidence_quality": "fresh"}
    return {
        "sink": dict(base, is_sink=True, distance=0, next_hop=None,
                     neighbors=["a", "b"]),
        "a": dict(base, next_hop="dead"),
        "b": dict(base, distance=1, next_hop="sink", neighbors=["sink", "a"]),
        "dead": dict(base, alive=False, neighbors=[]),
    }


class FakeClient:
    peak_rss_mb = 900.0

    def __init__(self, text):
        self.text = text
        self.calls = 0

    def complete(self, system, user, max_tokens=320, seed=7):
        self.calls += 1
        return {"text": self.text, "latency_s": 1.5, "input_tokens": 100,
                "output_tokens": 20, "rss_mb": 900.0}


class TestLocalLLMAgent(unittest.TestCase):
    def test_problem_nodes_grounded_candidates(self):
        problems = problem_nodes(obs(), "sink")
        self.assertIn("a", problems)
        self.assertTrue(problems["a"]["next_hop_invalid"])
        self.assertIn("sink", problems["a"]["candidate_next_hops"])
        self.assertNotIn("dead", problems["a"]["candidate_next_hops"])

    def test_parse_valid_and_invalid(self):
        problems = problem_nodes(obs(), "sink")
        good = json.dumps({"a": [["r", 0, 0], ["f", 0, 0], ["g", 0, 1]]})
        acts = parse_actions(good, obs(), problems=problems)
        kinds = [x.kind for x in acts]
        self.assertEqual(acts[0].node_id, "a")
        self.assertEqual(acts[0].next_hop, "sink")
        # f is not allowed on fresh evidence, so it is dropped as
        # invalid; reroute plus aggregation for one problem is allowed.
        self.assertEqual(kinds, ["reroute_flow", "toggle_aggregation"])
        with self.assertRaises(Exception):
            parse_actions("not json", obs())
        with self.assertRaises(Exception):  # ungrounded next hop
            parse_actions(json.dumps({"a": [["r", 0, 9]]}), obs(),
                          problems=problem_nodes(obs(), "sink"))
        with self.assertRaises(Exception):  # interval out of range
            parse_actions(json.dumps({"a": [["i", 0, 10]]}), obs(),
                          problems=problem_nodes(obs(), "sink"))
        with self.assertRaises(Exception):  # more than 3 actions
            parse_actions(json.dumps(
                {"a": [["f", 0, 0]] * (MAX_ACTIONS_PER_CALL + 1)}), obs())
        with self.assertRaises(Exception):  # unknown code
            parse_actions(json.dumps({"a": [["z", 0, 0]]}), obs(),
                          problems=problem_nodes(obs(), "sink"))

    def test_invalid_tuple_salvaged_valid_kept(self):
        stats = {}
        actions = parse_actions(json.dumps(
            {"a": [["r", 0, 9], ["r", 0, 0]]}),
            obs(), stats=stats, problems=problem_nodes(obs(), "sink"))
        self.assertEqual([x.kind for x in actions], ["reroute_flow"])
        self.assertEqual(stats["invalid_tuples"], 1)

    def test_schema_and_compact_prompt(self):
        self.assertEqual(
            ACTION_SCHEMA["properties"]["a"]["maxItems"], 3)
        agent = LocalLLMAgent(client=FakeClient("{}"), max_calls=6)
        problems = problem_nodes(obs(), "sink")
        prompt = agent.build_prompt(0, obs(), {"sink_id": "sink"}, problems)
        self.assertIn("allow=", prompt)
        self.assertNotIn("problem_nodes=", prompt)
        self.assertIn("allow=", prompt)
        self.assertIn('["r",0,0]', prompt)
        self.assertLess(len(prompt), 700)

    def test_agent_calls_once_per_signature_and_records_usage(self):
        client = FakeClient(json.dumps({"a": [["r", 0, 0]]}))
        agent = LocalLLMAgent(client=client, max_calls=4)
        agent.reset()
        meta = {"sink_id": "sink", "reporting_semantics": "legacy"}
        first = agent.decide(0, obs(), meta)
        second = agent.decide(15, obs(), meta)
        self.assertEqual(first[0].kind, "reroute_flow")
        self.assertEqual(second[0].kind, "abstain")
        self.assertEqual(client.calls, 1)
        usage = agent.usage_summary()
        self.assertEqual(usage["llm_calls"], 1)
        self.assertEqual(usage["llm_input_tokens"], 100)
        self.assertEqual(usage["llm_token_cost_usd"], 0.0)
        self.assertEqual(usage["llm_cost_status"],
                         "local_open_weight_no_spend")
        self.assertEqual(usage["llm_agent_version"], "allowed_tuples_relevance_v8")
        self.assertEqual(usage["llm_max_actions_per_call"], 3)
        self.assertEqual(usage["llm_truncated_calls"], 0)

    def test_allowed_tuples_relevance_filtered(self):
        o = obs()
        # Stale battery is irrelevant to a grounded reroute.
        o["a"]["stale_fields"] = ["batt_frac"]
        o["a"]["evidence_quality"] = "stale"
        problems = problem_nodes(o, "sink")
        self.assertIn(["r", 0, 0], allowed_tuples(o, problems))
        self.assertNotIn(["r", 0, 1], allowed_tuples(o, problems))
        self.assertIn(["f", 0, 0], allowed_tuples(o, problems))
        # Stale next-hop is relevant: reroute removed, refresh remains,
        # aggregation (alive/aggregate only) remains allowed.
        o["a"]["stale_fields"] = ["next_hop", "batt_frac"]
        problems = problem_nodes(o, "sink")
        allowed = allowed_tuples(o, problems)
        self.assertNotIn(["r", 0, 0], allowed)
        self.assertIn(["f", 0, 0], allowed)
        self.assertIn(["g", 0, 1], allowed)
        self.assertNotIn(["i", 0, 5000], allowed)

    def test_tuple_not_in_allow_list_invalid_with_reason(self):
        stats = {}
        actions = parse_actions(json.dumps(
            {"a": [["r", 0, 9], ["r", 0, 0], ["r", 0, 0]]}),
            obs(), stats=stats, problems=problem_nodes(obs(), "sink"))
        self.assertEqual([x.kind for x in actions], ["reroute_flow"])
        self.assertEqual(stats["invalid_tuples"], 2)
        self.assertTrue(any("allow list" in r
                            for r in stats["invalid_reasons"]))
        self.assertTrue(any("duplicate" in r
                            for r in stats["invalid_reasons"]))

    def test_parse_failure_abstains(self):
        agent = LocalLLMAgent(client=FakeClient("garbage"), max_calls=4)
        agent.reset()
        actions = agent.decide(0, obs(), {"sink_id": "sink"})
        self.assertEqual(actions[0].kind, "abstain")
        self.assertEqual(agent.usage_summary()["llm_parse_failures"], 1)

    def test_no_problems_no_call(self):
        healthy = obs()
        healthy["a"]["next_hop"] = "sink"
        client = FakeClient("{}")
        agent = LocalLLMAgent(client=client)
        agent.reset()
        actions = agent.decide(0, healthy, {"sink_id": "sink"})
        self.assertEqual(actions[0].kind, "abstain")
        self.assertEqual(client.calls, 0)


if __name__ == "__main__":
    unittest.main()
