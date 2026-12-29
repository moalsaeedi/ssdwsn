import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platform"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "platform-fast-simulator"))

from fastsim import SimConfig, Simulator
from fastsim.config import CORRECTED_REPORTING, LEGACY_REPORTING
from repairbench import (ExperimentConfig, ExperimentRunner, GuardrailConfig,
                         LLMAgentStub, QuarantineNode, RepairEnvironment,
                         RerouteFlow, SetReportingInterval, assess_inert,
                         make_agent, make_fault, make_topology, validate_split)
from repairbench.faults import FAMILIES


def small_sim(semantics=LEGACY_REPORTING, faults=None, sim_time=600, seed=1000):
    topo = make_topology("random_geometric", 25, seed)
    cfg = SimConfig(seed=seed, sim_time=sim_time, warmup=120,
                    reporting_semantics=semantics,
                    auto_recompute_on_fault=False)
    return topo, Simulator(topo, cfg, faults=faults or [])


class TestReportingSemantics(unittest.TestCase):
    def test_named_semantics_sync_and_validation(self):
        self.assertTrue(SimConfig(reporting_semantics=LEGACY_REPORTING)
                        .legacy_report_phase_only)
        self.assertFalse(SimConfig(reporting_semantics=CORRECTED_REPORTING)
                         .legacy_report_phase_only)
        self.assertEqual(SimConfig(legacy_report_phase_only=False)
                         .reporting_semantics, CORRECTED_REPORTING)
        with self.assertRaises(ValueError):
            SimConfig(reporting_semantics="sometimes")

    def test_legacy_period_fixed_corrected_variable(self):
        counts = {}
        for sem in (LEGACY_REPORTING, CORRECTED_REPORTING):
            for tti in (1500.0, 5000.0):
                topo = make_topology("random_geometric", 25, 1000)
                cfg = SimConfig(seed=1000, sim_time=600, warmup=120,
                                reporting_semantics=sem, report_tti_ms=tti)
                r = Simulator(topo, cfg).run()
                counts[(sem, tti)] = r.metrics["reports_generated"]
                self.assertEqual(r.reporting_semantics, sem)
        # Legacy: rptti shifts phase only, report count is invariant.
        self.assertEqual(counts[(LEGACY_REPORTING, 1500.0)],
                         counts[(LEGACY_REPORTING, 5000.0)])
        # Corrected: longer period means strictly fewer reports.
        self.assertLess(counts[(CORRECTED_REPORTING, 5000.0)],
                        counts[(CORRECTED_REPORTING, 1500.0)])


class TestGuardrailsEvidenceRollback(unittest.TestCase):
    def _env(self, guardrails=True, evidence=True, faults=None):
        topo, sim = small_sim(faults=faults)
        env = RepairEnvironment(sim, GuardrailConfig(guardrails, evidence),
                                agent_name="test")
        nid = next(n.node_id for n in topo.nodes
                   if not n.is_sink and sim.nodes[n.node_id].next_hop)
        return topo, sim, env, nid

    def test_guardrail_blocks_harmful_reroute(self):
        _, sim, env, nid = self._env()
        res = env.apply(200, RerouteFlow(node_id=nid, next_hop=nid))
        self.assertEqual(res.status, "blocked")
        self.assertTrue(res.prevented_harmful)
        self.assertEqual(env.harmful_actions, 0)
        self.assertEqual(env.prevented_harmful, 1)

    def test_unguarded_harmful_action_counted(self):
        _, sim, env, nid = self._env(guardrails=False, evidence=False)
        res = env.apply(200, RerouteFlow(node_id=nid, next_hop=nid))
        self.assertEqual(res.status, "executed")
        self.assertTrue(res.harmful)
        self.assertEqual(env.harmful_actions, 1)

    def test_schema_and_range_validation(self):
        _, sim, env, nid = self._env()
        self.assertEqual(env.apply(200, RerouteFlow(node_id="nope",
                                                    next_hop=nid)).status,
                         "blocked")
        self.assertEqual(env.apply(200, SetReportingInterval(
            node_id=nid, report_tti_ms=10)).status, "blocked")

    def test_evidence_check_holds_then_refresh_allows(self):
        topo = make_topology("random_geometric", 25, 1000)
        spec = make_fault("faulty_telemetry", 3, topo, 1000, fault_at=180)
        _, sim, env, _ = self._env(faults=spec.faults)
        target = spec.targets[0]
        nh = sim.nodes[target].next_hop or sim.sink_id
        res = env.apply(200, RerouteFlow(node_id=target, next_hop=nh))
        self.assertEqual(res.status, "held")
        self.assertEqual(env.evidence_holds, 1)
        from repairbench import RequestTelemetryRefresh
        self.assertEqual(env.apply(201, RequestTelemetryRefresh(
            node_id=target)).status, "refreshed")
        res2 = env.apply(202, RerouteFlow(node_id=target, next_hop=nh,
                                          fresh_measurement=True))
        self.assertIn(res2.status, ("executed", "blocked"))
        self.assertNotEqual(res2.status, "held")

    def test_evidence_relevance_stale_battery_does_not_hold_reroute(self):
        # Severity 1 telemetry biases batt/batt_frac only. That is
        # irrelevant to reroute grounding, relevant to interval writes.
        topo = make_topology("random_geometric", 25, 1000)
        spec = make_fault("faulty_telemetry", 1, topo, 1000, fault_at=180)
        _, sim, env, nid = self._env(faults=spec.faults)
        nh = sim.nodes[nid].next_hop or sim.sink_id
        res = env.apply(200, RerouteFlow(node_id=nid, next_hop=nh))
        self.assertNotEqual(res.status, "held")
        res2 = env.apply(200, SetReportingInterval(
            node_id=nid, report_tti_ms=5000))
        self.assertEqual(res2.status, "held")
        self.assertEqual(env.evidence_holds, 1)

    def test_evidence_check_off_is_a_factor(self):
        topo = make_topology("random_geometric", 25, 1000)
        spec = make_fault("faulty_telemetry", 3, topo, 1000, fault_at=180)
        _, sim, env, _ = self._env(evidence=False, faults=spec.faults)
        target = spec.targets[0]
        nh = sim.nodes[target].next_hop or sim.sink_id
        res = env.apply(200, RerouteFlow(node_id=target, next_hop=nh))
        self.assertNotEqual(res.status, "held")

    def test_snapshot_rollback_full_and_partial(self):
        _, sim, env, nid = self._env()
        sid = env.snapshot(150)
        prior = sim.nodes[nid].next_hop
        env.apply(200, SetReportingInterval(node_id=nid, report_tti_ms=5000))
        rb = env.rollback(210, sid)
        self.assertEqual(rb.status, "full")
        self.assertEqual(sim.nodes[nid].report_tti_ms, 1500.0)
        # Kill a node, then rollback must report partial, not success.
        victim = next(n for n in sim.nodes if n != sim.sink_id and n != nid)
        sim.nodes[victim].alive = False
        rb2 = env.rollback(220, sid)
        self.assertEqual(rb2.status, "partial")
        self.assertIn(victim, rb2.not_restored)

    def test_quarantine_critical_node_blocked(self):
        _, sim, env, nid = self._env()
        # Quarantining a node with children orphans them unless rerouted.
        children = [x for x, st in sim.nodes.items() if st.next_hop == nid]
        if children:
            res = env.apply(200, QuarantineNode(node_id=nid))
            self.assertEqual(res.status, "blocked")
            self.assertTrue(res.prevented_harmful)


class TestFaultsAndAgents(unittest.TestCase):
    def test_all_families_all_severities_build(self):
        topo = make_topology("random_geometric", 25, 1000)
        for family in FAMILIES:
            for severity in (1, 2, 3):
                spec = make_fault(family, severity, topo, 1000)
                self.assertTrue(spec.faults, (family, severity))
                self.assertEqual(spec.family, family)
        with self.assertRaises(ValueError):
            make_fault("nope", 1, topo, 1)
        with self.assertRaises(ValueError):
            make_fault("link_loss", 4, topo, 1)

    def test_inert_detection(self):
        topo = make_topology("random_geometric", 25, 1000)
        spec = make_fault("node_death", 2, topo, 1000)
        self.assertTrue(assess_inert(0.99, 0.985, 0, 0, spec)["inert"])
        self.assertFalse(assess_inert(0.99, 0.80, 0, 2, spec)["inert"])
        tel = make_fault("faulty_telemetry", 2, topo, 1000)
        self.assertFalse(assess_inert(0.99, 0.99, 0, 0, tel)["inert"])

    def test_unseen_split_enforced(self):
        validate_split("seen", "grid")
        validate_split("unseen", "clustered")
        with self.assertRaises(ValueError):
            validate_split("unseen", "grid")
        with self.assertRaises(ValueError):
            validate_split("seen", "corridor")

    def test_topology_families_connected(self):
        for family in ("random_geometric", "grid", "clustered",
                       "corridor", "sink_edge"):
            topo = make_topology(family, 25, 7)
            self.assertGreaterEqual(topo.settings["connected_fraction"], 0.9)

    def test_llm_stub_records_cost_makes_no_call(self):
        agent = LLMAgentStub(model="test", input_usd_per_1k=1.0)
        topo, sim = small_sim()
        env = RepairEnvironment(sim, GuardrailConfig(), "llm_stub")
        actions = agent.decide(200, env.observation(200), env.meta(200))
        self.assertEqual(actions[0].kind, "abstain")
        usage = agent.usage_summary()
        self.assertEqual(usage["llm_calls"], 0)
        self.assertGreater(usage["llm_input_tokens_est"], 0)
        self.assertGreater(usage["llm_token_cost_usd"], 0)
        with self.assertRaises(NotImplementedError):
            agent.complete("hello")

    def test_agents_exist_and_oracle_privileged(self):
        self.assertFalse(make_agent("rule_based").privileged)
        self.assertTrue(make_agent("oracle_ish").privileged)
        with self.assertRaises(ValueError):
            make_agent("nope")


class TestRunner(unittest.TestCase):
    def test_repeats_below_five_rejected(self):
        with self.assertRaises(ValueError):
            ExperimentConfig(repeats=4).validate()

    def test_episode_row_labelled_and_scored(self):
        runner = ExperimentRunner(ExperimentConfig(repeats=5))
        row = runner.run_episode("rule_based", "node_death", 2,
                                 LEGACY_REPORTING, "seen",
                                 "random_geometric", 1000)
        self.assertEqual(row["reporting_semantics"], LEGACY_REPORTING)
        self.assertIn(row["rollback_probe_status"],
                      ("full", "partial", "failed"))
        self.assertIn("harmful_actions", row)
        self.assertIn("total_energy_mc", row)
        self.assertIn("ctrl_total_packets", row)
        self.assertIsInstance(row["success"], bool)

    def test_summary_pass_k(self):
        rows = []
        for i in range(5):
            rows.append({
                "agent": "rule_based", "fault_family": "link_loss",
                "severity": 2, "reporting_semantics": LEGACY_REPORTING,
                "split": "seen", "guardrails": True, "evidence_check": True,
                "scoring_success": i != 4, "safe_success": i != 4,
                "window_coverage": 0.9, "harmful_actions": 0,
                "prevented_harmful_actions": 0, "evidence_holds": 0,
                "telemetry_refreshes": 0, "writes": 0,
                "total_energy_mc": 1000.0, "ctrl_total_packets": 100,
                "rollback_probe_status": "full"})
        summary = ExperimentRunner.summarise(rows)
        self.assertEqual(summary[0]["pass_rate"], 0.8)
        self.assertEqual(summary[0]["pass_k"], 0.0)
        self.assertEqual(summary[0]["k"], 5)


if __name__ == "__main__":
    unittest.main()
