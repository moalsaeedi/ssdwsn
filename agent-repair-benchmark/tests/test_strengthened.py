import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platform"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "platform-fast-simulator"))

from fastsim import SimConfig, Simulator
from fastsim.config import CORRECTED_REPORTING, LEGACY_REPORTING
from repairbench import (COMPOUND_FAMILIES, ExperimentConfig,
                         ExperimentRunner, GuardrailConfig,
                         OracleReferenceAgent, RepairEnvironment,
                         TabularQRepairAgent, encode_state, make_agent,
                         make_fault, make_topology)
from repairbench.agents import global_reroute_actions
from repairbench.faults import assess_inert


def small_sim(faults=None, seed=1000, n=25):
    topo = make_topology("random_geometric", n, seed)
    cfg = SimConfig(seed=seed, sim_time=600, warmup=120,
                    reporting_semantics=LEGACY_REPORTING,
                    auto_recompute_on_fault=False)
    return topo, Simulator(topo, cfg, faults=faults or [])


class TestOracleReference(unittest.TestCase):
    def test_oracle_privileged_and_old_name_honest(self):
        self.assertTrue(make_agent("oracle_reference").privileged)
        self.assertEqual(make_agent("oracle_ish").name, "privileged_rule")
        self.assertEqual(make_agent("privileged_rule").name, "privileged_rule")

    def test_global_reroute_avoids_dead_and_link_loss(self):
        topo, sim = small_sim()
        env = RepairEnvironment(sim, GuardrailConfig(), "test")
        obs = env.ground_truth_observation(200)
        sink = sim.sink_id
        victim = next(n for n in obs if n != sink and obs[n]["next_hop"] == sink)
        obs[victim]["alive"] = False
        actions, dist = global_reroute_actions(obs, sink)
        for a in actions:
            self.assertNotEqual(a.next_hop, victim)
            self.assertTrue(obs[a.next_hop]["alive"])

    def test_oracle_hotspot_does_not_quarantine_early(self):
        topo = make_topology("random_geometric", 25, 1000)
        spec = make_fault("energy_hotspot", 2, topo, 1000)
        _, sim = small_sim(faults=spec.faults)
        env = RepairEnvironment(sim, GuardrailConfig(), "oracle_reference")
        agent = OracleReferenceAgent()
        agent.reset(spec)
        actions = agent.decide(200, env.ground_truth_observation(200),
                               env.meta(200))
        # Battery is still near full at t=200, quarantine would sacrifice
        # delivery for no benefit. Aggregation and reroutes come first.
        self.assertNotIn("quarantine_node", [a.kind for a in actions])


class TestHotspotScaling(unittest.TestCase):
    def test_capped_scaling_sublinear_and_25_mote_unchanged(self):
        for n, sev2_count in ((25, 2), (100, 5), (250, 8)):
            topo = make_topology("clustered", n, 9000)
            capped = make_fault("energy_hotspot", 2, topo, 9000,
                                hotspot_scaling="capped")
            # Sink degree can cap the count below the formula.
            self.assertLessEqual(len(capped.targets), sev2_count)
            self.assertGreaterEqual(len(capped.targets), min(5, sev2_count))
            self.assertIn("15000 mC/s", capped.description)
        topo = make_topology("clustered", 250, 9000)
        legacy = make_fault("energy_hotspot", 2, topo, 9000)
        capped = make_fault("energy_hotspot", 2, topo, 9000,
                            hotspot_scaling="capped")
        self.assertGreaterEqual(len(legacy.targets), len(capped.targets))
        with self.assertRaises(ValueError):
            make_fault("energy_hotspot", 2, topo, 9000,
                       hotspot_scaling="sometimes")


class TestCompoundFaults(unittest.TestCase):
    def test_compound_builds_with_components(self):
        topo = make_topology("random_geometric", 25, 1000)
        for name, pair in COMPOUND_FAMILIES.items():
            for severity in (1, 2, 3):
                spec = make_fault(name, severity, topo, 1000)
                self.assertEqual([c[0] for c in spec.components], list(pair))
                self.assertTrue(spec.faults)
                self.assertFalse(spec.pure_evidence)

    def test_compound_telemetry_not_exempt_from_inert_test(self):
        topo = make_topology("random_geometric", 25, 1000)
        spec = make_fault("compound_telemetry_rule", 2, topo, 1000)
        self.assertTrue(spec.evidence_anomaly)
        self.assertTrue(assess_inert(0.99, 0.985, 0, 0, spec)["inert"])
        pure = make_fault("faulty_telemetry", 2, topo, 1000)
        self.assertFalse(assess_inert(0.99, 0.99, 0, 0, pure)["inert"])


class TestGuardrailEvidenceFactors(unittest.TestCase):
    def test_factor_cells_labelled_in_rows(self):
        for guardrails, evidence in ((True, True), (True, False),
                                     (False, True), (False, False)):
            cfg = ExperimentConfig(repeats=5, guardrails=guardrails,
                                   evidence_check=evidence,
                                   label="guardrail_evidence")
            row = ExperimentRunner(cfg).run_episode(
                "rule_based", "energy_hotspot", 3, LEGACY_REPORTING,
                "unseen", "clustered", 1000)
            self.assertEqual(row["guardrails"], guardrails)
            self.assertEqual(row["evidence_check"], evidence)
            self.assertEqual(row["tier"], "guardrail_evidence")
            if guardrails:
                self.assertEqual(row["harmful_actions"], 0)


class TestScale(unittest.TestCase):
    def test_100_mote_episode_and_scaled_budget(self):
        cfg = ExperimentConfig(repeats=5, n_motes=100, label="scale")
        row = ExperimentRunner(cfg).run_episode(
            "oracle_reference", "node_death", 2, CORRECTED_REPORTING,
            "unseen", "clustered", 7000)
        self.assertEqual(row["n_motes"], 100)
        self.assertEqual(row["max_writes"], 400)
        self.assertEqual(row["reporting_semantics"], CORRECTED_REPORTING)


class TestRLTabular(unittest.TestCase):
    def test_state_encoding_bounds(self):
        _, sim = small_sim()
        env = RepairEnvironment(sim, GuardrailConfig(), "rl_tabular")
        state = encode_state(env.observation(200), env.meta(200))
        self.assertEqual(len(state), 5)
        self.assertTrue(all(isinstance(x, int) for x in state))

    def test_training_updates_and_saves_qtable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.json"
            cfg = ExperimentConfig(repeats=5, label="rl_training",
                                   rl_training=True,
                                   rl_qtable_path=str(path))
            runner = ExperimentRunner(cfg)
            row = runner.run_episode("rl_tabular", "node_death", 2,
                                     LEGACY_REPORTING, "seen",
                                     "random_geometric", 30000)
            self.assertTrue(path.exists())
            agent = TabularQRepairAgent(qtable_path=path, training=False)
            self.assertEqual(agent.episodes_trained, 1)
            self.assertGreater(len(agent.q), 0)
            self.assertEqual(agent.epsilon, 0.0)  # frozen for evaluation
            self.assertIn("rl_episodes_trained", row)

    def test_rl_not_privileged(self):
        self.assertFalse(make_agent("rl_tabular").privileged)


if __name__ == "__main__":
    unittest.main()


class TestExpandedFixes(unittest.TestCase):
    def test_controller_severities_scoreable(self):
        cfg = ExperimentConfig(repeats=5, label="smoke")
        runner = ExperimentRunner(cfg)
        for severity in (1, 3):
            row = runner.run_episode(
                "rule_based", "controller_failure_partition", severity,
                LEGACY_REPORTING, "seen", "random_geometric", 1000)
            self.assertFalse(row["inert"], severity)
            self.assertIsNotNone(row["scoring_success"])

    def test_oracle_no_evidence_holds(self):
        cfg = ExperimentConfig(repeats=5, label="smoke")
        row = ExperimentRunner(cfg).run_episode(
            "oracle_reference", "compound_telemetry_rule", 2,
            LEGACY_REPORTING, "seen", "random_geometric", 1000)
        self.assertEqual(row["evidence_holds"], 0)

    def test_no_refresh_ablation_exists(self):
        self.assertEqual(make_agent("rule_no_refresh").name,
                         "rule_no_refresh")
