import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platform"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "platform-fast-simulator"))

from repairbench import make_fault, make_topology
from repairbench.faults import STALE_FAMILIES
from run_confirmatory import build_cells, interleaved


class TestConfirmatoryDesign(unittest.TestCase):
    def test_matrix_totals(self):
        cells = build_cells()
        self.assertEqual(len(cells), 150)
        self.assertEqual(sum(c["repeats"] * len(c["agents"])
                             for c in cells), 6530)
        self.assertEqual(sum(c["repeats"] for c in cells
                             if "llm_local" in c["agents"]), 1370)
        core = [c for c in cells if c["tier"] == "core"]
        self.assertTrue(all(c["repeats"] == 10 for c in core))
        self.assertEqual(sum(c["repeats"] for c in core), 720)

    def test_capped_hotspot_and_legacy_stress_labels(self):
        for c in build_cells():
            if c["tier"] == "legacy_stress":
                self.assertEqual(c["hotspot_scaling"], "legacy")
            else:
                self.assertEqual(c["hotspot_scaling"], "capped")

    def test_seed_pairing_across_semantics_and_factors(self):
        cells = build_cells()
        core = [c for c in cells if c["tier"] == "core"
                and c["family"] == "link_loss" and c["severity"] == 2
                and c["split"] == "seen"]
        self.assertEqual(len({c["seed_base"] for c in core}), 1)
        fact = [c for c in cells if c["tier"] == "factorial"
                and c["family"] == "node_death"]
        self.assertEqual(len(fact), 4)
        self.assertEqual(len({c["seed_base"] for c in fact}), 1)
        # Disjoint from screening 7000 and RL training 30000-30143
        for c in cells:
            self.assertGreaterEqual(c["seed_base"], 910000)

    def test_interleaving_covers_tiers_early(self):
        order = interleaved(build_cells())
        self.assertEqual(len(order), 150)
        self.assertEqual(len({c["tier"] for c in order[:7]}), 7)

    def test_stale_and_no_fault_specs(self):
        topo = make_topology("random_geometric", 25, 800000)
        for fam in STALE_FAMILIES:
            spec = make_fault(fam, 2, topo, 800000,
                              hotspot_scaling="capped")
            self.assertTrue(spec.evidence_anomaly)
            self.assertTrue(any(f.kind == "faulty_telemetry"
                                for f in spec.faults))
        spec = make_fault("no_fault", 0, topo, 800000)
        self.assertEqual(spec.faults, [])


if __name__ == "__main__":
    unittest.main()
