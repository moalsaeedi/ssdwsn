import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platform"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "platform-fast-simulator"))

from repairbench import ExperimentConfig, ExperimentRunner


def _row(protocol_fidelity, overrides=None):
    cfg = ExperimentConfig(
        agents=("rule_based",), families=("link_loss",), severities=(2,),
        reporting_semantics=("legacy_fixed_5s_phase_shift",),
        splits=(("seen", "random_geometric"),), repeats=5, n_motes=25,
        sim_time=300.0, warmup=60.0, fault_at=90.0, seed_base=910000,
        hotspot_scaling="capped", protocol_fidelity=protocol_fidelity,
        protocol_overrides=overrides)
    return ExperimentRunner(cfg).run_episode(
        "rule_based", "link_loss", 2, "legacy_fixed_5s_phase_shift",
        "seen", "random_geometric", 910000)


class TestProtocolFidelityWiring(unittest.TestCase):
    def test_default_off_row_has_no_pf_metrics(self):
        row = _row(False)
        self.assertEqual(row["protocol_fidelity"], 0)
        self.assertFalse(any(k.startswith("pf_") for k in row))

    def test_opt_in_row_records_pf_metrics_and_overrides(self):
        row = _row(True, {"duty_cycling": False})
        self.assertEqual(row["protocol_fidelity"], 1)
        self.assertIn("duty_cycling", row["protocol_overrides"])
        self.assertIn("pf_collisions", row)
        self.assertIn("pf_dio_tx", row)


if __name__ == "__main__":
    unittest.main()
