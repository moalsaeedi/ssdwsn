import math, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_scale_amendment import build_cells, planned, AREA_250
from repairbench.topologies import make_topology

class TestScaleAmendment(unittest.TestCase):
    def test_matrix_counts(self):
        cells = build_cells()
        self.assertEqual(planned(cells), 780)
        fd = [c for c in cells if c["tier"] == "amendment_500"]
        self.assertEqual(sum(sum(c["agent_repeats"].values()) for c in fd), 540)
        self.assertEqual(sum(c["agent_repeats"].get("llm_local", 0) for c in cells), 60)
        fa = [c for c in cells if c["geometry_mode"] == "fixed_area"]
        self.assertEqual(sum(sum(c["agent_repeats"].values()) for c in fa), 180)
        smoke = [c for c in cells if c["tier"] == "smoke_1000"]
        self.assertEqual(sum(sum(c["agent_repeats"].values()) for c in smoke), 60)
        self.assertTrue(all(c["agent_repeats"].get("llm_local", 0) == 0
                            for c in fa + smoke))
    def test_geometry_and_seeds(self):
        cells = build_cells()
        self.assertAlmostEqual(AREA_250, 1106.8, places=1)
        self.assertTrue(all(c["seed_base"] >= 980000 for c in cells))
        self.assertTrue(all(c["area_side_m"] == round(AREA_250, 1)
                            for c in cells if c["geometry_mode"] == "fixed_area"))
        # paired seeds across semantics and geometries for same family
        by = {}
        for c in cells:
            if c["n_motes"] == 500:
                by.setdefault(c["family"], set()).add(c["seed_base"])
        self.assertTrue(all(len(v) == 1 for v in by.values()))
    def test_clustered_area_override(self):
        topo = make_topology("clustered", 500, 990002, area_side_m=round(AREA_250, 1))
        xs = [n.pos[0] for n in topo.nodes if not n.is_sink]
        self.assertEqual(topo.settings["area_side_m"], round(AREA_250, 1))
        self.assertGreaterEqual(topo.settings["connected_fraction"], 0.9)
        self.assertLess(max(xs), AREA_250 * 1.2)

if __name__ == "__main__":
    unittest.main()
