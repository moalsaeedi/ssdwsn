"""Deterministic equivalence tests: typed Track F/I + fastsim vs the
original SSDWSN classes in ../staging.  Stdlib unittest only; no sockets,
no wall clock (all timestamps are parameters), fixed seeds throughout.

Run:  python3 -m unittest discover -s tests -v   (from validation/integration)
"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
PROGRAM = HERE.parents[1]
REPO = HERE.parents[1]
for p in (str(HERE), str(REPO / "agent-repair-benchmark" / "platform"),
          str(REPO / "agent-repair-benchmark"), str(REPO / "swarmsd-wsn"),
          str(PROGRAM / "tracks" / "platform-fast-simulator"),
          str(PROGRAM / "tracks" / "F-agent-repair-benchmark" / "prototype"),
          str(PROGRAM / "tracks" / "I-swarm-robotics" / "prototype")):
    if p not in sys.path:
        sys.path.insert(0, p)

from adapter import core as A          # noqa: E402
from adapter.core import O, ct         # noqa: E402
from fastsim.config import SimConfig   # noqa: E402
from fastsim.topology import Topology, NodeSpec, random_topology  # noqa: E402
from repairbench.actions import (Abstain, QuarantineNode, ReleaseQuarantine,  # noqa: E402
                                 RequestTelemetryRefresh, RerouteFlow, Rollback,
                                 SetReportingInterval, ToggleAggregation)
from repairbench.topologies import make_topology  # noqa: E402


def line_topology():
    # sink -- a -- b -- c, 60 m spacing, range 100: distances 0,1,2,3
    return Topology(nodes=[
        NodeSpec("1.0.0", (0.0, 0.0), is_sink=True, batt=9_000_000.0),
        NodeSpec("1.0.1", (60.0, 0.0)),
        NodeSpec("1.0.2", (120.0, 0.0)),
        NodeSpec("1.0.3", (180.0, 0.0)),
    ], source="test-line")


class TestStagingIsolation(unittest.TestCase):
    def test_ssdwsn_resolves_to_staging_not_original(self):
        import ssdwsn
        self.assertTrue(str(Path(ssdwsn.__file__).resolve())
                        .startswith(str(A.STAGING_DIR)))
        self.assertFalse(str(Path(ssdwsn.__file__).resolve())
                         .startswith(str(A.ORIGINAL_DIR)))


class TestIds(unittest.TestCase):
    def test_small_index_identity(self):
        self.assertEqual(A.wire_id("1.0.7"), "1.0.7")
        self.assertEqual(A.parse_typed_id("1.0.7"), (1, 7))

    def test_large_index_reencoded(self):  # M1: 500/1000-mote tiers
        self.assertEqual(A.wire_id("1.0.500"), "1.1.244")
        self.assertEqual(A.wire_id("1.0.1000"), "1.3.232")
        node = A.TypedNode("1.0.500", 1, 500, (0, 0))
        self.assertEqual(node.wire_addr.intValue(), 500)

    def test_original_addr_mangles_three_part_id(self):
        # Documents why the adapter strips the net before Addr().
        self.assertEqual(str(O.Addr("1.0.7")), "0.1")  # keeps only net byte
        self.assertEqual(str(O.Addr("0.7")), "0.7")

    def test_bad_ids_rejected(self):
        for bad in ("1.0", "a.b.c", "300.0.1", ""):
            with self.assertRaises(A.AdapterError):
                A.parse_typed_id(bad)


class TestTopology(unittest.TestCase):
    def test_adjacency_and_distances_match_fastsim(self):
        topo = make_topology("grid", 25, seed=3)
        ad = A.TopologyAdapter.from_fastsim(topo, ant_range=100.0)
        dist, adj = topo.sink_distances(100.0)
        self.assertEqual(ad.distances, dist)
        for nid, ns in adj.items():
            self.assertEqual(sorted(ad.adjacency[nid]), sorted(ns))

    def test_line_distances_and_neighbors(self):
        ad = A.TopologyAdapter.from_fastsim(line_topology())
        self.assertEqual(ad.distances,
                         {"1.0.0": 0, "1.0.1": 1, "1.0.2": 2, "1.0.3": 3})
        nt = ad.neighbor_table("1.0.2")
        self.assertEqual(sorted(nt), ["1.0.1", "1.0.3"])
        self.assertEqual(nt["1.0.1"].getToSinkDist(), 1)
        self.assertEqual(nt["1.0.1"].getPort(), ct.BASE_NODE_PORT + 1)
        self.assertTrue(ct.RSSI_MIN <= nt["1.0.1"].getRssi() <= ct.RSSI_MAX)

    def test_graph_attrs_sink_test_is_battery_based(self):  # M3
        ad = A.TopologyAdapter.from_fastsim(line_topology())
        self.assertTrue(ad.graph_node_attrs("1.0.0")["issink"])
        self.assertFalse(ad.graph_node_attrs("1.0.1")["issink"])
        topo = line_topology()
        topo.nodes[0].batt = 8_000_000.0     # Track I robot-scale battery
        ad2 = A.TopologyAdapter.from_fastsim(topo)
        self.assertFalse(ad2.graph_node_attrs("1.0.0")["issink"])

    def test_topo_json_shape(self):
        ad = A.TopologyAdapter.from_fastsim(line_topology())
        doc = ad.to_ssdwsn_topo_json()
        self.assertEqual(doc["nodeids"], ["1.0.0", "1.0.1", "1.0.2", "1.0.3"])
        self.assertEqual(doc["nodes"][0]["addr"], "0.0")
        self.assertTrue(doc["nodes"][0]["issink"])

    def test_random_topology_deterministic(self):
        a = A.TopologyAdapter.from_fastsim(random_topology(50, seed=5))
        b = A.TopologyAdapter.from_fastsim(random_topology(50, seed=5))
        self.assertEqual(a.distances, b.distances)
        self.assertEqual(a.to_ssdwsn_topo_json(), b.to_ssdwsn_topo_json())


class TestEnergy(unittest.TestCase):
    def mote(self, batt=5_000_000.0):
        return A.EnergyAdapter(A.TypedNode("1.0.1", 1, 1, (0, 0),
                                           batt_mc=batt))

    def test_legacy_charges_exact(self):
        e = self.mote()
        self.assertAlmostEqual(e.charge_tx(2.0), 34.8)          # 17.4*2
        self.assertAlmostEqual(e.charge_rx_legacy(0.001), 19.7)  # flat, M5
        self.assertAlmostEqual(e.charge_rx_legacy(10.0), 19.7)
        self.assertAlmostEqual(e.charge_keep_alive(3.0), 24.0)   # 8*3
        self.assertAlmostEqual(e.level_mc, 5_000_000 - 34.8 - 39.4 - 24.0)

    def test_corrected_rx_differs(self):
        e = self.mote()
        self.assertAlmostEqual(e.charge_rx_corrected(0.5), 9.85)
        self.assertAlmostEqual(e.charge_rx_corrected(1.0), 19.7)

    def test_write_charge_is_one_legacy_rx(self):  # Track F WRITE_ENERGY_MC
        self.assertAlmostEqual(self.mote().charge_write(), 19.7)

    def test_clamp_and_int_truncation(self):
        e = self.mote(10.0)
        e.charge_keep_alive(100.0)
        self.assertEqual(e.level_mc, 0.0)
        self.assertFalse(e.alive)
        self.assertIsInstance(e.battery.getLevel(), int)

    def test_zero_battery_guard(self):  # M2 falsy-zero bug in original
        self.assertEqual(O.Dischargable(0).getLevel(), ct.MAX_LEVEL)
        self.assertEqual(self.mote(0.0).level_mc, 0.0)

    def test_sink_chargable_never_discharges(self):
        sink = A.EnergyAdapter(A.TypedNode("1.0.0", 1, 0, (0, 0),
                                           is_sink=True, batt_mc=9_000_000))
        self.assertEqual(sink.charge_tx(100.0), 0.0)
        self.assertEqual(sink.charge_keep_alive(100.0), 0.0)
        self.assertTrue(sink.alive)

    def test_config_defaults_match_constants(self):
        cfg = SimConfig()
        self.assertEqual(cfg.batt_level, ct.BATT_LEVEL)
        self.assertEqual(cfg.sink_batt_level, ct.MAX_LEVEL)
        self.assertEqual(cfg.report_tti_ms, ct.RP_TTI)
        self.assertEqual(cfg.keep_alive_mc_per_s, ct.KEEP_ALIVE)
        self.assertEqual(cfg.radio_tx_mc_per_s, ct.RADIO_TX)
        self.assertEqual(cfg.radio_rx_mc_per_s, ct.RADIO_RX)
        self.assertEqual(cfg.ant_range, ct.INTF_PARAMS["sixlowpan"]["antRange"])


class TestReporting(unittest.TestCase):
    def test_legacy_period_is_phase_only(self):  # M6
        for rptti in (100, 1500, 3000, 5000):
            self.assertEqual(A.reporting_period_ms(rptti, A.LEGACY), 5000.0)
        self.assertEqual(A.reporting_period_ms(6000, A.LEGACY), 6000.0)
        self.assertEqual(A.reporting_period_ms(1500, A.CORRECTED), 1500.0)

    def test_set_interval_wraps_and_gates(self):
        r = A.ReportingAdapter(A.LEGACY)
        res = r.set_interval(3000)
        self.assertTrue(res["applied"] and not res["wrapped"])
        self.assertEqual(res["period_ms"], 5000.0)   # still phase only
        res = r.set_interval(60000)                  # Track F ceiling
        self.assertTrue(res["wrapped"])
        self.assertEqual(res["rptti_ms"], 55000.0)   # 60000-5000, once
        r2 = A.ReportingAdapter(A.CORRECTED)
        res = r2.set_interval(3000, ctrl_name="RPLS-ctrl")
        self.assertFalse(res["applied"])             # controller-name gate
        self.assertEqual(res["rptti_ms"], float(ct.RP_TTI))


class TestRouting(unittest.TestCase):
    def test_fastsim_next_hops_line(self):
        ad = A.TopologyAdapter.from_fastsim(line_topology())
        self.assertEqual(A.RoutingAdapter(ad).fastsim_next_hops(),
                         {"1.0.1": "1.0.0", "1.0.2": "1.0.1",
                          "1.0.3": "1.0.2"})

    def test_original_dijkstra_line_agrees(self):
        ad = A.TopologyAdapter.from_fastsim(line_topology())
        route = A.RoutingAdapter(ad).original_dijkstra_route("1.0.3", "1.0.0")
        self.assertEqual(route, ["1.0.3", "1.0.2", "1.0.1", "1.0.0"])

    def test_original_dijkstra_can_diverge(self):  # M7 weight inversion
        # Direct long link to sink vs two short hops: fastsim prefers the
        # direct neighbour (distance 1); quality-weight Dijkstra can
        # prefer accumulating two small (bad-link) weights... construct
        # and assert only that both are valid neighbour paths, recording
        # divergence when it occurs rather than assuming agreement.
        topo = Topology(nodes=[
            NodeSpec("1.0.0", (0.0, 0.0), is_sink=True, batt=9_000_000.0),
            NodeSpec("1.0.1", (95.0, 0.0)),    # in range of sink and 1.0.2
            NodeSpec("1.0.2", (50.0, 40.0)),   # close to sink
        ])
        ad = A.TopologyAdapter.from_fastsim(topo)
        nh = A.RoutingAdapter(ad).fastsim_next_hops()
        self.assertEqual(nh["1.0.1"], "1.0.0")       # distance-1 neighbour
        route = A.RoutingAdapter(ad).original_dijkstra_route("1.0.1", "1.0.0")
        self.assertEqual(route[0], "1.0.1")
        self.assertEqual(route[-1], "1.0.0")
        for u, v in zip(route, route[1:]):
            self.assertIn(v, dict(ad.adjacency[u]))

    def test_reroute_entry_round_trip(self):
        ad = A.TopologyAdapter.from_fastsim(line_topology())
        entry = A.RoutingAdapter(ad).reroute_entry("1.0.3", "1.0.1", ttl=0)
        raw = bytes(entry.toByteArray())
        back = O.Entry(bytearray(raw))
        self.assertEqual(A.RoutingAdapter.entry_next_hop(back), "0.1")
        self.assertTrue(back.getStats().isPermanent())
        self.assertEqual(O.Entry.getEntryWCKey(back), "src:3.*")


class TestControllerActions(unittest.TestCase):
    def setUp(self):
        self.ad = A.TopologyAdapter.from_fastsim(line_topology())
        self.ctrl = A.ControllerActionAdapter(self.ad)

    def test_reroute_exact(self):
        t = self.ctrl.translate(RerouteFlow(node_id="1.0.3", next_hop="1.0.1"))
        self.assertEqual(t.status, "exact")
        self.assertEqual(t.config_packet.getConfigId(),
                         O.ConfigProperty.ADD_RULE.getValue())
        self.assertTrue(t.config_packet.isWrite())
        self.assertEqual(A.RoutingAdapter.entry_next_hop(t.entry), "0.1")

    def test_aggregation_is_aggr_config(self):
        t = self.ctrl.translate(ToggleAggregation(node_id="1.0.2",
                                                  aggregate=True))
        self.assertEqual(t.config_packet.getConfigId(),
                         O.ConfigProperty.IS_AGGR.getValue())
        self.assertEqual(t.payload, b"\x01")
        self.assertEqual(t.status, "partial")

    def test_reporting_via_drl_payload(self):
        t = self.ctrl.translate(SetReportingInterval(node_id="1.0.2",
                                                     report_tti_ms=3000.0))
        self.assertEqual(t.config_packet.getConfigId(),
                         O.ConfigProperty.DRL_ACTION.getValue())
        dec = A.decode_drl_action(t.payload)
        self.assertEqual(dec["rptti_ms"], 3000.0)
        self.assertEqual(dec["next_hop"], "0.1")

    def test_drl_encode_decode_and_gate(self):
        payload = A.encode_drl_action(True, O.Addr("0.2"), 1500, drop_idle=4)
        dec = A.decode_drl_action(payload)
        self.assertEqual(dec, {"aggregate": True, "next_hop": "0.2",
                               "rptti_ms": 1500.0, "drop_idle": 4,
                               "gated": []})
        dec = A.decode_drl_action(payload, ctrl_name="RPLS-ctrl")
        self.assertEqual(sorted(dec["gated"]), ["aggregate", "rptti"])
        self.assertEqual(dec["next_hop"], "0.2")   # next-hop not gated

    def test_quarantine_partial_drop_report_only(self):
        t = self.ctrl.translate(QuarantineNode(node_id="1.0.2"))
        self.assertEqual(t.status, "partial")
        self.assertEqual(t.entry.getActions()[0].getTypeName(), "DROP")
        t2 = self.ctrl.translate(ReleaseQuarantine(node_id="1.0.2"))
        self.assertEqual(t2.config_packet.getConfigId(),
                         O.ConfigProperty.REM_RULE.getValue())

    def test_no_equivalent_actions(self):
        self.assertEqual(self.ctrl.translate(
            RequestTelemetryRefresh(node_id="1.0.2")).status, "no_equivalent")
        self.assertEqual(self.ctrl.translate(
            Rollback(node_id="1.0.2")).status, "no_equivalent")
        self.assertEqual(self.ctrl.translate(
            Abstain(node_id="1.0.2")).status, "noop")

    def test_unknown_node_rejected(self):
        with self.assertRaises(A.AdapterError):
            self.ctrl.translate(RerouteFlow(node_id="1.0.99",
                                            next_hop="1.0.1"))


class TestTrackI(unittest.TestCase):
    def test_world_topology_and_actions(self):
        from swarm.sim import EpisodeConfig, World, RADIO_R
        cfg = EpisodeConfig(seed=7, n_static=20, n_robots=3)
        world = World(cfg)
        ad = A.TopologyAdapter.from_track_i_world(world, ant_range=RADIO_R)
        self.assertEqual(len(ad.reg.nodes), 1 + 20 + 3)
        self.assertEqual(ad.reg.sink.typed_id, "1.0.0")
        robots = [n for n in ad.reg.nodes.values() if n.is_robot]
        self.assertEqual(len(robots), 3)
        self.assertTrue(all(n.batt_mc == 8_000_000.0 for n in robots))
        ctrl = A.ControllerActionAdapter(ad)
        self.assertEqual(ctrl.track_i("act_move", 0, (0, 0), 20).status,
                         "no_equivalent")                    # M8
        self.assertEqual(ctrl.track_i("act_aggregation", 0, True, 20).status,
                         "partial")
        t = ctrl.track_i("act_reporting", 0, 3000.0, 20)
        self.assertIn("fanned out to 23 motes", t.notes)     # global->per-node
        self.assertEqual(ctrl.track_i("act_refresh").status, "no_equivalent")

    def test_track_i_id_scheme(self):
        self.assertEqual(A.track_i_node_id("sink", 0, 90), "1.0.0")
        self.assertEqual(A.track_i_node_id("static", 0, 90), "1.0.1")
        self.assertEqual(A.track_i_node_id("robot", 0, 90), "1.0.91")


class TestMismatchRegistry(unittest.TestCase):
    def test_registry_complete(self):
        ids = [m.id for m in A.MISMATCHES]
        self.assertEqual(ids, [f"M{i}" for i in range(1, 13)])
        self.assertTrue(all(m.summary for m in A.MISMATCHES))


if __name__ == "__main__":
    unittest.main()
