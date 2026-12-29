import math, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from enhanced_ssdwsn.core import *

E = Config()  # enhanced default
L = Config(mode=Mode.LEGACY)

class Reporting(unittest.TestCase):
    def test_enhanced_period_is_interval(self):
        self.assertEqual(report_times(2.0, 10, E), [2,4,6,8,10])
        self.assertEqual(report_times(1.5, 6, E), [1.5,3,4.5,6])
        self.assertNotEqual(len(report_times(1.0,10,E)), len(report_times(5.0,10,E)))
    def test_legacy_phase_only(self):
        self.assertEqual(report_times(1.0, 12, L), [1,6,11])
        self.assertEqual(report_times(4.0, 12, L), [4,9])

class Flow(unittest.TestCase):
    def test_expiry_deletes_and_report_drop_recovers(self):
        ft = FlowTable(E); ft.add(FlowEntry("drop-report","DROP",
            (Window("type","eq",2),), idle_timeout_s=15, installed_s=0))
        self.assertEqual(ft.match({"type":2},1).action,"DROP")
        self.assertIsNone(ft.match({"type":2},16))  # expired, reporting resumes
        self.assertNotIn("drop-report", ft.entries)
    def test_legacy_never_expires(self):
        ft = FlowTable(L); ft.add(FlowEntry("d","DROP",(Window("type","eq",2),),
            idle_timeout_s=15, installed_s=0))
        self.assertIsNotNone(ft.match({"type":2},1000))
    def test_windows_evaluated_beyond_src_dst_type(self):
        ft = FlowTable(E)
        ft.add(FlowEntry("wild","FORWARD_U",(),priority=0))
        ft.add(FlowEntry("hot","DROP",(Window("temp","gt",80),
            Window("src","range",10,20)),priority=10))
        self.assertEqual(ft.match({"src":15,"temp":90},0).name,"hot")
        self.assertEqual(ft.match({"src":15,"temp":10},0).name,"wild")
        self.assertEqual(ft.match({"src":1,"temp":90},0).name,"wild")  # no src1~src12 regex bug
    def test_no_wildcard_packet_in_reachable(self):
        ft = FlowTable(E); ft.add(FlowEntry("a","DROP",(Window("type","eq",2),)))
        self.assertIsNone(ft.match({"type":0},0))
    def test_capacity_overflow_is_clean(self):
        ft = FlowTable(E, capacity=1); ft.add(FlowEntry("a","DROP"))
        with self.assertRaises(OverflowError): ft.add(FlowEntry("b","DROP"))

class Neighbours(unittest.TestCase):
    def test_over_26_paginated_not_zero(self):
        pages = neighbour_pages(list(range(60)), E)
        self.assertEqual([len(p["neighbours"]) for p in pages],[26,26,8])
        self.assertEqual(reassemble_neighbours(pages), list(range(60)))
    def test_exactly_26_and_27(self):
        self.assertEqual(len(neighbour_pages(list(range(26)),E)),1)
        self.assertEqual(len(neighbour_pages(list(range(27)),E)),2)
    def test_legacy_dense_reports_zero(self):
        self.assertEqual(neighbour_pages(list(range(27)),L)[0]["total"],0)
    def test_incomplete_pages_rejected(self):
        with self.assertRaises(ValueError):
            reassemble_neighbours(neighbour_pages(list(range(60)),E)[:1])

class EnergySideDelay(unittest.TestCase):
    def test_airtime_proportional(self):
        e=Energy(E); small=e.tx(10); big=e.tx(100)
        self.assertAlmostEqual(big/small,10.0)
        self.assertAlmostEqual(small,17.4*10*8/250000)
        self.assertAlmostEqual(Energy(E).rx(127),19.7*127*8/250000)
    def test_radio_states_distinct(self):
        e=Energy(E); e.state("idle",10); e.state("sleep",10)
        self.assertGreater(e.by_state_mc["idle"], e.by_state_mc["sleep"])
    def test_legacy_flat_rx(self):
        self.assertEqual(Energy(L).rx(10), Energy(L).rx(127))
    def test_side_channel_off_by_default_enhanced_costed_if_on(self):
        self.assertFalse(SideChannel(E).publish(100))
        sc=SideChannel(Config(side_channel_enabled=True)); en=Energy(E)
        self.assertTrue(sc.publish(100,en)); self.assertGreater(sc.cost_mc,0)
        self.assertGreater(en.charge_mc,0); self.assertGreater(sc.delay_s,0)
    def test_side_channel_legacy_free(self):
        sc=SideChannel(L); sc.publish(100); self.assertEqual(sc.cost_mc,0)
    def test_delay_uncensored(self):
        d=DelayMetrics(E); d.record(0.05); d.record(0.9)
        self.assertEqual(d.max_s,0.9); self.assertEqual(d.dropped,0)
        d2=DelayMetrics(L); self.assertFalse(d2.record(0.9)); self.assertEqual(d2.dropped,1)
    def test_per_flow_not_shared(self):
        d=DelayMetrics(E); r=d.per_flow({"a":[0.1,0.3],"b":[1.0]})
        self.assertAlmostEqual(r["a"]["mean_s"],0.2); self.assertEqual(r["b"]["mean_s"],1.0)

class PPO(unittest.TestCase):
    def test_ratio_same_action_identity_when_policy_unchanged(self):
        self.assertAlmostEqual(ppo_ratio([0.3], [0.0],[0.0],[1.0]),1.0)
    def test_ratio_known_value(self):
        # logp diff for a=0, old mean0, new mean1, std1 = -0.5
        self.assertAlmostEqual(ppo_ratio([0.0],[0.0],[1.0],[1.0]),math.exp(-0.5))
    def test_clipping(self):
        self.assertAlmostEqual(ppo_clipped_objective(2.0,1.0),1.2)
        self.assertAlmostEqual(ppo_clipped_objective(0.0,1.0),0.0)
    def test_no_cross_node_renormalisation_enhanced(self):
        a=[[0.2,0.2],[0.2,0.2]]
        self.assertEqual(prepare_actions(a,E),a)  # identical actions stay identical
        self.assertEqual(prepare_actions([[0.5]],E),[[0.5]])  # single node not forced 0
        self.assertEqual(prepare_actions(a,L),[[0,0],[0,0]])  # legacy defect labelled
    def test_bearing_full_circle_best_not_last(self):
        nbs=[{"id":1,"bearing":3.0},{"id":2,"bearing":5.5},{"id":3,"bearing":0.1}]
        self.assertEqual(bearing_action_to_neighbour(5.4,nbs)["id"],2)

class RoutingAggSeed(unittest.TestCase):
    def test_minimises_cost_prefers_better_link(self):
        r=Router(E); r.set_link("a","b",0.1); r.set_link("a","c",0.95); r.set_link("c","b",0.95)
        path,cost=r.route("a","b"); self.assertEqual(path,["a","c","b"])
    def test_weight_refresh_and_order(self):
        r=Router(E); r.set_link("a","b",0.9); r.set_link("b","s",0.9)
        self.assertEqual(r.route("a","s")[0],["a","b","s"])
        r.set_link("a","b",0.0)  # refreshed, not stale
        self.assertGreater(r.adj["a"]["b"],0.9)
    def test_unreachable(self):
        self.assertEqual(Router(E).route("a","z"),(None,math.inf))
    def test_aggregation_delta_and_expiry_full(self):
        ag=Aggregator(E)
        r1=ag.offer("n1",{"temp":20,"batt":90},0)
        r2=ag.offer("n1",{"temp":21,"batt":90},1)
        self.assertTrue(r1["full"]); self.assertEqual(r2["fields"],{"temp":21})
        self.assertEqual(ag.reconstruct([r1,r2]),{"temp":21,"batt":90})
        r3=ag.offer("n1",{"temp":22,"batt":89},100)  # cache expired -> full
        self.assertTrue(r3["full"])
    def test_aggregation_timer_flush(self):
        ag=Aggregator(E); ag.offer("n1",{"x":1},0)
        self.assertEqual(len(ag.flush_due(10,max_wait_s=5)),1)
        ag2=Aggregator(L); ag2.offer("n1",{"x":1},0)
        self.assertEqual(ag2.flush_due(1000,max_wait_s=5),[])
    def test_seed_deterministic_and_stream_independent(self):
        a=SeedManager(33).traffic_intervals("n1",5)
        self.assertEqual(a,SeedManager(33).traffic_intervals("n1",5))
        self.assertNotEqual(a,SeedManager(34).traffic_intervals("n1",5))
        self.assertNotEqual(a,SeedManager(33).traffic_intervals("n2",5))

if __name__=="__main__": unittest.main()
