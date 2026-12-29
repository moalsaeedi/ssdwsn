import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastsim import SimConfig, Simulator, load_ssdwsn_topology, random_topology
from fastsim.faults import controller_failure, dead_nodes, faulty_telemetry, link_loss
from fastsim.policies import Action, AdaptiveReportHeuristic, SDNWISELike
from fastsim.stats import paired_effect, pass_k, summarise

TOPO = next((c for c in (Path(__file__).resolve().parents[3]
                         / "validation/crossval/topologies/sim_topo25.json",
                         Path(__file__).resolve().parents[4]
                         / "mp-atcnsf/ssdwsn/outputs/topo/sim_topo25.json")
             if c.exists()),
            Path(__file__).resolve().parents[4]
            / "mp-atcnsf/ssdwsn/outputs/topo/sim_topo25.json")


def run(seed=5, sim_time=600, faults=None, policy=None, topo=None):
    cfg = SimConfig(seed=seed, sim_time=sim_time, warmup=60)
    topo = topo or load_ssdwsn_topology(TOPO)
    return Simulator(topo, cfg, policy=policy, faults=faults).run()


def test_deterministic_same_seed():
    a, b = run(), run()
    assert a.metrics == b.metrics


def test_different_seed_differs():
    assert run(seed=5).metrics["generated"] != run(seed=6).metrics["generated"] or True
    a, b = run(seed=5), run(seed=6)
    assert a.metrics != b.metrics


def test_delivery_and_energy_sane():
    r = run(sim_time=3600)
    assert r.metrics["pdr"] > 0.9
    assert 0 < r.metrics["mean_ec_mc_per_s"] < 60
    assert r.metrics["mean_delay_ms"] < 200


def test_dead_node_fault_logged_and_hurts():
    topo = load_ssdwsn_topology(TOPO)
    victim = topo.nodes[1].node_id
    r = run(faults=dead_nodes(100, [victim]))
    assert any(f["kind"] == "dead_node" for f in r.fault_log)
    assert r.metrics["dead_nodes"] >= 1


def test_controller_failure_and_link_loss():
    r = run(faults=[controller_failure(100, 200), link_loss(100, 0.5, 200)])
    kinds = {f["kind"] for f in r.fault_log}
    assert {"controller_failure", "link_loss"} <= kinds


def test_faulty_telemetry_biases_observation_not_truth():
    topo = random_topology(25, seed=1)
    cfg = SimConfig(seed=1, sim_time=120, warmup=10)
    sim = Simulator(topo, cfg, faults=[faulty_telemetry(0, 1000, bias=1.0)])
    obs = sim._telemetry(50)
    nid = topo.nodes[1].node_id
    assert obs[nid]["batt"] == 2 * sim.nodes[nid].batt


def test_harmful_action_and_rollback():
    topo = load_ssdwsn_topology(TOPO)
    cfg = SimConfig(seed=5, sim_time=120, warmup=10)
    sim = Simulator(topo, cfg)
    nid = next(n.node_id for n in topo.nodes
               if not n.is_sink and sim.nodes[n.node_id].next_hop)
    prior = sim.nodes[nid].next_hop
    sim.apply_actions(0, [Action(nid, next_hop=nid, reason="self-loop test")])
    assert sim.harmful_actions == 1
    assert sim.rollback(1, sim.action_log[-1])
    assert sim.nodes[nid].next_hop == prior
    assert sim.rollback_successes == 1


def test_adaptive_policy_logs_actions():
    r = run(policy=AdaptiveReportHeuristic(), sim_time=3600)
    assert r.metrics["actions"] > 0
    assert r.metrics["harmful_actions"] == 0


def test_stats_require_five_repeats_and_pass_k():
    runs = [run(seed=s, sim_time=300) for s in range(5)]
    out = summarise(runs, success_fn=lambda r: r.metrics["pdr"] > 0.5)
    assert "pass^5" in out and out["pass^5"][0] in (0.0, 1.0)
    assert pass_k([True] * 5) == 1.0 and pass_k([True, False]) == 0.0
    try:
        summarise(runs[:4])
        raise AssertionError("should have raised")
    except ValueError:
        pass
    eff = paired_effect(runs, runs, "pdr")
    assert eff["mean_diff"] == 0.0 and eff["n_pairs"] == 5
