import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from swarm.sim import (EpisodeConfig, World, run_episode, LEGACY,
                       CORRECTED, ENERGY_CAP, CTRL_CAP)


def test_determinism():
    a = run_episode(EpisodeConfig(seed=3))
    b = run_episode(EpisodeConfig(seed=3))
    assert a == b


def test_semantics_labels_and_legacy_phase():
    for sem in (LEGACY, CORRECTED):
        r = run_episode(EpisodeConfig(semantics=sem, seed=4))
        assert r["semantics"] == sem and r["action_space_version"] == 2
    # legacy: reporting interval change must not cut controller packets
    w = World(EpisodeConfig(semantics=LEGACY, seed=4))
    w.act_reporting(4000.0)
    c0 = w.ctrl_packets; w.epoch(0); legacy_pkts = w.ctrl_packets - c0
    w2 = World(EpisodeConfig(semantics=CORRECTED, seed=4))
    w2.act_reporting(4000.0)
    c0 = w2.ctrl_packets; w2.epoch(0); corr_pkts = w2.ctrl_packets - c0
    assert corr_pkts < legacy_pkts


def test_collision_guardrail():
    w = World(EpisodeConfig(seed=5))
    w.rpos[1] = (w.rpos[0][0] + 5, w.rpos[0][1])
    before = w.prevented
    assert not w.act_move(0, w.rpos[1]) or w.prevented > before


def test_rollback_pose_and_spent_energy():
    w = World(EpisodeConfig(seed=6))
    w.inject()
    start = list(w.rpos)
    for _ in range(5):
        w.act_move(0, (10, 10))
    e_before = w.energy
    status, unrestored = w.rollback()
    assert status in ("full", "partial")
    assert w.rpos[0] == start[0]
    assert w.energy >= e_before  # spent energy not restored


def test_budget_caps_equal():
    for agent in ("decoupled", "co_control"):
        r = run_episode(EpisodeConfig(agent=agent, seed=7,
                                      fault="controller_partition"))
        assert r["energy_cap"] == ENERGY_CAP and r["ctrl_cap"] == CTRL_CAP


def test_stuck_and_drift_faults():
    r = run_episode(EpisodeConfig(fault="stuck_robot", seed=8))
    assert r["rollback"] in ("full", "partial")
    r = run_episode(EpisodeConfig(fault="localisation_drift", seed=8))
    assert r["localisation_err_m"] >= 0


def test_scale_250_runs():
    r = run_episode(EpisodeConfig(n_static=225, n_robots=25, seed=9))
    assert r["total_nodes"] == 250


def test_no_harmful_with_guardrails():
    for fault in ("link_loss", "controller_partition", "stuck_robot"):
        r = run_episode(EpisodeConfig(fault=fault, seed=10))
        assert r["harmful"] == 0 and r["collisions"] == 0


def test_compound_faults_and_label():
    r = run_episode(EpisodeConfig(
        faults=("controller_partition", "stuck_robot"), severity=3,
        harder=True, tier="harder", seed=11))
    assert r["fault"] == "controller_partition+stuck_robot"
    assert r["rollback"] == "partial" and r["rollback_unrestored"] >= 3


def test_targeted_node_death_discriminates():
    # random death was inert in screening; targeted harder death must
    # hurt do-nothing coverage on at least some seeds
    covs = [run_episode(EpisodeConfig(
        agent="do_nothing", fault="node_death", severity=3,
        harder=True, seed=s))["coverage"] for s in range(20, 28)]
    assert min(covs) < 0.90


def test_drift_execution_error_and_refresh():
    w = World(EpisodeConfig(fault="localisation_drift", severity=3,
                            harder=True, seed=12))
    w.inject()
    assert max(w.drift) > 12
    d0 = max(w.drift)
    w.act_refresh()
    assert max(w.drift) < d0
    # drift must not inflate via link checks (regression)
    d1 = list(w.drift)
    w.connected(); w.connected()
    assert w.drift == d1


def test_propulsion_sensitivity_and_caps():
    lo = run_episode(EpisodeConfig(
        agent="decoupled", fault="node_death", severity=3, harder=True,
        propulsion_mc_per_m=225.0, seed=13))
    hi = run_episode(EpisodeConfig(
        agent="decoupled", fault="node_death", severity=3, harder=True,
        propulsion_mc_per_m=3600.0, seed=13))
    assert hi["propulsion_mc"] > lo["propulsion_mc"]
    assert hi["energy_cap"] == lo["energy_cap"] == 2600000.0
    big = run_episode(EpisodeConfig(n_static=225, n_robots=25, seed=13))
    assert big["energy_cap"] == 6500000.0 and big["ctrl_cap"] == 22500


def test_guardrails_off_counts_harm():
    rows = [run_episode(EpisodeConfig(
        agent=a, fault="link_loss", severity=3, harder=True,
        guardrails=False, seed=s))
        for a in ("decoupled", "co_control") for s in range(30, 38)]
    assert sum(r["harmful"] + r["collisions"] for r in rows) > 0
    assert all(r["prevented"] == 0 for r in rows)


def test_estimated_graph_guardrail_labels():
    r = run_episode(EpisodeConfig(
        agent="co_control", faults=("localisation_drift", "node_death"),
        severity=3, harder=True, seed=240037,
        guardrail_variant="estimated_graph"))
    assert r["guardrail_variant"] == "estimated_graph"
    assert r["field_side_m"] == 200.0 and r["n_tasks"] == 25
    assert r["ablation"] == "none" and r["death_mode"] == "targeted"


def test_fixed_density_scale_labels():
    r = run_episode(EpisodeConfig(
        agent="co_control", fault="node_death", severity=3, harder=True,
        seed=240038, n_static=225, n_robots=25, field_side=316.2,
        n_tasks=63, guardrail_variant="estimated_graph"))
    assert r["total_nodes"] == 250 and r["n_tasks"] == 63
    assert r["field_side_m"] == 316.2
    assert r["energy_cap"] == 26000.0 * 250
    assert r["ctrl_cap"] == 90 * 250


def test_ablations_and_oracle_run():
    for abl in ("no_motion", "no_network", "no_evidence",
                "no_rollback", "aggregation_off",
                "perfect_localisation"):
        r = run_episode(EpisodeConfig(
            agent="co_control", fault="node_death", severity=3,
            harder=True, seed=240039, ablation=abl,
            guardrail_variant="estimated_graph"))
        assert r["ablation"] == abl
        if abl == "no_rollback":
            assert r["rollback"] == "skipped_ablation"
        if abl == "perfect_localisation":
            assert r["localisation_err_m"] == 0.0
    r = run_episode(EpisodeConfig(
        agent="oracle_reference", fault="localisation_drift",
        severity=3, harder=True, seed=240040,
        guardrail_variant="estimated_graph"))
    assert r["localisation_err_m"] == 0.0


def test_learned_actor_critic_step():
    from swarm.sim import RL_ACTIONS, learned_features, World
    w = World(EpisodeConfig(seed=240041))
    feats = learned_features(w)
    assert len(feats) == 14
    weights = {"actor": [[0.0] * 14 for _ in RL_ACTIONS]}
    weights["actor"][RL_ACTIONS.index("joint")][0] = 1.0
    r = run_episode(EpisodeConfig(
        agent="learned_actor_critic", fault="node_death", severity=3,
        harder=True, seed=240041, learned_weights=weights,
        guardrail_variant="estimated_graph"))
    assert r["agent"] == "learned_actor_critic"


def test_random_death_count_matched():
    from swarm.sim import World
    for mode in ("targeted", "random"):
        w = World(EpisodeConfig(fault="node_death", severity=3,
                                harder=True, seed=240042,
                                death_mode=mode))
        w.inject()
        assert sum(1 for a in w.alive if not a) == 22
