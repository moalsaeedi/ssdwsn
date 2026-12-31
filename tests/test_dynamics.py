"""Time-varying links (Gauss-Markov shadowing) and random-waypoint mobility."""

import math

from ssdwsn.sim import Network, SimConfig


def _cfg(**over):
    cfg = SimConfig.from_dict({
        "sim_time": 300, "warmup": 60,
        "topology": {"type": "grid", "nodes": 25, "spacing": 30},
        "traffic": {"model": "periodic", "interval": 10.0},
    })
    return cfg.copy(**over) if over else cfg


def test_static_links_are_unchanged_by_disabled_dynamics():
    a = Network(_cfg(), "shortest-path", seed=2)
    b = Network(_cfg(**{"dynamics.update_interval_s": 0.5}), "shortest-path", seed=2)
    assert a.links.power == b.links.power
    assert not a.dynamics.enabled and not a.links.tracked
    sa, sb = a.run(), b.run()
    assert sa["pdr"] == sb["pdr"] and sb["link_changes"] == 0


def test_temporal_shadowing_is_stationary_and_correlated():
    sigma, tau = 4.0, 20.0
    net = Network(_cfg(**{"dynamics.shadowing_std_db": sigma, "dynamics.coherence_time_s": tau,
                          "traffic.model": "none"}), "shortest-path", seed=3)
    dyn = net.dynamics
    net.start()
    keys = list(dyn.temporal)
    assert len(keys) > 100
    x0 = [dyn.temporal[k] for k in keys]
    net.run(until=tau)
    x1 = [dyn.temporal[k] for k in keys]
    n = len(keys)
    var0 = sum(v * v for v in x0) / n
    var1 = sum(v * v for v in x1) / n
    corr = sum(a * b for a, b in zip(x0, x1)) / n / math.sqrt(var0 * var1)
    assert abs(math.sqrt(var1) - sigma) < 0.6
    assert abs(corr - math.exp(-1.0)) < 0.12
    # the link powers carry the temporal term
    i, j = keys[0]
    xi, yi = net.topology.positions[i]
    xj, yj = net.topology.positions[j]
    s_ij = net.links.tracked[(i, j)][0]
    expect = net.links.eirp - net.links.loss_fn(math.hypot(xi - xj, yi - yj), net.cfg.radio) - s_ij - x1[0]
    if expect >= net.links.floor:
        assert net.links.power[i][j] == expect
    assert net.metrics.network.dynamics.link_changes > 0


def test_random_waypoint_stays_in_area_and_respects_speed():
    cfg = _cfg(**{"dynamics.mobility": "random_waypoint", "dynamics.mobile_nodes": [3, 7, 11],
                  "dynamics.speed_min_mps": 1.0, "dynamics.speed_max_mps": 2.0, "dynamics.pause_s": 5.0,
                  "dynamics.area": [0.0, 0.0, 120.0, 120.0]})
    net = Network(cfg, "shortest-path", seed=4)
    start = {i: net.topology.positions[i] for i in (3, 7, 11)}
    still = net.topology.positions[0]
    s = net.run()
    for i in (3, 7, 11):
        x, y = net.topology.positions[i]
        assert 0.0 <= x <= 120.0 and 0.0 <= y <= 120.0
        assert net.nodes[i].position == (x, y)
        odo = net.dynamics.odometer[i]
        # never faster than the maximum speed; pauses make it slower than the minimum
        assert math.hypot(x - start[i][0], y - start[i][1]) <= odo + 1e-6
        assert 0.3 * 1.0 * 300 < odo <= 2.0 * 300 + 1e-6
    assert net.topology.positions[0] == still
    assert s["link_changes"] > 0


def test_network_keeps_delivering_with_mobile_nodes():
    cfg = _cfg(**{"dynamics.mobility": "random_waypoint", "dynamics.mobile_fraction": 0.2,
                  "dynamics.speed_max_mps": 1.0})
    s = Network(cfg, "link-quality", seed=5).run()
    assert s["link_changes"] > 0
    assert s["pdr"] > 0.5


def test_hard_timeout_expires_busy_rules():
    from ssdwsn.sim.flowtable import FlowTable
    from ssdwsn.sim.node import dst_rule
    from ssdwsn.data.addr import Addr
    ft = FlowTable(10, hard_timeout=20.0)
    entry = dst_rule(Addr(5), Addr(2), 30.0)
    ft.insert(entry, 0.0, 30.0)
    rule = ft.rules[0]
    for t in range(1, 21):
        rule.last_match = float(t)        # matched every second: idle never fires
        assert not rule.expired(float(t), ft.hard_timeout)
    assert rule.expired(20.5, ft.hard_timeout)
    ft.insert(entry, 20.5, 30.0)          # re-installation restarts the lifetime
    assert not ft.rules[0].expired(21.0, ft.hard_timeout)


def test_path_repair_improves_delivery_on_changing_links():
    cfg = _cfg(**{"dynamics.shadowing_std_db": 5.0, "dynamics.coherence_time_s": 30.0,
                  "traffic.interval": 5.0, "sim_time": 400})
    base = Network(cfg, "link-quality", seed=6)
    s0 = base.run()
    rep = Network(cfg.copy(controller_params={"link-quality": {"repair_paths": True}}), "link-quality", seed=6)
    s1 = rep.run()
    assert rep.metrics.events.get("route_repair", 0) > 0
    assert s1["pdr"] > s0["pdr"]
