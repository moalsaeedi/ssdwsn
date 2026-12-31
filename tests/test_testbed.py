"""Test-bed features: scheduled faults, attacks, jamming, traces, sweeps, harvesting."""

import io
import json
import math

import pytest

from ssdwsn.sim import Network, SimConfig
from ssdwsn.sim.energy import EnergyModel
from ssdwsn.sim.config import EnergyConfig
from ssdwsn.sim.experiment import run_sweep


def _cfg(events=(), **over):
    cfg = SimConfig.from_dict({
        "sim_time": 300, "warmup": 30,
        "topology": {"type": "grid", "nodes": 25, "spacing": 30},
        "traffic": {"model": "periodic", "interval": 5.0},
        "events": list(events),
    })
    return cfg.copy(**over) if over else cfg


def _beacons(trace_text, node, t0, t1):
    n = 0
    for line in trace_text.splitlines():
        r = json.loads(line)
        if r["ev"] == "tx" and r["node"] == node and r["type"] == "beacon" and t0 <= r["t"] < t1:
            n += 1
    return n


def test_fail_and_recover_node():
    buf = io.StringIO()
    net = Network(_cfg([{"at": 100, "action": "fail", "nodes": [6], "duration": 80}]),
                  "shortest-path", seed=1, trace=buf)
    net.run()
    text = buf.getvalue()
    assert _beacons(text, 6, 100.0, 180.0) == 0
    before = _beacons(text, 6, 20.0, 100.0)
    after = _beacons(text, 6, 200.0, 280.0)
    assert before > 0
    # one beacon timer after the reboot, not two
    assert abs(after - before) <= 2
    n6 = net.nodes[6]
    assert n6.alive and not n6.failed and n6.parent is not None
    assert net.metrics.events["node_failed"] == 1 and net.metrics.events["node_recovered"] == 1
    assert 6 not in net.metrics.deaths


def test_region_failure_and_busiest_selection():
    net = Network(_cfg([{"at": 100, "action": "fail", "region": [60, 60, 31]}]), "shortest-path", seed=2)
    net.run(until=101)
    failed = sorted(n.idx for n in net.nodes if n.failed)
    pos = net.topology.positions
    assert failed and all(math.hypot(pos[i][0] - 60, pos[i][1] - 60) <= 31 for i in failed)
    assert all(i not in net.sinks for i in failed)
    net2 = Network(_cfg([{"at": 150, "action": "attack", "type": "blackhole", "busiest": 2}]), "shortest-path", seed=2)
    net2.run(until=151)
    attackers = [n for n in net2.nodes if n.attack]
    top = sorted((n.forwarded for n in net2.nodes if not n.is_sink), reverse=True)[:2]
    assert len(attackers) == 2 and sorted(n.forwarded for n in attackers) == sorted(top)


def test_blackhole_and_selective_forwarding_drop_data():
    base = Network(_cfg(), "shortest-path", seed=3).run()
    bh = Network(_cfg([{"at": 60, "action": "attack", "type": "blackhole", "busiest": 2}]), "shortest-path", seed=3)
    s = bh.run()
    assert s["pdr"] < base["pdr"] - 0.1
    assert bh.metrics.drop_reasons["attack"] > 0
    sf = Network(_cfg([{"at": 60, "action": "attack", "type": "selective_forwarding", "busiest": 2,
                        "drop_probability": 0.5}]), "shortest-path", seed=3)
    s2 = sf.run()
    assert s["pdr"] < s2["pdr"] < base["pdr"]


def test_controller_outage_blocks_control_plane():
    net = Network(_cfg([{"at": 100, "action": "controller_outage", "duration": 50}]), "shortest-path", seed=4)
    net.run(until=120)
    assert not net.controller_up
    assert net.metrics.events["controller_outage_drop"] > 0
    net.run(until=160)
    assert net.controller_up


def test_jammer_raises_losses_and_is_removed_cleanly():
    ev = [{"at": 100, "action": "jammer", "position": [60, 60], "power_dbm": 0, "duration": 100}]
    base = Network(_cfg(), "shortest-path", seed=5).run()
    net = Network(_cfg(ev), "shortest-path", seed=5)
    net.run(until=150)
    near = min(range(net.n), key=lambda i: math.hypot(net.topology.positions[i][0] - 60,
                                                         net.topology.positions[i][1] - 60))
    assert net.channel.sensed_dbm(near) > -70
    s = net.run()
    assert s["pdr"] < base["pdr"]
    # after the jammer is off only frames on the air remain in the sensed energy
    assert all(v < 1e-6 for v in net.channel.signal_mw)
    pulsed = Network(_cfg([dict(ev[0], period=1.0, on_time=0.2)]), "shortest-path", seed=5).run()
    assert s["pdr"] < pulsed["pdr"]


def test_degrade_link_and_restore():
    net = Network(_cfg([{"at": 50, "action": "degrade_link", "link": [0, 1], "loss_db": 15, "duration": 50}]),
                  "shortest-path", seed=6)
    p0 = net.links.rx_power(0, 1)
    net.run(until=60)
    assert net.links.rx_power(0, 1) == pytest.approx(p0 - 15) or net.links.rx_power(0, 1) == -math.inf
    assert net.links.rx_power(1, 0) < p0 - 14
    net.run(until=110)
    assert net.links.rx_power(0, 1) == pytest.approx(p0)


def test_trace_matches_metrics():
    buf = io.StringIO()
    net = Network(_cfg(sim_time=150, warmup=0), "shortest-path", seed=7, trace=buf)
    net.run()
    recs = [json.loads(l) for l in buf.getvalue().splitlines()]
    kinds = {}
    for r in recs:
        kinds[r["ev"]] = kinds.get(r["ev"], 0) + 1
    assert kinds["gen"] == len(net.metrics.generated)
    assert kinds["deliver"] == len(net.metrics.delivered)
    assert kinds["tx"] == sum(net.metrics.frames_all.values())
    assert all(r["t"] <= 150.0 for r in recs)


def test_event_validation():
    with pytest.raises(ValueError):
        _cfg([{"at": 10, "action": "explode"}])
    with pytest.raises(ValueError):
        _cfg([{"at": 10, "action": "fail"}])
    with pytest.raises(ValueError):
        _cfg([{"at": 10, "action": "attack", "type": "wormhole", "nodes": [1]}])


def test_harvesting_profiles():
    cfg = EnergyConfig(harvest_power_mw=10.0, harvest_profile="solar", harvest_period_s=100.0)
    e = EnergyModel(cfg, 1.0)
    # a full period of a half-wave rectified sine: P * T / pi
    assert e.harvest(0.0, 100.0) == pytest.approx(0.010 * 100.0 / math.pi, rel=1e-9)
    assert e.harvest(50.0, 100.0) == pytest.approx(0.0, abs=1e-12)   # night
    assert e.harvest(0.0, 50.0) == pytest.approx(e.harvest(0.0, 100.0))
    const = EnergyModel(EnergyConfig(harvest_power_mw=500.0, battery_capacity_j=2.0), 1.0)
    const.update(100.0)
    # 0.5 W in, ~0.08 W out: the battery is full and stays capped
    assert const.residual(100.0) == pytest.approx(2.0)
    assert const.harvested > 40.0


def test_harvesting_extends_lifetime():
    over = {"energy.initial_energy_j": 5.0, "sim_time": 400, "traffic.interval": 2.0}
    s0 = Network(_cfg(**over), "shortest-path", seed=8).run()
    s1 = Network(_cfg(**dict(over, **{"energy.harvest_power_mw": 40.0})), "shortest-path", seed=8).run()
    assert not math.isnan(s0["first_node_death_s"])
    assert math.isnan(s1["first_node_death_s"]) or s1["first_node_death_s"] > s0["first_node_death_s"]


def test_sweep_runs_each_value():
    res = run_sweep(_cfg(sim_time=60, warmup=10), "traffic.interval", [2.0, 10.0], ["shortest-path"], [1])
    assert [v for v, _, _ in res] == [2.0, 10.0]
    gen = [runs[0]["generated"] for _, runs, _ in res]
    assert gen[0] > 2 * gen[1]
