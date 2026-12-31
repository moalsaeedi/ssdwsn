"""ContikiMAC-style low-power listening (mac.duty_cycle = "lpl")."""

from ssdwsn.sim import Network, SimConfig


def _cfg(**over):
    base = {
        "sim_time": 400, "warmup": 100,
        "topology": {"type": "grid", "nodes": 16, "spacing": 30, "sink_position": "corner"},
        "radio": {"propagation": "log_distance", "path_loss_exponent": 3.0,
                  "shadowing_std_db": 0.0, "fading_std_db": 0.0},
        "traffic": {"model": "periodic", "interval": 30.0, "payload_bytes": 20, "destination": "sink"},
        "protocol": {"beacon_interval": 30.0, "report_interval": 30.0},
        "mac": {"duty_cycle": "lpl"},
    }
    cfg = SimConfig.from_dict(base)
    return cfg.copy(**over) if over else cfg


def _duty(net):
    bat = [n for n in net.nodes if not n.is_sink]
    return sum(n.energy.radio_on_time for n in bat) / len(bat) / net.sim.now


def test_lpl_delivers_with_low_duty_cycle():
    on = Network(_cfg(**{"mac.duty_cycle": "none"}), "shortest-path", seed=3)
    s_on = on.run()
    lpl = Network(_cfg(), "shortest-path", seed=3)
    s = lpl.run()
    assert s["pdr"] >= 0.95
    assert _duty(lpl) < 0.05 < 0.99 < _duty(on)
    assert s["energy_mean_j"] < 0.1 * s_on["energy_mean_j"]
    # every hop waits for the next hop to wake up
    assert s["delay_mean_ms"] > 5 * s_on["delay_mean_ms"]
    # the mains-powered sink keeps listening
    sink = lpl.nodes[lpl.sinks[0]]
    assert sink.radio_on and sink.mac.always_on


def test_phase_lock_saves_radio_time():
    locked = Network(_cfg(), "shortest-path", seed=4)
    locked.run()
    unlocked = Network(_cfg(**{"mac.lpl_phase_lock": False}), "shortest-path", seed=4)
    unlocked.run()
    assert _duty(locked) < _duty(unlocked)
    assert any(n.mac.phase for n in locked.nodes)


def test_idle_cost_is_the_channel_checks():
    cfg = _cfg(**{"traffic.model": "none", "protocol.beacon_interval": 1000.0,
                  "protocol.report_interval": 1000.0, "sim_time": 200, "warmup": 50})
    net = Network(cfg, "shortest-path", seed=1)
    net.run()
    m = cfg.mac
    # two CCAs per wake-up interval (radio off in between) plus a few frames
    expected = m.lpl_cca_count * m.cca_duration_s / m.wakeup_interval_s
    assert expected * 0.8 < _duty(net) < expected * 3


def test_energy_detect_threshold_cannot_wake_on_weak_links():
    weak = Network(_cfg(**{"mac.lpl_cca_threshold_dbm": -60.0}), "shortest-path", seed=3)
    s = weak.run()
    assert s["pdr"] < 0.5


def test_lpl_is_deterministic():
    a = Network(_cfg(), "shortest-path", seed=9).run()
    b = Network(_cfg(), "shortest-path", seed=9).run()
    for k in ("pdr", "delay_mean_ms", "energy_mean_j", "collisions"):
        assert a[k] == b[k]
