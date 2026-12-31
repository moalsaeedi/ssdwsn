"""PHY, MAC, energy and the event kernel."""

import math

import pytest

from ssdwsn.sim.config import EnergyConfig, RadioConfig
from ssdwsn.sim.energy import EnergyModel
from ssdwsn.sim.engine import Simulator
from ssdwsn.sim.radio import (LinkModel, airtime, dbm_to_mw, max_range, mw_to_dbm, oqpsk_ber,
                              packet_error_rate, path_loss_fn)


def test_event_order_and_fifo():
    sim = Simulator(1)
    out = []
    sim.schedule(2.0, out.append, "c")
    sim.schedule(1.0, out.append, "a")
    sim.schedule(1.0, out.append, "b")
    ev = sim.schedule(1.5, out.append, "x")
    ev.cancel()
    sim.run(10)
    assert out == ["a", "b", "c"]
    assert sim.now == 10
    with pytest.raises(ValueError):
        sim.schedule(-1, out.append, 1)


def test_rng_streams_are_independent_and_reproducible():
    a, b = Simulator(7), Simulator(7)
    a.rng("mac").random()             # extra draws on one stream ...
    assert a.rng("traffic").random() == b.rng("traffic").random()   # ... do not shift another
    assert Simulator(8).rng("traffic").random() != b.rng("traffic").random()


def test_stop_sets_halted():
    sim = Simulator(1)
    sim.schedule(1, sim.stop)
    sim.schedule(2, lambda: None)
    sim.run(5)
    assert sim.halted and sim.now == 1


def test_dbm_conversions():
    assert dbm_to_mw(0) == pytest.approx(1.0)
    assert mw_to_dbm(dbm_to_mw(-37.5)) == pytest.approx(-37.5)


@pytest.mark.parametrize("model", ["friis", "log_distance", "log_normal_shadowing", "two_ray_ground", "itu_indoor"])
def test_path_loss_increases_with_distance(model):
    cfg = RadioConfig(propagation=model)
    f = path_loss_fn(model)
    losses = [f(d, cfg) for d in (2, 5, 10, 20, 50, 100)]
    assert all(b > a for a, b in zip(losses, losses[1:]))
    assert max_range(cfg) > 0


def test_ber_per_monotone():
    bers = [oqpsk_ber(s) for s in range(-10, 15)]
    assert all(b2 <= b1 for b1, b2 in zip(bers, bers[1:]))
    assert packet_error_rate(20, 50) < 1e-6
    assert packet_error_rate(-10, 50) > 0.99
    assert packet_error_rate(2, 100) > packet_error_rate(2, 20)


def test_airtime_250kbps():
    cfg = RadioConfig()
    # 50 byte SDN-WISE packet + 11 MAC + 6 PHY = 67 bytes = 2.144 ms
    assert airtime(50 + cfg.mac_overhead_bytes, cfg) == pytest.approx(67 * 8 / 250000)


def test_link_model_symmetric_shadowing():
    cfg = RadioConfig(shadowing_std_db=6, symmetric_shadowing=True)
    lm = LinkModel([(0, 0), (20, 0), (40, 0)], cfg, Simulator(3))
    assert lm.rx_power(0, 1) == pytest.approx(lm.rx_power(1, 0))
    det = LinkModel([(0, 0), (20, 0), (40, 0)], RadioConfig(shadowing_std_db=0), Simulator(3))
    assert det.rx_power(0, 1) > det.rx_power(0, 2)


def test_energy_integration():
    cfg = EnergyConfig(count_mcu=False, listen_duty_cycle=1.0)
    e = EnergyModel(cfg, 10.0)
    e.set_state("tx", 0.0)
    e.set_state("listen", 1.0)
    e.update(2.0)
    tx = cfg.tx_current_ma / 1000 * cfg.voltage
    rx = cfg.rx_current_ma / 1000 * cfg.voltage
    assert e.consumed == pytest.approx(tx + rx)
    assert e.residual(2.0) == pytest.approx(10.0 - tx - rx)
    assert math.isinf(EnergyModel(cfg, 1.0, mains=True).residual(100.0))
