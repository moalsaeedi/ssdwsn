"""Validate the channel against the analytical 802.15.4 model.

The channel is driven directly with stub nodes so that the measured frame
success rate can be compared with 1 - PER(SINR) without MAC/protocol effects.
"""

import math

from ssdwsn.sim.channel import BROADCAST, Channel, Frame
from ssdwsn.sim.config import EnergyConfig, RadioConfig
from ssdwsn.sim.energy import EnergyModel
from ssdwsn.sim.engine import Simulator
from ssdwsn.sim.radio import airtime, packet_error_rate


class _Links:
    """Fixed received powers: power[i][j] = dBm at j when i sends."""

    def __init__(self, power):
        self.power = power
        self.n = len(power)

    def audible(self, i):
        return {j: p for j, p in self.power[i].items() if p is not None}

    def sample(self, mean):
        return mean


class _Mac:
    def __init__(self):
        self.received = []

    def on_tx_end(self, frame):
        pass

    def on_frame(self, frame, rssi):
        self.received.append(frame)


class _Node:
    def __init__(self):
        self.alive = True
        self.overhears = False
        self.energy = EnergyModel(EnergyConfig(), 100.0)
        self.mac = _Mac()


class _Stats:
    def __init__(self):
        self.collisions = self.corruptions = self.tx = 0

    def on_transmission(self, frame, dur):
        self.tx += 1

    def on_collision(self, frame, j):
        self.collisions += 1

    def on_corruption(self, frame, j):
        self.corruptions += 1


def _setup(power, seed=1, **radio):
    sim = Simulator(seed)
    cfg = RadioConfig(rx_sensitivity_dbm=-110, noise_floor_dbm=-100, **radio)
    stats = _Stats()
    ch = Channel(sim, _Links(power), cfg, stats)
    ch.nodes = [_Node() for _ in power]
    return sim, ch, stats, cfg


def test_single_link_success_rate_matches_per():
    nbytes = 61
    for snr in (-1.0, -0.5, 0.0):
        sim, ch, stats, cfg = _setup([{1: -100 + snr}, {0: -100 + snr}], seed=int(10 * snr) + 50)
        n = 4000
        dur = airtime(nbytes, cfg)
        for k in range(n):
            sim.schedule_at(k * 2 * dur, ch.transmit, Frame(0, 1, "data", None, nbytes))
        sim.run(n * 2 * dur + 1)
        got = len(ch.nodes[1].mac.received) / n
        expect = 1.0 - packet_error_rate(snr, nbytes)
        sigma = math.sqrt(expect * (1 - expect) / n)
        assert abs(got - expect) < 4 * sigma + 1e-3, (snr, got, expect)
        assert stats.corruptions == n - len(ch.nodes[1].mac.received)


def test_equal_power_collision_destroys_both_frames():
    # 0 and 2 are hidden from each other, both reach 1 with the same power
    power = [{1: -60, 2: None}, {0: -60, 2: -60}, {1: -60, 0: None}]
    sim, ch, stats, cfg = _setup(power)
    sim.schedule_at(0.0, ch.transmit, Frame(0, 1, "data", None, 50))
    sim.schedule_at(0.0005, ch.transmit, Frame(2, 1, "data", None, 50))
    sim.run(1)
    assert ch.nodes[1].mac.received == []
    assert stats.collisions == 1     # the receiver was locked on the first frame


def test_strong_signal_survives_weak_interferer():
    power = [{1: -50}, {0: -50, 2: -95}, {1: -95}]
    sim, ch, stats, cfg = _setup(power)
    sim.schedule_at(0.0, ch.transmit, Frame(0, 1, "data", None, 50))
    sim.schedule_at(0.0005, ch.transmit, Frame(2, BROADCAST, "data", None, 50))
    sim.run(1)
    assert [f.src for f in ch.nodes[1].mac.received] == [0]


def test_half_duplex_sender_cannot_receive():
    power = [{1: -50}, {0: -50}]
    sim, ch, stats, cfg = _setup(power)
    sim.schedule_at(0.0, ch.transmit, Frame(0, 1, "data", None, 50))
    sim.schedule_at(0.0003, ch.transmit, Frame(1, 0, "data", None, 50))
    sim.run(1)
    assert ch.nodes[0].mac.received == [] and ch.nodes[1].mac.received == []
