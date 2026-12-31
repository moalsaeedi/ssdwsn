"""Deterministic tests for the opt-in protocol-fidelity layer.

Covers: v1/v2 preservation with the layer off, frame-size/header and
6LoWPAN fragmentation/compression arithmetic, CSMA/CA backoff bounds,
CCA/collision/capture, ACK retries and duplicate suppression, RPL
Trickle DIO/DAO traffic and DIS parent repair, OpenFlow packet-in /
flow-mod bytes and latency, duty cycling and radio-state energy, and
seeded determinism.  Sensitivity directions are in
run_protocol_sensitivity.py; a few are locked in here too.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastsim import SimConfig, Simulator, random_topology
from fastsim.faults import dead_nodes, link_loss
from fastsim.protocol import (
    ACK_WIRE_BYTES, ProtocolConfig, airtime_s, baseline_current_ma,
    cc2420_tx_current_ma, controller_round_trip_s, csma_backoff_s,
    frame_received, next_wake_time, openflow_flow_mod_bytes,
    openflow_packet_in_bytes, plan_frames, rank_of, rssi_dbm, sinr_db,
    trickle_imax_s, trickle_imin_s)
from fastsim.topology import NodeSpec, Topology


def line_topology(positions):
    """Sink at positions[0], motes after; ids 1.0.0, 1.0.1, ..."""
    nodes = [NodeSpec("1.0.0", positions[0], is_sink=True,
                      batt=9_000_000.0)]
    for i, pos in enumerate(positions[1:], start=1):
        nodes.append(NodeSpec(f"1.0.{i}", pos))
    return Topology(nodes=nodes, source="test_line")


def pf_run(topo, sim_time=120, seed=5, faults=None, policy=None, **proto_kw):
    cfg = SimConfig(seed=seed, sim_time=sim_time, warmup=30,
                    protocol_fidelity=True,
                    protocol=ProtocolConfig(**proto_kw))
    return Simulator(topo, cfg, policy=policy, faults=faults).run()


# ----- preservation ---------------------------------------------------------

def test_default_off_preserves_v1_and_v2_exactly():
    # Baseline captured before the layer existed (25 motes, seed 5,
    # 300 s, legacy reporting). Any change here breaks existing results.
    expected = {
        1: (651, 142976.40000078455, 1995),
        2: (636, 135077.03988813702, 1542),
    }
    for version, (delivered, energy, ctrl) in expected.items():
        topo = random_topology(25, seed=1)
        cfg = SimConfig(seed=5, sim_time=300, warmup=45,
                        action_space_version=version)
        m = Simulator(topo, cfg).run().metrics
        assert m["delivered"] == delivered
        assert m["total_energy_mc"] == energy
        assert m["ctrl_total_packets"] == ctrl
        assert "protocol_fidelity" not in m
        assert not any(k.startswith("pf_") for k in m)


def test_pf_deterministic_same_seed():
    a = pf_run(random_topology(25, seed=1), sim_time=180)
    b = pf_run(random_topology(25, seed=1), sim_time=180)
    assert a.metrics == b.metrics
    assert a.metrics["protocol_fidelity"] == 1


# ----- frame sizes, headers, 6LoWPAN -----------------------------------------

def test_frame_plan_headers_and_overhead():
    cfg = ProtocolConfig()
    assert cfg.mac_header_bytes == 9          # FCF2 seq1 PAN2 dst2 src2
    assert cfg.max_mac_payload_bytes == 116   # 127 - 9 - FCS2
    assert ACK_WIRE_BYTES == 11               # 6 PHY + 5 PSDU
    plan = plan_frames(32, cfg)               # data packet datagram
    assert len(plan.fragments) == 1
    frag = plan.fragments[0]
    assert frag.frag_header_bytes == 0
    assert frag.payload_bytes == 32 + 7       # + IPHC/NHC header
    assert frag.wire_bytes == 6 + 9 + 39 + 2  # PHY+MAC+payload+FCS
    assert plan.overhead_bytes == 24
    # Extended addressing and security grow the MAC header.
    ext = ProtocolConfig(addressing="extended", security_overhead_bytes=5)
    assert ext.mac_header_bytes == 21 + 5
    assert ext.max_mac_payload_bytes == 127 - 26 - 2


def test_fragmentation_rfc4944_rules():
    cfg = ProtocolConfig()
    plan = plan_frames(200, cfg)              # 207 B with IPHC header
    assert len(plan.fragments) == 2
    first, second = plan.fragments
    assert first.frag_header_bytes == 4       # FRAG1
    assert second.frag_header_bytes == 5      # FRAGN
    assert first.payload_bytes % 8 == 0       # non-final: 8-octet multiple
    assert second.offset_units == first.payload_bytes // 8
    assert first.payload_bytes + second.payload_bytes == 207
    for frag in plan.fragments:
        assert frag.wire_bytes - 6 <= 127     # PSDU limit
    # A 127 B datagram (legacy request size) must fragment once IPHC is on.
    assert len(plan_frames(127, cfg).fragments) == 2
    # Fragmentation disabled: oversize is an explicit error, not truncation.
    try:
        plan_frames(200, ProtocolConfig(fragmentation=False))
        raise AssertionError("should have raised")
    except ValueError:
        pass


def test_compression_modes_change_wire_bytes():
    sizes = {}
    for mode in ("iphc_udp", "iphc", "none"):
        cfg = ProtocolConfig(compression=mode)
        sizes[mode] = plan_frames(61, cfg).wire_bytes
    assert sizes["iphc"] < sizes["iphc_udp"] < sizes["none"]
    # Uncompressed IPv6+UDP (48 B) pushes a 61 B report over one frame
    # only via header growth; check the header arithmetic directly.
    assert ProtocolConfig(compression="none").header_bytes == 48
    assert ProtocolConfig(compression="custom",
                          compressed_header_bytes=10).header_bytes == 10


def test_airtime_at_250kbps():
    assert airtime_s(127) == 127 * 8 / 250_000
    assert abs(airtime_s(ACK_WIRE_BYTES) - 352e-6) < 1e-12


# ----- CSMA/CA, CCA, collision, capture ---------------------------------------

def test_csma_backoff_bounds_and_determinism():
    rng_a, rng_b = random.Random(7), random.Random(7)
    draws_a = [csma_backoff_s(rng_a, 3) for _ in range(200)]
    draws_b = [csma_backoff_s(rng_b, 3) for _ in range(200)]
    assert draws_a == draws_b
    unit = 320e-6                              # aUnitBackoffPeriod
    assert all(0 <= d <= 7 * unit for d in draws_a)
    assert all(abs(d / unit - round(d / unit)) < 1e-9 for d in draws_a)
    rng = random.Random(1)
    assert all(csma_backoff_s(rng, 5) <= 31 * unit for _ in range(200))


def test_capture_and_sensitivity_decisions():
    cfg = ProtocolConfig()
    # Strong desired, weak interferer: captured despite overlap.
    received, collided = frame_received(-70.0, [-90.0], cfg)
    assert received and not collided
    # Comparable interferer: SINR below threshold, collision loss.
    received, collided = frame_received(-80.0, [-78.0], cfg)
    assert not received and collided
    # Below CC2420 sensitivity: lost even with no interference.
    received, collided = frame_received(-96.0, [], cfg)
    assert not received and not collided
    # SINR sums interferers in linear power, not dB.
    assert sinr_db(-70.0, [-80.0, -80.0], cfg) < sinr_db(-70.0, [-80.0], cfg)
    # RSSI falls with distance; 100 m at exponent 2 is about -80 dBm.
    assert rssi_dbm(10, cfg) > rssi_dbm(100, cfg)
    assert abs(rssi_dbm(100, cfg) - (-80.05)) < 0.1


def test_hidden_terminal_collisions_occur_and_retries_recover():
    # Two senders either side of a relay: each hears the relay, not
    # necessarily each other. Synchronised legacy reports create real
    # contention; the MAC must record CCA-busy and collisions, and ACK
    # retries must still deliver most data with duty cycling off.
    topo = random_topology(25, seed=1)
    m = pf_run(topo, sim_time=300, duty_cycling=False).metrics
    assert m["pf_cca_busy"] > 0
    assert m["pf_collisions"] > 0
    assert m["pf_mac_retries"] > 0
    assert m["pf_ack_tx"] > 0
    assert m["pdr"] > 0.9


def test_ack_retries_exhaust_under_total_link_loss():
    # Fault-injected 100% loss on every link: frames are transmitted,
    # no ACK arrives, retries exhaust, nothing is delivered.
    topo = line_topology([(0, 0), (50, 0)])
    r = pf_run(topo, sim_time=90, duty_cycling=False, rpl=False,
               faults=[link_loss(0, 1.0, 1000)])
    m = r.metrics
    assert m["delivered"] == 0
    assert m["pf_mac_retry_exhausted"] > 0
    assert m["pf_mac_retries"] >= 3 * m["pf_mac_retry_exhausted"] - 3


def test_more_retries_help_under_partial_loss():
    topo = random_topology(25, seed=1)
    few = pf_run(topo, sim_time=300, duty_cycling=False,
                 mac_max_frame_retries=0, extra_frame_loss_prob=0.3).metrics
    topo = random_topology(25, seed=1)
    many = pf_run(topo, sim_time=300, duty_cycling=False,
                  mac_max_frame_retries=5, extra_frame_loss_prob=0.3).metrics
    assert many["pdr"] > few["pdr"]
    assert many["pf_mac_retries"] > few["pf_mac_retries"]


# ----- duty cycling and energy --------------------------------------------------

def test_duty_cycling_trades_delay_for_energy():
    topo = random_topology(25, seed=1)
    on = pf_run(topo, sim_time=300).metrics
    topo = random_topology(25, seed=1)
    off = pf_run(topo, sim_time=300, duty_cycling=False).metrics
    assert on["total_energy_mc"] < off["total_energy_mc"] / 4
    assert on["mean_delay_ms"] > off["mean_delay_ms"]
    assert on["pf_duty_deferrals"] > 0
    assert on["pf_mean_radio_duty_cycle"] < off["pf_mean_radio_duty_cycle"]


def test_radio_state_energy_accounting():
    cfg = ProtocolConfig()
    # CC2420 datasheet currents.
    assert cfg.rx_current_ma == 18.8
    assert cfg.tx_current == 17.4             # 0 dBm
    assert cc2420_tx_current_ma(-25) == 8.5
    assert cc2420_tx_current_ma(-10) == 11.0
    assert 8.5 < cc2420_tx_current_ma(-20) < 9.9
    # Duty-cycled baseline is far below always-on idle listening.
    assert baseline_current_ma(cfg) < 1.0
    assert baseline_current_ma(ProtocolConfig(duty_cycling=False)) == 18.8
    # State times roughly partition the run; energy in mJ = mC * V.
    m = pf_run(random_topology(25, seed=1), sim_time=300).metrics
    total_t = (m["pf_mean_radio_tx_time_s"] + m["pf_mean_radio_rx_time_s"]
               + m["pf_mean_radio_idle_sleep_time_s"])
    assert abs(total_t - 300) < 30            # baseline excludes active time
    assert m["pf_mean_energy_mj"] > 0
    assert abs(m["pf_mean_energy_mj"]
               - m["total_energy_mc"] / 25 * 3.0) < 1e-6


def test_next_wake_time():
    assert next_wake_time(0.0, 0.05, 0.125) == 0.05
    assert next_wake_time(0.05, 0.05, 0.125) == 0.05
    assert abs(next_wake_time(0.06, 0.05, 0.125) - 0.175) < 1e-12


# ----- RPL ------------------------------------------------------------------------

def test_rpl_trickle_and_rank_parameters():
    cfg = ProtocolConfig()
    assert abs(trickle_imin_s(cfg) - 4.096) < 1e-9
    assert abs(trickle_imax_s(cfg) - 4.096 * 256) < 1e-6
    assert rank_of(0, cfg) == 256
    assert rank_of(2, cfg) == 768
    assert rank_of(10 ** 9, cfg) == 0xFFFF


def test_rpl_control_traffic_present_and_scales_with_dio_interval():
    fast = pf_run(random_topology(25, seed=1), sim_time=300,
                  dio_interval_min_exp=10).metrics
    slow = pf_run(random_topology(25, seed=1), sim_time=300,
                  dio_interval_min_exp=14).metrics
    assert fast["pf_dio_tx"] > slow["pf_dio_tx"] > 0
    assert fast["pf_dao_tx"] > 0
    assert fast["pf_dao_ack_tx"] > 0
    # RPL off: no DIO/DAO at all (legacy beacons instead).
    off = pf_run(random_topology(25, seed=1), sim_time=300, rpl=False).metrics
    assert off["pf_dio_tx"] == 0 and off["pf_dao_tx"] == 0


def test_rpl_parent_repair_after_parent_death():
    # Chain sink - A - B, plus C near B as alternate parent. Kill A:
    # B must solicit with DIS and repair via C's DIO, not instantly.
    topo = line_topology([(0, 0), (60, 0), (120, 0), (60, 60)])
    # ids: sink 1.0.0, A 1.0.1, B 1.0.2, C 1.0.3
    cfg = SimConfig(seed=5, sim_time=240, warmup=30, protocol_fidelity=True,
                    protocol=ProtocolConfig(duty_cycling=False))
    sim = Simulator(topo, cfg, faults=dead_nodes(60, ["1.0.1"]))
    assert sim.nodes["1.0.2"].next_hop in ("1.0.1", "1.0.3")
    r = sim.run()
    m = r.metrics
    assert m["pf_dis_tx"] > 0
    assert m["pf_parent_repairs"] >= 1
    assert sim.nodes["1.0.2"].pf_parent == "1.0.3"
    assert m["pf_mean_repair_latency_s"] > 0


def test_rpl_repair_suppressed_without_auto_recompute():
    topo = line_topology([(0, 0), (60, 0), (120, 0), (60, 60)])
    cfg = SimConfig(seed=5, sim_time=180, warmup=30, protocol_fidelity=True,
                    auto_recompute_on_fault=False,
                    protocol=ProtocolConfig(duty_cycling=False))
    sim = Simulator(topo, cfg, faults=dead_nodes(60, ["1.0.1"]))
    parent_before = sim.nodes["1.0.2"].pf_parent
    m = sim.run().metrics
    assert m["pf_parent_repairs"] == 0
    assert sim.nodes["1.0.2"].pf_parent == parent_before


# ----- OpenFlow ---------------------------------------------------------------------

def test_openflow_byte_counts_and_latency():
    cfg = ProtocolConfig()
    # packet_in: 24 fixed + 32 match + 2 pad + data (capped at 128)
    assert openflow_packet_in_bytes(32, cfg) == 24 + 32 + 2 + 32
    assert openflow_packet_in_bytes(500, cfg) == 24 + 32 + 2 + 128
    # flow_mod: 48 fixed + 32 match + 24 instructions
    assert openflow_flow_mod_bytes(cfg) == 104
    base = controller_round_trip_s(90, 104, cfg)
    slower = controller_round_trip_s(
        90, 104, ProtocolConfig(controller_process_s=0.01))
    assert slower > base
    assert base > 2 * cfg.controller_one_way_s


def test_openflow_flow_miss_integration_and_latency_sensitivity():
    fast = pf_run(random_topology(25, seed=1), sim_time=300,
                  duty_cycling=False, controller_process_s=0.0005).metrics
    slow = pf_run(random_topology(25, seed=1), sim_time=300,
                  duty_cycling=False, controller_process_s=0.05).metrics
    assert fast["pf_of_packet_ins"] > 0
    assert fast["pf_of_flow_mods"] > 0
    assert fast["pf_of_packet_in_bytes"] > fast["pf_of_packet_ins"] * 58
    assert fast["pf_of_flow_mod_bytes"] == fast["pf_of_flow_mods"] * 104
    assert slow["pf_mean_of_latency_s"] > fast["pf_mean_of_latency_s"]
    # OpenFlow off: abstract controller model, no packet-in accounting.
    off = pf_run(random_topology(25, seed=1), sim_time=300,
                 duty_cycling=False, openflow=False).metrics
    assert off["pf_of_packet_ins"] == 0


# ----- sensitivity directions ---------------------------------------------------------

def test_path_loss_and_tx_power_sensitivity():
    # Steeper path loss: weaker RSSI everywhere, worse delivery.
    mild = pf_run(random_topology(25, seed=1), sim_time=300,
                  duty_cycling=False, path_loss_exponent=2.0).metrics
    steep = pf_run(random_topology(25, seed=1), sim_time=300,
                   duty_cycling=False, path_loss_exponent=3.5).metrics
    assert steep["pdr"] < mild["pdr"]
    assert steep["pf_sensitivity_losses"] >= mild["pf_sensitivity_losses"]


def test_fragmentation_visible_in_metrics():
    # Uncompressed headers fragment far more packets than IPHC.
    iphc = pf_run(random_topology(25, seed=1), sim_time=300,
                  duty_cycling=False, compression="iphc_udp").metrics
    none = pf_run(random_topology(25, seed=1), sim_time=300,
                  duty_cycling=False, compression="none").metrics
    assert none["pf_fragmented_packets"] > iphc["pf_fragmented_packets"]
    assert none["pf_wire_bytes_tx"] > iphc["pf_wire_bytes_tx"]


def test_invalid_protocol_parameters_rejected():
    for kwargs in ({"addressing": "bogus"}, {"compression": "bogus"},
                   {"mac_min_be": 6, "mac_max_be": 5},
                   {"extra_frame_loss_prob": 1.5},
                   {"wake_interval_s": 0}):
        try:
            ProtocolConfig(**kwargs)
            raise AssertionError(f"should have raised for {kwargs}")
        except ValueError:
            pass
