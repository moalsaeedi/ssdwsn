"""Tests for the ns-3.41-calibrated protocol preset.

The preset is opt-in only: ProtocolConfig defaults and the
protocol_fidelity=False path must be exactly as before (the latter is
locked by test_protocol_fidelity.py).  Fit evidence, sweep and remaining
misfit are in validation/calibration/CALIBRATION.md at the programme
root; these tests lock the preset's identity and direction, not the
full 600 s fit (which run_calibration.py reproduces).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastsim import (NS3_CALIBRATED_PRESET, NS3_CALIBRATED_PRESET_NAME,
                     PROTOCOL_PRESETS, ProtocolConfig, SimConfig, Simulator,
                     ns3_calibrated_protocol_config, protocol_preset,
                     random_topology)


def test_preset_identity_and_only_four_overrides():
    assert NS3_CALIBRATED_PRESET_NAME == "ns3_41_legacy_sync_v1"
    assert PROTOCOL_PRESETS[NS3_CALIBRATED_PRESET_NAME] is \
        NS3_CALIBRATED_PRESET
    cfg = ns3_calibrated_protocol_config()
    assert cfg.duty_cycling is False
    assert cfg.cca_threshold_dbm == -85.5
    assert cfg.mac_min_be == 4
    assert cfg.capture_sinr_db == -3.0
    # Everything else stays at the cited defaults.
    default = ProtocolConfig()
    for field in ("mac_max_be", "mac_max_csma_backoffs",
                  "mac_max_frame_retries", "path_loss_exponent",
                  "path_loss_ref_db", "shadowing_sigma_db", "rpl",
                  "openflow", "wake_interval_s", "tx_power_dbm",
                  "receiver_sensitivity_dbm", "noise_floor_dbm"):
        assert getattr(cfg, field) == getattr(default, field), field


def test_defaults_unchanged_by_preset():
    # Constructing/using the preset must not mutate the defaults that
    # existing protocol-fidelity results were produced with.
    _ = ns3_calibrated_protocol_config()
    default = ProtocolConfig()
    assert default.duty_cycling is True
    assert default.cca_threshold_dbm == -77.0
    assert default.capture_sinr_db == 3.0
    assert SimConfig().protocol_fidelity is False
    assert SimConfig().protocol == default


def test_preset_lookup_and_overrides():
    assert protocol_preset(NS3_CALIBRATED_PRESET_NAME) == \
        ns3_calibrated_protocol_config()
    overridden = ns3_calibrated_protocol_config(duty_cycling=True,
                                                wake_interval_s=0.0625)
    assert overridden.duty_cycling is True
    assert overridden.wake_interval_s == 0.0625
    assert overridden.cca_threshold_dbm == -85.5  # preset value kept
    try:
        protocol_preset("no_such_preset")
        raise AssertionError("should have raised")
    except ValueError:
        pass
    # Mutating a returned config does not corrupt the preset dict.
    cfg = ns3_calibrated_protocol_config()
    cfg.cca_threshold_dbm = -70.0
    assert NS3_CALIBRATED_PRESET["cca_threshold_dbm"] == -85.5


def test_preset_moves_delivery_and_delay_toward_ns3_direction():
    # Same topology/seeds/duration, legacy synchronised reporting:
    # preset must deliver more data and reports at much lower delay
    # than the uncalibrated protocol defaults (the ns-3 direction).
    def run(protocol):
        topo = random_topology(25, seed=1)
        cfg = SimConfig(seed=5, sim_time=300, warmup=45,
                        protocol_fidelity=True, protocol=protocol)
        return Simulator(topo, cfg).run().metrics

    default = run(ProtocolConfig())
    preset = run(ns3_calibrated_protocol_config())
    assert preset["pdr"] > default["pdr"]
    assert preset["reports_delivered"] > default["reports_delivered"]
    assert preset["mean_delay_ms"] < default["mean_delay_ms"] / 2
    # Always-on radio costs idle-listening energy: no free lunch, and
    # the preset must not be read as a duty-cycled energy model.
    assert preset["total_energy_mc"] > default["total_energy_mc"]
    assert preset["pf_duty_deferrals"] == 0
