"""Deterministic sensitivity checks for the protocol-fidelity layer.

One factor at a time around the pf default, paired seeds, 25 motes,
300 s, legacy reporting (the synchronised-report semantics existing
tracks use).  Writes results/protocol_sensitivity.json and prints a
table.  Pure standard library; run from this directory:

    python3 run_protocol_sensitivity.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastsim import SimConfig, Simulator, random_topology
from fastsim.policies import Action, Policy
from fastsim.protocol import ProtocolConfig


class StaggerPhase(Policy):
    """Legacy semantics: report_tti is a phase shift, so spreading it
    per node de-synchronises the 5 s report burst."""
    name = "stagger_phase"

    def act(self, t, telemetry):
        actions = []
        for i, (nid, obs) in enumerate(sorted(telemetry.items())):
            if obs["is_sink"]:
                continue
            tti = float((i * 197) % 5000)
            if obs["report_tti_ms"] != tti:
                actions.append(Action(nid, report_tti_ms=tti,
                                      reason="stagger"))
        return actions


class AggregateAll(Policy):
    name = "aggregate_all"

    def act(self, t, telemetry):
        return [Action(nid, aggregate=True, reason="agg")
                for nid, obs in telemetry.items()
                if not obs["is_sink"] and not obs["aggregate"]]

SEEDS = (5, 6, 7)
KEYS = ("pdr", "mean_delay_ms", "total_energy_mc", "ctrl_total_packets",
        "reports_generated", "reports_delivered",
        "pf_collisions", "pf_channel_access_failures", "pf_mac_retries",
        "pf_dio_tx", "pf_parent_repairs", "pf_of_packet_ins",
        "pf_mean_of_latency_s", "pf_fragmented_packets",
        "pf_wire_bytes_tx", "pf_mean_radio_duty_cycle")

VARIANTS = [
    ("pf_default", {}),
    ("duty_off", {"duty_cycling": False}),
    ("wake_4hz", {"wake_interval_s": 0.25}),
    ("wake_16hz", {"wake_interval_s": 0.0625}),
    ("no_phase_lock_strobe", {"phase_lock": False}),
    ("rpl_off_legacy_beacon", {"rpl": False}),
    ("dio_imin_1s", {"dio_interval_min_exp": 10}),
    ("dio_imin_16s", {"dio_interval_min_exp": 14}),
    ("dio_rfc_default_8ms", {"dio_interval_min_exp": 3,
                             "dio_interval_doublings": 20}),
    ("openflow_off", {"openflow": False}),
    ("controller_process_10ms", {"controller_process_s": 0.01}),
    ("controller_link_1mbps", {"controller_link_bps": 1e6}),
    ("no_header_compression", {"compression": "none"}),
    ("extended_addressing", {"addressing": "extended"}),
    ("security_overhead_10B", {"security_overhead_bytes": 10}),
    ("mac_retries_0", {"mac_max_frame_retries": 0}),
    ("mac_retries_6", {"mac_max_frame_retries": 6}),
    ("mac_min_be_0", {"mac_min_be": 0}),
    ("mac_min_be_5", {"mac_min_be": 5}),
    ("capture_sinr_10db", {"capture_sinr_db": 10.0}),
    ("capture_sinr_0db", {"capture_sinr_db": 0.0}),
    ("path_loss_exp_3", {"path_loss_exponent": 3.0}),
    ("path_loss_exp_1p6", {"path_loss_exponent": 1.6}),
    ("tx_power_-10dbm", {"tx_power_dbm": -10.0}),
    ("cca_threshold_-85dbm", {"cca_threshold_dbm": -85.0}),
    ("extra_loss_10pct", {"extra_frame_loss_prob": 0.10}),
    ("shadowing_sigma_4db", {"shadowing_sigma_db": 4.0}),
    ("shadowing_sigma_8db", {"shadowing_sigma_db": 8.0}),
]


def run_variant(proto_kwargs):
    rows = []
    for seed in SEEDS:
        topo = random_topology(25, seed=1)
        cfg = SimConfig(seed=seed, sim_time=300, warmup=45,
                        protocol_fidelity=True,
                        protocol=ProtocolConfig(**proto_kwargs))
        rows.append(Simulator(topo, cfg).run().metrics)
    return {k: sum((r[k] or 0.0) for r in rows) / len(rows) for k in KEYS}


def main():
    # Reference rows with the layer off, same seeds/topology.
    refs = {}
    for version in (1, 2):
        rows = []
        for seed in SEEDS:
            topo = random_topology(25, seed=1)
            cfg = SimConfig(seed=seed, sim_time=300, warmup=45,
                            action_space_version=version)
            rows.append(Simulator(topo, cfg).run().metrics)
        refs[f"v{version}_pf_off"] = {
            k: sum((r.get(k) or 0.0) for r in rows) / len(rows)
            for k in KEYS[:4]}
    results = {"seeds": list(SEEDS), "n_motes": 25, "sim_time_s": 300,
               "reference_pf_off": refs, "variants": {}}
    # Structural variants: de-synchronised report phase, and v2 report
    # aggregation composed with the protocol layer.
    for name, policy, version, warmup in (
            ("staggered_report_phase", StaggerPhase(), 1, 5),
            ("v2_aggregation_pf", AggregateAll(), 2, 45)):
        rows = []
        for seed in SEEDS:
            topo = random_topology(25, seed=1)
            cfg = SimConfig(seed=seed, sim_time=300, warmup=warmup,
                            action_space_version=version,
                            protocol_fidelity=True)
            rows.append(Simulator(topo, cfg, policy=policy).run().metrics)
        results["variants"][name] = {
            "protocol_overrides": {},
            "mean_metrics": {k: sum((r[k] or 0.0) for r in rows) / len(rows)
                             for k in KEYS}}
        m = results["variants"][name]["mean_metrics"]
        print(f"{name:28s} pdr={m['pdr']:.3f} delay={m['mean_delay_ms']:7.1f}ms "
              f"E/mote={m['total_energy_mc']/25:8.0f}mC ctrl={m['ctrl_total_packets']:6.0f} "
              f"coll={m['pf_collisions']:6.0f} dio={m['pf_dio_tx']:5.0f} "
              f"reports={m['reports_delivered']:.0f}/{m['reports_generated']:.0f}")
    for name, kwargs in VARIANTS:
        results["variants"][name] = {"protocol_overrides": kwargs,
                                     "mean_metrics": run_variant(kwargs)}
        m = results["variants"][name]["mean_metrics"]
        print(f"{name:28s} pdr={m['pdr']:.3f} delay={m['mean_delay_ms']:7.1f}ms "
              f"E/mote={m['total_energy_mc']/25:8.0f}mC ctrl={m['ctrl_total_packets']:6.0f} "
              f"coll={m['pf_collisions']:6.0f} dio={m['pf_dio_tx']:5.0f} "
              f"repairs={m['pf_parent_repairs']:4.0f} "
              f"of_lat={m['pf_mean_of_latency_s']*1000:6.1f}ms")
    out = Path(__file__).resolve().parent / "results" / "protocol_sensitivity.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
