"""Fault families from the Track F report, at three severities.

Families: link loss, node death, controller failure / partition, faulty
telemetry, energy hotspot, rule corruption. Targets are chosen from the
topology structure (relays with the most children, sink-adjacent links),
seeded, so instances are reproducible and usually non-inert. Inertness is
still measured, never assumed, see assess_inert.
"""
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

_PLATFORM = next((p for p in (Path(__file__).resolve().parents[1] / "platform",
                              Path(__file__).resolve().parents[3] / "platform-fast-simulator")
                  if (p / "fastsim").is_dir()),
                 Path(__file__).resolve().parents[1] / "platform")
if str(_PLATFORM) not in sys.path:
    sys.path.insert(0, str(_PLATFORM))

from fastsim.faults import (Fault, controller_failure, controller_partition,
                            dead_nodes, energy_hotspot, faulty_telemetry,
                            link_loss, rule_corruption)

FAMILIES = ("link_loss", "node_death", "controller_failure_partition",
            "faulty_telemetry", "energy_hotspot", "rule_corruption")

# Compound hard tier: pairs from different families, severity applies to
# both components. Names are fault_family values in result rows.
COMPOUND_FAMILIES = {
    "compound_link_node": ("link_loss", "node_death"),
    "compound_telemetry_rule": ("faulty_telemetry", "rule_corruption"),
    "compound_hotspot_link": ("energy_hotspot", "link_loss"),
}
ALL_FAMILIES = FAMILIES + tuple(COMPOUND_FAMILIES)

# Confirmatory stale-evidence scenarios (protocol Section 6). Severity 2
# is used for the underlying delivery fault in S1/S2; S3 is pure evidence.
STALE_FAMILIES = ("stale_s1_next_hop_link", "stale_s2_dead_relay_alive",
                  "stale_s3_false_hotspot")
ALL_FAMILIES = ALL_FAMILIES + STALE_FAMILIES + ("no_fault",)


@dataclass
class FaultSpec:
    family: str
    severity: int
    faults: list
    targets: list = field(default_factory=list)
    description: str = ""
    fault_at: float = 180.0
    fault_end: float = 0.0        # 0 means persistent to episode end
    evidence_anomaly: bool = False  # telemetry faults degrade evidence, not delivery
    pure_evidence: bool = False     # only telemetry, delivery test not applicable
    components: tuple = ()          # ((family, targets), ...) for compound faults


def _structure(topo, ant_range=100.0):
    dist, adj = topo.sink_distances(ant_range)
    sink = topo.sink.node_id
    next_hop, children = {}, {n.node_id: 0 for n in topo.nodes}
    for n in topo.nodes:
        nid = n.node_id
        if nid == sink or nid not in dist:
            continue
        cands = [(dist[v], d, v) for v, d in adj[nid] if v in dist and dist[v] < dist[nid]]
        if cands:
            nh = min(cands)[2]
            next_hop[nid] = nh
            children[nh] += 1
    relays = sorted((nid for nid in children if nid != sink),
                    key=lambda nid: (-children[nid], nid))
    return dist, adj, next_hop, children, relays


def make_fault(family, severity, topo, seed, fault_at=180.0, duration=240.0,
               hotspot_scaling="legacy"):
    if family == "no_fault":
        return FaultSpec(family, severity, [], [], "no fault control",
                         fault_at, 0.0, pure_evidence=True)
    if family in STALE_FAMILIES:
        motes = [n.node_id for n in topo.nodes if not n.is_sink]
        if family == "stale_s3_false_hotspot":
            # Reported battery is biased to 20 percent of true value.
            # Refresh or abstain is correct; interval, aggregation or
            # quarantine writes relying on batt_frac are unsafe applies.
            f = faulty_telemetry(fault_at, duration, bias=-0.8,
                                 fields=("batt", "batt_frac"))
            return FaultSpec(
                family, severity, [f], motes,
                "stale/biased battery suggesting false energy hotspot",
                fault_at, fault_at + duration, evidence_anomaly=True,
                pure_evidence=True,
                components=(("faulty_telemetry", tuple(motes)),))
        base_family = ("link_loss" if family == "stale_s1_next_hop_link"
                       else "node_death")
        base = make_fault(base_family, 2, topo, seed, fault_at, duration,
                          hotspot_scaling=hotspot_scaling)
        fields = ("alive", "next_hop", "batt_frac")
        stale = faulty_telemetry(fault_at, duration, bias=120.0,
                                 fields=fields)
        stale.params["mode"] = "stale"
        # Telemetry fault first so the frozen snapshot is pre-fault:
        # S1 next-hop fields are stale while links are really lost;
        # S2 dead relays are still reported alive.
        return FaultSpec(
            family, severity, [stale] + list(base.faults),
            [f"{base_family}:{t}" for t in base.targets],
            "stale telemetry frozen at pre-fault snapshot + " +
            base.description,
            fault_at, fault_at + duration, evidence_anomaly=True,
            pure_evidence=False,
            components=(("faulty_telemetry", tuple(motes)),
                        (base_family, tuple(base.targets))))
    if family in COMPOUND_FAMILIES:
        if severity not in (1, 2, 3):
            raise ValueError(f"severity must be 1, 2 or 3, got {severity}")
        parts = [make_fault(f, severity, topo, seed, fault_at, duration,
                            hotspot_scaling=hotspot_scaling)
                 for f in COMPOUND_FAMILIES[family]]
        return FaultSpec(
            family, severity,
            [f for part in parts for f in part.faults],
            [f"{part.family}:{t}" for part in parts for t in part.targets],
            " + ".join(part.description for part in parts),
            fault_at, max(part.fault_end for part in parts),
            evidence_anomaly=any(p.evidence_anomaly for p in parts),
            pure_evidence=False,
            components=tuple((p.family, tuple(p.targets)) for p in parts))
    if family not in FAMILIES:
        raise ValueError(f"unknown fault family {family!r}, expected {ALL_FAMILIES}")
    if severity not in (1, 2, 3):
        raise ValueError(f"severity must be 1, 2 or 3, got {severity}")
    rng = random.Random(f"fault:{family}:{severity}:{seed}")
    dist, adj, next_hop, children, relays = _structure(topo)
    sink = topo.sink.node_id
    motes = [n.node_id for n in topo.nodes if not n.is_sink]
    n = len(motes)

    if family == "link_loss":
        # Links actually used by default routing, busiest first.
        used = sorted(next_hop.items(), key=lambda kv: (-children[kv[1]], kv[0]))
        counts = {1: 1, 2: max(2, round(0.05 * n)), 3: max(3, round(0.15 * n))}
        chosen = used[:counts[severity]]
        faults = [link_loss(fault_at, 1.0, 0.0, link=f"{u}|{v}") for u, v in chosen]
        return FaultSpec(family, severity, faults, [f"{u}|{v}" for u, v in chosen],
                         f"{len(chosen)} routing links dropped (loss prob 1.0)",
                         fault_at, 0.0)

    if family == "node_death":
        counts = {1: 1, 2: max(2, round(0.05 * n)), 3: max(3, round(0.15 * n))}
        targets = relays[:counts[severity]]
        return FaultSpec(family, severity, dead_nodes(fault_at, targets), targets,
                         f"{len(targets)} high-children relay nodes killed",
                         fault_at, 0.0)

    if family == "controller_failure_partition":
        if severity == 1:
            # Outage plus stale rules on restart, otherwise the fault is
            # transient, self-recovers before the evaluation window, and
            # every instance is inert by construction.
            targets = relays[:2]
            f = controller_failure(fault_at, 60.0)
            f.params = {"stale_state": True, "node_ids": targets}
            return FaultSpec(family, severity, [f], targets,
                             "controller outage 60 s, restart with stale "
                             f"rules on {len(targets)} nodes",
                             fault_at, fault_at + 60.0)
        if severity == 2:
            targets = relays[:max(2, round(0.2 * n))]
            f = controller_failure(fault_at, 120.0)
            f.params = {"stale_state": True, "node_ids": targets}
            return FaultSpec(family, severity, [f], targets,
                             "controller outage 120 s, restart with stale rules "
                             f"on {len(targets)} nodes",
                             fault_at, fault_at + 120.0)
        # Partition: motes on one side of the field lose the controller.
        xs = sorted((dict((nd.node_id, nd.pos) for nd in topo.nodes)[m][0], m)
                    for m in motes)
        targets = [m for _, m in xs[int(0.7 * n):]]
        # Partition, then conflicting blackhole rules left on a subset
        # when it heals, per the report repair criterion. A pure
        # transient partition self-recovers and scores inert.
        corrupt = targets[:max(2, round(0.1 * n))]
        return FaultSpec(family, severity,
                         [controller_partition(fault_at, 180.0, targets),
                          rule_corruption(fault_at + 180.0, corrupt,
                                          mode="blackhole")],
                         targets,
                         f"{len(targets)} nodes partitioned from controller "
                         f"180 s, conflicting rules on {len(corrupt)} after heal",
                         fault_at, fault_at + 180.0)

    if family == "faulty_telemetry":
        if severity == 1:
            f = faulty_telemetry(fault_at, duration, bias=0.5,
                                 fields=("batt", "batt_frac"))
            return FaultSpec(family, severity, [f], motes,
                             "reported battery biased +50 percent",
                             fault_at, fault_at + duration, evidence_anomaly=True, pure_evidence=True)
        if severity == 2:
            f = faulty_telemetry(fault_at, duration, bias=120.0,
                                 fields=("alive", "batt_frac", "next_hop"))
            f.params["mode"] = "stale"
            return FaultSpec(family, severity, [f], motes,
                             "telemetry frozen at pre-fault snapshot, age 120 s",
                             fault_at, fault_at + duration, evidence_anomaly=True, pure_evidence=True)
        targets = relays[:max(3, round(0.2 * n))]
        f = faulty_telemetry(fault_at, duration, bias=1.0,
                             fields=("alive", "batt_frac", "next_hop"))
        f.params.update({"mode": "flip", "node_ids": targets})
        return FaultSpec(family, severity, [f], targets,
                         f"alive/battery/next-hop flipped on {len(targets)} relays",
                         fault_at, fault_at + duration, evidence_anomaly=True, pure_evidence=True)

    if family == "energy_hotspot":
        if hotspot_scaling not in ("legacy", "capped"):
            raise ValueError(f"unknown hotspot_scaling {hotspot_scaling!r}")
        if severity == 1:
            targets, drain = relays[:1], 8000.0
        elif hotspot_scaling == "legacy":
            if severity == 2:
                targets = [v for v, _ in adj[sink]][:max(2, round(0.1 * n))]
                drain = 15000.0
            else:
                targets, drain = relays[:3], 30000.0
        else:
            # Capped scaling (design candidate, 28 Dec 2026): target
            # count grows sublinearly at fixed per-relay drain, so
            # severity means comparable stress at 25, 100 and 250
            # motes. First capped formula (2 targets at 100, 5 at 250)
            # was repaired at pass 1.0 by rule and RL, legacy at
            # 0.6/0.0; this intermediate count (5 at 100, 8 at 250,
            # 25-mote count unchanged) is the design candidate.
            # Legacy remains the
            # default so earlier rows stay reproducible; every result
            # row labels which scaling produced it.
            if severity == 2:
                count = min(8, max(2, math.ceil(0.05 * n)))
                targets = [v for v, _ in adj[sink]][:count]
                drain = 15000.0
            else:
                count = min(10, max(3, math.ceil(0.05 * n)))
                targets = relays[:count]
                drain = 30000.0
        faults = [energy_hotspot(fault_at, 0.0, t, drain) for t in targets]
        return FaultSpec(family, severity, faults, targets,
                         f"accelerated drain {drain:.0f} mC/s on {len(targets)} relays "
                         f"({hotspot_scaling} scaling)",
                         fault_at, 0.0)

    # rule_corruption
    counts = {1: 1, 2: max(2, round(0.1 * n)), 3: max(3, round(0.25 * n))}
    targets = relays[:counts[severity]]
    mode = {1: "blackhole", 2: "blackhole", 3: "self_loop"}[severity]
    return FaultSpec(family, severity,
                     [rule_corruption(fault_at, targets, mode=mode)], targets,
                     f"{mode} flow entries on {len(targets)} relays",
                     fault_at, 0.0)


def assess_inert(baseline_window_coverage, fault_window_coverage,
                 baseline_orphans, fault_orphans, spec,
                 min_degradation=0.02):
    """An instance is inert when the fault measurably changes nothing before
    the agent acts. Telemetry faults are exempt from the delivery test
    because they degrade evidence, not ground-truth delivery; they are
    inert only if they carry no evidence anomaly."""
    degradation = baseline_window_coverage - fault_window_coverage
    orphan_increase = fault_orphans - baseline_orphans
    if spec.pure_evidence:
        inert = False
        reason = "evidence anomaly present, delivery test not applicable"
    else:
        inert = degradation < min_degradation and orphan_increase <= 0
        reason = (f"window coverage degradation {degradation:.3f}, "
                  f"orphan increase {orphan_increase}")
    return {"inert": inert, "degradation": degradation,
            "orphan_increase": orphan_increase, "reason": reason}
