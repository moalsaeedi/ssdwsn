"""First-class fault and faulty-telemetry primitives (Track F requirement).

A fault is a scheduled, seeded, logged mutation of simulator state. Policies
never see the fault list directly, they see telemetry, which may itself be
corrupted by a telemetry fault. Ground truth stays in the action/fault log
for scoring harmful actions and rollbacks.
"""
from dataclasses import dataclass, field


@dataclass
class Fault:
    kind: str            # link_loss | dead_node | controller_failure | controller_partition | faulty_telemetry | energy_hotspot | rule_corruption
    at: float            # simulated seconds
    duration: float = 0.0  # 0 means until end of run
    target: str = ""     # node id, "a|b" link, or "" for controller
    magnitude: float = 1.0  # loss prob, telemetry bias fraction, etc.
    params: dict = field(default_factory=dict)

    def active(self, t):
        return self.at <= t and (self.duration == 0 or t < self.at + self.duration)


def link_loss(at, prob, duration=0.0, link=""):
    return Fault("link_loss", at, duration, link, prob)


def dead_nodes(at, node_ids, duration=0.0):
    return [Fault("dead_node", at, duration, nid) for nid in node_ids]


def controller_failure(at, duration):
    return Fault("controller_failure", at, duration)


def faulty_telemetry(at, duration, bias=0.5, fields=("batt", "delay", "throughput")):
    return Fault("faulty_telemetry", at, duration, "", bias, {"fields": list(fields)})


def controller_partition(at, duration, node_ids):
    """Partitioned nodes cannot reach the controller for the duration."""
    return Fault("controller_partition", at, duration, ",".join(node_ids),
                 1.0, {"node_ids": list(node_ids)})


def energy_hotspot(at, duration, node_id, drain_mc_per_s):
    return Fault("energy_hotspot", at, duration, node_id, drain_mc_per_s)


def rule_corruption(at, node_ids, mode="blackhole", duration=0.0):
    """mode: blackhole (next hop cleared), self_loop, or far_hop."""
    return Fault("rule_corruption", at, duration, ",".join(node_ids), 1.0,
                 {"node_ids": list(node_ids), "mode": mode})
