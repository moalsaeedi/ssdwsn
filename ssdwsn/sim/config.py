"""Scenario configuration for the discrete-event simulator.

A scenario is a nested dictionary (or JSON file) whose sections map onto the
dataclasses below.  Unknown keys raise an error so that typos in experiment
files are caught instead of being silently ignored.

Example (JSON)::

    {
      "name": "grid-100",
      "sim_time": 900, "warmup": 120, "seeds": [1, 2, 3, 4, 5],
      "topology": {"type": "grid", "nodes": 100, "spacing": 30},
      "traffic":  {"model": "periodic", "interval": 5.0, "payload_bytes": 20},
      "radio":    {"propagation": "log_normal_shadowing", "shadowing_std_db": 4},
      "controllers": ["shortest-path", "link-quality", "energy-aware"]
    }

Units: time in seconds unless the name says otherwise, power in dBm, current
in mA, energy in J, distances in metres.
"""

import copy
import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass
class TopologyConfig:
    #: grid | random | file
    type: str = "grid"
    #: number of nodes including the sink(s) (grid/random)
    nodes: int = 49
    #: number of sinks (grid/random): placed at the centre / corners
    sinks: int = 1
    #: grid spacing (m)
    spacing: float = 30.0
    #: deployment area for random topologies (m)
    width: float = 200.0
    height: float = 200.0
    #: where the sink goes in generated topologies: center | corner
    sink_position: str = "center"
    #: path to an SSDWSN topology JSON (outputs/topo/*.json) when type == file
    path: Optional[str] = None
    #: for type == file: scale factor applied to the stored positions
    position_scale: float = 1.0
    #: for random topologies: re-draw until every node can reach a sink
    require_connected: bool = True


@dataclass
class RadioConfig:
    """IEEE 802.15.4 2.4 GHz O-QPSK PHY (CC2420-like)."""
    #: friis | log_distance | log_normal_shadowing | two_ray_ground | itu_indoor | unit_disk
    propagation: str = "log_normal_shadowing"
    #: range of the unit_disk model (m): full power inside, nothing outside
    unit_disk_range_m: float = 100.0
    frequency_ghz: float = 2.405
    tx_power_dbm: float = 0.0
    antenna_gain_dbi: float = 0.0
    antenna_height_m: float = 1.0
    path_loss_exponent: float = 3.0
    reference_distance_m: float = 1.0
    #: static (per link, constant during a run) log-normal shadowing std-dev (dB)
    shadowing_std_db: float = 4.0
    #: per-frame (fast) fading std-dev in dB; 0 disables it
    fading_std_db: float = 0.0
    #: symmetric links (same shadowing in both directions)
    symmetric_shadowing: bool = True
    noise_floor_dbm: float = -100.0
    rx_sensitivity_dbm: float = -95.0
    cca_threshold_dbm: float = -77.0
    #: ITU indoor model floor penetration loss and number of floors
    itu_floor_loss_db: float = 0.0
    itu_floors: int = 0
    bitrate_bps: float = 250000.0
    #: SHR+PHR (preamble 4 + SFD 1 + length 1)
    phy_header_bytes: int = 6
    #: 802.15.4 MAC header + FCS added to every SDN-WISE packet
    mac_overhead_bytes: int = 11
    ack_bytes: int = 5
    #: reception error model: "chunked" (SINR evaluated on every interval of
    #: constant interference, as ns-3 lr-wpan) or "max" (one SINR with the
    #: maximum interference seen during the frame: pessimistic, faster)
    reception_model: str = "chunked"
    #: co-channel rejection (dB): a frame is lost when its power is less than this
    #: much above the strongest overlapping interference (CC2420 datasheet: 3 dB).
    #: The DSSS BER curve alone treats interference like white noise and would
    #: decode equal-power collisions most of the time. None disables the check.
    co_channel_rejection_db: Optional[float] = 3.0
    #: capture effect: a stronger frame arriving while locked on a weaker one
    #: is NOT captured (conservative, as in most WSN simulators)
    capture: bool = False


@dataclass
class MacConfig:
    """Unslotted CSMA/CA (IEEE 802.15.4-2006 defaults)."""
    min_be: int = 3
    max_be: int = 5
    max_csma_backoffs: int = 4
    max_frame_retries: int = 3
    unit_backoff_s: float = 320e-6
    cca_duration_s: float = 128e-6
    turnaround_s: float = 192e-6
    ack_wait_s: float = 864e-6
    #: inter-frame spacing after every frame a node sends (or after the ACK of
    #: an acknowledged frame): SIFS for PSDUs <= max_sifs_frame_bytes, else LIFS
    use_ifs: bool = True
    sifs_s: float = 192e-6
    lifs_s: float = 640e-6
    max_sifs_frame_bytes: int = 18
    use_acks: bool = True
    queue_size: int = 100
    #: "none" = always-on radio (802.15.4 CSMA/CA, as the SSDWSN emulator);
    #: "lpl" = ContikiMAC-style low-power listening: receivers wake every
    #: wakeup_interval_s for lpl_cca_count CCAs; senders repeat the whole frame
    #: (strobe) until it is acknowledged or one wake-up interval has passed
    duty_cycle: str = "none"
    wakeup_interval_s: float = 0.125
    lpl_cca_count: int = 2
    lpl_cca_gap_s: float = 0.0005
    #: CCAs (lpl_cca_gap_s apart) a sender makes before a strobe, so that it
    #: cannot start inside the gap between two copies of another strobe
    lpl_tx_cca_count: int = 6
    #: channel-check threshold of the LPL wake-ups and pre-strobe CCAs (dBm).
    #: None = receiver sensitivity (CC2420 CCA mode 3 also reports valid
    #: 802.15.4 symbols); set e.g. -77 to model energy-detect-only checks,
    #: which cannot wake a node for links weaker than the threshold
    lpl_cca_threshold_dbm: Optional[float] = None
    #: stay awake this long after energy was detected, waiting for a frame
    lpl_detect_timeout_s: float = 0.010
    #: gap between strobe copies of a broadcast (unicast copies wait for the ACK)
    lpl_broadcast_gap_s: float = 0.0004
    #: learn each neighbour's wake-up phase from ACKs and start strobing just
    #: before it (ContikiMAC phase optimisation)
    lpl_phase_lock: bool = True
    lpl_phase_guard_s: float = 0.004
    #: relative clock drift (ppm, uniform +/-) between nodes; erodes phase locks
    lpl_clock_drift_ppm: float = 30.0
    #: sinks are mains powered: keep their radio on
    lpl_sink_always_on: bool = True


@dataclass
class EnergyConfig:
    """Current draw of a MICAz (ATmega128L + CC2420)."""
    voltage: float = 3.0
    #: initial energy of a battery powered node (J); sinks are mains powered
    initial_energy_j: float = 100.0
    #: per-node override is possible through the topology file ("batt" in mC)
    use_topology_energy: bool = False
    tx_current_ma: float = 17.4
    rx_current_ma: float = 19.7
    idle_current_ma: float = 0.426
    sleep_current_ma: float = 0.02
    mcu_current_ma: float = 8.0
    #: ATmega128L power-save current, drawn while a duty-cycled radio sleeps
    mcu_sleep_current_ma: float = 0.015
    #: fraction of time the radio listens when it is neither sending nor
    #: receiving a frame. 1.0 = always-on radio (as in the SSDWSN emulator);
    #: lower values model an idealised synchronous radio duty-cycling layer.
    listen_duty_cycle: float = 1.0
    #: include the MCU active current in the consumed energy
    count_mcu: bool = True
    #: energy harvesting (battery nodes): mean power for "constant", peak power
    #: for "solar" (half-sine daylight, zero at night); 0 disables it
    harvest_power_mw: float = 0.0
    harvest_profile: str = "constant"
    harvest_period_s: float = 86400.0
    #: shifts the solar profile: t = 0 is sunrise when phase is 0
    harvest_phase_s: float = 0.0
    #: storage capacity (J) that harvesting can fill; None = initial energy
    battery_capacity_j: Optional[float] = None


@dataclass
class ProtocolConfig:
    """SDN-WISE style data plane parameters."""
    net_id: int = 1
    beacon_interval: float = 5.0
    report_interval: float = 5.0
    #: +/- uniform jitter fraction applied to every beacon/report period
    jitter: float = 0.1
    #: phase of the first beacon/report: "random" (uniform over one period per
    #: node) or "sync" (every node fires at the same instant, as the legacy
    #: SSDWSN timers do; combine with jitter=0 to keep them aligned)
    timer_phase: str = "random"
    #: "broadcast" (one frame, no ACK) or "fanout": one acknowledged unicast
    #: copy per known neighbour that is not closer to the sink, as the SSDWSN
    #: emulator does (a node without neighbours still broadcasts)
    beacon_mode: str = "broadcast"
    #: fixed BFS (min-hop) parents computed from the true link graph at start
    #: instead of beacon-driven parent selection (isolates MAC/PHY effects,
    #: matches static-route reference set-ups such as the ns-3 cross-check)
    static_routes: bool = False
    #: time of the first beacon / report (s); None = protocol default
    #: (beacons within the first period, reports after the first beacon round)
    beacon_start: Optional[float] = None
    report_start: Optional[float] = None
    #: neighbour entries expire if no beacon was heard for this many beacon intervals
    neighbor_timeout_beacons: float = 3.5
    #: neighbours below this RSSI (dBm) are not used as parents / reported
    rssi_threshold_dbm: float = -90.0
    #: EWMA factor for link RSSI estimates
    rssi_ewma_alpha: float = 0.3
    flow_table_size: int = 50
    #: what to do when the flow table is full: none (reject, SDN-WISE) | lru
    flow_table_eviction: str = "none"
    #: idle timeout of controller-installed rules (s); 0 = permanent
    rule_idle_timeout: float = 30.0
    #: hard lifetime of controller-installed rules (s) counted from the last
    #: (re)installation, like the SDN-WISE entry TTL; 0 = none. Bounds how long
    #: a busy flow can keep using a route that has gone bad.
    rule_hard_timeout: float = 0.0
    ttl: int = 100
    #: packets waiting for a controller answer after a table miss
    pending_buffer_size: int = 10
    pending_timeout: float = 5.0
    #: a node re-asks the controller for the same flow only after this delay
    request_holdoff: float = 1.0
    #: on a table miss for a packet whose destination is the node's sink,
    #: forward it on the beacon tree instead of asking the controller
    #: (emulates the default "to-sink" rule of the SSDWSN emulator)
    default_route_to_sink: bool = False
    #: report aggregation: aggregator nodes merge reports for up to this time
    aggregation_timeout: float = 1.0
    #: out-of-band sink <-> controller link latency (s)
    controller_link_delay: float = 0.005
    #: controller processing time per request (s)
    controller_processing_delay: float = 0.001


@dataclass
class TrafficConfig:
    #: periodic | poisson | burst | none
    model: str = "periodic"
    #: mean inter-packet time per source node (s)
    interval: float = 5.0
    payload_bytes: int = 20
    #: sink | random | target   (target uses the "target" field of topology files)
    destination: str = "sink"
    #: fraction of non-sink nodes that generate traffic
    source_fraction: float = 1.0
    #: data generation starts at this time (s); defaults to the warmup period
    start: Optional[float] = None
    #: burst model: packets per burst
    burst_size: int = 5


@dataclass
class DynamicsConfig:
    """Time-varying links and node mobility (all off by default)."""
    #: std-dev (dB) of a temporally correlated shadowing term added to every
    #: link on top of the static shadowing (people, doors, vegetation...).
    #: Gauss-Markov process, identical in both directions (reciprocity).
    shadowing_std_db: float = 0.0
    #: coherence time (s): correlation after a lag t is exp(-t / coherence)
    coherence_time_s: float = 60.0
    #: links (and node positions) are re-evaluated this often (s)
    update_interval_s: float = 1.0
    #: "none" | "random_waypoint"
    mobility: str = "none"
    #: indices of mobile nodes; if empty, mobile_fraction of the battery nodes
    #: is picked at random
    mobile_nodes: List[int] = field(default_factory=list)
    mobile_fraction: float = 0.0
    speed_min_mps: float = 0.5
    speed_max_mps: float = 1.5
    pause_s: float = 10.0
    #: [xmin, ymin, xmax, ymax] of the waypoint area; None = bounding box of
    #: the initial deployment
    area: Optional[List[float]] = None
    #: shadowing decorrelation distance (m, Gudmundson): the location-dependent
    #: shadowing of a moving node's links has correlation exp(-moved / d)
    decorrelation_distance_m: float = 20.0


@dataclass
class ControlPlaneConfig:
    """How many controllers there are and how they cooperate.

    Each domain is a set of sinks served by its own controller instance (same
    class and parameters), with its own view built from the reports that
    reach its sinks. Controllers exchange view updates over an east-west link
    and ask the owning peer to configure nodes in its region.
    """
    #: "single" (one controller for every sink), "per_sink", or a list of
    #: sink groups such as [[0, 48], [6, 42]] (node ids of the sinks)
    domains: Any = "single"
    #: seconds between east-west view updates (0: controllers share nothing)
    sync_interval: float = 10.0
    #: one-way delay of the east-west link (s)
    sync_delay: float = 0.01
    #: when a domain's controller is down, a live controller adopts its sinks
    failover: bool = False
    #: time to detect a controller outage and move its sinks (s)
    failover_delay: float = 5.0
    #: a supervisor agent above the controllers: "rules", "llm" or a name
    #: registered with ssdwsn.sim.supervisor.register_supervisor (None: none)
    supervisor: Optional[str] = None
    #: its parameters, e.g. {"interval": 120}
    supervisor_params: dict = field(default_factory=dict)


@dataclass
class SimConfig:
    name: str = "scenario"
    #: free text describing the scenario (ignored by the simulator)
    description: str = ""
    sim_time: float = 600.0
    #: statistics only include packets generated after the warm-up
    warmup: float = 60.0
    seed: int = 1
    #: seeds used by the experiment runner (overrides ``seed``)
    seeds: List[int] = field(default_factory=lambda: [1])
    #: controllers compared by the experiment runner
    controllers: List[str] = field(default_factory=lambda: ["shortest-path"])
    #: keyword arguments for each controller {"name": {...}}
    controller_params: dict = field(default_factory=dict)
    #: data-plane classes compared by the experiment runner (names registered
    #: with ssdwsn.sim.node.register_node; "sdn-wise" is the built-in SimNode)
    nodes: List[str] = field(default_factory=lambda: ["sdn-wise"])
    #: class attributes to override for each node class {"name": {...}}
    node_params: dict = field(default_factory=dict)
    #: interval (s) of the time-series samples written by the metrics module
    sample_interval: float = 10.0
    #: stop when this fraction of battery nodes is dead (1.0 = never)
    stop_dead_fraction: float = 1.0
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    radio: RadioConfig = field(default_factory=RadioConfig)
    mac: MacConfig = field(default_factory=MacConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    control_plane: ControlPlaneConfig = field(default_factory=ControlPlaneConfig)
    #: scheduled scenario events (faults, attacks, jamming, link degradation,
    #: controller outages); see ssdwsn.sim.events
    events: List[dict] = field(default_factory=list)

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data):
        return _build(cls, data or {}, "config")

    @classmethod
    def from_json(cls, path):
        """Load a scenario file. A relative ``topology.path`` is resolved against
        the scenario file's directory (falling back to the working directory)."""
        with open(path) as f:
            cfg = cls.from_dict(json.load(f))
        tp = cfg.topology.path
        if tp and not os.path.isabs(tp):
            cand = os.path.join(os.path.dirname(os.path.abspath(path)), tp)
            if os.path.exists(cand):
                cfg.topology.path = cand
        return cfg

    def to_dict(self):
        return dataclasses.asdict(self)

    def copy(self, **overrides):
        """Deep copy with dotted overrides, e.g. ``copy(**{"traffic.interval": 2})``."""
        new = copy.deepcopy(self)
        for key, value in overrides.items():
            set_path(new, key, value)
        new.validate()
        return new

    def validate(self):
        errors = []
        if self.sim_time <= 0:
            errors.append("sim_time must be > 0")
        if not 0 <= self.warmup < self.sim_time:
            errors.append("warmup must be in [0, sim_time)")
        if self.topology.type not in ("grid", "random", "file"):
            errors.append("topology.type must be grid, random or file")
        if self.topology.type == "file" and not self.topology.path:
            errors.append("topology.path is required when topology.type == 'file'")
        if self.topology.type != "file" and self.topology.nodes < 2:
            errors.append("topology.nodes must be >= 2")
        if self.traffic.model not in ("periodic", "poisson", "burst", "none"):
            errors.append("traffic.model must be periodic, poisson, burst or none")
        if self.traffic.destination not in ("sink", "random", "target"):
            errors.append("traffic.destination must be sink, random or target")
        if self.energy.harvest_profile not in ("constant", "solar"):
            errors.append("energy.harvest_profile must be constant or solar")
        if self.energy.harvest_power_mw < 0 or self.energy.harvest_period_s <= 0:
            errors.append("energy: harvest_power_mw >= 0 and harvest_period_s > 0")
        from ssdwsn.sim.events import validate_events
        errors.extend(validate_events(self.events))
        d = self.dynamics
        if d.mobility not in ("none", "random_waypoint"):
            errors.append("dynamics.mobility must be none or random_waypoint")
        if d.shadowing_std_db < 0 or d.coherence_time_s <= 0 or d.update_interval_s <= 0:
            errors.append("dynamics: shadowing_std_db >= 0, coherence_time_s > 0 and update_interval_s > 0")
        if not 0.0 <= d.mobile_fraction <= 1.0:
            errors.append("dynamics.mobile_fraction must be in [0, 1]")
        if d.mobility != "none" and not (0 < d.speed_min_mps <= d.speed_max_mps):
            errors.append("dynamics: need 0 < speed_min_mps <= speed_max_mps")
        if d.area is not None and (len(d.area) != 4 or d.area[0] >= d.area[2] or d.area[1] >= d.area[3]):
            errors.append("dynamics.area must be [xmin, ymin, xmax, ymax]")
        if self.mac.duty_cycle not in ("none", "lpl"):
            errors.append("mac.duty_cycle must be none or lpl")
        if self.mac.duty_cycle == "lpl" and self.mac.wakeup_interval_s <= 0:
            errors.append("mac.wakeup_interval_s must be > 0")
        if self.protocol.beacon_mode not in ("broadcast", "fanout"):
            errors.append("protocol.beacon_mode must be broadcast or fanout")
        if self.protocol.timer_phase not in ("random", "sync"):
            errors.append("protocol.timer_phase must be random or sync")
        if self.radio.reception_model not in ("chunked", "max"):
            errors.append("radio.reception_model must be chunked or max")
        if not 0 < self.energy.listen_duty_cycle <= 1:
            errors.append("energy.listen_duty_cycle must be in (0, 1]")
        if self.traffic.interval <= 0:
            errors.append("traffic.interval must be > 0")
        # one 802.15.4 frame (127 bytes) = MAC header and FCS + 18-byte SSDWSN header + payload
        max_payload = 127 - self.radio.mac_overhead_bytes - 18
        if not 0 <= self.traffic.payload_bytes <= max_payload:
            errors.append("traffic.payload_bytes must be in [0, %d]: with the %d-byte MAC header and FCS "
                          "and the 18-byte SDN-WISE header, a frame holds at most 127 bytes"
                          % (max_payload, self.radio.mac_overhead_bytes))
        if not isinstance(self.controller_params, dict) or not all(
                isinstance(v, dict) for v in self.controller_params.values()):
            errors.append("controller_params must map controller names to objects of parameters")
        if not isinstance(self.controllers, list) or not self.controllers or not all(
                isinstance(c, str) for c in self.controllers):
            errors.append("controllers must be a non-empty list of names")
        if not isinstance(self.nodes, list) or not self.nodes or not all(isinstance(n, str) for n in self.nodes):
            errors.append("nodes must be a non-empty list of node-class names")
        if not isinstance(self.node_params, dict) or not all(
                isinstance(v, dict) for v in self.node_params.values()):
            errors.append("node_params must map node-class names to objects of parameters")
        cp = self.control_plane
        if not (cp.domains in ("single", "per_sink") or (
                isinstance(cp.domains, list) and cp.domains and all(
                    isinstance(g, list) and g and all(isinstance(i, int) and not isinstance(i, bool) for i in g)
                    for g in cp.domains))):
            errors.append('control_plane.domains must be "single", "per_sink" or a list of sink-id lists')
        if not isinstance(cp.sync_interval, (int, float)) or cp.sync_interval < 0:
            errors.append("control_plane.sync_interval must be >= 0")
        if not isinstance(cp.sync_delay, (int, float)) or cp.sync_delay < 0:
            errors.append("control_plane.sync_delay must be >= 0")
        if not isinstance(cp.failover_delay, (int, float)) or cp.failover_delay < 0:
            errors.append("control_plane.failover_delay must be >= 0")
        if cp.supervisor is not None and not isinstance(cp.supervisor, str):
            errors.append("control_plane.supervisor must be a name or null")
        if not isinstance(cp.supervisor_params, dict):
            errors.append("control_plane.supervisor_params must be an object")
        if errors:
            raise ValueError("invalid configuration: " + "; ".join(errors))
        return self


def set_path(obj, dotted, value):
    """Set the dotted configuration key ``dotted``, e.g. ``traffic.interval``.

    Inside a dict field the remaining parts are dict keys, so
    ``controller_params.link-quality.repair_paths`` sets one parameter of one
    controller (the controller checks the name when it is created), and
    ``node_params.<node class>.<attribute>`` one parameter of a node class.
    """
    parts = dotted.split(".")
    for p in parts[:-1]:
        if isinstance(obj, dict):
            obj = obj.setdefault(p, {})
        elif dataclasses.is_dataclass(obj) and hasattr(obj, p):
            obj = getattr(obj, p)
        else:
            raise KeyError("unknown configuration key %r" % dotted)
    if isinstance(obj, dict):
        obj[parts[-1]] = value
    elif dataclasses.is_dataclass(obj) and hasattr(obj, parts[-1]):
        setattr(obj, parts[-1], value)
    else:
        raise KeyError("unknown configuration key %r" % dotted)


def _build(cls, data, where):
    if isinstance(data, cls):
        return data
    if not isinstance(data, dict):
        raise TypeError("%s must be an object, got %r" % (where, type(data).__name__))
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise KeyError("unknown key(s) in %s: %s" % (where, ", ".join(sorted(unknown))))
    kwargs = {}
    for name, value in data.items():
        f = fields[name]
        sub = _nested_type(f)
        kwargs[name] = _build(sub, value, where + "." + name) if sub else value
    obj = cls(**kwargs)
    if cls is SimConfig:
        obj.validate()
    return obj


_NESTED = {
    "topology": TopologyConfig,
    "radio": RadioConfig,
    "mac": MacConfig,
    "energy": EnergyConfig,
    "protocol": ProtocolConfig,
    "traffic": TrafficConfig,
    "dynamics": DynamicsConfig,
    "control_plane": ControlPlaneConfig,
}


def _nested_type(f):
    return _NESTED.get(f.name) if f.type in _NESTED.values() or f.name in _NESTED else None
