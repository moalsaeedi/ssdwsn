from dataclasses import dataclass, field

from .protocol import ProtocolConfig

LEGACY_REPORTING = "legacy_fixed_5s_phase_shift"
CORRECTED_REPORTING = "corrected_variable_period"
REPORTING_SEMANTICS = (LEGACY_REPORTING, CORRECTED_REPORTING)


@dataclass
class SimConfig:
    """Defaults mirror SSDWSN constants (ssdwsn/util/constants.py) and the
    archived topology settings, unless a field says otherwise."""
    seed: int = 5
    sim_time: float = 3600.0          # ct.SIM_TIME
    warmup: float = 300.0             # controller learning starts at 300 s
    ant_range: float = 100.0          # sixlowpan antRange, metres
    bandwidth_kbps: float = 250.0     # sixlowpan bandwidth
    header_len: int = 18              # ct.DFLT_HDR_LEN
    payload_len: int = 109            # ct.DFLT_PAYLOAD_LEN
    beacon_period: float = 5.0        # ct.BE_TTI / MAX_BE_TTI cycle
    report_period: float = 5.0        # legacy: rptti + (MAX_RP_TTI - rptti)
    report_tti_ms: float = 1500.0     # ct.RP_TTI, phase only in legacy code
    sensor_mean_interval: float = 10.0  # Temperature expovariate(1/10)
    sensor_start: float = 30.0        # sensingQueueWorker initial sleep
    report_start: float = 30.0        # reportWorker initial sleep
    max_delay_ms: float = 200.0       # ct.MAX_DELAY, drop threshold
    ttl_max: int = 100                # ct.TTL_MAX
    flow_idle_timeout: float = 4.0    # ct.RL_IDLE (see legacy_expiry note)
    # Energy, millicoulomb. ct.KEEP_ALIVE, RADIO_TX, RADIO_RX, BATT_LEVEL.
    batt_level: float = 5_000_000.0
    sink_batt_level: float = 9_000_000.0
    keep_alive_mc_per_s: float = 8.0
    radio_tx_mc_per_s: float = 17.4
    radio_rx_mc_per_s: float = 19.7
    # Legacy quirks, kept explicit so papers can state which semantics ran.
    legacy_rx_energy: bool = True     # receivedRadio ignores duration, charges 19.7 mC per packet
    legacy_tx_energy: bool = True     # transmitRadio timed around sendto only, not airtime
    legacy_report_phase_only: bool = True  # rptti shifts phase, period stays 5 s
    # Named reporting semantics. This is the label that must appear in every
    # result row. It is kept in sync with legacy_report_phase_only below.
    reporting_semantics: str = LEGACY_REPORTING
    # Benchmarks may disable automatic route recomputation after faults so a
    # repair agent, not the simulator, has to restore routing.
    auto_recompute_on_fault: bool = True
    legacy_flow_expiry_broken: bool = True  # remvExpiredEnties deletes local var, not entry
    # Channel surrogate. Legacy relies on mac802154_hwsim; no explicit loss
    # model in node code beyond range and RSSI beacon gating.
    link_loss_prob: float = 0.0
    queue_limit: int = 100            # ct.BUFFER_SIZE
    ctrl_delay: float = 0.025         # controller sendNetworkPacket sleep
    aggregation: bool = False
    aggregation_window: float = 4.0
    # Action-space version. 1 is the original skeleton behaviour, preserved
    # exactly for existing track results: aggregation flag is a no-op,
    # rerouting has no link-quality or congestion cost, and reporting has
    # no freshness metric. 2 is the enriched action space added after
    # Track D showed v1 profiles tie: working report aggregation with
    # suppression and buffering delay, distance-dependent link loss with
    # bounded retries, relay processing queues so congestion binds, and
    # controller-state age-of-information accounting. Opt in explicitly
    # with action_space_version=2 and record it in every result row.
    action_space_version: int = 1
    # v2 aggregation: buffer reports at an aggregating node for up to
    # aggregation_window seconds or aggregation_max_batch reports, then
    # forward one aggregate packet of base + delta bytes per source.
    aggregation_max_batch: int = 8
    aggregation_base_bytes: int = 31
    aggregation_delta_bytes: int = 8
    # v2 link model: p_loss = base + coeff * (dist/range)^exponent,
    # capped, with bounded retransmission and exponential backoff.
    link_loss_base: float = 0.005
    link_loss_coeff: float = 0.35
    link_loss_exponent: float = 3.0
    link_loss_cap: float = 0.60
    max_retries: int = 3
    retry_backoff_s: float = 0.02
    # v2 congestion: each relay serialises packet processing. Service
    # time is per packet plus per byte; the waiting queue is finite, so
    # fast reporting and funnelled rerouting drop packets under load.
    process_service_s: float = 0.004
    process_service_per_byte_s: float = 0.00003
    process_queue_limit: int = 8
    # v2 freshness: a mote's controller state is stale when the newest
    # delivered report from it was generated more than this long ago.
    stale_threshold_s: float = 10.0
    # Protocol-fidelity layer (fastsim/protocol.py). Opt in explicitly
    # with protocol_fidelity=True and record it in every result row.
    # Default False preserves v1/v2 behaviour and metrics exactly: no
    # extra RNG draws, no extra metrics keys, no changed energy or delay.
    # When True, frame sizes/headers, IEEE 802.15.4 CSMA/CA with CCA,
    # collisions and capture, ACK retries, 6LoWPAN fragmentation and
    # header compression, RPL DIO/DIS/DAO control traffic with parent
    # repair, OpenFlow packet-in/flow-mod bytes and latency, and
    # duty-cycled radio-state energy (CC2420 datasheet currents) replace
    # the abstract link/energy/controller models. It composes with
    # action_space_version (aggregation, queues, freshness still apply);
    # the v2 distance-loss curve is superseded by the physical model.
    protocol_fidelity: bool = False
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    extra: dict = field(default_factory=dict)


    def __post_init__(self):
        if self.action_space_version not in (1, 2):
            raise ValueError(
                f"action_space_version must be 1 or 2, "
                f"got {self.action_space_version!r}")
        if self.reporting_semantics not in REPORTING_SEMANTICS:
            raise ValueError(
                f"reporting_semantics must be one of {REPORTING_SEMANTICS}, "
                f"got {self.reporting_semantics!r}")
        # The named semantics is authoritative when explicitly corrected.
        # For backwards compatibility, a caller that only flips the legacy
        # boolean also gets the matching label.
        if self.reporting_semantics == CORRECTED_REPORTING:
            self.legacy_report_phase_only = False
        elif not self.legacy_report_phase_only:
            self.reporting_semantics = CORRECTED_REPORTING
