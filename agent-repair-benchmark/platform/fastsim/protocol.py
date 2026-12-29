"""Protocol-fidelity layer: pure functions and parameters (stdlib only).

Opt-in via ``SimConfig(protocol_fidelity=True)``.  Nothing in this module is
consulted on the default path, so v1/v2 results are preserved exactly.

Parameter sources (cited inline at each constant; full table with URLs in
``validation/PROTOCOL_FIDELITY_LAYER.md`` at the programme root):

* IEEE 802.15.4 (2.4 GHz O-QPSK, 250 kbit/s, 16 us symbol): PHY overhead
  4-octet preamble + 1-octet SFD + 1-octet PHR; PSDU max 127 octets; MAC
  FCF 2 + sequence 1 + addressing + FCS 2; ACK PSDU 5 octets (11 on air);
  unslotted CSMA/CA macMinBE=3, macMaxBE=5, macMaxCSMABackoffs=4,
  aUnitBackoffPeriod=20 symbols (320 us), CCA 8 symbols (128 us),
  aTurnaroundTime=12 symbols (192 us), aMaxFrameRetries=3,
  aMinSIFSPeriod=12 symbols, aMinLIFSPeriod=40 symbols,
  macAckWaitDuration=54 symbols (2.4 GHz).
* 6LoWPAN: RFC 4944 fragmentation (FRAG1 header 4 octets, FRAGN 5 octets,
  non-final fragment payload a multiple of 8 octets, datagram_offset in
  8-octet units, reassembly timer at most 60 s); RFC 6282 LOWPAN_IPHC/NHC
  header compression (40-octet IPv6 + 8-octet UDP header compressed to a
  few octets; exact size depends on context/address elision, hence a
  configurable mode rather than a single claimed constant).
* RPL: RFC 6550 (DIO/DIS/DAO/DAO-ACK, Trickle per RFC 6206,
  DEFAULT_DIO_REDUNDANCY_CONSTANT k=10, DEFAULT_MIN_HOP_RANK_INCREASE=256;
  RFC Trickle defaults DIOIntervalMin=3 (Imin 8 ms) and 20 doublings are
  available by configuration, but the default here is the widely deployed
  DIOIntervalMin=12 (Imin 4096 ms) with 8 doublings, as in Contiki/RIOT
  style configurations, because the RFC Imin is a formation burst value
  that deployments routinely override).
* OpenFlow 1.3: 8-octet common header; ofp_packet_in fixed part
  8+4+2+1+1+8=24 octets before the match, then match, 2-octet pad and
  included data (miss_send_len default 128); ofp_flow_mod fixed part
  48 octets before match and instructions.
* Radio energy: Texas Instruments CC2420 datasheet (SWRS041) typical
  currents: RX/idle 18.8 mA, TX 17.4 mA at 0 dBm (8.5/9.9/11/14 mA at
  -25/-15/-10/-5 dBm), sleep (TRX_OFF, regulator on) 426 uA,
  power-down 20 uA, sensitivity -95 dBm.  Charge is tracked in mC
  (mA * s) to match the existing battery accounting; energy in mJ uses a
  configurable supply voltage (default 3.0 V, inside the 2.1-3.6 V range).
* Duty cycling: ContikiMAC-style asynchronous low-power listening
  (Dunkels, SICS T2011:13): periodic channel checks, commonly 8 Hz
  (125 ms wake interval), sender strobing for broadcast / unknown phase,
  and the phase-lock optimisation for unicast to a known neighbour phase.

Everything labelled "modelling choice" below is not a standard constant:
path-loss exponent/reference, noise floor, capture SINR threshold, CCA
threshold, controller processing time and channel bandwidth, RPL option
sizes, and the channel-check duration.  Each is configurable and covered
by the sensitivity script.
"""
import math
from dataclasses import dataclass, field

# --- IEEE 802.15.4 constants (2.4 GHz) -------------------------------------
SYMBOL_S = 16e-6                 # 250 kbit/s O-QPSK symbol duration
PHY_OVERHEAD_BYTES = 6           # preamble 4 + SFD 1 + PHR 1
MAX_PSDU_BYTES = 127             # aMaxPHYPacketSize
FCS_BYTES = 2
ACK_PSDU_BYTES = 5               # FCF 2 + sequence 1 + FCS 2
ACK_WIRE_BYTES = PHY_OVERHEAD_BYTES + ACK_PSDU_BYTES   # 11 on air
UNIT_BACKOFF_S = 20 * SYMBOL_S   # aUnitBackoffPeriod = 320 us
CCA_S = 8 * SYMBOL_S             # phyCCADuration = 128 us
TURNAROUND_S = 12 * SYMBOL_S     # aTurnaroundTime = 192 us
SIFS_S = 12 * SYMBOL_S           # aMinSIFSPeriod
LIFS_S = 40 * SYMBOL_S           # aMinLIFSPeriod
ACK_WAIT_S = 54 * SYMBOL_S       # macAckWaitDuration, 2.4 GHz

# CC2420 TX current (mA) by output power (dBm), datasheet typical values.
CC2420_TX_CURRENT_MA = ((-25.0, 8.5), (-15.0, 9.9), (-10.0, 11.0),
                        (-5.0, 14.0), (0.0, 17.4))


@dataclass
class ProtocolConfig:
    """All protocol-fidelity parameters.  Defaults are the cited values
    above unless the comment says "modelling choice"."""

    # Frame format / addressing. Short (16-bit) src+dst with PAN-id
    # compression gives MAC header FCF2+seq1+dstPAN2+dst2+src2 = 9 bytes;
    # extended addressing gives 2+1+2+8+8 = 21. Security header optional
    # (auxiliary security header + MIC; 0 = no link-layer security).
    addressing: str = "short"            # "short" | "extended"
    security_overhead_bytes: int = 0
    # 6LoWPAN header compression mode (RFC 6282 / RFC 4944):
    #   "iphc_udp"  IPHC+NHC compressed IPv6/UDP, typical 7 bytes
    #   "iphc"      IPHC only (e.g. ICMPv6/RPL), typical 3 bytes
    #   "none"      uncompressed IPv6+UDP, 48 bytes
    #   "custom"    use compressed_header_bytes verbatim
    compression: str = "iphc_udp"
    compressed_header_bytes: int = 7
    fragmentation: bool = True
    reassembly_timeout_s: float = 60.0   # RFC 4944 upper bound

    # CSMA/CA (IEEE 802.15.4 unslotted defaults).
    mac_min_be: int = 3
    mac_max_be: int = 5
    mac_max_csma_backoffs: int = 4
    mac_max_frame_retries: int = 3       # aMaxFrameRetries
    ack_requested: bool = True           # unicast frames request ACK
    # Modelling choices: CCA energy-detect threshold and capture.
    cca_threshold_dbm: float = -77.0
    capture_sinr_db: float = 3.0
    noise_floor_dbm: float = -100.0
    receiver_sensitivity_dbm: float = -95.0   # CC2420 datasheet
    # Log-distance path loss (modelling choice): PL(d) = ref + 10*n*log10(d)
    # with d in metres, clamped below at 1 m. ref 40.05 dB is free-space
    # loss at 1 m for 2.4 GHz; n=2 is free-space-like outdoor propagation.
    path_loss_ref_db: float = 40.05
    path_loss_exponent: float = 2.0
    # Static per-directed-link log-normal shadowing sigma (dB), modelling
    # choice; 0 disables.  Typical outdoor/indoor values are 4-8 dB.
    shadowing_sigma_db: float = 0.0
    tx_power_dbm: float = 0.0
    # Optional extra per-frame loss probability on top of the physical
    # model (e.g. fading not otherwise represented). Default 0: loss is
    # decided by sensitivity/SINR/collision, plus any injected fault.
    extra_frame_loss_prob: float = 0.0
    mac_queue_limit: int = 16

    # Radio energy, CC2420 typical currents (mA == mC/s).
    rx_current_ma: float = 18.8
    idle_current_ma: float = 18.8        # idle listening == RX current
    sleep_current_ma: float = 0.426      # TRX_OFF, regulator on
    tx_current_ma: float = None          # None: from CC2420 table/power
    supply_voltage_v: float = 3.0        # modelling choice, for mJ only

    # Duty cycling (ContikiMAC-style). Phase-locked unicast defers to the
    # receiver wake instant; without phase lock, and for broadcast, the
    # sender strobes repeated copies until the receiver wakes.
    duty_cycling: bool = True
    wake_interval_s: float = 0.125       # 8 Hz channel check
    channel_check_s: float = 0.0005      # modelling choice (0.5 ms CCA)
    phase_lock: bool = True
    rx_wake_window_s: float = 0.02       # stay-on window after wake-up

    # RPL (RFC 6550). Message sizes are estimates including typical
    # options, because option sets vary by deployment (modelling choice):
    # DIO base 24 + DODAG configuration option 16 + prefix option 32 is
    # 72 before IPHC; the default 64 assumes no prefix option. DIS base 2
    # (+ solicited-information option), DAO base 4 + target 18 + transit
    # 22, DAO-ACK base 4. Sizes are the ICMPv6/RPL datagram presented to
    # 6LoWPAN, before compression overhead is added by the frame planner.
    rpl: bool = True
    dio_bytes: int = 64
    dis_bytes: int = 16
    dao_bytes: int = 44
    dao_ack_bytes: int = 12
    dio_interval_min_exp: int = 12       # Imin = 2^12 ms = 4.096 s
    dio_interval_doublings: int = 8      # Imax = Imin * 2^8
    dio_redundancy_k: int = 10           # RFC 6550 default; 0 = infinity
    min_hop_rank_increase: int = 256     # RFC 6550 default
    parent_failure_threshold: int = 3    # consecutive MAC failures -> repair
    rpl_repair_window_s: float = 0.5     # modelling choice: DIO collect window
    rpl_repair_cooldown_s: float = 60.0  # modelling choice: anti-flap hysteresis;
    # parent-death repair bypasses the cooldown
    dao_ack_requested: bool = True

    # OpenFlow 1.3 controller channel (modelling choices for the wired
    # sink-controller link and controller processing; byte counts follow
    # the specification structures, see openflow_*_bytes below).
    openflow: bool = True
    of_match_bytes: int = 32             # OXM match, padded (choice)
    of_miss_send_len: int = 128          # OF default miss_send_len
    of_instruction_bytes: int = 24       # apply-actions 8 + output 16
    controller_link_bps: float = 100e6
    controller_one_way_s: float = 0.001
    controller_process_s: float = 0.0005
    controller_timeout_s: float = 5.0

    def __post_init__(self):
        if self.addressing not in ("short", "extended"):
            raise ValueError(f"addressing must be short|extended, got {self.addressing!r}")
        if self.compression not in ("iphc_udp", "iphc", "none", "custom"):
            raise ValueError(f"unknown compression mode {self.compression!r}")
        checks = [
            (0 <= self.mac_min_be <= self.mac_max_be <= 8, "mac BE range"),
            (self.mac_max_csma_backoffs >= 0, "mac_max_csma_backoffs"),
            (self.mac_max_frame_retries >= 0, "mac_max_frame_retries"),
            (0.0 <= self.extra_frame_loss_prob <= 1.0, "extra_frame_loss_prob"),
            (self.wake_interval_s > 0, "wake_interval_s"),
            (0 < self.channel_check_s <= self.wake_interval_s, "channel_check_s"),
            (self.path_loss_exponent > 0, "path_loss_exponent"),
            (self.shadowing_sigma_db >= 0, "shadowing_sigma_db"),
            (self.controller_link_bps > 0, "controller_link_bps"),
            (self.dio_interval_min_exp >= 0 and self.dio_interval_doublings >= 0,
             "dio interval"),
            (self.mac_queue_limit >= 1, "mac_queue_limit"),
            (self.security_overhead_bytes >= 0, "security_overhead_bytes"),
        ]
        for ok, name in checks:
            if not ok:
                raise ValueError(f"invalid protocol parameter: {name}")

    # -- derived sizes ------------------------------------------------------
    @property
    def mac_header_bytes(self):
        # FCF 2 + sequence 1 + destination PAN 2 + dst + src (PAN-id
        # compression elides the source PAN).
        addr = 2 if self.addressing == "short" else 8
        return 2 + 1 + 2 + addr + addr + self.security_overhead_bytes

    @property
    def max_mac_payload_bytes(self):
        """Largest 6LoWPAN payload (incl. fragment header) in one frame."""
        return MAX_PSDU_BYTES - self.mac_header_bytes - FCS_BYTES

    @property
    def header_bytes(self):
        """Compressed (or not) IPv6/upper-layer header bytes on the wire."""
        return {"iphc_udp": 7, "iphc": 3, "none": 48,
                "custom": self.compressed_header_bytes}[self.compression]

    @property
    def tx_current(self):
        if self.tx_current_ma is not None:
            return self.tx_current_ma
        return cc2420_tx_current_ma(self.tx_power_dbm)


# --- calibrated preset -------------------------------------------------------
# Fitted 2026-12-29 against the ns-3.41 lr-wpan+6LoWPAN replay in
# validation/crossval (legacy-sync-fanout arm: synchronised 5 s reports,
# always-on radio, static BFS-parent routes, 25/50/100 motes, 600 s,
# seeds 5/6/7).  Sweep, loss definition, before/after divergence,
# sensitivity and remaining misfit: validation/calibration/CALIBRATION.md
# (script validation/calibration/run_calibration.py).
#
# Only four parameters differ from the ProtocolConfig defaults:
#   duty_cycling=False     the ns-3 replay (and legacy SSDWSN) radio is
#                          always on; 8 Hz ContikiMAC deferral alone adds
#                          ~62 ms/hop, which no CCA/capture value can
#                          reconcile with ns-3's 9-19 ms data delay.
#   cca_threshold_dbm=-85.5
#                          default -77 dBm hears only ~71 m at exponent
#                          2.0, so in-range (100 m) neighbours are hidden
#                          terminals; -85.5 dBm hears ~187 m.  ns-3's
#                          range model makes every in-range transmitter
#                          audible at full power, i.e. a wider effective
#                          CCA domain than the -77 dBm default.
#   capture_sinr_db=-3     default +3 dB kills frames an 802.15.4
#                          DSSS receiver (ns-3 PER model) often decodes;
#                          -3 dB is the fitted effective threshold.
#   mac_min_be=4           default 3 under-spreads the synchronised
#                          report burst and under-states delay by
#                          ~20%; 4 (within the standard's configurable
#                          range) fits delivery and delay jointly.
# Everything else, including RPL, OpenFlow, CSMA/CA backoff exponents,
# retries and path-loss exponent 2.0, stays at the cited defaults; the
# sweep found no standard-compliant improvement from moving them.
#
# Scope: this preset is calibrated for always-on-radio delivery/delay
# under legacy synchronised reporting on topologies like the archived
# ones.  It is NOT a duty-cycled-energy calibration (re-enabling duty
# cycling reintroduces the deferral/strobing divergence), and RPL DIO
# traffic remains a structural difference from the ns-3 replay's beacon
# fanout.  Opt in explicitly and record the preset name in result rows;
# defaults above are unchanged, so existing results reproduce exactly.
NS3_CALIBRATED_PRESET_NAME = "ns3_41_legacy_sync_v1"
NS3_CALIBRATED_PRESET = {
    "duty_cycling": False,
    "cca_threshold_dbm": -85.5,
    "capture_sinr_db": -3.0,
    "mac_min_be": 4,
}

PROTOCOL_PRESETS = {
    NS3_CALIBRATED_PRESET_NAME: NS3_CALIBRATED_PRESET,
}


def protocol_preset(name, **overrides):
    """ProtocolConfig for a named preset, with optional explicit overrides.

    Overrides are applied on top of the preset and are the caller's
    responsibility to record; unknown preset names raise ValueError.
    """
    if name not in PROTOCOL_PRESETS:
        raise ValueError(
            f"unknown protocol preset {name!r}; "
            f"known: {sorted(PROTOCOL_PRESETS)}")
    kwargs = dict(PROTOCOL_PRESETS[name])
    kwargs.update(overrides)
    return ProtocolConfig(**kwargs)


def ns3_calibrated_protocol_config(**overrides):
    """The ns-3.41-calibrated preset (see NS3_CALIBRATED_PRESET above)."""
    return protocol_preset(NS3_CALIBRATED_PRESET_NAME, **overrides)


def cc2420_tx_current_ma(power_dbm):
    """Interpolate the CC2420 datasheet TX-current table (clamped)."""
    table = CC2420_TX_CURRENT_MA
    if power_dbm <= table[0][0]:
        return table[0][1]
    if power_dbm >= table[-1][0]:
        return table[-1][1]
    for (p0, i0), (p1, i1) in zip(table, table[1:]):
        if p0 <= power_dbm <= p1:
            return i0 + (i1 - i0) * (power_dbm - p0) / (p1 - p0)
    return table[-1][1]  # unreachable


@dataclass(frozen=True)
class Fragment:
    index: int
    payload_bytes: int      # datagram bytes carried (incl. IPHC header in frag 0)
    frag_header_bytes: int  # 0 unfragmented, 4 FRAG1, 5 FRAGN (RFC 4944)
    wire_bytes: int         # full PPDU bytes on air (PHY+MAC+payload+FCS)
    offset_units: int       # datagram_offset, in 8-octet units


@dataclass(frozen=True)
class FramePlan:
    datagram_bytes: int     # upper-layer datagram presented to 6LoWPAN
    header_bytes: int       # compressed IPv6/UDP header added on the wire
    fragments: tuple        # tuple[Fragment, ...]

    @property
    def wire_bytes(self):
        return sum(f.wire_bytes for f in self.fragments)

    @property
    def overhead_bytes(self):
        return self.wire_bytes - self.datagram_bytes


def plan_frames(datagram_bytes, cfg):
    """6LoWPAN encapsulation + fragmentation plan for one datagram.

    ``datagram_bytes`` is the upper-layer payload (e.g. the SDN-WISE
    packet).  The compressed IPv6 header is added once, in the first
    fragment.  If the result fits the MAC payload capacity it travels
    unfragmented with no fragment header; otherwise RFC 4944 FRAG1/FRAGN
    headers apply and every non-final fragment carries a multiple of
    8 datagram octets.  With fragmentation disabled an oversize datagram
    raises ValueError, so callers must drop it explicitly.
    """
    if datagram_bytes < 0:
        raise ValueError("datagram_bytes must be >= 0")
    total = datagram_bytes + cfg.header_bytes
    cap = cfg.max_mac_payload_bytes
    overhead = PHY_OVERHEAD_BYTES + cfg.mac_header_bytes + FCS_BYTES
    if total <= cap:
        frag = Fragment(0, total, 0, overhead + total, 0)
        return FramePlan(datagram_bytes, cfg.header_bytes, (frag,))
    if not cfg.fragmentation:
        raise ValueError(
            f"datagram {total} B exceeds MAC payload capacity {cap} B "
            "and fragmentation is disabled")
    fragments = []
    remaining, offset = total, 0
    index = 0
    while remaining > 0:
        frag_hdr = 4 if index == 0 else 5       # FRAG1 / FRAGN, RFC 4944
        room = cap - frag_hdr
        if remaining <= room:
            take = remaining
        else:
            take = (room // 8) * 8              # 8-octet multiple rule
            if take <= 0:
                raise ValueError("MAC payload capacity too small to fragment")
        fragments.append(Fragment(index, take, frag_hdr,
                                  overhead + frag_hdr + take, offset // 8))
        remaining -= take
        offset += take
        index += 1
    return FramePlan(datagram_bytes, cfg.header_bytes, tuple(fragments))


def airtime_s(wire_bytes, bandwidth_kbps=250.0):
    return wire_bytes * 8 / (bandwidth_kbps * 1000.0)


# --- propagation / capture ---------------------------------------------------

def path_loss_db(distance_m, cfg):
    d = max(float(distance_m), 1.0)
    return cfg.path_loss_ref_db + 10.0 * cfg.path_loss_exponent * math.log10(d)


def rssi_dbm(distance_m, cfg, tx_power_dbm=None):
    power = cfg.tx_power_dbm if tx_power_dbm is None else tx_power_dbm
    return power - path_loss_db(distance_m, cfg)


def _dbm_to_mw(dbm):
    return 10.0 ** (dbm / 10.0)


def sinr_db(desired_dbm, interferer_dbms, cfg):
    """SINR of a desired signal against summed interference + noise."""
    interference = _dbm_to_mw(cfg.noise_floor_dbm) + sum(
        _dbm_to_mw(x) for x in interferer_dbms)
    return desired_dbm - 10.0 * math.log10(interference)


def frame_received(desired_dbm, interferer_dbms, cfg):
    """(received, collided) under sensitivity + capture-threshold model.

    A frame overlapping others is *captured* when its SINR still clears
    the threshold; it is a collision loss when overlap exists and SINR
    does not.  Below sensitivity it is lost regardless of interference.
    """
    if desired_dbm < cfg.receiver_sensitivity_dbm:
        return False, bool(interferer_dbms)
    if sinr_db(desired_dbm, interferer_dbms, cfg) >= cfg.capture_sinr_db:
        return True, False
    return False, bool(interferer_dbms)


def csma_backoff_s(rng, be):
    """Unslotted CSMA/CA backoff: uniform integer backoff periods."""
    return rng.randint(0, (1 << be) - 1) * UNIT_BACKOFF_S


def next_wake_time(t, phase, interval):
    """First wake instant >= t for a node waking at phase + k*interval."""
    if t <= phase:
        return phase
    k = math.ceil((t - phase) / interval)
    return phase + k * interval


def duty_cycle_fraction(cfg):
    if not cfg.duty_cycling:
        return 1.0
    return min(1.0, cfg.channel_check_s / cfg.wake_interval_s)


def baseline_current_ma(cfg):
    """Average current when neither transmitting nor receiving a frame:
    idle listening if always on, else channel-check/sleep average."""
    if not cfg.duty_cycling:
        return cfg.idle_current_ma
    frac = duty_cycle_fraction(cfg)
    return frac * cfg.rx_current_ma + (1.0 - frac) * cfg.sleep_current_ma


# --- RPL ---------------------------------------------------------------------

def trickle_imin_s(cfg):
    return (2 ** cfg.dio_interval_min_exp) / 1000.0


def trickle_imax_s(cfg):
    return trickle_imin_s(cfg) * (2 ** cfg.dio_interval_doublings)


def rank_of(hop_distance, cfg):
    """RPL rank with MinHopRankIncrease per hop (root rank 256)."""
    if hop_distance >= 10 ** 9:
        return 0xFFFF  # INFINITE_RANK
    return cfg.min_hop_rank_increase * (hop_distance + 1)


# --- OpenFlow 1.3 --------------------------------------------------------------

def openflow_packet_in_bytes(data_len, cfg):
    """ofp_packet_in: 24 fixed + match + 2 pad + included data."""
    included = min(max(data_len, 0), cfg.of_miss_send_len)
    return 24 + cfg.of_match_bytes + 2 + included


def openflow_flow_mod_bytes(cfg):
    """ofp_flow_mod: 48 fixed + match + instructions."""
    return 48 + cfg.of_match_bytes + cfg.of_instruction_bytes


def controller_round_trip_s(packet_in_bytes, flow_mod_bytes, cfg):
    """Wired sink-controller round trip: serialisation + propagation +
    controller processing.  Wireless hops to/from the sink are simulated
    as real frames separately and are not included here."""
    serial = (packet_in_bytes + flow_mod_bytes) * 8 / cfg.controller_link_bps
    return serial + 2.0 * cfg.controller_one_way_s + cfg.controller_process_s
