# Protocol-fidelity layer for the platform fast simulator

Date: 29 December 2026. Status: implemented, opt-in, tested, sensitivity
sweep run. Pure Python standard
library, consistent with the rest of the platform.

## 1. How to enable, and what is preserved

```python
from fastsim import SimConfig, Simulator, ProtocolConfig, random_topology

cfg = SimConfig(seed=5, sim_time=300, warmup=45,
                protocol_fidelity=True)                      # defaults
cfg = SimConfig(seed=5, sim_time=300, warmup=45,
                protocol_fidelity=True,
                protocol=ProtocolConfig(duty_cycling=False,
                                        dio_interval_min_exp=14))
metrics = Simulator(random_topology(25, seed=1), cfg).run().metrics
```

`protocol_fidelity=False` is the default and preserves existing results
exactly. The layer lives in `fastsim/protocol.py` (parameters and pure
functions) and `fastsim/protocol_sim.py` (a `Simulator` mixin that is
only called when the flag is on). With the flag off there are no extra
RNG draws, no extra metrics keys, and no changed energy or delay
accounting. This is locked in by
`test_default_off_preserves_v1_and_v2_exactly`, which asserts the
pre-layer baseline captured before implementation (25 motes, seed 5,
300 s, legacy reporting: v1 delivered 651, energy 142976.40000078455 mC,
controller packets 1995; v2 delivered 636, energy 135077.03988813702 mC,
controller packets 1542). All 9 original platform tests and all 7
action-space v2 tests still pass unchanged.

The layer composes with `action_space_version`: v2 aggregation, relay
processing queues and freshness accounting still apply on top of the
protocol model. The v2 distance-dependent loss curve is superseded by
the physical reception model when the layer is on, because counting both
would double-count link loss. Injected `link_loss` faults still apply as
an additional per-frame loss probability.

Record `protocol_fidelity` (metrics key, value 1) and the
`ProtocolConfig` overrides in every result row, in the same way
`action_space_version` and `reporting_semantics` are recorded.

## 2. What is modelled

### 2.1 Frame sizes and headers

A packet's `size` is treated as the upper-layer datagram presented to
6LoWPAN. On the wire each frame carries: PHY overhead 6 bytes (4 preamble
+ 1 SFD + 1 PHR), MAC header 9 bytes with short addressing and PAN-id
compression (FCF 2 + sequence 1 + destination PAN 2 + destination 2 +
source 2; 21 bytes with extended addressing), optional auxiliary
security overhead, the 6LoWPAN payload, and a 2-byte FCS. Maximum PSDU
is 127 bytes, so the default MAC payload capacity is 116 bytes. An ACK
is 5 bytes of PSDU, 11 bytes on air. Airtime is wire bytes at the
configured bandwidth (250 kbit/s default, 32 us per byte).

### 2.2 IEEE 802.15.4 unslotted CSMA/CA, CCA, collisions, capture

Each fragment goes through unslotted CSMA/CA: backoff uniform in
`[0, 2^BE - 1]` unit backoff periods (20 symbols, 320 us), BE starting
at macMinBE=3, escalating to macMaxBE=5 on busy CCA, channel access
failure after macMaxCSMABackoffs=4 busy CCAs. CCA (8 symbols, 128 us)
senses energy at the sender: the channel is busy if any overlapping
transmission arrives above the CCA threshold. Hidden terminals therefore
pass CCA and collide at the receiver, as in the real protocol.

Reception is decided at frame end. A frame is lost if its RSSI is below
receiver sensitivity, if the receiver was transmitting (half duplex), if
the receiver was asleep outside its wake window, or if its SINR against
the summed power of all overlapping transmissions plus the noise floor
is below the capture threshold. Overlap with sufficient SINR is counted
as capture. RSSI follows log-distance path loss with optional static
per-directed-link log-normal shadowing. Interframe spacing (SIFS/LIFS)
separates successive frames from one sender, and each sender has a
finite MAC queue (default 16) with one active transfer, so a node cannot
transmit and receive at once and queues bind under bursts.

### 2.3 ACKs and retries

Unicast frames request an ACK, sent after aTurnaroundTime (12 symbols,
192 us). The sender listens for macAckWaitDuration (54 symbols). A lost
frame, a lost ACK, or an ACK collision triggers retransmission with
fresh CSMA/CA, up to aMaxFrameRetries=3 by default. Receivers suppress
duplicates by transfer and fragment identity and re-ACK them, so ACK
loss does not double-deliver. Broadcast frames (beacon, DIO, DIS) are
unacknowledged and unretried.

### 2.4 6LoWPAN fragmentation and header compression

Header compression modes: `iphc_udp` (7 bytes, typical LOWPAN_IPHC plus
UDP NHC), `iphc` (3 bytes), `none` (48 bytes, uncompressed IPv6 plus
UDP), and `custom`. If datagram plus compressed header exceeds the MAC
payload capacity, RFC 4944 fragmentation applies: FRAG1 header 4 bytes,
FRAGN header 5 bytes, every non-final fragment carries a multiple of 8
datagram bytes, and offsets are counted in 8-byte units. Fragments are
sent sequentially, each with its own CSMA/CA and ACK; the packet is
delivered to the next layer only when all fragments arrive, and partial
reassembly is counted as a reassembly failure. With fragmentation
disabled, an oversize datagram is dropped explicitly and counted, never
truncated.

### 2.5 RPL control traffic and parent repair

With `rpl=True` (default in this layer) the legacy 5 s beacon is
replaced by RPL: Trickle-timed DIO broadcasts (RFC 6206 timer, transmit
in the second half of the interval, suppression at redundancy constant
k=10, interval doubling to Imax), DAO propagation hop by hop toward the
root with DAO-ACKs, and DIS solicitation on parent loss. Rank is
MinHopRankIncrease (256) per hop, infinite rank 0xFFFF. Rank and
distance come from DIOs, not from a global BFS refresh.

Parent repair triggers on parent death, on a parent advertising
infinite rank, or on repeated MAC failures to the parent. Hysteresis is
deliberate and documented in code: a repair cooldown (default 60 s,
bypassed by parent death), MAC-failure repair only switches to a
strictly better rank than the current parent, a parent still heard via
recent DIO with no better candidate does not orphan the node, equal-rank
siblings are only chosen on DIO evidence heard after orphaning (stale
equal rank may be a fellow orphan and would form a parent cycle), and
descendants (rank above the node's prior rank) are never chosen.
Control packets carry TTL and visited-path loop detection, so a parent
cycle cannot circulate DAO or OpenFlow requests forever. Automatic
repair honours `auto_recompute_on_fault`: with it False, DIO/DIS/DAO
traffic still runs but parent changes remain the agent's job, which is
what repair benchmarks need.

### 2.6 OpenFlow packet-in / flow-mod

Flow misses are asynchronous. A packet-in request travels hop by hop to
the sink as real wireless frames; its size follows OpenFlow 1.3
`ofp_packet_in` (24 fixed bytes + match + 2 pad + included data capped
at miss_send_len 128). The wired sink-controller round trip charges
serialisation at the configured link rate, one-way propagation, and
controller processing. A flow-mod response (48 fixed bytes + match +
instructions, 104 bytes at defaults) travels the reverse path, the flow
is installed, and buffered packets are forwarded. Packets arriving
during a pending request are buffered at the node. Controller failure,
request/response MAC failure, and a configurable timeout drop the
buffered packets and are counted. Flow expiry still follows the existing
`legacy_flow_expiry_broken` flag.

### 2.7 Duty cycling and radio-state energy

Duty cycling is ContikiMAC-style asynchronous low-power listening:
periodic channel checks (default 8 Hz, 125 ms wake interval, 0.5 ms
check), per-node seeded wake phase, phase-locked unicast deferral to
the receiver wake instant, and repeated-copy strobing for broadcast and
for unicast without phase lock (modelled as channel occupancy plus
copy-count TX energy; each broadcast neighbour receives the copy that
lands in its wake window). If CSMA delay outlasts a receiver wake
window, the sender re-defers to the next wake instead of transmitting
to a sleeping radio. A receiver that detects activity addressed to it
stays awake for the retransmission. The sink is always on
(mains-powered border-router assumption).

Energy is integrated from radio state times: TX, RX, CCA, ACK and
strobe active time, plus a baseline of idle listening when always on or
channel-check/sleep average when duty cycling, excluding time already
charged as active. Currents are CC2420 datasheet typical values (see
Section 3). Charge is tracked in mC to match existing battery
accounting; `pf_mean_energy_mj` converts at a configurable supply
voltage (default 3.0 V). The legacy keep-alive charge is not added in
this mode, to avoid double counting. Overhearing neighbours that are
awake are charged header-decode RX time before the address filter drops
the frame.

### 2.8 Metrics

About 50 `pf_*` metrics are added only when the layer is on: frames and
wire/datagram bytes transmitted, overhead ratio, fragmented packets and
fragments, reassembly failures, CCA checks/busy, backoffs, channel
access failures, collisions, captures, sensitivity/SINR/half-duplex/
duty-missed losses, ACKs sent/lost, MAC retries and exhaustion,
duplicates suppressed, overheard frames, duty deferrals and mean
deferral, strobe copies, DIO/DIS/DAO/DAO-ACK counts, Trickle resets,
parent repairs (started, succeeded, failed, no-better-parent) and mean
repair latency, OpenFlow packet-ins/flow-mods and their byte totals,
timeouts, request failures and mean flow-install latency, mean radio
TX/RX/idle-sleep times, radio-on duty cycle, and mean energy in mJ.
Existing metrics keep their names; note that in this mode
`mean_tx_packets` counts frames (including fragments and retries) and
energy is datasheet radio energy, so absolute values are not comparable
with v1/v2 rows. That incomparability is the point of the layer, and it
is why the flag must be recorded.

## 3. Parameter sources

Standard or datasheet values are defaults. Modelling choices are
labelled as such in `fastsim/protocol.py` and are all configurable.

| Parameter | Default | Source |
|---|---|---|
| PHY overhead, PSDU max, MAC header, FCS, ACK size | 6 B, 127 B, 9 B short / 21 B extended, 2 B, 11 B on air | IEEE 802.15.4 frame format (2.4 GHz O-QPSK) |
| Symbol, unit backoff, CCA, turnaround, SIFS/LIFS, ACK wait | 16 us, 20, 8, 12, 12/40, 54 symbols | IEEE 802.15.4 constants |
| macMinBE / macMaxBE / macMaxCSMABackoffs / aMaxFrameRetries | 3 / 5 / 4 / 3 | IEEE 802.15.4 defaults |
| FRAG1 / FRAGN headers, 8-byte fragment rule, reassembly timer | 4 B / 5 B, yes, 60 s | RFC 4944 |
| IPHC/NHC compressed header | 7 B typical (mode-dependent) | RFC 6282; exact size depends on context and address elision |
| DIO redundancy k, MinHopRankIncrease, infinite rank | 10, 256, 0xFFFF | RFC 6550 |
| Trickle timer behaviour | transmit in [I/2, I), suppression, doubling | RFC 6206, RFC 6550 |
| DIO Imin / doublings | 2^12 ms, 8 (deployment choice) | RFC 6550 defaults are 2^3 ms and 20; deployments such as Contiki/RIOT override Imin upward. Both are one config change away and the RFC default is in the sensitivity sweep |
| DIO/DIS/DAO/DAO-ACK sizes | 64 / 16 / 44 / 12 B | Estimates including typical options (modelling choice; option sets vary) |
| OpenFlow header, packet-in fixed, flow-mod fixed, miss_send_len | 8 B, 24 B, 48 B, 128 B | OpenFlow 1.3 specification structures |
| OF match / instruction bytes | 32 B / 24 B | Modelling choice (OXM match content varies) |
| RX/idle, TX at 0 dBm, sleep currents; sensitivity | 18.8 mA, 17.4 mA, 0.426 mA; -95 dBm | TI CC2420 datasheet SWRS041, typical values. TX current interpolates the datasheet table (-25 to 0 dBm) |
| Duty cycling mechanism, 8 Hz check | ContikiMAC style | Dunkels, ContikiMAC, SICS T2011:13; 4/8/16 Hz are the common check rates |
| Path-loss reference / exponent, shadowing sigma | 40.05 dB at 1 m, 2.0, 0 dB | Modelling choice. 40.05 dB is free-space loss at 1 m, 2.4 GHz |
| CCA threshold, capture SINR, noise floor | -77 dBm, 3 dB, -100 dBm | Modelling choices; sensitivity-swept because results depend on them |
| Controller link, one-way delay, processing | 100 Mbit/s, 1 ms, 0.5 ms | Modelling choices for a wired sink-controller link |
| Channel-check duration, RX wake window, repair window/cooldown, parent-failure threshold | 0.5 ms, 20 ms, 0.5 s / 60 s, 3 | Modelling choices |
| Supply voltage for mJ conversion | 3.0 V | Modelling choice inside the CC2420 2.1-3.6 V range. Charge in mC does not depend on it |

Reference pages consulted for the constants above include the IEEE
802.15.4 CSMA/CA parameter summary at
https://www.prismmodelchecker.org/casestudies/zigbee/ , the CC2420
datasheet at https://www.mouser.it/datasheet/2/405/1/cc2420-3374387.pdf ,
the 802.15.4 frame format at
https://docs.nordicsemi.com/r/bundle/ps_nrf52840/page/radio.html , RPL
constants in RFC 6550 Section 17 (summarised at
https://datatracker.ietf.org/meeting/84/agenda/roll-drafts.pdf ), and
ContikiMAC channel-check rates at
https://github.com/contiki-os/contiki/wiki/RDC-Phase-optimization .
RFC 4944, RFC 6206, RFC 6282 and RFC 6550 are cited by number; the
OpenFlow structures are from the ONF OpenFlow 1.3 specification.

## 4. Validation

`tests/test_protocol_fidelity.py`, 23 deterministic seeded tests, all
passing (manual runner, since pytest is not installed in this VM; the
tests are plain pytest-style functions). They cover: exact v1/v2
preservation with the layer off; pf determinism under the same seed;
frame-plan header arithmetic for short/extended addressing and security
overhead; RFC 4944 fragmentation rules (header sizes, 8-byte multiples,
offset units, PSDU limit, explicit oversize drop); compression-mode wire
sizes; airtime; CSMA backoff bounds, quantisation and determinism;
capture/sensitivity/SINR-sum decisions; hidden-terminal contention with
CCA-busy, collisions, retries and recovery; ACK retry exhaustion under
100 percent injected link loss; more retries helping under partial loss;
duty cycling trading delay for energy; CC2420 current table and
radio-state time partitioning; Trickle/rank parameters; DIO traffic
scaling with DIO interval and vanishing with RPL off; parent repair
after parent death via DIS/DIO to the correct alternate parent, and its
suppression when `auto_recompute_on_fault=False`; OpenFlow byte counts,
latency ordering, flow-miss integration and byte totals; path-loss and
fragmentation sensitivity directions; and invalid-parameter rejection.

Two bugs found by exercising the layer are worth recording because the
fixes are part of the model: control packets (DAO, OpenFlow request)
originally bypassed TTL decrement and could circulate forever in a
parent cycle, and DAO forwarding refreshed TTL at each hop. Both are
fixed with TTL enforcement, visited-path loop detection, and
descendant/sibling rank rules in parent selection. A third finding was
model behaviour, not a bug: temporary MAC-failure repair exploration
originally advertised infinite rank and cascaded children into
orphanhood; it now keeps forwarding and advertising its rank while
exploring, and only parent death poisons.

## 5. Sensitivity results

`run_protocol_sensitivity.py` runs one factor at a time around the pf
default, paired seeds 5/6/7, 25 motes, 300 s, legacy reporting, and
writes `results/protocol_sensitivity.json`. Reference rows with the
layer off (same seeds): v1 PDR 1.000, delay 2.0 ms, energy 143036 mC
total; v2 PDR 0.984, delay 19.9 ms, energy 135137 mC total. Those energy
totals are legacy accounting and are not comparable with pf rows.

Selected pf rows (means over the three seeds; energy per mote):

| Variant | PDR | Delay ms | Energy mC/mote | Collisions | Reports delivered /1350 |
|---|---|---|---|---|---|
| pf default | 0.944 | 37.7 | 186 | 2975 | 369 |
| duty cycling off | 0.990 | 7.2 | 5639 | 3131 | 215 |
| wake 4 Hz | 0.773 | 47.7 | 184 | 2348 | 550 |
| wake 16 Hz | 0.968 | 17.9 | 202 | 3414 | 214 |
| no phase lock (strobe) | 0.926 | 37.7 | 214 | 2281 | 137 |
| RPL off, legacy beacon | 0.953 | 38.6 | 209 | 2886 | 396 |
| DIO Imin 16 s | 0.955 | 37.8 | 179 | 2927 | 363 |
| DIO RFC default Imin 8 ms | 0.943 | 38.0 | 195 | 2927 | 385 |
| no header compression | 0.931 | 39.8 | 192 | 3016 | 246 |
| MAC retries 0 / 6 | 0.924 / 0.948 | 37.0 / 38.7 | 176 / 192 | 735 / 5197 | 331 / 349 |
| macMinBE 5 | 0.945 | 45.5 | 184 | 2834 | 620 |
| capture SINR 0 dB / 10 dB | 0.968 / 0.911 | 37.4 / 37.7 | 183 / 186 | 1809 / 3970 | 703 / 149 |
| path-loss exponent 3.0 / 1.6 | 0.336 / 0.963 | 11.6 / 38.3 | 191 / 173 | 1783 / 421 | 152 / 847 |
| CCA threshold -85 dBm | 0.958 | 38.2 | 176 | 529 | 855 |
| shadowing sigma 4 dB / 8 dB | 0.946 / 0.880 | 38.6 / 37.2 | 183 / 183 | 2576 / 2217 | 415 / 483 |
| v2 aggregation + pf | 0.949 | 45.4 | 175 | 999 | 450 |

Findings that matter for how results may be used:

1. Duty cycling is the dominant energy term and a first-order delay
   term. Default pf energy is 186 mC per mote per 300 s against
   5639 mC always-on (about 30x), at PDR 0.944 against 0.990 and mean
   data delay 37.7 ms against 7.2 ms. Wake rate moves all three:
   4 Hz saves almost no further energy over 8 Hz in this traffic
   regime but costs substantial PDR, because flow-install latency
   (mean 332 ms at 4 Hz, 124 ms at 8 Hz, 62 ms at 16 Hz) and per-hop
   deferral compound. Any lifetime claim from the abstract model that
   does not state a duty-cycle assumption is not supported.
2. Legacy synchronised reporting is a burst-collapse regime under a
   real MAC. All motes report in phase every 5 s; per-hop report
   transfer failure was about 53 percent in the default single-seed
   run, and only about 27 percent of reports were delivered, while
   exponentially-timed data delivered at 0.944. Changing report TTI
   after start does not de-synchronise legacy reports (phase is set at
   start; the staggered-phase variant confirms this), so the burst is a
   property of the legacy semantics, not of a policy. v2 aggregation
   composed with pf cuts collisions from 2975 to 999 and wire bytes
   roughly in half. Absolute report-delivery numbers are strongly
   parameter-sensitive (capture threshold, CCA threshold, macMinBE and
   path-loss exponent each move them by factors), so they support
   ordering and mechanism claims, not absolute PDR claims for a real
   deployment.
3. Carrier-sense and capture parameters are not details. A more
   sensitive CCA threshold (-85 dBm) cuts collisions about 5.6x and
   more than doubles report delivery; capture threshold 0 dB against
   10 dB moves report delivery from 703 to 149. Papers using this layer
   must state these values and ideally sweep them.
4. Path loss must be calibrated against topology range. At exponent
   3.0 the sensitivity range is about 68 m while the unit-disk topology
   still links motes at up to 100 m, and PDR collapses to 0.336. That
   row is a calibration warning, not a protocol result: choose
   exponent/reference and `ant_range` together.
5. RPL control traffic at deployment DIO settings is modest (217 DIO
   transmissions network-wide in 300 s at defaults, 126 at Imin 16 s,
   495 at the RFC 8 ms Imin) and is not the main cost driver; the report
   burst and duty cycling are. OpenFlow byte overhead is small
   (about 27 packet-ins and flow-mods per run at defaults, 104-byte
   flow-mods), but flow-install latency under duty cycling is not:
   it is dominated by wireless hops to and from the sink, not by the
   wired controller round trip (controller processing 10 ms and a
   1 Mbit/s controller link move mean install latency only from
   124 ms to about 146 ms and 130 ms).
6. Header compression and addressing matter through fragmentation:
   no compression raises fragmented packets from 54 to 137 and wire
   bytes from about 493 kB to 706 kB per run; extended addressing
   raises fragmented packets to 95. Retries trade wire bytes for PDR
   (0 retries: 243 kB wire, PDR 0.924; 6 retries: 703 kB, PDR 0.948),
   and most of that traffic is report-burst retransmission.

Runtime: about 0.6 s wall for the 25-mote 300 s default run, about
15 s for 100 motes at 600 s, and about 92 s for 250 motes at 600 s on
this VM. The layer is therefore routine at 25-100 motes and a
deliberate, budgeted choice at 250 motes or hour-long runs. The main
costs are per-frame channel-overlap scans and broadcast reception
evaluation per neighbour.

## 6. Limitations

- Single channel, single collision domain model with log-distance path
  loss and optional static shadowing. No fast fading, no frequency
  diversity or channel hopping (no TSCH), no external interference
  (Wi-Fi coexistence), no antenna patterns, and no capture effect from
  preamble timing beyond the SINR threshold. The CCA/capture/path-loss
  sensitivity above bounds how far absolute numbers can be trusted.
- Unslotted CSMA/CA only; no beacon-enabled superframe, no GTS, no
  802.15.4e/eTSCH scheduling. Backoff radio state is treated as sleep;
  CCA is charged at RX current.
- Duty cycling is ContikiMAC-style with phase lock by default, which is
  an optimistic bound for unicast; broadcast strobing is modelled as
  occupancy plus copy energy, without per-copy ACK gaps in the
  interference calculation. Clock drift between wake phases is not
  modelled, so phase lock never degrades.
- RPL is a faithful control-traffic and parent-repair model, not a full
  RFC 6550 stack: one DODAG, storing-mode DAO propagation, no objective
  function beyond rank and distance (no ETX/MRHOF), no downward source
  routing, no RPL security, no DTSN-triggered DAO storms, and message
  sizes are typical-option estimates. Initial parent/rank come from the
  topology, so DODAG formation from cold start is not simulated; DIO
  traffic from t=0 represents steady-state maintenance plus repair.
- 6LoWPAN fragmentation is sequential per fragment with MAC ACKs;
  fragment pipelining, reassembly buffer contention, mesh-under
  forwarding, and neighbour-discovery registration traffic are not
  modelled. Header compression size is a mode constant, not a
  field-by-field IPHC encoding.
- OpenFlow models one controller, one flow entry per node (the existing
  platform semantics), buffered packet-in with reverse-path flow-mod,
  and a wired sink-controller link. No TLS, no controller failover or
  load balancing, no table-miss variation per flow, and match/instruction
  byte counts are configurable estimates.
- Energy is radio-only at CC2420 typical currents. MCU, sensing,
  regulator losses beyond the sleep current, battery internal
  resistance and voltage droop, and temperature effects are excluded.
  The sink is mains-powered and excluded from mote energy metrics, as
  before.
- Synchronised legacy reporting has no clock drift or processing
  jitter, so burst contention is an upper bound on synchronisation
  harm. Corrected reporting semantics with per-node periods should be
  used when the research question is about reporting rate rather than
  legacy behaviour.
- No calibration against hardware or an instrumented legacy run has
  been done for this layer. It is validated for internal consistency,
  standard-parameter arithmetic, determinism, preservation of existing
  results, and sensitivity direction. Absolute PDR, delay and lifetime
  claims for a real deployment still need the instrumented validation
  already flagged in the platform REPORT.md.

## 7. Files

- `tracks/platform-fast-simulator/fastsim/protocol.py`: parameters with
  inline citations, frame/fragment planning, propagation/capture,
  Trickle and OpenFlow byte/latency functions.
- `tracks/platform-fast-simulator/fastsim/protocol_sim.py`: CSMA/CA,
  ACK/retry, duty cycling, RPL, OpenFlow and energy simulation mixin.
- `tracks/platform-fast-simulator/fastsim/config.py`: `protocol_fidelity`
  flag and `protocol` config on `SimConfig`.
- `tracks/platform-fast-simulator/fastsim/simulator.py`: guarded hooks
  only; default paths unchanged. `fastsim/__init__.py` exports
  `ProtocolConfig`.
- `tracks/platform-fast-simulator/tests/test_protocol_fidelity.py`:
  23 deterministic tests.
- `tracks/platform-fast-simulator/run_protocol_sensitivity.py` and
  `results/protocol_sensitivity.json`: sensitivity sweep and raw means.
- `tracks/platform-fast-simulator/README.md`: short usage note.
