# Audit of the original SSDWSN implementation

## 1. Scope and method

This audit examines the local SSDWSN clone at
`~/workspace/research/mp-atcnsf/ssdwsn`, snapshot `f58d5d7`
("enhanced reward function"), in the context of the follow-on programme in
`~/workspace/research/ssdwsn-program/`. The clone was not modified.

The audit is a static, source-level review of the simulator core
(`ssdwsn/main.py`, `ssdwsn/ctrl/`, `ssdwsn/data/`, `ssdwsn/openflow/`,
`ssdwsn/app/`, `ssdwsn/util/constants.py` and `ssdwsn/util/utils.py`),
together with the saved topology and result artefacts under `outputs/`.
No live simulation was run for this audit: a run requires root-level
`mac802154_hwsim`/`wpan` interface creation, a separately running
visualiser, one operating-system process per node, and real-time
execution (the controller waits 300 s before starting a learning agent,
and the nominal simulation time is 3600 s). Several modules also have
import-time side effects, so import alone is not a safe unit test.
Findings below are therefore stated as properties of the code paths,
with file and function references, and are graded by their effect on
experimental conclusions rather than by code style.

Severity scale:

- **S1, critical:** can invalidate a headline claim (for example that a
  reporting interval was adapted, or that one controller outperformed
  another) even if the run completes without errors.
- **S2, major:** materially biases metrics, restricts the operating
  regime, or makes results difficult to reproduce or compare.
- **S3, minor:** latent defects, dead code, or robustness problems that
  matter mainly when the code is extended.

## 2. Executive verdict

SSDWSN is best understood as a real-time, host-based emulation harness
with a software-defined control layer, not as a discrete-event network
simulator and not as an implementation of the OpenFlow wire protocol.
Its distinctive and defensible element is that node-to-node traffic is
carried as UDP/IPv6 over Linux `mac802154_hwsim` 6LoWPAN interfaces,
while a controller installs SDN-WISE-style flow entries and
configuration actions through a sink gateway. That is a useful systems
artefact.

However, in its present form the implementation does not support
quantitative claims about adaptive reporting, energy saving, or the
relative merit of the bundled controllers without substantial
qualification. The most consequential reasons are:

1. The report and beacon periods are fixed at 5 s by construction; the
   learned "reporting interval" only shifts the phase of the single
   report inside each 5 s cycle (Section 6).
2. In the forecasting controllers, a drop rule for REPORT packets is
   installed and, because flow-entry expiry never actually deletes
   entries, reporting to the controller can stop permanently while a
   side channel continues to supply the controller with node state
   (Sections 6 and 9).
3. The energy model charges reception as a flat fee per packet and
   transmission in proportion to the duration of a local `sendto`
   call, while a fixed keep-alive term dominates the battery budget;
   it is a charge-accounting heuristic, not a radio energy model
   (Section 7).
4. Controller observations and headline metrics are partly supplied
   over a ZeroMQ status side channel that bypasses the wireless
   network, and delay/throughput state is averaged across nodes
   through a shared buffer (Section 9).
5. Flow matching does not evaluate the installed match windows; it
   reduces entries to a regular-expression key over source, destination
   and type, with a permanent wildcard entry that matches everything
   (Section 8).
6. The learning update is not a correct PPO update, actions are
   renormalised across nodes at every step, and two of the three
   action components are silently ignored for the baseline
   controllers, so controller comparisons are not like-for-like
   (Section 10).

None of this makes the artefact unusable. It does mean that follow-on
work should treat the original code as a reference implementation to be
validated against, and should base new quantitative claims on a
deterministic, seeded experiment layer in which reporting, energy,
metrics and actuation semantics are explicit and unit-tested.

## 3. Architecture

### 3.1 Layers and responsibilities

| Layer | Main files | Responsibility |
|---|---|---|
| Entry point and orchestration | `ssdwsn/main.py` | Connects to the visualiser over Socket.IO, receives topology and settings, creates `wpan` radios, spawns one process per controller, sink and mote through a `ProcessPoolExecutor`. |
| Visualisation and run control | `ssdwsn/util/plot/app.py`, static web assets | Socket.IO server on port 4455; relays start/stop, topology save/open, graph and statistics events. It is part of the control path, not merely a display: the simulation is started from the browser payload. |
| Controller | `ssdwsn/ctrl/controller.py` | ZeroMQ packet-in/packet-out proxies to sinks, routing-request handling, source-route and hop-by-hop rule setup, configuration packets, learning-worker launch after a fixed 300 s delay. Six controller variants share the base class. |
| Controller network view | `ssdwsn/ctrl/graph.py` | NetworkX `MultiDiGraph` of nodes and directed neighbour edges; builds the observation matrix for agents; updates edges from REPORT packets and node fields from the status side channel. |
| Control protocol | `ssdwsn/openflow/packet.py`, `entry.py`, `window.py`, `action.py`, `stat.py` | Custom binary packet, flow-entry, match-window, action and statistics encodings derived from SDN-WISE (the file headers cite the SDN-WISE Java implementation and Anadiotis et al., *Computer Networks*, 2019). |
| Data plane node | `ssdwsn/data/node.py` | `Node`, `Mote` and `Sink` processes; neighbour and flow tables; beacon, report, status, battery and socket workers; packet dispatch and forwarding. |
| Node models | `ssdwsn/data/sensor.py`, `battery.py`, `intf.py`, `prop.py`, `addr.py`, `neighbor.py` | Traffic generators, battery accounting, interface parameters and Linux interface setup, propagation/RSSI models, two-byte addresses and neighbour records. |
| Learning applications | `ssdwsn/app/agent.py`, `network.py`, `dataset.py`, `routing.py` | PPO-style adaptive traffic control (ATCP), network-state forecasting (NSFP), the joint MP-ATCNSF agent, and DQN-style RPLS, DRLIR and RLSDWSN baselines; Dijkstra routing for controller rule setup. |
| Shared constants and helpers | `ssdwsn/util/constants.py`, `utils.py` | Packet layout, timers, energy constants, ports, bit manipulation and address helpers. `Constants` is a mutable class-level namespace; run settings overwrite its fields in `main.begin`. |

### 3.2 Communication channels

There are four distinct channels, and keeping them separate is essential
when interpreting results:

1. **Node-to-node wireless path.** UDP over IPv6 on per-node
   `6lowpan-<node-id>` interfaces (`Node.socketWorker`,
   `Node.txHandler`). This is the only path that traverses the
   emulated IEEE 802.15.4 medium.
2. **Sink-to-controller path.** ZeroMQ publish/subscribe over TCP on
   localhost, with `IN` (packet-in) and `OUT` (packet-out) topic
   prefixes (`Sink.controllerTx`, `Sink.packetOutWorker`,
   `Controller.packetInWorker`, `Controller.sendNetworkPacket`). No
   delay, loss or energy cost is modelled on this path, apart from a
   fixed 25 ms sleep after each packet-out.
3. **Status side channel.** Every active node publishes a JSON status
   record over ZeroMQ every 2 s (`Node.statusWorker`), and link/node
   colour and per-packet performance records are appended to the same
   stream. The controller merges these into its graph
   (`Controller.nodeSTWorker`). Battery, traffic counters, reporting
   interval, position and delay/throughput therefore reach the
   controller without traversing the wireless network and without
   depending on REPORT delivery.
4. **Visualiser channel.** Socket.IO between the visualiser, the main
   process and the controller, carrying topology, settings, graph
   snapshots and aggregate statistics.

A consequence is that "controller global visibility" in this
implementation is a hybrid of in-band REPORT packets (neighbour edges,
distance, density) and out-of-band status telemetry (most scalar state
used by the agents). Experiments that claim to evaluate reporting
overhead, forecasting under reduced reporting, or control under partial
observability must account for the side channel, or disable it.

### 3.3 Process and concurrency model

Each mote, sink and controller runs in its own process. Inside a node,
workers are submitted to a thread pool and each worker creates its own
asyncio event loop (`Node.connect`, and the `asyncio.run` wrapper in
each worker). Shared mutable state — the flow table, neighbour table,
battery, statistics counters and the `self.stats` byte buffer — is
accessed from several threads and loops without locking. Packet
transmission is dispatched to an executor per packet
(`Node.txpacket`), so transmissions from one node are not serialised
through a single radio queue; each transmit thread additionally runs a
shell command (`ip addr show ...`) and a `netifaces` lookup for every
packet and every neighbour copy. Timing and loss therefore depend on
host CPU load, process scheduling and logging volume (loggers are set
to DEBUG) as well as on the modelled network. This is the single
largest obstacle to reproducibility and to scaling studies: at 250
nodes the harness needs 250 processes, 250 `wpan` radios and 250
6LoWPAN interfaces on one host, and any slowdown is indistinguishable
in the metrics from network congestion.

## 4. Protocol reality: wpan, 6LoWPAN and "OpenFlow"

### 4.1 What is genuinely IEEE 802.15.4 / 6LoWPAN

The radio path is real Linux networking, not a reimplementation:

- `main.begin` loads the `mac802154_hwsim` kernel module and creates
  one virtual radio per node with `wpan-hwsim add`.
- `SixLowPan.config` in `ssdwsn/data/intf.py` sets PAN ID `0xbeef`,
  sets page-0 channel 26 (2.48 GHz), creates a `lowpan` interface
  named `6lowpan-<node-id>` on the `wpan` device, and brings both
  interfaces up.
- Nodes exchange UDP datagrams over IPv6 (`AF_INET6`, `SOCK_DGRAM`)
  addressed to the neighbour interface's IPv6 address and the
  neighbour's UDP port (base port 6660 plus node sequence). The kernel
  therefore performs 6LoWPAN header compression and, when needed,
  fragmentation, and the `mac802154` stack performs its default
  medium-access behaviour for unicast frames.

That is a meaningful property: header compression, fragmentation,
link-layer acknowledgement and retransmission behaviour are whatever
the host kernel implements, rather than a simplified model.

### 4.2 What is not modelled or not configured

Several qualifications follow from the code (S2):

- **No network-namespace isolation in practice.** `SixLowPan.config`
  moves the PHY to the node process's namespace
  (`iwpan phy ... set netns <pid>`), but all node processes are forked
  from the same host namespace, so the move is effectively a no-op and
  every `6lowpan-*` interface remains visible to every process. The
  transmit path relies on this: it looks up the *neighbour's*
  interface address by name in its own namespace
  (`ni.ifaddresses('6lowpan-' + neighbour_id)`). The design therefore
  assumes a single shared host network, not isolated node stacks.
- **No explicit address, route or device binding.** The active
  configuration path does not assign the generated IPv6 address
  (`self.ip6`), does not set the 802.15.4 short address, does not set
  transmit power, and does not bind the UDP socket to the node's
  device (the `SO_BINDTODEVICE` call is commented out). Operation
  depends on kernel link-local addressing and default interface
  selection.
- **Broadcast is emulated as replicated unicast.** When a packet's
  destination or next hop is the broadcast address, `Node.txHandler`
  iterates the precomputed neighbour table and sends a separate UDP
  unicast copy to each neighbour. There is no link-layer broadcast,
  no overhearing by non-neighbours, and each copy is independently
  acknowledged at the link layer. Beacon and discovery overhead in
  this harness is therefore unicast-replication overhead, which grows
  linearly with degree in a way true broadcast would not.
- **Neighbourhood is an oracle, not a radio outcome.** The neighbour
  table is initialised from the saved topology file: every node reads
  all positions, computes distances, and admits neighbours within the
  100 m unit-disk range (`Node.initNeighborTable`). Transmission is
  only attempted to table entries, and reception RSSI/distance are
  taken from the table, not measured. A packet from a sender absent
  from the table is assigned maximum RSSI (255) and default range
  (`Node.rxPacket`), so unknown senders look like perfect links.
- **One PAN, one channel, no duty cycling.** All radios share PAN
  `0xbeef` and channel 26. There is no channel hopping, no TSCH or
  low-power listening, no CCA threshold configuration in the active
  path, no transmit-power control, and no interference model beyond
  whatever contention `mac802154_hwsim` produces among the replicated
  unicasts. The propagation models in `ssdwsn/data/prop.py` affect
  only the RSSI values written into neighbour tables and reports;
  they do not attenuate, delay or drop actual frames.
- **Artificial delay is added in software.** Before sending, the
  transmit thread sleeps for propagation time (distance / 10^8) and
  transmission time (packet length in kbit / 250 kbit/s), i.e. about
  4.06 ms for a 127-byte packet. Because each packet runs in its own
  executor thread, these sleeps overlap; they do not serialise access
  to a shared channel. Queueing delay is thus a mixture of thread-pool
  scheduling, shell-command latency and kernel behaviour.

### 4.3 The control protocol is SDN-WISE-like, not OpenFlow

The `openflow` package implements a custom, SDN-WISE-derived protocol.
It borrows OpenFlow concepts — flow entries, match windows, actions,
packet-in/packet-out, a controller with a global view — but none of
the OpenFlow wire format, handshake, feature negotiation, multipart
messages, group/meter tables or error handling. Papers and
documentation should describe it as an SDN-WISE-style or OpenFlow-like
control protocol, not as OpenFlow.

### 4.4 Packet formats

All control and data packets share an 18-byte header
(`ssdwsn/util/constants.py`, `Packet` in `ssdwsn/openflow/packet.py`):

| Offset | Field | Size | Notes |
|---:|---|---:|---|
| 0 | net / ack flag | 1 | Low 7 bits are the subnet id; the top bit is reused as a beacon "acked" flag. |
| 1 | length | 1 | Total packet length in bytes, maximum 127. |
| 2 | destination | 2 | Two-byte node address; `255.255` is broadcast. |
| 4 | source | 2 | Two-byte node address. |
| 6 | type | 1 | 0 DATA, 1 BEACON, 2 REPORT, 3 REQUEST, 4 RESPONSE, 5 OPEN_PATH, 6 CONFIG, 7 REG_PROXY, 8 AGGR. |
| 7 | TTL | 1 | Hop count, initialised to 100, decremented on each transmission. |
| 8 | next hop | 2 | Forwarding next hop, rewritten per hop. |
| 10 | previous hop | 2 | Rewritten by each transmitter. |
| 12 | timestamp | 6 | Origin wall-clock time: 4-byte seconds plus 2-byte ten-thousandths. Reset by the originator at transmit time and adjusted for residence time at intermediate nodes. |
| 18 | payload | up to 109 | Type-specific, below. |

The maximum packet size is 127 bytes (18 + 109), matching the IEEE
802.15.4 maximum PSDU. However, the packet is carried as a UDP payload,
so IPv6/UDP/6LoWPAN headers are added on top; a maximum-size SSDWSN
packet cannot fit in a single 802.15.4 frame and will be fragmented by
the kernel. The format does not budget for stack overhead, and the
software transmission-time sleep is computed from the SSDWSN packet
length alone.

Payload formats:

- **DATA:** opaque sensor payload. The temperature sensor emits short
  ASCII readings with a sequence suffix; there is no application
  sequence number, acknowledgement or retransmission at this layer.
- **BEACON (12 bytes):** distance-to-sink (1), battery (4), position
  x/y (2 + 2; z is written over the following info byte and then
  overwritten by the interface/sensor type setters), packed
  sensor/interface type (1), port offset (2).
- **REPORT (13 bytes + neighbours):** the beacon fields plus a
  neighbour count (1) and 3 bytes per neighbour (address 2, RSSI 1).
  `MAX_NEIG` is computed as
  `round((109 - (18 + 13)) / 3) = 26`, double-counting the header, so
  the largest report is 109 bytes rather than 127. More importantly,
  if a node has more than 26 neighbours, `setNeighborsSize` refuses
  the size and leaves the count at zero, and every neighbour entry is
  then rejected: **a dense node reports no neighbours at all**, and
  the controller deletes its outgoing edges on receipt (S1, see
  Section 8).
- **REQUEST:** id (1), part (1), total (1), then a fragment of the
  unknown packet that triggered the request. Fragment capacity is
  computed as `109 - (18 + 3) = 88` bytes, again double-counting the
  header.
- **RESPONSE:** one encoded flow entry.
- **OPEN_PATH:** window count (1), optional match windows (5 bytes
  each), then a source route of two-byte addresses. The window
  decoding loop is off by one (`range(n - 1)` with a mutated index),
  so installed windows from an OPEN_PATH packet are unreliable; in
  practice the controller sends OPEN_PATH with zero windows.
- **CONFIG:** path length (1), source-route path (2 bytes per hop),
  configuration id with a write flag in the top bit (1), then
  parameters. Configuration properties are RESET, DIST, MY_ADDRESS,
  IS_AGGR, GET_RULE, REM_RULE, ADD_RULE and DRL_ACTION.
- **REG_PROXY (22 bytes):** datapath id (8 ASCII bytes), MAC (6),
  port (2), controller IPv4 address (4) and port (2). Sent by each
  sink every 5 s over the ZeroMQ channel; the controller records sink
  ids but does not use the remaining fields.
- **AGGR:** aggregation type (1) followed by concatenated
  delta-encoded report payloads. Each delta record is a length byte,
  source address (2), timestamp (6), and tag/value pairs for changed
  fields, with a neighbour-diff section. The controller reconstructs
  full reports, filling unchanged fields from its existing graph —
  so aggregated reporting is stateful and loss of a delta silently
  leaves stale values in the controller view.

The DRL_ACTION configuration payload used by the learning agents is a
tagged sequence: `[1, is-aggregator] [2, next-hop (2 bytes)]
[3, reporting interval (2 bytes)] [5, drop-report idle time]`. Tag 4
(data interval) is defined in the constants but never used; the data
generation rate is not actuated by any controller.

Flow entries (`Entry`) encode as: window count (1), windows (5 bytes
each: a bit-packed operator/operand-type/size byte plus two 16-bit
operands), then length-prefixed actions, then a 12-byte statistics
block (installation time 4, idle timeout 1, packet counter 4, byte
counter 4). Actions are NULL, FORWARD_U, FORWARD_B, DROP, ASK, SET
and MATCH. Two encoding defects matter (S2): entry decoding passes
`entry[i:-1]` to `Stat`, dropping the last statistics byte, so a
decoded entry always has its idle timeout reset to the default and
its counters zeroed — a transmitted "permanent" or custom idle value
does not survive the wire; and `Packet.setPayload` assigns to the
slice `data[18:len(payload)]` instead of `data[18:18+len(payload)]`,
which resizes the internal buffer on every parse. The first
`length` bytes remain correct, so packets still work, but the
internal invariant (a 127-byte buffer) is broken and `toIntArray`
returns more than a packet's worth of bytes. Packet validation is
also nominal: `isssdwsnPacket` tests the network id of the freshly
zeroed buffer before parsing, so it is always true for received data;
there is no magic number, version, checksum or authentication, and
any UDP datagram of 18–127 bytes arriving on a node port is parsed as
an SSDWSN packet.

## 5. Traffic generation

Only the temperature sensor is usable as shipped. It generates a
reading from a normal distribution around a per-node random mean and
sleeps for an exponential interval with mean 10 s
(`Temperature.run`); the comment claiming a 5 s mean is wrong.
`Sensor.__init__` reseeds the global random generator from wall-clock
time for every node, so traffic is not reproducible from the
configured random seed. The other sensor classes are broken or
incomplete: `Humidity`, `Pressure`, `SwitchOnOff`, `Sound`, `Camera`
and `MythingsIoT` call the base constructor without the required node
argument, `Sound.run` references an undefined index and a non-existent
sample path, and `Camera` can generate payloads far larger than the
109-byte maximum, which `DataPacket` then silently truncates by
refusing the payload. The sensing queue holds 100 items; on overflow
the sample is dropped with a log warning. Data packets are addressed
to the sink and forwarded by flow-table lookup; there is no
end-to-end reliability, congestion control or duplicate suppression.

## 6. Reporting and beaconing: the fixed 5-second cycle

This is the most important finding for interpreting published and
future results (S1).

`Node.reportWorker` executes, after an initial 30 s delay:

```text
sleep(rptti)
send one REPORT
sleep(MAX_RP_TTI - rptti)
```

with `MAX_RP_TTI = 5000` ms. The period between reports is therefore
`rptti + (5000 - rptti) = 5000` ms for every value of `rptti`. The
learned reporting-interval action, mapped by the agents into
1500–5000 ms, does not change the reporting rate, the number of report
packets, or their energy cost. It only shifts the phase of the single
report within each 5 s cycle. The same construction in
`Node.beaconWorker` makes the beacon period exactly `MAX_BE_TTI =
5000` ms regardless of `betti`, and no controller actuates `betti` at
all.

Three secondary effects follow:

- When a new `rptti` is applied mid-cycle, the in-progress sleep keeps
  the old value and the complementary sleep uses the new one, so one
  transitional cycle can be shorter or longer than 5 s. Thereafter the
  period is again exactly 5 s. Any measured difference between
  controllers that is attributed to reporting-rate adaptation is, in
  this code, a phase/collision effect plus noise.
- On receipt of a DRL_ACTION, the node sets
  `rptti = elapsed_since_packet_timestamp + commanded_value`, wrapping
  once if it exceeds 5000 ms (`Node.execWriteConfig`). The stored and
  reported `rptti` therefore includes configuration delivery delay and
  is not the commanded interval; the `rptti` series in the results is
  a phase variable contaminated by control-path latency.
- The MP-ATCNSF and NSFP agents additionally install a DROP entry for
  the node's own REPORT packets with an idle timeout equal to the
  observation window (15 s), intending to suppress reporting while
  forecasting. Flow-entry expiry is broken (Section 8): expired
  entries are never deleted, and matching an entry restores its idle
  timeout. The drop rule can therefore suppress REPORT delivery to
  the controller indefinitely after the first forecasting step, while
  the status side channel continues to update battery, counters and
  metrics. Controller state then looks fresh in exactly the
  configuration that is supposed to demonstrate forecasting under
  suppressed reporting.

Correct descriptions of the original system should say that nodes
report once per 5 s cycle with an adjustable phase, and that beaconing
is fixed at 5 s. Claims about adaptive reporting intervals, reporting
overhead reduction, or energy saved by reporting less often are not
supported by this code.

## 7. Energy model

Battery state is a single integer charge level in millicoulombs
(`ssdwsn/data/battery.py`, constants in `ssdwsn/util/constants.py`).
Motes start at the topology value (5,000,000 mC in the saved
topologies); sinks use a `Chargable` battery whose drain methods are
no-ops, so sink energy is infinite. The model is:

- **Keep-alive:** `8 mC/s` of wall-clock time, charged every 2 s by
  `checkBatteryWorker`. This dominates the budget: over a 3600 s run
  it consumes 28,800 mC, about 0.58% of the initial charge, and alone
  implies a lifetime of about 625,000 s (174 hours). No node can die
  in a one-hour run through keep-alive drain.
- **Reception:** a flat `19.7 mC` per received datagram.
  `Battery.receivedRadio(t)` ignores its duration argument (the
  duration-proportional line is commented out), and the caller passes
  the time spent blocked waiting for a packet, which would in any case
  be idle-listening time rather than reception airtime. One received
  packet costs as much as about 2.5 s of keep-alive, regardless of
  packet size. Because broadcast is replicated unicast, every
  neighbour copy is charged; non-neighbours are charged nothing, so
  there is no overhearing cost.
- **Transmission:** `17.4 mC/s` multiplied by the measured duration of
  the local `sendto` call only. The software airtime sleep (about
  4 ms for a full packet) happens *before* the timed section and is
  not charged. Transmission cost is therefore proportional to host
  system-call latency, typically orders of magnitude below the
  0.07 mC that 4.06 ms at 17.4 mA would imply, and it varies with host
  load.
- **Not modelled:** idle listening as a distinct state, sleep and
  duty cycling, sensing, processing, aggregation computation,
  controller/sink energy, voltage conversion (the constants discuss
  joules at length, but the code accounts charge only), battery
  non-linearity, self-discharge and energy harvesting. The
  `KEEP_SLEEP` constant is unused.

Two further defects matter. First, when the battery reaches zero,
`checkBatteryWorker` marks the node inactive and exits, but the
socket worker keeps receiving and forwarding packets; a dead node
remains a router. Second, the controller infers whether a graph node
is a sink from `batt == MAX_LEVEL` (9,000,000), so the saved
200-node topology, whose sink battery is 50,000,000, misclassifies
the sink as a mote in agent observations, and any mote starting at
exactly 9,000,000 would be excluded as a sink.

In short, the energy numbers are a relative accounting heuristic in
which reception count and elapsed time dominate and transmission is
nearly free. They can support within-harness comparisons of packet
counts, but not lifetime, energy-efficiency or reporting-overhead
claims in physical units.

## 8. Routing and controller behaviour

### 8.1 Discovery and the default route

A mote starts inactive with sink distance 101. The sink beacons every
5 s; a mote that hears a beacon advertising a smaller distance adopts
the sender as next hop toward the sink, becomes active, and rebroadcasts
in its own beacon cycle to neighbours that are further from the sink.
Every received non-acked beacon also triggers an immediate acked
beacon reply, so beacon traffic is roughly doubled. Distance only
improves monotonically except for a narrow update when the current
next hop advertises a changed distance; there is no route expiry,
loop detection beyond TTL, or recovery if the next hop dies — and, as
noted, dead nodes keep forwarding anyway.

The initial flow entry installed at start-up has **no match windows**
and a FORWARD_U action to the current next hop. Its wildcard key is
`.*`, which matches every packet. Consequently the packet-in fallback
in `Node.runFlowMatch` — wrap the unknown packet in a REQUEST to the
controller — is unreachable while the initial entry exists, and
packets for any destination, not only the sink, are forwarded toward
the sink. The reactive OpenFlow-style loop (unknown flow, packet-in,
rule installation) is therefore largely decorative in the default
configuration; forwarding is gradient routing toward the sink,
overridden per-source by agent-installed next-hop rules.

### 8.2 Flow matching does not evaluate windows

`Node.runFlowMatch` never calls `matchRule`/`matchWindow`. It builds
an event string `src:<src>dst:<dst>typ:<type>` and selects entries
whose key, derived from the entry's windows by
`Entry.getEntryWCKey`, matches as a regular expression; the longest
key wins. Consequences (S1/S2):

- Windows over any field other than source, destination and type, and
  windows with operators other than equality, are silently ignored.
  The SET and MATCH actions and the status register are effectively
  dead code; SET additionally calls an undefined `doOperation`.
- Key construction collapses consecutive wildcards, and regex matching
  is unanchored at the end, so a rule for source 1 also matches source
  12, 123, and so on.
- Priority is key length, not installation order or specificity in
  general; two entries with the same key cannot coexist because
  insertion overwrites by key, and the duplicate check
  (`searchRule`) is unreachable because the key is never empty.
- The table holds at most 50 entries for motes; on overflow the
  logging statement references `self.id` on the `FlowTable` object,
  which does not exist, raising an exception inside rule insertion.

### 8.3 Entry expiry is broken

`Node.remvExpiredEnties` decrements idle timeouts but, for expired
entries, executes `del value` — deleting the local variable, not the
flow-table entry. Entries therefore never expire. Combined with the
statistics truncation on decode (Section 4.4) and idle restoration on
every match, idle-timeout semantics are absent: the REPORT drop rule
of Section 6, clustering rules with a 20 s idle value, and any other
temporary rule persist for the life of the process. This also means
flow-table occupancy only grows.

### 8.4 Controller routing computations

Two different shortest-path computations coexist:

- For routing requests, `srRulesSetup`/`h2hRuleSetup` use the custom
  `Dijkstra` in `ssdwsn/app/routing.py` over edge `weight`. The weight
  defined in `Graph.addEdge` is a quality score in which **higher is
  better** (RSSI ratio, delay headroom, throughput ratio, distance
  headroom, averaged), but Dijkstra minimises the sum, so it prefers
  worse links, subject to hop count. Weights are computed once, when
  an edge is first added, from the target node's then-current delay,
  throughput and distance, and are never updated
  (`updateEdgeWeight` is never called), so routing uses stale,
  inverted costs. `getRoute` also stores `p.reverse()` — that is,
  `None` — in its cache and returns the route in reverse order;
  callers happen to reverse it again, which masks the defect but
  makes the API treacherous.
- For agent actions, each agent instead calls NetworkX
  `shortest_path` (unweighted hop count) from node to sink to build
  the CONFIG source route. If no path exists in the directed graph,
  NetworkX raises and, in most agents, the learning worker dies; only
  MP-ATCNSF catches the exception, and then returns possibly
  unassigned variables.

Controller graph maintenance has further gaps: `checkConsistency`,
which would remove stale nodes, is commented out in `updateMap` and
references a non-existent constant `ct.REP_IDLE` (the constant is
`RP_IDLE`), so dead or silent nodes and their edges remain in the
view forever, except that a report with zero neighbours (the dense
node case of Section 4.4) deletes that node's outgoing edges.
`updateMap` assumes the reporting node already exists in the graph
and raises otherwise, which would kill the packet-in worker, as that
worker has no exception handling. Aggregation reconstruction in
`Controller.getAggrPackets` has index-arithmetic defects, including
constructing an address from the sum of two payload bytes, and the
node-side aggregation path can raise on delta encoding when distance
or info fields change (`payload += int`), when a single cached
payload is passed where a list is expected, and it withholds cached
deltas until a size threshold is crossed with no timer flush, so
aggregated reports can be delayed indefinitely. Aggregation should be
treated as unvalidated.

## 9. Metrics, state and reward validity

The metrics logged to TensorBoard (`Episode/D`, `T`, `E`, `DP`, `TX`,
`RX`, `RT`, `EC` and variants) derive from the controller graph, which
is fed by the side channel and by in-band reports. Specific validity
problems (S1/S2):

- **Delay is truncated by construction.** `Node.rxPacket` drops any
  packet whose age exceeds `MAX_DELAY` (200 ms by default) at every
  hop, for every packet type, including REPORT and CONFIG. Reported
  delay is therefore the mean of a distribution censored at 200 ms,
  and control packets that arrive late are discarded rather than
  delivered late. Delay itself is computed from the origin timestamp
  with residence-time adjustments in `txHandler`; the timestamp is
  reset by the originator on each transmission attempt.
- **Throughput is per-packet, not goodput.** At the sink, each DATA
  packet contributes `packet_kbit / delay_seconds`, and the
  controller averages the last five such values in a buffer keyed
  only by metric name, shared across all source nodes
  (`Controller.nodeSTWorker` `perf_buffer`). The value written into a
  node's graph record is thus a mixture of other nodes' recent
  packets. The same applies to delay. There is no delivery-ratio,
  goodput, or per-flow accounting; sink packet-in/packet-out counters
  mix DATA, REPORT, REQUEST and REG_PROXY traffic.
- **Counters are cumulative and rates are misdefined.**
  `Node.updateStats` never updates the reference timestamp, so each
  `rate` is a cumulative count divided by time since start. Agents
  mostly consume cumulative `*_val` counters, which grow without
  bound and encode elapsed time as much as behaviour. Status records
  reset the per-interval `*_val_ts` fields every 2 s, but the graph
  merge averages some fields through a one-element buffer and writes
  others directly, so fields have inconsistent smoothing.
- **Reward.** The ATCP/MP-ATCNSF reward combines normalised
  throughput, a constant, normalised delay, energy-consumption rate
  derived from battery differences over the step, and the variance of
  that rate across nodes. Given the energy model, the energy term is
  dominated by keep-alive (common to all controllers) and reception
  counts; given the shared performance buffer, the throughput and
  delay terms are not attributable to the node whose action is being
  rewarded. The forecasting reward compares the prediction with the
  midpoint of the previous and next observations rather than with a
  future actual at a stated horizon, which is an interpolation target
  and leaks next-step information into the definition of success.

## 10. Learning agents

All six agents share the same interaction pattern: observe the graph
state matrix (one row per active non-sink node, 23 features plus a
raw epoch timestamp), emit one action row per node, translate actions
into DRL_ACTION configuration packets sent sequentially to every node
(each packet-out sleeps 25 ms, so actuation of 250 nodes takes over
6 s before wireless delivery), wait 15 s (ATCP and baselines) or
observe for 15 s plus a 15 s reset (NSFP/MP-ATCNSF), then compute
reward. Episodes never terminate (`done` is always false), training
runs for `max_epochs=-1`, and the configured simulation time is never
enforced anywhere in the code. There is no evaluation mode, no held-out
topology, and no checkpointing of the best policy in the active path.

Defects that affect conclusions (S1):

- **Action renormalisation.** Every step applies
  `MinMaxScaler((0,1)).fit_transform(action)` across nodes, per action
  dimension. The executed action is therefore a relative ranking: the
  minimum node always receives 0 and the maximum always 1, identical
  actions collapse to 0, and a single node's action is always 0. The
  buffer stores the pre-scaler action, so the learner is credited for
  actions that were not executed.
- **Next-hop encoding.** The action is interpreted as an angle in
  `[0, pi]`, while neighbour bearings are normalised to `[0, 2pi)`;
  half the compass is unreachable or systematically biased. Only
  neighbours with strictly smaller sink distance are eligible. In the
  RPLS/DRLIR/RLSDWSN step functions the best-angle variable is never
  updated inside the loop, so the *last* eligible neighbour wins
  regardless of angle.
- **Baseline actuation is gated.** In `Node.execWriteConfig`, the
  aggregator flag and reporting interval are applied only when the
  controller type is ATCP or MP-ATCNSF. For RPLS, DRLIR and RLSDWSN
  those action components are silently discarded; only the next-hop
  rule is installed. Baseline comparisons therefore confound algorithm
  with actuation rights.
- **PPO update.** The policy network samples a fresh action when
  `training_step` recomputes `log_prob`; the ratio is between
  log-probabilities of two different sampled actions, not the
  probability of the executed action under new and old policies. The
  log-probability also includes a tanh-squashing correction although
  the action is not tanh-squashed, and the action scale is fixed at
  approximately 1. Entropy coefficients are configured but unused.
  This is a PPO-shaped update, not PPO.
- **Forecasting setup.** NSFP/MP-ATCNSF observations stack 15
  one-second snapshots of all nodes into one matrix; attention is
  applied across node-time rows without positional encoding (it is
  commented out). Predictions are formed by scaling the current
  observation by the action, so the forecaster can only express
  multiplicative adjustments of the latest values, and the reward
  target is the midpoint construction noted in Section 9.
- **Import fragility.** `agent.py` imports `from app.utilts import
  polyak_average`, which only resolves if the inner `ssdwsn/`
  directory is on the path; importing the package in the normal way
  fails. Module import also seeds everything, clears the CUDA cache
  and selects a device.

## 11. Reproducibility and testability

- **Seeds.** `seed_everything(33)` runs at agent import, but sensor
  traffic is reseeded from wall-clock time per node, log-normal
  shadowing uses unseeded `gauss`, topology generation in the
  visualiser is not seeded in any artefact, and the configured
  `randomseed` setting is stored in `Constants` and never used to
  seed anything. DataLoader worker count equals the host CPU count,
  and GPU execution is selected automatically. Two runs of the same
  topology will differ in traffic, timing, loss and learning.
- **Run definition.** A run is defined by a browser payload
  (topology, controller type, sensor types, propagation model,
  settings). Saved topology files contain nodes only; the settings,
  controller choice and software version are not saved with the
  TensorBoard CSV exports under `outputs/results/`, so those results
  cannot be regenerated from the artefacts alone. The nominal
  simulation time, beacon/report settings and idle timeout are
  accepted from the visualiser but, as shown above, several have no
  effect on behaviour.
- **Timing races.** Fixed sleeps structure the run: nodes wait 20 s
  after interface setup before starting workers, reporting and
  sensing start after 30 s, sinks re-register every 5 s, and the
  controller starts learning after 300 s regardless of whether
  discovery has converged. On a loaded host these phases overlap
  differently, changing the effective experiment.
- **Dependencies and installation.** `requirements.txt` is a full
  environment freeze of about 160 packages including CUDA wheels,
  `setup.py` declares a console entry point `app:main` that does not
  exist, `install.sh` uses `sudo`, `chmod -R 777`, kills processes on
  the simulator ports, and deletes logs on run. The code uses
  `distutils` and `asyncore`, removed from current Python versions,
  and the licence metadata is inconsistent (`LICENSE` is GPL-3.0
  text; `CITATION.cff` declares AGPL-3.0-or-later; source headers say
  GPL-3.0-or-later).
- **Tests.** There is no test suite. `ssdwsn/test.py` is a scratch
  file of commented experiments. Nothing exercises packet
  round-tripping, entry encoding, flow matching, expiry, reporting
  period, energy accounting or routing, which is how the defects in
  Sections 6–10 persisted. The architecture resists unit testing:
  global mutable constants, import-time side effects, direct shell
  and kernel manipulation in interface setup, wall-clock sleeps in
  workers, and no clock, transport or radio abstraction to substitute
  in tests.

## 12. What the implementation can and cannot support

| Claim | Supported? | Basis |
|---|---|---|
| A software-defined control layer can install forwarding and configuration state in emulated 6LoWPAN nodes through a sink gateway. | Yes, as a systems demonstration. | Real `mac802154_hwsim` data path; CONFIG/OPEN_PATH/RESPONSE handling in `node.py` and `controller.py`. |
| Nodes report topology state to the controller and the controller maintains a graph view. | Yes, with the side-channel qualification. | REPORT handling and `Graph.updateMap`; scalar state largely via ZeroMQ status. |
| Reporting interval is adaptively controlled to save energy or overhead. | No. | Period fixed at 5 s; only phase changes (Section 6). |
| Forecasting suppresses reporting while preserving controller accuracy. | No, not as coded. | Drop rule plus broken expiry plus side-channel state (Sections 6, 9). |
| Energy consumption and lifetime comparisons in physical units. | No. | Charge heuristic; reception flat fee; transmission charged on `sendto` duration; keep-alive dominates (Section 7). |
| Controller A outperforms controller B (ATCP/MP-ATCNSF vs RPLS/DRLIR/RLSDWSN). | Not like-for-like. | Baseline actuation gating, action renormalisation, invalid PPO ratio, shared metric buffers (Sections 9, 10). |
| Routing is quality-aware shortest path. | No. | Inverted, stale Dijkstra weights for requests; hop-count paths for agent actions (Section 8.4). |
| Results scale to 250 nodes. | Only as host emulation. | One process and radio per node; timing depends on host load (Section 3.3). |
| The protocol is OpenFlow. | No. | SDN-WISE-derived custom encoding (Section 4.3). |

## 13. Recommendations for follow-on work

In priority order:

1. **Freeze claim language.** Describe the original system as
   fixed-period (5 s) reporting with adjustable phase, SDN-WISE-style
   control over emulated 6LoWPAN, and heuristic charge accounting.
   Re-examine any statement that depends on adaptive
   reporting, forecasting-under-suppression, or baseline superiority.
2. **Build the deterministic experiment layer first**, as already
   planned in the programme: seeded discrete-event simulation with
   explicit reporting period semantics, a radio/MAC abstraction
   (unit-disk, log-normal shadowing with seeded draws, and a
   contention model), airtime-based energy accounting with distinct
   TX/RX/idle/sleep states, and per-flow delivery, delay and goodput
   metrics. Validate it against small `mac802154_hwsim` runs of the
   original code where the two should agree (packet formats, rule
   installation, gradient formation).
3. **Fix or bypass the S1 defects before reusing code paths:**
   report/beacon period construction; flow-entry expiry deletion;
   neighbour-count overflow (truncate to 26 and flag truncation,
   rather than reporting zero); statistics truncation on entry
   decode; flow matching by window evaluation with explicit priority;
   Dijkstra weight sign and refresh; removal of the status side
   channel from the observation path, or its explicit modelling as
   oracle telemetry with cost.
4. **Repair the learning loop** if the agents are to be compared:
   execute the action that is stored, remove cross-node
   renormalisation or make it part of the declared action space,
   compute PPO ratios for the executed action, give all controllers
   identical actuation rights, define forecasting targets as future
   actuals at a stated horizon, and add a frozen-policy evaluation
   phase on held-out topologies and seeds.
5. **Add tests before refactoring:** packet and entry round-trip
   property tests, reporting-period test with a fake clock, expiry
   test, neighbour-overflow test, energy-accounting test against
   hand-computed airtime, and routing tests on graphs with known
   optima. These are cheap and would have caught most S1 findings.
6. **Make runs self-describing:** save topology, settings, controller,
   seed, software revision and host description with every result
   set; enforce simulation time; replace fixed startup sleeps with
   readiness conditions; pin a minimal dependency set; resolve the
   licence inconsistency before any new public release.

## 14. Summary of findings by severity

**S1, critical**

- Report and beacon periods fixed at 5 s; learned interval changes
  phase only (`Node.reportWorker`, `Node.beaconWorker`).
- REPORT drop rule in NSFP/MP-ATCNSF combined with non-expiring flow
  entries can permanently stop in-band reporting while side-channel
  state masks the loss (`Node.remvExpiredEnties`,
  `Node.execWriteConfig`).
- Dense nodes (>26 neighbours) report zero neighbours; controller
  deletes their edges (`ReportPacket.setNeighbors`,
  `Graph.updateMap`).
- Energy model: flat reception fee, transmission charged on
  `sendto` duration, keep-alive dominance, dead nodes keep routing
  (`Battery`, `Node.txHandler`, `Node.socketWorker`,
  `Node.checkBatteryWorker`).
- Controller state and metrics partly from an uncosted side channel;
  delay/throughput averaged across nodes through a shared buffer;
  delay censored by a 200 ms drop rule (`Controller.nodeSTWorker`,
  `Node.rxPacket`).
- Flow matching ignores match windows; permanent wildcard entry makes
  packet-in fallback unreachable (`Node.runFlowMatch`,
  `Node.initFlowTable`).
- Learning: cross-node action renormalisation, invalid PPO ratio,
  baseline actuation gating, interpolation forecasting target
  (`ssdwsn/app/agent.py`, `Node.execWriteConfig`).
- Routing weights inverted and stale; agent routes are hop-count
  (`Graph.addEdge`, `Dijkstra`, agent `step` functions).
- Aggregation path unvalidated and capable of raising or withholding
  reports indefinitely (`ReportPacket.getAggrPayload`,
  `Node.rxReport`, `Controller.getAggrPackets`).

**S2, major**

- Broadcast as replicated unicast; oracle neighbour table; unknown
  senders assigned perfect RSSI; no namespace isolation, address
  assignment, device binding or transmit-power control in the active
  6LoWPAN setup.
- 127-byte packet budget ignores UDP/IPv6/6LoWPAN overhead and
  fragmentation.
- Entry statistics truncated on decode; packet payload slice defect;
  packet validation nominal; REQUEST fragmentation/merge defects;
  OPEN_PATH window decoding off by one; CONFIG read path defects
  (`path.reverse()` result used as a list, `len()` of an integer,
  distance write using `==` instead of assignment, undefined
  `reset`/`doOperation`).
- Propagation models: ITU constructor passes an enum where a dict is
  expected; two-ray model has a misspelled parameter key and a
  dimensionally incorrect path-loss expression; log-normal shadowing
  passes variance where a standard deviation is expected; none of the
  models affects actual frame delivery.
- Sensor classes other than temperature are broken; traffic reseeded
  from wall-clock time; configured seed unused.
- Process-per-node real-time execution; per-packet shell commands;
  shared mutable state across threads and event loops; fixed startup
  sleeps; simulation time unenforced; infinite training.
- No tests, no run metadata with results, environment-freeze
  requirements, broken console entry point, licence inconsistency.

**S3, minor**

- Dead code and unused constants (data-interval action tag, sleep
  energy, several network architectures in `network.py`, alternative
  interface configurations preserved in comments).
- Misleading comments (temperature mean interval, beacon packet size
  TODO, throughput units) and naming (`TowRayGround`, `utilts`,
  `remvExpiredEnties`, `denisty`) that impede maintenance.
- Bare exception handlers that swallow configuration and aggregation
  errors, making silent non-actuation likely during long runs.
