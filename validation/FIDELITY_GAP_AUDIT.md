# Fidelity gap audit: fastsim (Track F) and swarm epoch model (Track I)

Date: 29 December 2026. Scope: `tracks/platform-fast-simulator/fastsim/`
(`simulator.py`, `config.py`, `topology.py`, `policies.py`, `faults.py`),
`tracks/F-agent-repair-benchmark/prototype/repairbench/` (`environment.py`,
`actions.py`, `runner.py`, `faults.py`), and
`tracks/I-swarm-robotics/prototype/swarm/sim.py`, audited against
IEEE 802.15.4 PHY/MAC (CSMA/CA), 6LoWPAN (RFC 4944/6282, ND RFC 6775),
RPL (RFC 6550, Trickle RFC 6206, metrics RFC 6551/6552), OpenFlow 1.3 /
SDN-WISE-style SDWSN control, and standard queueing, interference and
radio-energy modelling.

## 0. Verdict in one paragraph

fastsim is a seeded discrete-event **graph-and-counters surrogate**, not a
protocol simulator: unit-disk links, per-sender serialisation only, no
shared medium, no CSMA/CA, no ACKs, no 6LoWPAN fragmentation or header
accounting, no RPL, and an OpenFlow-like control plane reduced to one
boolean per node plus instantaneous, lossless, free agent writes and
omniscient telemetry. Track I is one level further removed: an epoch
model with **no packets at all**, where PDR, congestion, aggregation
suppression and state age are closed-form formulas. This is defensible for
comparing *repair policies under a fixed abstract fault model* — which is
what Track F mostly claims — but absolute PDR/pass/energy/overhead numbers,
the evidence-check null, all scale claims, and Track I's co-control margin
are properties of the surrogate's formulas until at least the top-ranked
gaps below are sensitivity-tested. Nothing in either track currently
supports a claim about a real 802.15.4/6LoWPAN/RPL deployment, or about
SDWSN versus RPL.

A version fact that conditions everything below: Track F's core
confirmatory matrix ran `action_space_version=1` (the confirmatory runner
never overrides the default), in which aggregation is a no-op, there is no
distance-dependent link loss, no retries, no relay process queue, TX
energy is charged as **zero** (`legacy_tx_energy=True`) and RX energy is a
flat 19.7 mC per packet regardless of size (`legacy_rx_energy=True`). The
500/1000-mote scale amendment ran v2. Track I claims "v2 mechanisms
aligned" but re-implements them as epoch formulas, not by calling fastsim.

## 1. What is actually modelled

**fastsim (F).** Nodes on a 2-D plane, undirected unit-disk adjacency
(range 100 m), BFS hop distance to a central sink as the routing metric,
single next hop = neighbour with smallest BFS distance. Events: sense
(Poisson, mean 10 s/node), report (5 s legacy phase-only, or corrected
variable period, default 1.5 s), beacon (every 5 s, unicast fan-out to
each farther neighbour), per-hop arrival after airtime
(`size*8/250 kbit/s`) serialised on the *sender's* radio only, control
epoch every 15 s, faults. Packet sizes fixed: data 32 B, beacon 30 B,
report 61 B, request 127 B, response 60 B. v2 adds iid distance-dependent
link loss `p = 0.005 + 0.35*(d/range)^3` capped at 0.60, up to 3 retries
with 20 ms doubling backoff, a relay process queue (limit 8, service
4 ms + 0.03 ms/B), working report aggregation (window 4 s, batch 8,
size 31 + 8 B/source capped at 127 B), and controller-state-age metrics.
Agent writes (reroute, reporting interval, aggregation, quarantine,
refresh, rollback) execute instantly at the control epoch for a flat
19.7 mC and one counted controller packet, unless the controller is down
or the node is partitioned (binary). Telemetry at each control epoch is
the exact global state (alive, battery, BFS distance, neighbours, exact
per-neighbour loss probability, queues, drops), corrupted only by an
injected telemetry fault; a refresh restores exact truth instantly.

**swarm (I).** 60 epochs of 10 s. Static motes plus kinematic robots
(6 m/epoch step applied instantaneously at action time) in a 200 m field,
radio range 42 m, sense range 26 m. Connectivity is BFS existence over
the unit-disk graph; there is no next-hop state, no packet, no queue.
Per epoch: `pdr = (connected, alive, uncorrupted, unquarantined fraction)
* (1 - congestion_drop)`, with `congestion_drop` from an invented
capacity `260*(n/90)^0.7` packets/epoch; aggregation suppression
`1 - 0.65*agg_frac`; state age from formulas (2.5 s legacy, period/2
corrected, +4 s * agg_frac, +7.5 s * severity if stale); corrected report
period `max(1, tti_ms/1000*3.33)` s, so the default 1500 ms maps to a
5 s period — identical to legacy. Actions cost flat energy/packet counts
(reroute 50 mC/3 packets, aggregation/reporting/quarantine 30 mC/2,
refresh 100 mC/5, move 2 packets + 900 mC/m propulsion). A robot within
18 m of the partition line "bridges" the partition. Rollback teleports
robots back at propulsion cost and restores flags.

## 2. Mechanism-by-mechanism mapping

| Mechanism | Modelled as | Real protocol behaviour | Missing / wrong | Direction of bias |
|---|---|---|---|---|
| PHY / link existence | Undirected unit disk, 100 m (F) / 42 m (I); v2 iid loss by distance only | 802.15.4 2.4 GHz O-QPSK, 250 kbit/s, sensitivity ≈ −85 dBm class, log-normal shadowing, multipath fading, asymmetric and time-correlated links, grey zone | No path-loss/shadowing/fading, no asymmetry (adjacency and loss are symmetric by construction), no temporal correlation or burstiness, no external interference (Wi-Fi/BLE), no channel selection, TX power never stated; 100 m range is optimistic for 0 dBm indoor, 42 m in I is inconsistent with F for the same radio | Links too clean and too stable; reroute targets that "work" in-model sit in the real grey zone; link-loss faults (p=1.0 on chosen links) are the only bad links in v1 |
| MAC access | Sender-side serialisation (`tx_busy_until`); unlimited parallel transmissions by different senders, all succeed | Unslotted CSMA/CA: random backoff (BE 3–5, unit backoff 320 µs), CCA, turnaround, ACK + `macAckWaitDuration`, up to `macMaxFrameRetries`=3, `macMaxCSMABackoffs`=4 then channel-access failure; or beacon-enabled slotted CSMA/CA, or TSCH (802.15.4e) scheduling | No CCA, backoff, collision, capture effect, hidden/exposed terminals, ACK loss vs data loss distinction, duplicate suppression, IFS, or channel-access failure. v2 "retries" are end-of-hop iid re-rolls after 20/40/80 ms, not MAC retries, and never generate duplicates | PDR and delay optimistic, increasingly with load and scale; congestion never binds at the MAC, so reporting-rate and aggregation trade-offs are understated in F v1 and formula-driven in I |
| Duty cycling | Radio always on; keep-alive 8 mC/s charged to every mote | Real motes sleep: ContikiMAC/TSCH/CSL duty cycles of order 0.1–1%, wake-up and strobing costs dominate latency and energy; always-on RX at ~19.7 mA is a mains-powered assumption | No sleep schedule, no rendezvous latency, no strobe/ACK energy, no clock drift | Energy dominated by a constant that no action can change; latency floor missing, so the 200 ms `max_delay` drop rule is far easier to satisfy than on a duty-cycled MAC |
| Frame format / sizes | Fixed 30–127 B packets; request = 127 B | 802.15.4 PSDU max 127 B *including* MAC header and FCS; PHY preamble/SFD/length add 6 B on air; ACK frames, beacon frames have their own formats | Request at 127 B leaves zero room for MAC/6LoWPAN/UDP headers — physically unsendable as one frame; airtime ignores PHY overhead (~19% on a 32 B data frame); report size fixed at 61 B although the comment says it grows 3 B/neighbour | Airtime and energy understated for small frames; control overhead understated most where it matters (flow setup) |
| 6LoWPAN adaptation | Absent; packets are abstract byte counts | RFC 4944/6282: IPHC header compression with contexts, mesh-under vs route-over, fragmentation/reassembly (FRAG1/FRAGN) for IPv6's 1280 B MTU, RFC 6775 ND (DAR/DAC, address registration, duplicate detection) | No fragmentation (aggregation capped at 127 B by fiat instead of fragmenting or truncating sources), no header-compression state or context failure, no ND traffic, no address/neighbour-cache limits, no reassembly buffer drops | Aggregation benefit overstated (unbounded sources squeezed into one frame at 8 B each, no fragment loss amplification); control/report sizes optimistic |
| Routing (data plane) | BFS hop count on the true graph, recomputed omnisciently (`refresh_distances` every control epoch); one next hop per node | RPL: DIO Trickle timers, DAO/DAO-ACK, DIS, DODAG rank, OF0/MRHOF with ETX, parent sets, storing vs non-storing mode, loop avoidance via rank/version, local repair (poisoning) and global repair (version increment); or SDN-WISE beacon-based topology discovery with RSSI gating | No DIO/DAO overhead, no ETX estimation noise, no rank loops or inconsistency, no downward-route state, no repair traffic or convergence time; distance labels are always globally correct and free, only next-hop pointers can be stale. No RPL baseline exists anywhere in either track | Do-nothing is handicapped relative to any self-healing routing: RPL local repair would fix many link-loss/node-death instances with no agent at all, so the agent's marginal value and the do-nothing gap (pass 0.206 core) are inflated; any "SDWSN vs RPL" reading is unsupported |
| SDWSN / OpenFlow control plane | One boolean `flow_installed` per node; on miss, counters +1/+1 and a flat 25 ms delay, packet then forwarded; flow expiry broken by default (`legacy_flow_expiry_broken=True`, idle timeout 4 s never fires, also in v2 runs); agent writes instant and lossless | OpenFlow: match fields, priority, actions, table size limits, PacketIn buffering/rate limits, FlowMod + Barrier, multipart stats polling, idle/hard timeouts, controller channel over TCP/TLS with ordering and retransmission; SDN-WISE: flow setup flooded/unicast via sink, stateful vs stateless forwarding, beacon/report state synchronisation | No per-flow entries (one boolean covers all destinations/classes), no table capacity, no PacketIn storm or controller CPU queue, request/response never traverse the network (no airtime, loss, queueing or energy on relays — only counters), 25 ms flat regardless of hop count, no dissemination delay/loss/partial installation for agent writes, no versioning or ordering, rollback is instant and total except binary partition/death | Controller overhead and recovery time understated, most at scale and under partition; rollback success overstated; quarantine/reroute appear free of the multi-hop cost that in reality competes with the data traffic being repaired |
| Telemetry / observation | Exact global state every 15 s at zero cost; exact per-neighbour loss probabilities; refresh = instant truth; guardrail connectivity invariant computed on the true graph (F; I has an estimated-graph variant) | Controller knows only what reports carried: delayed, lossy, aggregated, sampled; neighbour/link quality estimated from beacons/ACKs with noise and asymmetry; stats polling itself costs packets | Observation bypasses the report path entirely — the measured state-age metric describes a state the agent never actually uses; evidence faults are the only source of observation error, and they are labelled (`evidence_quality`, `stale_fields`) in the observation itself | Agent and guardrail performance optimistic; the evidence-check comparison is tested in a world where stale evidence is flagged as stale and refresh is perfect and instant (see gap 2) |
| Queues | F: sender queue counter, limit 100, effectively a deep FIFO of scheduled transmissions; v2 relay process queue limit 8, service ~5.8 ms per report; beacons bypass it; reports have no deadline. I: no queues, capacity formula | Finite MAC queues (often 4–16 frames), drop-tail or CoDel-like behaviour, head-of-line blocking, priority between control and data, bufferbloat vs the 200 ms delay budget | 100-deep sender queue with no queueing-delay cap for reports; v2 process service (172 reports/s/node) is an invented CPU bottleneck with no datasheet basis, applied at the sink too; no per-neighbour queueing, no control/data priority, no receiver buffer | F v1: congestion almost never drops, so fast reporting looks free. F v2 scale: drops are governed by the invented process queue, masking the real sink channel-capacity bound (gap 5). I: congestion is whatever the capacity exponent says |
| Interference | None; v2 loss is iid per attempt, independent across links and time | SINR-based reception, capture, correlated interference footprint larger than communication range, hidden terminals around the sink funnel | No interference range > TX range, no spatial reuse limit, no funnel-effect collapse near the sink | Scale and corrected-reporting results optimistic; sink-adjacent relay choice (the hotspot fault's targets) is far less costly in-model than on a shared channel |
| Energy | Charge accounting in mC, no voltage. F v1: TX 0, RX flat 19.7 mC/packet, keep-alive 8 mC/s. F v2: TX 17.4 mA × airtime × (0.5+2·frac²), RX still flat by default. I: idle 80 mC/epoch, radio 14 mC/report-hop × 2.2 fudge, propulsion 900 mC/m, hotspot −1.4M mC/epoch | CC2420-class currents (TX 17.4 mA at 0 dBm, RX 19.7 mA — the model's constants) applied for actual radio-on time, plus sleep µA, MCU, sensing, voltage conversion, battery discharge curve and internal resistance | RX flat charge is ~500× the airtime-scaled cost for a 61 B report (19.7 vs 0.038 mC) and ~1000× for a beacon; TX free in v1; overhearing/promiscuous RX, CCA listening, ACK RX, retransmission RX all absent; hotspot drain 8,000–30,000 mC/s is 8–30 A — a fault-injection device, not a load; battery 5,000,000 mC with no voltage makes cross-device (mote vs robot) energy caps unit-inconsistent | Energy rankings are driven by RX packet count and the keep-alive constant, not by radio physics; aggregation/reporting energy savings have the right sign but wrong magnitude and wrong mechanism; energy-floor guardrail and hotspot conclusions are artefacts of the drain magnitude |
| Traffic | Poisson sensing (mean 10 s), periodic reports/beacons with synchronised starts (all reports start at 30 s, beacons aligned to period) | Event-driven correlated sensing (a physical event triggers many motes at once), report jitter, Trickle suppression | No correlated bursts — the exact condition that collapses CSMA/CA and queues; synchronised beacon/report phases create artificial alignment that real jitter/Trickle would break, in the opposite direction | Worst-case congestion never tested; phase artefacts possible in delay/age metrics |
| Faults | Link loss p=1.0 on busiest routing links; targeted relay death; controller outage/partition with stale rules injected on heal; telemetry bias/stale/flip; hotspot drain; rule corruption (blackhole/self-loop/far-hop) | Gradual link degradation, intermittent connectivity, clock drift, memory corruption, Byzantine/misconfigured nodes, partial controller failure | Faults are clean, binary, persistent and perfectly targeted at structurally important nodes; no flapping links (the hardest case for both RPL and agents), no fault that also corrupts the guardrail's graph except I's estimated variant | Repair difficulty is "identify the broken pointer", not "diagnose under noise"; rule-based agent's advantage is maximised by construction |
| Track I motion/coverage | 6 m step teleported at action epoch; collision = robot–robot < 4 m at endpoint; coverage = task within 26 m of a connected node; drift = same deterministic offset (d, −0.6d) for all robots; partition bridged by proximity < 18 m | Differential-drive kinematics, acceleration/turning, obstacles, transit-time link breakage, sensing quality vs range/occlusion, localisation error growth and correlation | No transit dynamics (connectivity evaluated only at endpoints), no static-obstacle or robot–static collision, binary coverage, drift direction identical for every robot so estimated-graph errors are perfectly correlated, bridging is a proximity flag not a relay path with capacity | Co-control's joint scoring is evaluated in a world where motion is free of transit risk and bridging is binary; decoupled baseline's harm (collisions, partition) is endpoint-counted |

## 3. Ranked gaps by threat to conclusions

**1. No shared medium: no CSMA/CA, collision, capture or interference
(F and I).** The single largest fidelity gap. Every PDR, delay and pass
number is computed in a world where simultaneous transmissions never
interfere. Sanity check at F's defaults (100 motes, corrected 1.5 s
reporting): ~67 reports/s originate, final-hop airtime alone is
67 × 1.95 ms ≈ 13% of the sink's channel, before second hops, beacons
(unicast fan-out, ~0.6 tx/s/node), data and retries; a real CSMA/CA
channel at that offered load with hidden terminals loses a visible
fraction to collisions and backoff, and the 200 ms delay budget starts
binding. At 1000 motes the final hop alone needs ~130% of one channel —
physically impossible for a single sink radio — yet the model can still
deliver, throttled only by the invented sink process queue. *Threatens:*
absolute pass rates everywhere; the 500/1000-mote scale amendment
(rule 0.833 at 500 fixed-density) most of all; any energy-per-delivered
or overhead-per-delivered ratio. *Cheap fix:* add a collision model —
per-receiver SINR/capture or at minimum a busy-channel check within an
interference radius with CSMA backoff draws — as a sensitivity arm, and
report how pass rates move; do not rerun the frozen confirmatory matrix,
label it a fidelity sensitivity.

**2. Omniscient, free, labelled telemetry; instant perfect refresh;
true-graph guardrails (F; I confirmatory estimated-graph variant is the
honourable exception).** The agent observes exact global state including
exact link-loss probabilities, stale fields arrive labelled as stale, and
one refresh restores truth instantly for 1 counted packet. In a real
SDWSN the controller's view *is* the report stream: delayed, lossy,
aggregated — the very quantities the actions manipulate. *Threatens:*
Primary4, the evidence-check null (unsafe applies 0 vs 0): the check is
redundant in a benchmark where evidence quality is disclosed in the
observation and refresh is free and perfect; this null should not be
stated as a finding about evidence checking in general. Also inflates
rule/RL/oracle pass rates and guardrail effectiveness (Primary3 harmful
0 vs 0.183/ep: the guardrail evaluates the true graph, so "guardrails
prevent harm" is partly "an oracle connectivity check prevents harm").
*Cheap fix:* sensitivity arm where telemetry is the last delivered report
per node (state age then binds), refresh costs a multi-hop round trip
with loss, and guardrails use the estimated graph; I already has the
estimated-graph machinery to copy.

**3. No self-healing routing baseline: BFS labels are omniscient and
RPL/SDN-WISE repair does not exist.** `refresh_distances` recomputes true
hop distances every control epoch for free; only next-hop pointers go
stale, and nothing in the network ever fixes them except the agent.
RPL local repair, parent-set failover, or SDN-WISE beacon re-discovery
would recover a large share of link-loss/node-death instances unaided.
*Threatens:* the do-nothing pass rate (0.206 core) and hence the size of
every agent's improvement; the framing "agents repair SDWSN" vs the
defensible "agents repair a network whose routing layer does not repair
itself". *Cheap fix:* add a "routing self-repair" baseline arm (nodes
re-select next hop from beacon distance after a detection delay, with
beacon overhead counted) and report agent value *over that baseline*;
cite RPL behaviour rather than simulating it fully.

**4. Agent writes and rollback are instantaneous, lossless and nearly
free; control traffic never traverses the network.** A reroute costs
19.7 mC and one counted packet whether the node is 1 or 8 hops away,
during congestion, or across a healing partition; rollback restores all
reachable nodes in the same instant. Flow-setup request/response likewise
never consume airtime or relay energy. *Threatens:* recovery-time and
rollback-probe conclusions, controller-overhead comparisons between
agents that write at different rates (rule vs LLM write counts are
compared in a currency that understates multi-hop cost), and partition
family results. *Cheap fix:* charge writes a per-hop airtime/energy/loss
path along current next hops with a dissemination delay, as a sensitivity
arm; at minimum state the assumption wherever overhead is reported.

**5. Scale results are governed by invented bottlenecks, not the real
one.** v2's process queue (limit 8, ~5.8 ms/report, sink included) and
iid loss cap throughput where a real deployment is capped by sink
channel capacity, CSMA collapse in the funnel, and DIO/DAO or
report-funnel overhead. The trend "rule pass falls to 0.833 at 500,
0.667 at 1000 smoke" mixes v1-core/v2-scale mechanisms (already
disclosed as confounded) with a bottleneck that has no datasheet basis.
*Threatens:* all scaling language. *Cheap fix:* sensitivity over process
service time (×0.25/×4) and a hard sink airtime budget; report which
bottleneck binds in each cell (queue drops vs link drops already
recorded).

**6. Energy model: TX free (v1 core), RX flat ~500–1000× airtime cost,
keep-alive constant dominates, hotspot drain is 8–30 A.** The currents
match a CC2420, but they are not applied to radio-on time in the core
matrix. Energy differences between agents therefore measure "who caused
fewer receptions" plus a constant, and the energy-hotspot family tests
whether the agent reacts to a node being drained at amperes, with
quarantine magically shedding 90% of drain. *Threatens:* energy-vs-baseline
columns, energy-floor guardrail, hotspot family pass rates, Track I
equal-energy-cap fairness (propulsion 900 mC/m vs radio 14 mC/hop × 2.2
fudge vs idle 80 mC/epoch are three unrelated currencies summed under
one cap; co-control's energy advantage 34,299 vs 40,654 mC is partly
"the formula rewards what co-control does"). *Cheap fix:* recompute
energy post hoc from recorded tx/rx packet counts and sizes under
airtime-scaled TX/RX + sleep current, as a reported sensitivity; sweep
propulsion (already done in I: 225–3600 mC/m, pass margin persists —
that sweep is the right pattern).

**7. Track I PDR/congestion/aggregation are formulas that favour the
joint policy by construction.** Suppression `1 − 0.65·agg_frac`, capacity
`260·(n/90)^0.7`, age penalties, partition bridging by proximity, and a
decoupled baseline that aggregates every other node regardless of
freshness while co-control aggregates near-sink nodes and slows
reporting only under corrected semantics — the comparison partly measures
whose hardcoded heuristics match the hardcoded formulas. Corrupt nodes
still relay for connectivity/coverage (BFS includes them) while being
excluded from PDR, an inconsistency no real stack has. *Threatens:* the
headline co-control margin (pass 0.829 vs 0.721, +0.108) as a claim
about co-control rather than about these heuristics in this epoch model.
The margin's persistence across propulsion sweep, estimated-graph
guardrails and ablations is genuine evidence *within* the model; it is
not evidence about packet-level behaviour. *Cheap fix:* cross-replay
exists — extend it to replay I's action traces through fastsim v2 (with
gap 1's collision sensitivity) for a subset of cells and check the sign
of the margin; vary suppression/capacity coefficients ±50%.

**8. Link model: unit disk + symmetric iid loss; no fading, asymmetry,
grey zone or flapping.** Reroute quality (the core repair action) is
judged on links that are either perfect (v1), p=1.0 (fault), or iid by
distance (v2). Real parent selection lives on ETX estimation over
asymmetric, bursty links; a "closer to sink" neighbour at 95 m is often
the worst choice. The guardrail's harmful definition (dead/non-neighbour/
orphaning; risky if p>0.20 in v2) cannot see this in v1. *Threatens:*
harmful-action rates and reroute-heavy agents' pass rates on real links.
*Cheap fix:* log-normal shadowing + asymmetric per-direction loss +
two-state burstiness as a sensitivity arm; ETX-based next-hop cost in
the rule agent.

**9. No 6LoWPAN: fragmentation, header compression, ND absent;
127 B request frame unsendable; aggregation squeezes unbounded sources
into one frame.** Mostly an overhead/accounting gap rather than a
ranking gap, except aggregation: real aggregation either fragments
(loss amplification, reassembly state) or truncates source lists, both
of which erode the measured suppression benefit and the freshness
accounting. *Threatens:* aggregation conclusions in v2 scale cells and
I; controller-overhead absolutes. *Cheap fix:* cap sources per aggregate
by a realistic byte budget including MAC+IPHC+UDP headers, charge
fragmentation when exceeded.

**10. Queues: 100-deep sender FIFO (F v1) vs invented process queue
(v2) vs none (I); no priority, no receiver buffers, reports have no
deadline.** Congestion either never binds or binds at an arbitrary
point; control traffic never queues behind data, so repair actions are
never delayed by the congestion they are fixing. *Threatens:*
reporting-interval conclusions (fast reporting is free in v1, costly
only via formula in I), delay metrics. *Cheap fix:* finite MAC queue
(8–16) with drop-tail and a report deadline; sensitivity over queue
limit.

**11. Always-on radio, no duty cycling or TSCH; synchronised periodic
traffic, no correlated event bursts.** Latency floor and wake-up energy
missing; worst-case offered load (event-triggered many-to-one burst)
never tested. *Threatens:* delay-budget pass criteria and energy
absolutes; less so agent rankings. *Cheap fix:* add a rendezvous delay
draw per hop and a correlated-burst traffic arm; state the always-on
assumption explicitly.

**12. Faults are clean, binary, persistent and optimally targeted.**
No flapping, gradual degradation, or faults in the guardrail's own
inputs (except I estimated variant). This maximises the rule-based
agent's structural advantage and minimises the diagnostic ambiguity
where an LLM might plausibly help or harm differently. *Threatens:*
generality of the rule-vs-LLM gap (0.904 vs 0.604) beyond this fault
taxonomy — the gap's size within the taxonomy is well estimated; its
portability is not. *Cheap fix:* one flapping-link and one
gradual-degradation family in a sensitivity tier, reported separately,
never pooled with confirmatory cells.

## 4. What survives the audit

- **Relative agent ranking under a fixed abstract fault model (F).**
  Rule > RL > LLM > do-nothing, with large margins and paired CIs, is
  unlikely to invert from MAC/PHY fidelity alone, because all agents face
  the same surrogate; gaps 2, 3 and 12 bound its *external* meaning, not
  its internal validity.
- **Guardrails prevent structurally harmful writes** — true by
  construction of the check; the honest claim is about the cost side
  (blocked good writes, budget), which the model does measure.
- **Reporting-semantics labelling** (legacy phase-only vs corrected) is
  exactly the right discipline and should be extended to every fidelity
  sensitivity above: label, never pool.
- **Track I margin sign within its epoch model**, across propulsion
  sweep, guardrail variants and ablations — as a model-internal result.
- **Inert-instance detection and paired baselines** are good practice
  that many protocol-level studies omit.

## 5. Validation owed, in priority order

1. Collision/CSMA sensitivity arm in fastsim (gap 1) on a subset of
   confirmatory cells; report pass-rate movement per agent.
2. Report-path telemetry + estimated-graph guardrails + costly refresh
   (gap 2); re-examine the evidence-check null there before stating it.
3. Self-repairing routing baseline (gap 3); restate agent value over it.
4. Multi-hop write/rollback dissemination cost (gap 4) and post-hoc
   airtime-scaled energy recomputation (gap 6) — both are accounting
   changes, cheap, no rerun of agent logic needed for the latter.
5. Track I cross-replay through fastsim v2 + coefficient sensitivity
   (gap 7); sink airtime budget in scale cells (gap 5).
6. External anchor: one small scenario (25–50 motes, one fault family)
   in Contiki-NG/Cooja or ns-3 with 802.15.4 CSMA/CA + 6LoWPAN + RPL,
   comparing PDR/delay/energy ordering against fastsim on the same
   topology. This is the only item that converts "sensitivity" into
   "validation"; everything above is internal.

## 6. Wording limits until then

Supported: "in a seeded discrete-event surrogate with unit-disk links,
no MAC contention, omniscient telemetry and instantaneous control
writes, rule-based repair passes 0.90 vs LLM 0.60…". Not supported:
absolute PDR/energy/overhead values as deployment predictions; "evidence
checking is redundant" without the labelled-telemetry qualifier; scaling
claims to 500–1000 motes as network claims rather than surrogate claims;
co-control superiority as a robotics/networking claim rather than an
epoch-model result; any comparison against RPL or a real SDWSN stack.
