# Platform track: fast reproducible experiment layer for SSDWSN

Date: 27 December 2026. Status: audit complete, design complete, minimal
runnable skeleton built and tested in this directory. No GitHub push was
made. No result in this report is invented: code claims carry file and line
evidence from the local clone at `~/workspace/research/mp-atcnsf/ssdwsn`,
archived numbers come from the CSV files under
`~/workspace/research/mp-atcnsf/exp/outputs/results`, and skeleton numbers
come from runs executed on 27 December 2026 in this VM, saved in
`results/skeleton_benchmark_seed5.json`.

## 1. Feasibility verdict

Feasible, and it is the right first build. A pure standard library,
seeded discrete-event surrogate already runs a full 3600 second,
250-mote scenario in about 10 seconds of wall time on this VM, against
3600 seconds of real time plus kernel interface setup for the legacy
stack, a speed-up of roughly 360 times at the largest archived size and
roughly 6900 times at 25 motes (0.52 seconds). That makes 10 to 30 seed
repeats per condition routine for non-learning baselines, and makes
learning baselines bounded by policy training cost rather than by
simulated time.

Two cautions define the rest of this report. First, the legacy code has
several semantics that are almost certainly unintended, listed in
Section 3, and any paper must state whether it reproduces legacy
semantics or corrected semantics, because the two give different
conclusions, most importantly for report-interval adaptation. Second,
the archived results are usable for ordering and magnitude validation
only, not as ground truth, for reasons in Section 5.

## 2. Audit: where the wpan and real-time coupling lives

The clone is 13,511 lines of Python. The coupling is concentrated in
four files, which is good news: the semantics worth preserving
(topology, traffic, energy, flow rules, controller overhead, agent
observation and action spaces) are separable from the transport that
blocks execution.

### 2.1 Kernel radio coupling

- `ssdwsn/data/intf.py:205` defines `SixLowPan`, a `mac802154_hwsim`
  interface. Its `config()` method, from `ssdwsn/data/intf.py:225`
  onward, shells out to `wpan-hwsim add` (`intf.py:232`, `intf.py:321`,
  `intf.py:340`), `ip netns add wpan<seq>` (`intf.py:234`),
  `iwpan dev ... set pan_id` (`intf.py:238`, `intf.py:328`,
  `intf.py:349`), `ip link add link wpan<seq> name 6lowpan-<id> type
  lowpan` (`intf.py:239`, `intf.py:331`, `intf.py:359`), and channel
  and netns moves (`intf.py:352` to `intf.py:354`). All of this needs
  root, the `mac802154_hwsim` kernel module, and the `iwpan` and
  `wpan-hwsim` tools, none of which are available in this VM.
- `ssdwsn/main.py:372` runs `modprobe mac802154_hwsim` at start-up, and
  `main.py:378` to `main.py:388` deletes and recreates one wpan
  interface per node port before spawning processes.
- `ssdwsn/data/node.py:181` calls `self.wintf.config(getpid())` in
  `Node.run()`, so every mote and sink process configures a kernel
  interface before doing anything else. A failure there ends the node.
- `ssdwsn/data/node.py:196` resolves the interface with
  `socket.if_nametoindex(self.wintf.name)` and binds an IPv6 UDP socket
  scoped to it (`node.py:197` to `node.py:214`, and the datagram
  endpoint at `node.py:409` to `node.py:412`).
- Transmission, `Node.txHandler` at `node.py:248`, shells out to
  `ip addr show dev 6lowpan-<id>` per packet (`node.py:264`,
  `node.py:299`) and looks up the neighbour IPv6 address with
  `netifaces.ifaddresses('6lowpan-<id>')` (`node.py:268`,
  `node.py:303`). Broadcast is a per-neighbour loop of unicast sends
  (`node.py:261` to `node.py:297`), so broadcast cost scales with
  degree. That fan-out cost is a semantic worth preserving.
- The controller channel is ZeroMQ plus SocketIO to a visualisation
  server: `ssdwsn/ctrl/controller.py:44` to `controller.py:46`,
  sockets at `controller.py:170` to `controller.py:245`, and
  `await self.sio.connect(ct.SIM_URL)` at `controller.py:264`. The
  sink to controller path is `Sink.controllerTx` at `node.py:1675`
  and `Sink.packetOutWorker` at `node.py:1657`. None of this is needed
  for experiments, but the packet counts on this channel are the
  controller overhead metric, so the surrogate must count them.

### 2.2 Real-time coupling

- `ct.SIM_TIME = 3600` at `ssdwsn/util/constants.py:84`, overridable
  from topology settings at `main.py:364`. There is no virtual clock
  anywhere: every timestamp is `time.time()`.
- Each node is a separate process. `main.py:400` creates a
  `ProcessPoolExecutor(max_workers=int(settings['mxnodes']))`, with
  `mxnodes` set to 1000 in every archived topology, and
  `main.py:405` to `main.py:411` submits one process per controller,
  sink and mote. Inside a node, workers are threads running asyncio
  loops (`node.py:222` to `node.py:236`).
- Start-up alone burns about 21 seconds of wall time per node:
  `await asyncio.sleep(1)` at `node.py:214` and
  `await asyncio.sleep(20)` at `node.py:218`, before workers start.
  Sensing and reporting each wait a further 30 seconds
  (`node.py:1596` in `Mote.sensingQueueWorker`, `node.py:444` in
  `reportWorker`).
- Periodic workers sleep in real time: beacons at `node.py:431` and
  `node.py:437`, reports at `node.py:446` and `node.py:453`, battery
  checks every 2 seconds at `node.py:400`, status publication at
  `node.py:517` to `node.py:518`.
- Per-hop latency is also slept, not computed: propagation
  `time.sleep(dist/1e8)` and transmission
  `time.sleep(len*0.001*8/bandwidth)` at `node.py:289` to
  `node.py:290` and `node.py:325` to `node.py:326`. The formulas are
  exactly what a discrete-event model needs, they are just executed as
  wall-clock delays inside a thread pool, so queueing behaviour depends
  on host scheduling.
- Agents step in real time. ATCP, RPLS, DRLIR and RLSDWSN sleep
  15 seconds per environment step (`agent.py:176`, `agent.py:1469`,
  `agent.py:1830`, `agent.py:2168`), NSFP and MP-ATCNSF collect
  observations with 1 second sleeps (`agent.py:498`, `agent.py:905`),
  and every learning controller waits 300 seconds before the agent
  starts (`controller.py:863`, `controller.py:888`,
  `controller.py:913`, `controller.py:938`, `controller.py:963`,
  `controller.py:988`). Observation timestamps are wall clock
  (`agent.py:108` and equivalents), and TensorBoard steps are
  `int(time.time() - self.init_ts)` (`agent.py:559` onward).
- Randomness is not seeded in any usable way. The agent module calls
  `seed_everything(33, workers=True)` once at import (`agent.py:55`),
  topology settings carry `randomseed: 5` into `ct.RANDOM_SEED`
  (`main.py:367`), but sensors explicitly reseed from wall time:
  `random.seed(time.time())` at `ssdwsn/data/sensor.py:109`, with the
  seeded alternative commented out at `sensor.py:108`. Propagation
  shadowing uses the global `random.gauss` (`ssdwsn/data/prop.py:23`,
  `prop.py:320`). Two legacy runs with the same nominal seed therefore
  do not repeat.

### 2.3 Dependency audit

`requirements.txt` is a full environment freeze of about 160 pinned
packages, including CUDA wheels, Jupyter, Sphinx and Sanic, and
`setup.py` feeds the whole file into `install_requires`. The imports
actually used by the simulation core are far fewer: numpy, pandas,
networkx, torch, pytorch-lightning, scikit-learn, matplotlib,
tensorboard, pyzmq, python-socketio, aiohttp, aiofiles, janus,
netifaces, psutil, requests, expiringdict. Two import defects matter
for portability: `from app.utilts import polyak_average` at
`agent.py:32` assumes a top-level `app` package, and
`from asyncore import loop` at `main.py:22` uses a module removed in
Python 3.12, which is the VM Python. The skeleton therefore depends on
nothing outside the standard library, and the learning layer should
depend only on numpy and torch, pinned in its own file.

## 3. Legacy semantics: preserve, flag, or fix

These are the behaviours a surrogate must either reproduce or
deliberately correct, with the choice recorded per experiment. The
skeleton exposes each as a named `SimConfig` flag.

1. Report interval adaptation does not change report frequency.
   `reportWorker` sleeps `rptti` milliseconds, sends one report, then
   sleeps `MAX_RP_TTI - rptti` (`node.py:446` to `node.py:453`), so
   the period is always 5 seconds and the learned `rptti` only shifts
   phase. The same pattern holds for beacons (`node.py:431` to
   `node.py:437`). This is the single most consequential finding for
   the programme: in legacy semantics, the ATCP and MP-ATCNSF action
   that sets `rptti` cannot reduce controller traffic by sending fewer
   reports. Any energy or overhead gain must come from aggregation,
   next-hop choice, or phase alignment. The skeleton defaults to
   legacy phase-only behaviour (`legacy_report_phase_only=True`) and
   can switch to true period control for corrected-semantics studies.
   Mohammed should decide which semantics future papers claim, and
   the MP-ATCNSF manuscript wording on report adaptation should be
   checked against this before submission. That check is flagged
   here, not done here, because the manuscript is awaiting co-author
   approval.
2. Receive energy ignores duration. `Battery.receivedRadio` at
   `ssdwsn/data/battery.py:48` to `battery.py:51` subtracts a flat
   19.7 mC per received packet, with the duration-scaled version
   commented out. Transmit energy is timed around `sendto` only
   (`node.py:291` to `node.py:293`), excluding the slept airtime, so
   it is near zero and host-dependent. Keep-alive is 8 mC per second
   (`constants.py` `KEEP_ALIVE`, applied at `node.py:401`), which
   over 3600 seconds is 28,800 mC of the roughly 65,000 to 105,000 mC
   total drop, so receive count is the main differentiator between
   policies. Skeleton flags: `legacy_rx_energy`, `legacy_tx_energy`.
3. Flow expiry is broken. `remvExpiredEnties` at `node.py:1025`
   onward executes `del value`, deleting a local variable, not the
   flow-table entry, so installed rules never expire despite
   `ct.RL_IDLE = 4`. Controller overhead in legacy runs is therefore
   a one-off flow-setup cost per node, not a recurring cost. Skeleton
   flag: `legacy_flow_expiry_broken`.
4. Delay drop threshold. A packet arriving with end-to-end delay at
   or above `ct.MAX_DELAY = 200` ms is dropped at the receiver
   (`node.py:361` to `node.py:365`). Throughput is recorded per
   delivered data packet as `len*0.001*8/(recv_ts-send_ts)`
   (`node.py:372` to `node.py:376`), which is a per-packet rate, not
   aggregate goodput. The platform reports both, and papers should
   prefer PDR and aggregate goodput.
5. Traffic. Archived topologies are all temperature sensors. The
   temperature source draws inter-arrival times from
   `random.expovariate(1/10)`, mean 10 seconds (`sensor.py:171`),
   despite a comment saying 5 seconds, and payload is a short string,
   so data packets are about 32 bytes on the wire
   (`packet.py:489`), not the 127 byte MTU. Beacon packets are
   30 bytes (`packet.py:273`), reports 31 bytes plus 3 bytes per
   neighbour (`packet.py:643`, `constants.py` `NEIGH_LEN`).
6. Topology and routing. Neighbours are unit-disk within
   `antRange = 100` m (`node.py:1352` to `node.py:1364`,
   `intf.py:73`), positions come from the topology JSON `pos` field
   (`node.py:643` to `node.py:680`), sink distance is learned from
   beacons gated by RSSI (`node.py:1109` onward), and controller
   routing is Dijkstra over the reported graph (`controller.py:725`
   `srRulesSetup`, `ssdwsn/app/routing.py:31`). Agent next-hop
   actions choose among neighbours closer to the sink by angle
   (`agent.py:144` to `agent.py:162`). The surrogate preserves all
   of this: unit-disk adjacency, BFS sink distance as the beacon
   fixed point, Dijkstra-equivalent next hop, and angle-based action
   decoding for learning policies.
7. Observation and action spaces. All six agents share 23 observation
   columns plus a timestamp (`agent.py:74` to `agent.py:77` and
   equivalents): port, interface and datatype codes, distance,
   density, active and failed links, position, battery, delay,
   throughput, tx/rx packet and byte counters, drops, in/out
   controller counters, and `rptti`. ATCP, RPLS, DRLIR and RLSDWSN
   act on aggregation, next hop and `rptti`; NSFP forecasts battery
   and tx/rx counters; MP-ATCNSF does both. The platform telemetry
   dictionary must emit exactly these fields so existing agent code
   can be ported without redesign.
8. There is no SDN-WISE baseline in the clone. `CONTROLLERS` at
   `main.py:118` to `main.py:125` lists only the six learning
   controllers, and a search for SDWISE finds only the archived
   results folder and SDN-Wise attribution comments in
   `ssdwsn/openflow/`. The archived SDWISE numbers were produced by
   code that is not in this clone, or by a configuration not recorded.
   The platform therefore defines an explicit SDN-WISE-like baseline:
   fixed 1500 ms report TTI, no aggregation, Dijkstra routing, flow
   setup on miss. It must be named as a reimplementation in papers,
   not presented as the original.

## 4. Surrogate design

### 4.1 Principles

Discrete-event, not time-stepped and not a learned surrogate. A
learned surrogate would need training data the programme does not have
and would hide exactly the mechanisms, report phase, flow setup,
broadcast fan-out, receive-energy dominance, that the papers need to
attribute effects to. Event-driven simulation with the legacy formulas
preserves mechanisms, runs three orders of magnitude faster than real
time, and is bit-reproducible under a seed.

### 4.2 Core model

- Event queue: heap ordered by simulated time, event types sense,
  report, beacon, per-hop arrival, control epoch, fault start and
  fault end. No wall clock anywhere in the model.
- Randomness: named streams derived from one seed, traffic, channel,
  fault, topology, policy, so a study can vary one source while
  holding others fixed, and common random numbers pair baselines on
  identical traffic and topology realisations.
- Radio: per-node transmit serialisation, airtime equals
  `size*8/bandwidth` at 250 kbit/s, propagation `dist/1e8`, matching
  `node.py:289` to `node.py:290`. Broadcast is per-neighbour unicast
  fan-out, matching `node.py:261`. Optional seeded link loss, and
  fault-driven loss, replace the implicit kernel MAC behaviour, which
  is stated as a modelling limitation, not hidden.
- Queues: per-node queue limit 100 (`ct.BUFFER_SIZE`), drops counted
  by cause: queue full, TTL, delay threshold, link loss, dead next
  hop, controller down.
- Flow semantics: first data or report packet from a node triggers a
  controller request and response, counted as controller overhead,
  with 25 ms controller delay (`controller.py:831`), then forwards
  along the installed next hop. Expiry follows the legacy flag in
  Section 3.
- Energy: legacy or corrected charging per Section 3, keep-alive
  integrated exactly, battery death removes the node and triggers
  route recomputation.
- Controller overhead: sink-to-controller packets (data, reports,
  requests) and controller-to-sink packets (responses, config,
  packet-out) counted separately, matching the archived `TX_in` and
  `RX_out` definitions at `node.py:500` to `node.py:503` and
  `agent.py:246` to `agent.py:253`.

### 4.3 Deployment requirements from the research gaps review

Mohammed supplied `AI_research_gaps_review.md` and asked for its
deployment requirements to be built into the platform, since Track F,
the agent repair benchmark, will build on it. The review was treated
as unverified. Two citations used here were checked against arXiv on
27 December 2026: Duesterwald et al., arXiv:2609.08832, whose abstract
reports a 77 percent per-run pass rate but only 53 percent success on
all five repeats, which is the pass^k motivation, and Lu et al.,
arXiv:2608.14877, a survey of deep RL for 6G AI-RAN, whose existence
and scope were verified but whose specific benchmark recommendations
were not read in full, so no claim is attributed to it beyond topic.
The faulty-telemetry figures in the review were not verified and are
not used. The requirements themselves are adopted as programme
instructions regardless of citation status:

- Stress scenarios and several random seeds in every shared
  benchmark, with at least five repeats per condition. Enforced in
  code: `fastsim/stats.py` `summarise()` raises below five repeats.
- Unseen topologies: topology families are split into training,
  validation and held-out test seeds, and held-out families, grid,
  clustered, corridor, sink-at-edge, that no policy sees during
  tuning. Archived topologies are one family, not the benchmark.
- All-repeats success beside averages: `pass^k` for k equal to the
  repeat count, reported with pass rate, for any condition with a
  defined success criterion. For continuous metrics, the analogue is
  the worst-repeat and the share of repeats beating the baseline.
- Harmful-action and rollback logging: every policy action is logged
  with prior state, and an action is flagged harmful when its next
  hop is dead, not a neighbour, or not closer to the sink. Rollback
  restores prior state from the log entry and is itself logged and
  scored. Both are implemented and tested in the skeleton.
- Faulty-telemetry injection: telemetry faults bias named observation
  fields while ground truth is unchanged, so a policy can be scored
  on whether it acts on corrupted evidence. Implemented in
  `fastsim/faults.py` and `Simulator._telemetry`.
- Fault injection as first-class primitives: link loss, dead nodes
  and controller failure are scheduled, seeded, logged scenario
  objects with start, duration, target and magnitude, not ad hoc
  code branches. Implemented and tested.

### 4.4 Module layout

Current skeleton, all under this track directory:

- `fastsim/config.py`, `SimConfig` with legacy-semantics flags.
- `fastsim/topology.py`, archived topology loader plus seeded random
  deployments, adjacency and sink distances.
- `fastsim/simulator.py`, event core, node state, flow and controller
  accounting, telemetry, action application, harmful-action detection,
  rollback, metrics.
- `fastsim/policies.py`, policy interface, SDN-WISE-like baseline,
  adaptive-report heuristic baseline.
- `fastsim/faults.py`, fault and faulty-telemetry primitives.
- `fastsim/stats.py`, mean and t confidence intervals, pass^k,
  paired-by-seed effect sizes, five-repeat enforcement.
- `tests/test_fastsim.py`, nine tests, all passing on 27 December
  2026, run with a manual runner because pytest is not installed in
  the VM. The tests are pytest-compatible.
- `results/skeleton_benchmark_seed5.json`, the benchmark numbers
  quoted in Section 5.

Planned additions, in dependency order: observation-vector emitter
matching the 23 legacy columns; aggregation model; CSMA-style channel
contention option; ported RPLS, DRLIR and RLSDWSN DQN baselines;
ported PPO ATCP, NSFP and MP-ATCNSF with the forecasting head;
scenario matrix runner writing one row per run to CSV with full
config and seed provenance; analysis script producing the tables and
figures in Section 7 directly from those rows.

## 5. Validation against archived results

Archived data: seven methods, SDWISE, RPLS, DRLIR, RLSDWSN, ATCP,
NSFP, MP_ATCNSF, at mote counts 25 to 250 in steps of 25, one run per
cell, TensorBoard CSV exports with columns Wall time, Step, Value.
MP_ATCNSF has no 100-mote cell. Step counts differ sharply by method,
for example at 100 motes SDWISE logs 164 steps, NSFP 66, and at
250 motes ATCP 47 against RLSDWSN 124, because agent step periods and
training time differ, so final-step comparisons mix different
effective horizons. Reward scales are not comparable across methods:
DRLIR reward at 100 motes is about 28,000, ATCP about 287, NSFP about
minus 0.01, because each agent defines its own reward. Report TTI
varies only for ATCP and MP_ATCNSF, as expected. There is no seed,
topology hash or config recorded per run. Conclusion: usable for
magnitude and ordering checks on EC, delay, TX and controller counts,
not usable as ground truth, and not usable for significance claims.

Skeleton against archived SDWISE, seed 5, archived topology files,
legacy semantics, archived values averaged over the final 20 logged
steps of the single archived run:

| Motes | EC archived | EC skeleton | Delay archived ms | Delay skeleton ms | TX archived | TX skeleton | Ctrl-in archived | Ctrl-in skeleton |
|---|---|---|---|---|---|---|---|---|
| 25 | 18.51 | 19.71 | 3.90 | 2.12 | 2603 | 3005 | 17600 | 26659 |
| 50 | 22.89 | 23.91 | 5.29 | 2.69 | 3363 | 3847 | 35173 | 53470 |
| 100 | 29.23 | 29.86 | 6.69 | 3.69 | 4473 | 5000 | 68143 | 106946 |
| 250 | not quoted, run degraded | 40.65 | not quoted | 6.23 | not quoted | 7007 | not quoted | 267312 |

Reading of the table. Energy consumption rate matches within about
2 to 7 percent and grows with network size at the same rate, which
validates the traffic, report, beacon and receive-energy accounting
in aggregate. Transmit counts are about 12 to 15 percent high. Delay
is about half the archived value, consistent with missing kernel MAC
contention, per-packet subprocess and socket overhead, and processing
delay, all of which the legacy stack pays and the surrogate does not.
Controller-in packets are about 50 percent high: the skeleton counts
every generated report and data packet reaching the sink, 25 motes
times about 714 reports plus about 351 data packets each, while the
archived sink counter reaches only about two thirds of that, which
suggests legacy packet loss, inactive nodes, or counter resets in
`statusWorker` (`node.py:501` onward zeroes the per-interval counters
every 2 seconds) that the archived export does not let us separate.
Adding legacy beacon acknowledgements was tried and rejected: it
overshot archived EC and TX by a wide margin, which itself suggests
legacy beacon traffic was far below the nominal 5 second cycle, most
likely because neighbour tables and active flags were often stale.

Validation verdict: the surrogate is calibrated well enough on energy
and counts to rank policies and to size experiments, and its delay
and controller-count biases are systematic and explainable. It is not
yet calibrated well enough to claim absolute delay or overhead values
against the legacy stack. Closing that gap needs one instrumented
legacy run on a machine with wpan support, or Mohammed's original run
logs if they exist, to separate loss, inactivity and counter effects.
Until then, papers should report surrogate results as surrogate
results, with this validation table, not as reproductions of archived
numbers.

## 6. Common scenario matrix

### 6.1 Dimensions

- Mote counts: 25, 50, 75, 100, 150, 200, 250 for scaling curves,
  matching archived sizes, plus 500 as a stress size once runtime is
  confirmed. One sink by default, multi-sink only in Track B.
- Topology families: archived files; seeded uniform random at matched
  density; grid with jitter; clustered, two or three clusters with a
  sparse bridge; corridor, elongated field with sink at one end;
  sink-at-edge and sink-at-corner. Training, validation and held-out
  test seed sets are disjoint, and at least one family is fully
  held out from tuning for unseen-topology claims.
- Traffic regimes: legacy temperature, exponential mean 10 seconds;
  periodic 10 seconds; bursty, Markov on-off with mean rate matched;
  event-driven, a spatial hotspot raising rate tenfold for 300
  seconds; mixed sensor types using the existing sound, switch and
  camera generators in `sensor.py` once ported; high load, mean
  2 seconds, as a stress regime.
- Channel and environment: unit-disk baseline; log-normal shadowing
  RSSI gating using `prop.py` parameters, ple 4, variance 2; link
  loss 1, 5 and 10 percent; node death, 5 and 10 percent of motes at
  a seeded time; controller failure, 60 and 300 second outages;
  faulty telemetry, bias plus or minus 50 percent on battery, delay
  and throughput for 300 seconds. Fault conditions are where pass^k,
  harmful actions and rollback success are scored.
- Duration: 3600 simulated seconds, 300 second warm-up excluded from
  metrics, matching the legacy learning start. Shorter 900 second
  runs only for screening, labelled as such.

### 6.2 Baselines

All seven run on identical scenario, seed and traffic streams:

1. SDN-WISE-like, reimplemented, fixed report TTI, no aggregation,
   Dijkstra routing. Named as a reimplementation, per Section 3.
2. RPLS, DQN baseline ported from `agent.py:1345`.
3. DRLIR, DQN baseline ported from `agent.py:1695`.
4. RLSDWSN, DQN baseline ported from `agent.py:2055`.
5. ATCP, PPO adaptive traffic control, ported from `agent.py:62`.
6. NSFP, PPO forecasting, ported from `agent.py:444`. Note NSFP alone
   does not act on the network, so it is scored on forecast error and
   on downstream metrics only when coupled to a controller.
7. MP-ATCNSF, joint PPO, ported from `agent.py:844`.

Plus two non-learning references every track should include: an
oracle shortest-path with perfect state, as an upper bound, and the
adaptive-report heuristic in the skeleton, as a cheap sanity floor.
Learning baselines are trained on training topologies and seeds only,
frozen, then evaluated on validation and held-out sets. Training
compute is reported per baseline, because unequal training budgets
are a common hidden confound.

### 6.3 Metrics

Primary, per run: packet delivery ratio; mean and 95th percentile
end-to-end delay; aggregate goodput at the sink; mean and minimum
residual battery; energy consumption rate mean and variance across
nodes, matching archived EC and EC_var; controller-in and
controller-out packets and bytes; drops by cause; dead and unreachable
node counts; Jain fairness index over residual battery and over
delivered packets per node; time to first node death in long runs.
Forecasting: RMSE and MAE per forecasted field, plus calibration if a
track claims uncertainty. Deployment and safety: harmful actions per
1000 actions, rollback attempts and success rate, pass^k and pass
rate under each fault condition, recovery time to within 5 percent of
pre-fault PDR. Every metric is stored per run, never only as an
aggregate, so analysis choices stay auditable.

### 6.4 Seeds, repeats and statistics

- Minimum five repeats per condition, enforced in code. Default for
  headline comparisons: 20 seeds. Screening: 10 seeds. Fault and
  pass^k conditions: at least 10 repeats, because pass^5 from five
  repeats is a coarse 0 or 1 per condition and needs many conditions
  or more repeats to compare methods.
- Common random numbers: the same seed set, topology realisations and
  traffic streams for every method in a comparison, so differences
  are paired by seed.
- Reporting: mean, standard deviation, 95 percent t confidence
  interval, and n, for every number in a table. Paired differences
  against the SDN-WISE-like baseline and against the strongest
  baseline, with Cohen dz effect size and win, loss and tie counts
  across seeds, from `fastsim/stats.py`.
- Significance: Wilcoxon signed-rank on paired seed differences as
  the default test, because run metrics are rarely normal, with Holm
  correction across the metrics and sizes in a family of claims.
  Effect sizes and intervals are primary, p-values secondary. No
  claim rests on a single seed, a single topology, or a best run.
- Success criteria for pass^k are defined before running, per
  condition, for example PDR at or above 0.9, no harmful action, and
  recovery within 120 seconds after fault end. Changing the
  criterion after seeing results invalidates the pass^k claim.
- Failures are reported: crashed runs, diverged training, unreachable
  topologies and timeouts appear in the run table with reasons, and
  are counted, not silently dropped.

### 6.5 Compute budget

Measured skeleton wall time per 3600 second run, seed 5, this VM:
25 motes 0.52 seconds, 50 motes 1.19, 100 motes 2.85, 250 motes
10.12. These are single measurements on a shared VM, so budgets below
carry a safety factor and must be re-measured on the machine that
runs the final experiments.

- Screening tier: 7 baselines, 4 sizes (25, 50, 100, 250), 3 traffic
  regimes, 10 seeds, one topology family. That is 840 runs at a mean
  of about 3.7 seconds, about 52 minutes single-core, before learning
  training cost.
- Confirmatory tier: 7 baselines, 6 sizes, 2 topology families
  including one held-out, 20 seeds, legacy traffic plus one stress
  regime. That is 3360 runs, roughly 3 to 5 hours single-core at
  skeleton speed, trivially parallel across seeds.
- Fault tier: 6 fault conditions, 4 sizes, 10 repeats, per method
  under test. That is 240 runs per method, under 30 minutes.
- Learning training is the real budget. A PPO agent stepping every
  15 simulated seconds over 3600 seconds takes 240 environment steps
  per episode, each step now costing milliseconds of simulation
  instead of 15 seconds of sleep, so training cost is dominated by
  network updates on CPU. Budget cap to agree with Mohammed: no
  baseline gets more than a fixed wall-clock training allowance,
  suggested 2 hours per size class, and the allowance is reported.
  GPU availability in this VM was not confirmed and no budget here
  assumes it.

## 7. Prototype plan and tests

Done in the skeleton: event core, topology loading and generation,
legacy and corrected semantics flags, SDN-WISE-like and heuristic
baselines, fault and faulty-telemetry primitives, harmful-action and
rollback logging, statistics with five-repeat enforcement and pass^k,
nine passing tests covering determinism, seed sensitivity, delivery
and energy sanity, dead-node, controller-failure and link-loss
faults, telemetry bias isolation, harmful-action detection and
rollback restoration, adaptive-policy action logging, and statistics
guards.

Next, in order, each with tests before use in any paper:

1. Observation emitter matching the 23 legacy columns, tested field
   by field against `agent.py` definitions.
2. Aggregation model, tested for packet-count and delay accounting
   against `ct.AGGR_BUFFER_SIZE` and the aggregate packet format.
3. Channel contention option, CSMA-style backoff, tested for delay
   increase under load and calibrated against the archived delay gap
   in Section 5.
4. DQN baseline ports, RPLS, DRLIR, RLSDWSN, tested for action-space
   equivalence, then trained under the common budget.
5. PPO ports, ATCP, NSFP, MP-ATCNSF, including the forecasting head
   and reward definitions copied exactly, with reward-scale
   differences documented rather than normalised away silently.
6. Scenario runner and run-table writer with config, seed, topology
   hash, code version and wall time per run; analysis script that
   regenerates every table and figure from the run table alone.
7. Track F interface: fault scenario definitions, success criteria,
   action and rollback log export in a stable schema, so the repair
   benchmark consumes the platform without forking it.

## 8. Blockers and decisions for Mohammed

1. Legacy versus corrected semantics, above all report-interval
   phase-only behaviour in Section 3 item 1. This affects MP-ATCNSF
   wording and every future claim about adaptive reporting. Decision
   needed before Track A to F experiments are designed, not after.
2. One instrumented legacy run, or original run logs, to close the
   delay and controller-count validation gap in Section 5. Without
   it, absolute values stay surrogate-relative.
3. The archived SDWISE code or configuration, if it exists outside
   this clone. Without it, the baseline is a reimplementation and
   must be labelled as such.
4. Training compute allowance per learning baseline, and whether a
   GPU machine is available, since that sets feasible PPO budgets.
5. GitHub sign-in on this VM and licence confirmation, already noted
   in PROGRAM.md, before any of this is pushed. Nothing was pushed
   from this track.
6. Success criteria for pass^k fault conditions, to be fixed with
   Track F before its first runs.

## 9. Summary for the programme

The platform is feasible now, not after further study. The skeleton
in this directory already provides seeded, reproducible, fault-aware
simulation at roughly 360 to 6900 times real-time speed, with
deployment requirements from Mohammed's review built in as enforced
rules rather than aspirations. The critical path is porting the six
learning baselines faithfully, deciding legacy versus corrected
semantics, and closing the validation gap with one instrumented
legacy run. Every other track should design against the scenario
matrix in Section 6 so results stay comparable across papers.

## 10. Addendum, 27 December 2026: action space v2

Track D screening exposed a platform blocker, not only a model failure:
under action space v1 every legacy profile tied, aggregation was a
no-op, rerouting changed no measured metric, corrected planners simply
discovered slow reporting, and harmful actions did not discriminate.
The action space is now versioned.

### Migration note

`SimConfig.action_space_version` defaults to 1, which preserves the
original skeleton behaviour exactly, so existing Track A, B, C, D, E
and F results remain reproducible and their test suites still pass
(A 8, B 14, C 12, D 8, E 11, F 38 tests, re-run 27 December 2026).
Opt into the enriched space explicitly with
`SimConfig(..., action_space_version=2)` and record the version in
every result row, as `run_v2_checks.py` does. Both reporting semantics
remain available and labelled in v2: legacy fixed 5 s period with
phase shift, and corrected variable period. New metrics are additive
in both versions: reports suppressed, aggregate packets, aggregation
delay, report sources delivered, controller-state age (all motes and
reachable motes), stale-state fraction, queue drops, link drops,
retransmissions, process delay, max process queue and risky actions.

### What v2 changes

- Working aggregation. An aggregating node buffers reports for up to
  `aggregation_window` (4 s) or `aggregation_max_batch` (8), then
  forwards one aggregate packet, base plus delta bytes per source,
  which the next aggregator can re-aggregate. Suppression saves
  downstream transmissions, receive energy and controller packets.
  The cost is buffering delay and staler controller state, both
  measured per source, so freshness accounting survives suppression.
- Link quality and rerouting. Loss probability is distance dependent,
  `0.005 + 0.35 * (dist/range)^3` capped at 0.60, with up to three
  retransmissions and exponential backoff, and transmit energy grows
  with distance. Long hops cost retries, energy, delay and controller
  packets. Energy-aware rerouting trades more retries and ex-ante
  risky actions for lower delay, fresher state and better delivery.
  Risky actions, lossy link, congested relay or near-dead relay, are
  counted separately from the structural harmful definition, so
  Track F v1 scoring is unchanged.
- Congestion with binding capacity. Each relay serialises packet
  processing, 4 ms plus 0.03 ms per byte, with a waiting queue of 8.
  Synchronised report bursts and fast corrected reporting queue and
  drop; aggregation relieves the queue. Beacons bypass the queue,
  matching their separate control-plane role.
- Freshness accounting. Controller-state age is sampled at every
  control epoch as time since generation of the newest delivered
  report per mote, reported for all motes and for reachable motes,
  with stale fraction above `stale_threshold_s` (10 s). Reporting
  interval therefore trades freshness against energy, controller
  overhead and congestion, instead of slow reporting dominating.

### Evidence, `run_v2_checks.py`, results in `results/action_space_v2.json`

Track D-style planner comparison, six D profiles, both semantics,
nominal and high traffic, five paired repeats, stated intent coverage
at least 0.90, reachable state age at most 10 s, energy at most
6500 mC per mote, controller packets at most 80 per mote. Nominal
traffic, corrected semantics: safe_default is freshest, age 2.29 s,
but infeasible at 8328 mC and 156 controller packets per mote with
1037 queue drops; report_slow is cheaper, 5748 mC and 71 packets,
but age 7.52 s and intent cost 3.37; report_mid_agg and
energy_reroute are feasible in all repeats at cost 3.00 and 2.96,
age 7.39 and 7.22 s, suppressing about 1700 reports per episode.
Slow reporting no longer dominates. Legacy nominal: aggregation
profiles cut energy from 5601 to about 5170 mC per mote and
controller packets from 66 to 44, at age 9.4 against 6.0 s and stale
fraction 0.30 against 0.14. Legacy profile pairs that differ only in
report TTI still tie, as they must, because legacy TTI is phase only;
pairs differing in aggregation or rerouting now separate. High
traffic separates profiles on cost, coverage, queue drops and
retries, although the nominal controller cap makes every profile
infeasible there, so intent caps must scale with offered traffic.

Track F core subset under v2, unmodified runner with only the
SimConfig factory patched to opt into v2, do-nothing against
rule-based, six fault families, severity 2, both semantics, seen
split, five scored repeats: discrimination is preserved. Do-nothing
passes only faulty telemetry; rule-based passes controller partition,
faulty telemetry, link loss and rule corruption at 1.00, energy
hotspot at 0.80 and node death at 0.40, in both semantics, with zero
harmful executed actions. No existing track prototype broke.

Regression tests in `tests/test_action_space_v2.py`, seven tests, lock
in each tradeoff direction, v1 aggregation no-op against v2
suppression, congestion binding and relief, freshness against cost,
slow-reporting dominance broken under the stated intent, determinism,
semantics labelling and version validation. The nine original
platform tests still pass.

### Limits

v2 parameters are modelling choices, not calibrated measurements:
link-loss curve, processing service time, queue limit and aggregation
window need sensitivity sweeps and, for absolute claims, the same
instrumented legacy run or original logs already flagged in
Section 5. Aggregation covers reports, not data packets. Harmful
action labelling remains structural plus ex-ante risky; counterfactual
harm, as in Track F, is still the stronger definition for papers.
