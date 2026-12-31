# SSDWSN discrete-event simulator (`ssdwsn.sim`): reference

This is the reference for the models, the metrics and their limits. For a
guided start, see [getting-started.md](getting-started.md) and the
[documentation index](README.md).

`ssdwsn.sim` is a deterministic, discrete-event simulator of a software-defined
wireless sensor network (SDN-WISE data plane, IEEE 802.15.4 radios). It is meant
for **evaluating new proposals**, such as routing metrics, controller algorithms,
flow-table policies, report and aggregation tuning, and DRL agents. You can
compare them against baselines on identical scenarios, with repeatable results
and confidence intervals.

It complements the real-time emulator in `ssdwsn/main.py`. The emulator needs
root, the `mac802154_hwsim` kernel module and one process per node, and it
measures time with the wall clock, so its results depend on the host's load. The
simulator runs on any OS with Python ≥ 3.9 and needs only the standard library
(numpy is optional, for the RL environment). The same seed always gives the
same result. One run of a 100-node, 5-minute scenario takes about 8 s on one
core, and `-j N` runs controllers and seeds in parallel. Larger networks take
longer: see [Scale and run time](#scale-and-run-time).

It reuses the emulator's SDN-WISE classes (`ssdwsn.openflow.packet`, `entry`,
`window`, `action`), so rules and packets are byte-compatible with the
emulator.

Features at a glance:

| area | what is modelled |
|---|---|
| PHY | path-loss models incl. unit disk; static, temporally correlated and per-frame shadowing; chunk-wise SINR with the O-QPSK BER; co-channel rejection; half duplex |
| MAC | 802.15.4 CSMA/CA with ACKs, retries and IFS, or ContikiMAC-style low-power listening with phase lock |
| mobility | random waypoint, with location shadowing that decorrelates as nodes move |
| data plane | SDN-WISE beacons, reports, aggregation, requests, OPEN_PATH/CONFIG, windowed flow table with idle and hard timeouts |
| control plane | report-based `NetworkView`, in-band `ControllerAPI`, plug-in controllers, opt-in path repair, one or several controllers (east-west updates, delegation, failover), a supervisor agent above them, single- and multi-agent RL environments, language-model controller |
| energy | MICAz state currents, sleep state, constant or solar harvesting |
| test bed | scheduled node crashes and reboots, regional failures, controller outages, jammers, link degradation, blackhole/selective-forwarding/sinkhole attackers, packet traces, parameter sweeps |
| validation | analytical PER tests and a replay of an ns-3.41 lr-wpan study (`validation/simulator/NS3_CROSSCHECK.md`) |

## Quick start

```bash
pip install -e .            # or: export PYTHONPATH=$PWD
python -m ssdwsn.sim list   # registered controllers and node classes
python -m ssdwsn.sim run -c examples/scenarios/grid49.json -j 4 -o results/grid49
python -m ssdwsn.sim replay -c examples/scenarios/testbed_faults.json --controller link-quality -o replay.html
```

`run` evaluates every controller, combined with every node class (`--nodes`,
by default the SDN-WISE data plane `sdn-wise`), on every seed. Each
combination is a *variant*, named after what the experiment varies: the
controller, the node class, or `controller+node` when both vary. It prints
mean ± 95 % CI per metric and paired differences against the first variant
(the baseline), marking significant ones with `*`. It writes the following
files to `-o DIR`:

| file | content |
|---|---|
| `runs.csv` | one row per (controller, node class, seed) with every metric |
| `summary.csv`, `summary.json` | per controller and node class: mean, std, 95 % CI (Student-t), n; paired comparison vs baseline |
| `summary.txt` | the printed table |
| `config.json` | the exact configuration that was run |
| `timeseries/<variant>_seed<k>.csv` | alive nodes, residual energy, PDR, frames and rules every `sample_interval` s |

Override any configuration value without editing files:

```bash
python -m ssdwsn.sim run -c examples/scenarios/random100.json \
    --set topology.nodes=150 --set traffic.interval=2 --seeds 1 2 3 4 5
```

Sweep one parameter (every value × controller × seed), with a long-format CSV:

```bash
python -m ssdwsn.sim sweep -c examples/scenarios/grid49.json --param traffic.interval \
    --values 1 2 5 10 --controllers shortest-path link-quality --seeds 1 2 3 -j 8 -o sweep.csv
```

Every value runs on the same seeds, so under each metric the sweep also
prints the paired difference of each value against the first one.

Write a JSON Lines packet trace per run with `run --trace DIR`, or
`Network(cfg, ctrl, seed, trace="run.jsonl")`. The record types are listed in
`ssdwsn/sim/trace.py`: `tx`, `collision`, `corrupt`, `mac_fail`, `gen`,
`deliver`, `drop` (with the `node` that dropped the packet), `ctrl_drop`,
`ctrl_in`, `ctrl_out`, `death` and `event`.

`replay` records one run into a self-contained HTML player, optionally with
the result table of a full experiment and an MP4 export: see
[replay.md](replay.md). `Network.every(interval, fn)` adds a read-only probe
that is called every `interval` simulated seconds; it draws no random
numbers, so it does not change the results.

Example scenarios in `examples/scenarios/`:

| file | purpose |
|---|---|
| `grid49.json`, `random100.json` | baseline comparisons |
| `lifetime.json` | battery lifetime (FND/HND) |
| `emulator_topo25.json` | a topology saved by the emulator's web UI |
| `lpl_grid49.json` | low-power listening |
| `dynamic_links.json` | time-varying links and walking nodes |
| `testbed_faults.json` | regional crash, pulsed jammer, controller outage, selective forwarding |
| `llm_grid49.json` | `link-quality` against the `llm` controller (needs a model server; [LLM controller](llm.md)) |
| `multi_controller.json` | one controller per sink, a regional controller outage, failover |

From Python:

```python
from ssdwsn.sim import Network, SimConfig, run_experiment

cfg = SimConfig.from_json("examples/scenarios/grid49.json")
summary = Network(cfg, "link-quality", seed=1).run()          # one run -> dict of metrics
runs, stats = run_experiment(cfg, ["shortest-path", "link-quality"], seeds=range(1, 11), jobs=4)
```

## Evaluating a new proposal

1. Write a controller (see `examples/my_controller.py`):

   ```python
   from ssdwsn.sim import Controller, register_controller

   @register_controller("my-proposal")
   class MyProposal(Controller):
       control_interval = 30.0                 # call on_interval() every 30 s

       def link_cost(self, u, v):              # routing metric used by Dijkstra
           return self.view.etx(u, v) / max(self.view.node(v).energy_fraction, 0.05)

       def on_interval(self):                  # periodic optimisation
           for n in self.view.sensor_nodes():
               self.api.set_report_interval(n, 20.0)
   ```

2. Compare it with the baselines on the same seeds:

   ```bash
   python -m ssdwsn.sim run -c examples/scenarios/grid49.json --plugin path/to/my_proposal.py \
       --controllers link-quality my-proposal --seeds 1 2 3 4 5 6 7 8 9 10 -j 4 -o results/mine
   ```

   `--plugin` accepts a `.py` file or an importable module. Pass parameters
   through the scenario file, e.g. `"controller_params": {"my-proposal": {"alpha": 2}}`,
   on the command line with `--set controller_params.my-proposal.alpha=2`, or
   sweep them with `sweep --param controller_params.my-proposal.alpha`. They
   become attributes of the controller instance. A parameter must override a
   class attribute, so a misspelt name raises an error instead of silently
   running the default.

   The workflow, from a first run to a paper, is in [proposals.md](proposals.md).

### Controller override points

| method | called when | default |
|---|---|---|
| `link_cost(u, v)` | Dijkstra needs the cost of link u→v | `1` (hop count) |
| `compute_route(src, dst)` | a route is needed | Dijkstra on `link_cost` over the view |
| `on_request(node, packet)` | a node had a flow-table miss (REQUEST arrived) | `compute_route` + `api.install_path` |
| `on_report(node)` | the view was updated from a node's REPORT | — |
| `on_interval()` | every `control_interval` s | — |
| `on_node_lost(node)` | a node stopped reporting for 3.5 report intervals | — |
| `on_start()` | the network starts | — |

Set `repair_paths = True` (class attribute, or
`"controller_params": {"name": {"repair_paths": true}}`) to re-route installed
paths as soon as a report shows that one of their links is gone. The SDN-WISE
baseline only reacts to table misses, so a busy flow keeps a broken route until
its rules time out. `api.routes` holds every path installed with
`install_path`.

### What a controller can see: `self.view` (`NetworkView`)

The view is built **only from REPORT/AGGR packets that reached a sink**, so it is
stale and incomplete exactly as a real controller's would be.

* `view.nodes[idx]` → `NodeView`: `hops`, `energy_j`, `energy_fraction`, `pos`,
  `last_report`, `report_interval`, `reports`, `is_sink`
* `view.links[u][v]` is the RSSI (dBm) at which v hears u; `view.heard[v][u]` is
  the same, indexed by the receiver
* `view.rssi(u, v)`, `view.prr(u, v, nbytes)`, `view.etx(u, v)`,
  `view.successors(u)`, `view.shortest_path(src, dst, cost)`, `view.sinks()`,
  `view.sensor_nodes()`

`prr` is predicted from the reported RSSI. It multiplies the probability that a
frame is above the receiver sensitivity (Gaussian with σ = √(fading² + 2²) dB)
by 1 − PER(SNR). `etx = 1 / (prr(u→v) · prr_ack(v→u))`.

### What a controller can do: `self.api` (`ControllerAPI`)

Every action is sent **in-band**: as source-routed CONFIG packets along the
min-ETX path from the sink, or as an SDN-WISE OPEN_PATH. These packets cost
airtime and energy and can be lost.

* `install_path(path, idle_timeout=None, method="auto"|"open_path"|"config")`
* `install_rule(node, entry)` / `remove_rule(node, entry=None)` accept any SDN-WISE
  `Entry`, with windows on packet bytes or the status register
* `make_rule(dst, next_hop, idle_timeout)` builds a destination-based rule
* `set_report_interval(node, s)`, `set_beacon_interval(node, s)`, `set_aggregator(node, on)`.
  A CONFIG packet carries a period as 16 bits of milliseconds, so `s` must be
  between 0.05 and 65.535 s; other values raise `ValueError`.
* `oracle()` returns the ground-truth `Network`. Use it **only** for upper-bound
  baselines or debugging, never in a proposal.

### Data-plane extensions: node classes

The data plane is `ssdwsn.sim.node.SimNode`, registered as `sdn-wise`. To
evaluate a node-side proposal, such as a new parent selection, aggregation
scheme or link estimator, subclass it, override what it changes
(`_select_parent`, `make_report`, `_aggregate`, `on_mac_sent`, `on_overhear`
with `overhears = True`; state lost on a reboot belongs in `_reset_state`)
and register it with `@register_node("my-node")`. Then:

* `--plugin my_node.py --nodes sdn-wise my-node` compares it with SDN-WISE on
  the same seeds (`run`, `sweep`, and `replay --experiment`);
  `replay --node my-node` records it. The scenario keys `nodes` and
  `node_params` do the same from a file.
* Class attributes are its parameters: `"node_params": {"my-node": {"margin": 1}}`,
  `--set node_params.my-node.margin=1`, or `sweep --param node_params.my-node.margin`.
  A name that is not a class attribute is an error.
* In Python: `Network(cfg, controller, node_class="my-node")`, or the class itself.

`examples/my_node.py` is a worked example, explained in
[proposals.md](proposals.md#node-side-proposals).

## Learning-based controllers: `ssdwsn.sim.env.SDWSNEnv`

`SDWSNEnv` is an environment with the Gymnasium interface (no dependency on
Gymnasium): `reset(seed) -> (obs, info)` and
`step(action) -> (obs, reward, terminated, truncated, info)`. Each step advances
the simulation by `step_interval` simulated seconds. See
`examples/rl_random_agent.py`.

* `obs["nodes"]` is an `[N, 8]` array with these columns: known, is_sink,
  energy fraction, hops/DIST_MAX, normalised degree, mean neighbour PRR,
  report interval / base, report age / base. `obs["adjacency"]` is the
  `[N, N]` matrix of predicted PRR. Everything comes from the controller's
  view.
* `action` is a dict with optional keys `report_interval`, `beacon_interval`,
  `aggregator`, `node_cost` (a multiplier on the cost of links into a node),
  and `reroute`. Each key takes a per-node list or a `{node: value}` dict.
  `action` can also be a callable `f(api, view)`.
* `reward_fn(env, delta)` receives the per-step counter changes (`generated`,
  `delivered`, `energy_j`, `comm_energy_j`, `control_frames`, `dead`). The
  default is `PDR − 0.05·radio mJ/node − 0.01·control frames/node`.

`SDWSNEnv` drives one controller, so it needs
`control_plane.domains = "single"`. With several controllers,
`ssdwsn.sim.marl.MultiAgentSDWSNEnv` makes each controller an agent, with
PettingZoo's parallel API, per-region or shared rewards, and actions limited
to the agent's own region; see
[one learning agent per controller](agents.md#one-learning-agent-per-controller).

For a language model in the same loop, see the `llm` controller
([LLM controller](llm.md)): it turns the view into a prompt and the model's
JSON answer into checked in-band actions, with decision latency and a
response cache for reproducible runs.

## Several controllers: `control_plane`

By default one logical controller serves every sink. The `control_plane`
section splits the sinks into **control domains**, each with its own
controller:

```json
"control_plane": {"domains": "per_sink", "sync_interval": 10, "sync_delay": 0.01,
                  "failover": true, "failover_delay": 5}
```

| key | default | |
|---|---|---|
| `domains` | `"single"` | `"single"`, `"per_sink"`, or groups of sink ids such as `[[22, 44], [72, 77]]` |
| `sync_interval` | 10 | seconds between east-west updates; 0: the controllers share nothing |
| `sync_delay` | 0.01 | one-way delay of the east-west link (s) |
| `failover` | false | a live controller adopts the sinks of a controller that is down |
| `failover_delay` | 5 | time to detect the outage and move the sinks (s) |
| `supervisor` | null | a supervisor agent above the controllers: `"rules"`, `"llm"` or a registered name ([Agents](agents.md)) |
| `supervisor_params` | {} | its parameters, e.g. `{"interval": 120}` |

How the controllers work together:

* **One instance per domain.** Each domain runs its own instance of the
  scenario's controller, with the same class and parameters;
  `self.domain` is its index. It receives the packets of its own sinks only,
  and builds its view from the reports they deliver.
* **East-west updates.** Every `sync_interval`, each controller sends its
  peers the nodes whose reports it received since its last update: the
  node's state and neighbour list, 17 bytes plus 3 per neighbour. A peer
  keeps an entry only if it is newer than its own. `NodeView.origin` records
  the domain each node came from, and `on_sync(peer, nodes)` is called after
  an update.
* **Delegation.** A controller sends packets only through the sinks it
  serves (`self.connected_sinks()`). To configure a node of another domain,
  it asks that domain's controller over the east-west link, and that
  controller sends the CONFIG through its own sinks.
* **Outages and failover.** A `controller_outage` event with `"domain": d`
  (or a list) takes down only those controllers; without it, all of them go
  down. With `failover`, the sinks of a controller that is down move to the
  next live controller after `failover_delay`, and move back when it recovers.

With several domains, the summary adds `control_domains`,
`east_west_messages`, `east_west_bytes`, `east_west_delegations`, `failover`
and `failback`. The numbers a controller adds itself, such as `llm_*`, are
summed over the controllers. One `llm` controller per domain gives one
language-model agent per region ([LLM controller](llm.md#several-agents)).

`examples/scenarios/multi_controller.json` has 100 nodes, 4 sinks and
time-varying links, and the controller of domain 0 is down from 300 to 600 s.
Its results are in [the test-bed guide](testbed.md#several-controllers).

A **supervisor** (`control_plane.supervisor`) runs a slow loop above the
controllers. It reads one row per controller, built from what that
controller knows. It sets their tunable parameters and region-wide report,
beacon and aggregation settings, and can move sinks between them; see
[Agents above the controllers](agents.md).

## Models

### Event kernel and reproducibility
`engine.Simulator` keeps a heap of events with FIFO tie-breaking. Every random
component draws from its own named stream, `random.Random("ssdwsn:<seed>:<name>")`.
Two controllers run with the same seed therefore see the same topology,
shadowing and traffic arrivals (common random numbers), so you can compare them
with paired statistics across seeds. `tests/test_sim.py` checks that identical
seeds give identical results and that traffic is identical across controllers.

### PHY (`radio.py`, `channel.py`)
* Path loss: `friis`, `log_distance`, `log_normal_shadowing` (default: n = 3,
  σ = 4 dB static per-link shadowing, symmetric by default), `two_ray_ground`,
  `itu_indoor`, and `unit_disk` (`unit_disk_range_m`, as ns-3
  RangePropagationLossModel). Optional per-frame fading (`radio.fading_std_db`).
* The radio is CC2420-like: 0 dBm TX, −95 dBm sensitivity, −100 dBm noise floor,
  −77 dBm CCA threshold, 250 kb/s, 6-byte PHY header, 11-byte MAC overhead and
  5-byte ACKs.
* Reception: the receiver locks onto the first frame above its sensitivity, and
  only while its radio is on. By default (`reception_model = "chunked"`, as ns-3
  lr-wpan) the frame is split into intervals of constant interference. The
  decoding probability is the product over intervals of
  (1 − BER(SINR_k))^bits_k, with the IEEE 802.15.4 O-QPSK BER. A short overlap
  therefore costs only the bits it hits. `"max"` uses one SINR against the
  maximum interference seen during the frame, which is pessimistic and faster.
* A frame is also lost when its SIR is below the co-channel rejection threshold
  (`co_channel_rejection_db`, 3 dB from the CC2420 datasheet; `null` disables
  it, as in ns-3). Radios are half-duplex.
* As a result, hidden terminals, collisions and capture failures emerge from
  the model. Collisions are counted only at the intended receivers.
  `tests/test_channel_validation.py` checks the single-link success rate
  against the analytical PER and the chunk-wise model against its closed form.

### MAC (`mac.py`)
* `mac.duty_cycle = "none"` (default): unslotted IEEE 802.15.4 CSMA/CA with
  macMinBE 3, macMaxBE 5, 4 backoffs and 3 retries. It uses real ACK frames with
  turnaround and ACK-wait timing, and applies SIFS/LIFS after every frame
  (`use_ifs`). It suppresses duplicates and has a FIFO queue of 100 frames.
* `mac.duty_cycle = "lpl"`: ContikiMAC-style low-power listening
  (`LplMac`).
  * Each receiver wakes every `wakeup_interval_s` (default 1/8 s) by its own
    drifting clock (`lpl_clock_drift_ppm`). It makes `lpl_cca_count` CCAs, with
    the radio off in between, and goes back to sleep unless energy was detected.
  * A sender makes `lpl_tx_cca_count` CCAs. It then repeats the full frame
    until it is acknowledged, or for one wake-up interval; broadcasts are
    repeated for the whole interval.
  * Phase lock learns each neighbour's wake-up time from ACKs and starts the
    strobe just before it.
  * Busy channels and failed strobes back off by whole wake-up intervals, as
    Contiki's CSMA does on top of an RDC layer.
  * Mains-powered sinks stay awake (`lpl_sink_always_on`).
  * The channel-check threshold defaults to the receiver sensitivity (CC2420
    CCA mode 3). Set `lpl_cca_threshold_dbm` to −77 to model energy-detect-only
    checks, which cannot wake a node for links weaker than the threshold.
  * Broadcast strobes are expensive. With 8 Hz checks, beacon and report
    periods of 5 s saturate dense neighbourhoods; `lpl_grid49.json` uses 30 s.

### Energy (`energy.py`)
Energy is integrated over the time spent in each radio state, using MICAz
currents at 3 V: TX 17.4 mA, RX/listen 19.7 mA, sleep 0.02 mA, MCU 8 mA
active and 0.015 mA in power-save while the duty-cycled radio sleeps. With the
always-on MAC, `listen_duty_cycle` < 1 approximates an idealised synchronous
duty cycle. Sinks are mains powered. A node dies when its battery is empty.
`stop_dead_fraction` ends the run early, for lifetime studies (FND/HND
metrics).

Optional harvesting tops up the battery, up to `battery_capacity_j`:
`harvest_power_mw` is the mean power for the `constant` profile and the peak
for `solar`. The solar profile is a half sine with period `harvest_period_s`
and zero output at night.

### Dynamics and mobility (`dynamics.py`)
Section `dynamics`, all off by default:
* `shadowing_std_db`, `coherence_time_s`: a Gauss-Markov shadowing term per
  link, the same in both directions. Its autocorrelation is
  exp(−lag / coherence).
* `mobility = "random_waypoint"`: moves the `mobile_nodes`, or a
  `mobile_fraction` of the battery nodes, at `speed_min_mps`–`speed_max_mps`
  with `pause_s` pauses, inside `area` (default: the deployment's bounding box).
  When a node moves, its path loss follows the new distance and the static
  shadowing of its links decorrelates as exp(−moved / `decorrelation_distance_m`)
  (Gudmundson).
* Links are re-evaluated every `update_interval_s`, and `link_changes` counts
  links crossing the sensitivity.

### Scheduled events: faults and attacks (`events.py`)
`"events": [...]` lists actions with `at`, an optional `duration` after which
the action is undone, and a node selection. The selection is `nodes`,
`random: k`, `busiest: k` (the k nodes that have forwarded the most data) or
`region: [x, y, r]`.

| action | effect |
|---|---|
| `fail` / `recover` | crash (RAM lost: flow table, neighbours, queues; battery kept) / cold reboot |
| `controller_outage` | packets to and from the controller are lost |
| `jammer` | interference from `position` at `power_dbm` through the SINR and CCA model; `period` / `on_time` for pulsed jamming |
| `degrade_link` | adds `loss_db` to `link: [i, j]` |
| `attack` | `blackhole`, `selective_forwarding` (`drop_probability`) or `sinkhole` (advertises 0 hops); `control: true` also drops forwarded reports |

Attackers keep reporting normally, so the controller cannot see them unless a
proposal detects them.

`net.events.log` records what each event did: `t`, `action`, the `nodes` it
acted on and its other `params`, plus an entry with `"end": True` when an
event with a `duration` is undone. [testbed.md](testbed.md) has examples.

### Data plane (`node.py`, `flowtable.py`)
This follows SDN-WISE:
* Beacons build a hop-count gradient. Parent selection uses hysteresis and
  breaks loops, and ignores links below `rssi_threshold_dbm`.
* REPORTs list the neighbours above the threshold, at most `MAX_NEIG` of them,
  with their RSSI. They travel up the beacon tree, optionally merged by
  aggregator nodes into AGGR packets.
* A flow-table miss buffers the packet and sends a REQUEST, fragmented into
  parts when needed. The controller then answers with OPEN_PATH or CONFIG
  ADD_RULE.
* The flow table applies the full SDN-WISE window semantics: every window must
  match, the most specific rule wins, and rules have idle timeouts. Its capacity
  is limited, and it can optionally evict the least recently used rule.
* Supported CONFIG properties: ADD_RULE, REM_RULE, RP_TTI (report interval),
  BE_TTI (beacon interval) and IS_AGGR.
* Sinks reach the controller over an out-of-band link with configurable delay.
* Every packet is sent in one 802.15.4 frame of at most 127 bytes: the 11-byte
  MAC header and FCS, the 18-byte SSDWSN header and the payload. A data
  payload can therefore be at most 98 bytes. SDN-WISE has no fragmentation, so
  a packet that would not fit is dropped as `frame_too_long`, and aggregators
  close an AGGR packet before it would exceed the frame.
* `rule_hard_timeout` bounds the lifetime of a rule since its last
  installation, like the SDN-WISE entry TTL.
* Reference set-ups can use `timer_phase` (`random` or `sync`),
  `beacon_start` and `report_start`, `beacon_mode` (`broadcast`, or `fanout`
  for acknowledged unicast copies as in the emulator), and `static_routes`
  (fixed BFS parents).

### Traffic (`traffic.py`)
The traffic models are `periodic`, `poisson`, `burst` and `none`. Destinations
can be `sink`, `random`, or `target` (read from the "target" field of emulator
topology files). Data is generated from the end of the warmup by default.

## Metrics

Delivery and delay metrics count only data packets **generated after the
warmup**. Energy, frame and overhead counters cover the measurement window
`[warmup, end]`.

| group | keys |
|---|---|
| delivery | `pdr`, `generated`, `delivered`, `throughput_bps`, `hops_mean`, `report_pdr`, `report_delay_mean_ms`, `report_delay_p95_ms` |
| delay | `delay_mean_ms`, `delay_p50_ms`, `delay_p95_ms`, `delay_p99_ms`, `jitter_ms` |
| energy | `energy_total_j`, `energy_mean_j`, `energy_max_j`, `energy_std_j`, `energy_comm_mean_j` (radio TX/RX only), `energy_per_delivered_mj`, `residual_energy_min_j` |
| lifetime | `first_node_death_s`, `half_nodes_death_s`, `alive_fraction`, `radio_duty_cycle` |
| overhead | `control_frames`, `control_bytes`, `data_frames`, `data_bytes`, `control_overhead_ratio`, `control_frames_per_delivered`, `frames_<type>` (beacon, report, request, config, open_path, aggr, ack, ...) |
| MAC/PHY | `collisions`, `corrupted_frames`, `retransmissions`, `cca_busy`, `mac_drops`, `duplicates` |
| control plane | `requests`, `rules_installed`, `table_full`, `rules_mean` |
| several controllers | `control_domains`, `east_west_messages`, `east_west_bytes`, `east_west_delegations`, `failover`, `failback` |
| supervisor | `supervisor`, `supervisor_decisions`, `supervisor_actions_applied`, `supervisor_actions_rejected`, `supervisor_actions_unchanged`, `supervisor_actions_lost`, ... ([Agents](agents.md)) |
| `llm` controller | `llm_decisions`, `llm_calls`, `llm_cache_hits`, `llm_actions_applied`, `llm_actions_rejected`, ... ([LLM controller](llm.md#results)) |
| losses | `lost_<reason>`: `retries_exceeded`, `channel_access_failure`, `queue_overflow`, `no_rule`, `no_route`, `ttl_expired`, `node_dead`, `node_failed`, `attack`, ... |
| dynamics | `link_changes` |

`report_pdr` counts the reports that reach a sink, including those carried in
AGGR packets; `report_delay_*` covers plain REPORT packets only, because an
aggregated report no longer carries its own timestamp.

When the radio is always on, `energy_mean_j` is dominated by idle listening and
the MCU, which do not depend on the protocol. To compare how much energy the
protocols themselves use, look at `energy_comm_mean_j` and
`energy_per_delivered_mj`.

## Scale and run time

The simulator has no fixed limit on the number of nodes. Addresses are two
bytes (up to 65 534 nodes), routes can have up to 100 hops, and a report
lists at most 26 neighbours. In practice, run time and the protocol's own
traffic set the limit.

The table below was made with `python examples/scalability.py`. Each size is
`random100.json` scaled up at constant density (100 nodes per 250 m × 250 m),
with more sinks for larger networks. Every run uses the link-quality
controller, seed 1, and simulates 300 s (120 s warm-up) on one core of a
4-core cloud VM (Python 3.13). Beacons and reports are sent every 5 s (the
simulator's default) or every 30 s (the period of every example scenario).

| nodes | sinks | area (m) | run time, 5 s periods | data PDR | report PDR | control/data frames | run time, 30 s periods | data PDR | report PDR | control/data frames |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 1 | 250 × 250 | 8 s | 0.945 | 0.934 | 3.0 | 2.5 s | 0.982 | 0.990 | 0.6 |
| 250 | 1 | 395 × 395 | 50 s | 0.730 | 0.667 | 3.3 | 17 s | 0.881 | 0.811 | 1.1 |
| 500 | 2 | 559 × 559 | 230 s | 0.527 | 0.482 | 5.2 | 49 s | 0.864 | 0.785 | 0.9 |
| 1000 | 4 | 791 × 791 | 510–600 s | 0.581 | 0.491 | 5.2 | 178 s | 0.831 | 0.741 | 1.7 |

The delivery ratios are exact: the same seed gives the same result. Run times
depend on the machine and its load. The 1000-node run took 513 s alone and
603 s while another run shared the machine.

* **Run time grows faster than the number of nodes.** 10 times the nodes
  took 60–70 times as long. Every frame is evaluated at every node that can
  sense it, down to 10 dB below the noise floor: about 80 nodes per frame in
  the 100-node network and about 200 in the 1000-node one. Larger networks
  also send more frames, and more control frames per data frame.
* **With the default 5 s periods, delivery collapses as the network grows.**
  Every node's beacons and reports converge on the sinks. At 500 nodes there
  are five control frames on the air for every data frame. Most lost data
  packets run out of MAC retries (at 250 nodes, 966 of 1237 losses), and the
  controller's view goes stale because a third to more than half of the
  reports are lost.
* **Slower control traffic restores it.** With 30 s periods, the same
  networks deliver 83–98 % of their data, and they run 3–5 times faster
  because there are fewer frames to simulate.

For large networks, set `protocol.report_interval` and
`protocol.beacon_interval` to suit the size, and add sinks. This collapse is
the protocol's behaviour, which the simulator reproduces. A proposal that
reduces control traffic or spreads it out is exactly what such a scenario
can evaluate.

## Scenario files

Scenario files are JSON with the sections `topology`, `radio`, `mac`, `energy`,
`protocol`, `traffic`, `dynamics` and `control_plane`, plus top-level `name`, `description`,
`sim_time`, `warmup`, `seeds`, `controllers`, `controller_params`, `nodes`, `node_params`,
`sample_interval`, `stop_dead_fraction` and `events`.
`ssdwsn/sim/config.py` documents every field with its unit and default. Unknown
keys are rejected, so a typo raises an error instead of silently running the
defaults.

Topologies saved by the emulator's web UI (`outputs/topo/*.json`) load with
`"topology": {"type": "file", "path": "...", "position_scale": 0.4}`. A relative
path is resolved against the scenario file's directory. The loader reads
positions, sinks, traffic targets and, if `energy.use_topology_energy` is set,
each node's battery level.

## Validation

* `tests/test_channel_validation.py` checks the PHY against closed forms:
  single-link PER, the co-channel rejection threshold, and chunk-wise SINR on a
  partial overlap.
* `validation/simulator/run_ns3_crosscheck.py` replays the ns-3.41 lr-wpan
  study in `validation/crossval/`: the same topologies, unit-disk links,
  traffic and timing. With ns-3's reception rule (no co-channel rejection),
  data PDR matches ns-3 to three decimals in all six cells. Data delay is
  3–12 % lower. The collapse of synchronised reports is reproduced: report PDR
  0.56/0.41/0.31 vs ns-3 0.49/0.36/0.24 at 25/50/100 motes. The table and a
  discussion are in `validation/simulator/NS3_CROSSCHECK.md`;
  `tests/test_ns3_crosscheck.py` guards it.

## Assumptions and limitations

State these in your paper's simulation set-up section:

* Beacon-enabled (slotted) 802.15.4, TSCH and multiple channels are not
  modelled. Fast fading is i.i.d. per frame; time-varying shadowing and
  mobility are available in `dynamics`.
* There is no preamble capture of a later, stronger frame unless
  `radio.capture` is set. The co-channel rejection threshold makes
  equal-power collisions always fatal, whereas ns-3 decodes some of them
  (see the cross-check).
* The LPL MAC follows ContikiMAC's mechanisms but not its code. Its fast-sleep
  optimisation and burst (frame-pending) transfers are not modelled.
* Frame timing does not include IPv6/6LoWPAN processing. Delays are about 10 %
  below ns-3 with a full IP stack.
* The controller predicts link quality from the reported RSSI. It does not
  measure it, so overhearing-based estimators belong in the data plane.
* The sink–controller link is out-of-band and never loses packets, except
  during a scheduled `controller_outage`. Every controller has the same link
  delay to its sinks.
* With several controllers, every domain runs the same controller class. The
  east-west link has a fixed delay and loses nothing. A controller knows at
  once when a peer is down, so it never delegates to one.
* A node whose battery runs dry stays dead even if harvesting would refill it.

## Tests

```bash
python -m pytest tests
```
