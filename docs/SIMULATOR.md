# SSDWSN discrete-event simulator (`ssdwsn.sim`)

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
same result. One run of a 100-node, 10-minute scenario takes about 15 s on one
core, and `-j N` runs controllers and seeds in parallel.

It reuses the emulator's SDN-WISE classes (`ssdwsn.openflow.packet`, `entry`,
`window`, `action`), so rules and packets are byte-compatible with the
emulator.

## Quick start

```bash
pip install -e .            # or: export PYTHONPATH=$PWD
python -m ssdwsn.sim list   # registered controllers
python -m ssdwsn.sim run -c examples/scenarios/grid49.json -j 4 -o results/grid49
```

`run` evaluates every controller on every seed. It prints mean ± 95 % CI per
metric and paired differences against the first controller (the baseline),
marking significant ones with `*`. It writes the following files to `-o DIR`:

| file | content |
|---|---|
| `runs.csv` | one row per (controller, seed) with every metric |
| `summary.csv`, `summary.json` | mean, std, 95 % CI (Student-t), n; paired comparison vs baseline |
| `summary.txt` | the printed table |
| `config.json` | the exact configuration that was run |
| `timeseries/<controller>_seed<k>.csv` | alive nodes, residual energy, PDR, frames and rules every `sample_interval` s |

Override any configuration value without editing files:

```bash
python -m ssdwsn.sim run -c examples/scenarios/random100.json \
    --set topology.nodes=150 --set traffic.interval=2 --seeds 1 2 3 4 5
```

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
   through the scenario file, e.g. `"controller_params": {"my-proposal": {"alpha": 2}}`;
   they become attributes of the controller instance.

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
* `set_report_interval(node, s)`, `set_beacon_interval(node, s)`, `set_aggregator(node, on)`
* `oracle()` returns the ground-truth `Network`. Use it **only** for upper-bound
  baselines or debugging, never in a proposal.

### Data-plane extensions

The data plane is `ssdwsn.sim.node.SimNode`. To evaluate a node-side proposal,
such as a new parent selection, a new aggregation scheme or passive link
estimation, subclass it and override methods such as `_select_parent`,
`make_report`, `_aggregate` or `on_overhear` (set `overhears = True`). Then
pass your class as `Network(cfg, controller, node_class=MyNode)`.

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
  `itu_indoor`. Optional per-frame fading (`radio.fading_std_db`).
* The radio is CC2420-like: 0 dBm TX, −95 dBm sensitivity, −100 dBm noise floor,
  −77 dBm CCA threshold, 250 kb/s, 6-byte PHY header, 11-byte MAC overhead and
  5-byte ACKs.
* Reception: the receiver locks onto the first frame above its sensitivity. At
  the end of the frame it is decoded with probability 1 − PER. PER uses the IEEE
  802.15.4 O-QPSK BER formula with the SINR against the **maximum** interference
  seen during the frame. The frame is also lost when its SIR is below the
  co-channel rejection threshold (3 dB, from the CC2420 datasheet). Radios are
  half-duplex.
* As a result, hidden terminals, collisions and capture failures emerge from
  the model. Collisions are counted only at the intended receivers.
  `tests/test_channel_validation.py` checks the single-link success rate
  against the analytical PER.

### MAC (`mac.py`)
Unslotted IEEE 802.15.4 CSMA/CA with macMinBE 3, macMaxBE 5, 4 backoffs and
3 retries. It uses real ACK frames with turnaround and ACK-wait timing,
suppresses duplicates, and has a FIFO queue of 100 frames.

### Energy (`energy.py`)
Energy is integrated over the time spent in each radio state, using MICAz
currents: TX 17.4 mA, RX/listen 19.7 mA, MCU 8 mA, at 3 V. With
`listen_duty_cycle` < 1 the model approximates an idealised synchronous
duty-cycled radio. Sinks are mains powered. A node dies when its battery is
empty. `stop_dead_fraction` ends the run early, for lifetime studies (FND/HND
metrics).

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
| delivery | `pdr`, `generated`, `delivered`, `throughput_bps`, `hops_mean` |
| delay | `delay_mean_ms`, `delay_p50_ms`, `delay_p95_ms`, `delay_p99_ms`, `jitter_ms` |
| energy | `energy_total_j`, `energy_mean_j`, `energy_max_j`, `energy_std_j`, `energy_comm_mean_j` (radio TX/RX only), `energy_per_delivered_mj`, `residual_energy_min_j` |
| lifetime | `first_node_death_s`, `half_nodes_death_s`, `alive_fraction` |
| overhead | `control_frames`, `control_bytes`, `data_frames`, `data_bytes`, `control_overhead_ratio`, `control_frames_per_delivered`, `frames_<type>` (beacon, report, request, config, open_path, aggr, ack, ...) |
| MAC/PHY | `collisions`, `corrupted_frames`, `retransmissions`, `cca_busy`, `mac_drops`, `duplicates` |
| control plane | `requests`, `rules_installed`, `table_full`, `rules_mean` |
| losses | `lost_<reason>`: `retries_exceeded`, `channel_access_failure`, `queue_overflow`, `no_rule`, `no_route`, `ttl_expired`, `node_dead`, ... |

When the radio is always on, `energy_mean_j` is dominated by idle listening and
the MCU, which do not depend on the protocol. To compare how much energy the
protocols themselves use, look at `energy_comm_mean_j` and
`energy_per_delivered_mj`.

## Scenario files

Scenario files are JSON with the sections `topology`, `radio`, `mac`, `energy`,
`protocol` and `traffic`, plus top-level `sim_time`, `warmup`, `seeds`,
`controllers`, `controller_params`, `sample_interval` and `stop_dead_fraction`.
`ssdwsn/sim/config.py` documents every field with its unit and default. Unknown
keys are rejected, so a typo raises an error instead of silently running the
defaults.

Topologies saved by the emulator's web UI (`outputs/topo/*.json`) load with
`"topology": {"type": "file", "path": "...", "position_scale": 0.4}`. A relative
path is resolved against the scenario file's directory. The loader reads
positions, sinks, traffic targets and, if `energy.use_topology_energy` is set,
each node's battery level.

## Assumptions and limitations

State these in your paper's simulation set-up section:

* Beacon-enabled (slotted) 802.15.4, multiple channels and mobility are not
  modelled. Shadowing is static for the whole run, and fast fading is i.i.d.
  per frame.
* Interference uses the maximum over the frame (a pessimistic choice) rather
  than chunk-wise SINR. There is no preamble capture unless `radio.capture` is
  set.
* `listen_duty_cycle` scales the idle-listening energy; it does not simulate a
  duty-cycled MAC protocol such as X-MAC or ContikiMAC.
* The controller predicts link quality from the reported RSSI. It does not
  measure it, so overhearing-based estimators belong in the data plane.
* The sink–controller link is out-of-band and never loses packets.

## Tests

```bash
python -m pytest tests
```
