# Using `ssdwsn.sim` as a test bed

A test-bed experiment asks how a network, and the proposal that controls it,
behaves when things go wrong. Nodes crash and reboot, an area loses power, a
jammer switches on, the controller becomes unreachable, a link fades, or
compromised nodes start dropping traffic. In `ssdwsn.sim` these are
**scheduled events** in the scenario file. They are deterministic, so every
controller under test meets exactly the same failures at the same times.

<p align="center">
  <a href="media/testbed_faults.mp4"><img src="media/testbed_faults.gif" width="880" alt="Replay of testbed_faults: regional crash, jammer, controller outage, selective forwarding"></a><br>
  <sub><code>examples/scenarios/testbed_faults.json</code>, recorded with <code>replay --video</code>: <a href="media/testbed_faults.mp4">MP4 (73 s)</a></sub>
</p>

## Scheduled events

`"events"` is a list of objects. Each one has a time `at` (s), an `action` and,
optionally, a `duration` (s) after which the action is undone.

```json
"events": [
  {"at": 300, "action": "fail", "region": [150, 150, 40], "duration": 180},
  {"at": 500, "action": "jammer", "position": [45, 45], "power_dbm": 0,
   "duration": 120, "period": 2.0, "on_time": 0.5},
  {"at": 700, "action": "controller_outage", "duration": 60},
  {"at": 850, "action": "attack", "type": "selective_forwarding", "busiest": 3,
   "drop_probability": 0.7}
]
```

| action | effect | parameters |
|---|---|---|
| `fail` | crash: the node loses its RAM (flow table, neighbours, queues) and keeps its battery | node selection |
| `recover` | cold reboot of crashed nodes | node selection |
| `controller_outage` | packets to and from the controller are lost | `domain`: one control domain or a list, with [several controllers](#several-controllers) (default: all) |
| `jammer` | interference from a point, through the same SINR and CCA model as frames | `position: [x, y]`, `power_dbm` (default 0), optional `period` and `on_time` (s) for pulsed jamming |
| `degrade_link` | extra attenuation on one link | `link: [i, j]`, `loss_db`, `symmetric` (default true) |
| `attack` | compromised forwarders | `type`: `blackhole`, `selective_forwarding` (`drop_probability`, default 0.5) or `sinkhole` (advertises hop count 0 and drops); `control: true` also drops forwarded reports and requests |
| `stop_attack` | the nodes behave again | node selection |

**Node selection**, for `fail`, `recover`, `attack` and `stop_attack`:

| key | selects |
|---|---|
| `nodes: [3, 7]` | these nodes |
| `random: k` | k battery nodes, drawn from the scenario's `events` random stream |
| `busiest: k` | the k battery nodes that have forwarded the most data so far: a targeted attack, or the worst-case failure |
| `region: [x, y, r]` | every battery node within r metres of (x, y): a correlated failure such as a power cut |

Sinks are never picked unless the event has `include_sinks: true`.

The controller learns about a failure only from the reports that stop
arriving: it drops a node from its view after 3.5 report intervals. That is
105 s with the 30 s report period of the example scenarios, and 17.5 s with
5 s. Lower `protocol.report_interval` to study faster detection, at the cost
of more control traffic (see
[Scale and run time](SIMULATOR.md#scale-and-run-time)).

Attackers keep sending their own reports normally, so the controller cannot see
them unless a proposal detects them. That is what makes the attack events
useful for evaluating detection and trust schemes.

## Several controllers

With `control_plane.domains` set to `"per_sink"` or to groups of sinks, each
group of sinks has its own controller. The controllers exchange view updates
over an east-west link, configure each other's nodes on request, and can
take over each other's sinks
([the model](SIMULATOR.md#several-controllers-control_plane)). An outage
then hits one region instead of the whole network.

`examples/scenarios/multi_controller.json` has 100 nodes, 4 sinks and
time-varying links, so routes keep breaking and need the controller. The
controller of domain 0 is down from 300 to 600 s. With a single controller,
domain 0 is the whole control plane:

```bash
python -m ssdwsn.sim sweep -c examples/scenarios/multi_controller.json \
    --param control_plane.domains --values single per_sink -j 4
python -m ssdwsn.sim sweep -c examples/scenarios/multi_controller.json \
    --param control_plane.failover --values false true -j 4
```

| control plane (5 seeds) | PDR | delay (ms) | control frames | east-west traffic |
|---|---|---|---|---|
| one controller | 0.674 ± 0.038 | 8.53 ± 0.84 | 14671 ± 1256 | — |
| one per sink | 0.744 ± 0.025 | 7.47 ± 0.60 | 13391 ± 1290 | 410 ± 8 kB |
| one per sink, failover after 5 s | 0.762 ± 0.021 | | | |

Paired over the seeds, one controller per sink delivers +0.070 ± 0.020 more
data than a single controller, with −1.06 ± 0.53 ms of delay and −1280 ± 882
control frames: the three other regions keep their controller. Failover adds
+0.018 ± 0.006, since the orphaned region gets a controller back after 5 s.
All four differences are significant.

Distribution has a price when nothing fails. With traffic between random
nodes and no outage, many flows cross domains, and a controller routes them
with what its peers last told it:

```bash
python -m ssdwsn.sim sweep -c examples/scenarios/multi_controller.json \
    --set traffic.destination=random --set 'events=[]' \
    --param control_plane.sync_interval --values 10 0 60 -j 4
```

| control plane (5 seeds, no outage) | PDR | paired difference |
|---|---|---|
| one controller | 0.299 ± 0.023 | |
| one per sink, east-west updates every 10 s | 0.278 ± 0.018 | −0.021 ± 0.010 vs one controller |
| one per sink, updates every 60 s | 0.264 ± 0.020 | −0.014 ± 0.003 vs every 10 s |
| one per sink, no updates | 0.229 ± 0.016 | −0.049 ± 0.005 vs every 10 s |

All the differences are significant. With updates every 10 s, the
controllers exchange 523 kB and relay 5670 configurations to each other,
and the nodes send 500 ± 82 more flow requests than with one controller.
Any-to-any traffic over changing links is hard for SDN-WISE whatever the
control plane, hence the low delivery for all of them. Placement,
synchronisation and failover policies can be compared the same way
([control-plane proposals](proposals.md#control-plane-proposals)). A
supervisor agent above the controllers can take over the sinks of a
controller that is down, among other policies; its results on this scenario
are in [Agents above the controllers](agents.md#results).

## Time-varying links and mobility

The `dynamics` section is off by default.

```json
"dynamics": {
  "shadowing_std_db": 4.0, "coherence_time_s": 60,
  "mobility": "random_waypoint", "mobile_fraction": 0.1,
  "speed_min_mps": 0.5, "speed_max_mps": 1.5, "pause_s": 10
}
```

* `shadowing_std_db` and `coherence_time_s` add a Gauss-Markov shadowing term
  to every link, the same in both directions. Its correlation after a lag t is
  exp(−t / coherence).
* `mobility: "random_waypoint"` moves `mobile_nodes` (a list of indices), or a
  `mobile_fraction` of the battery nodes, inside `area` (default: the
  deployment's bounding box). The static shadowing of a moving node's links
  decorrelates with the distance moved, exp(−moved / `decorrelation_distance_m`).
* Links are re-evaluated every `update_interval_s`. The metric `link_changes`
  counts links that crossed the receiver sensitivity.

<p align="center">
  <a href="media/dynamic_links.mp4"><img src="media/dynamic_links.png" width="760" alt="dynamic_links replay: five nodes walk through the grid"></a><br>
  <sub><code>dynamic_links.json</code>: five walking nodes (white rings) and fading links: <a href="media/dynamic_links.mp4">MP4</a></sub>
</p>

## Energy, lifetime and harvesting

* `energy.initial_energy_j` sets the battery (sinks are mains powered).
  A node dies when it is empty, and `stop_dead_fraction` ends the run once that
  fraction of nodes is dead (lifetime studies: `first_node_death_s`,
  `half_nodes_death_s`).
* `mac.duty_cycle: "lpl"` switches to ContikiMAC-style low-power listening.
  With the always-on MAC, idle listening dominates the energy, so compare
  protocols on `energy_comm_mean_j` (radio TX and RX only) or
  `energy_per_delivered_mj`.
* `energy.harvest_power_mw` with `harvest_profile: "constant"` or `"solar"`
  (a half sine over `harvest_period_s`, zero at night) refills the battery up to
  `battery_capacity_j`.

## Observing a run

### The replay player

`python -m ssdwsn.sim replay` records one run and writes an HTML file that
plays it back: frames, failures, the jammer, the outage and attackers, with
live counters and charts. See [replay.md](replay.md).

### Packet traces

`run --trace DIR` writes one JSON Lines file per run, or pass
`trace="run.jsonl"` to `Network`. Each line has `t` (simulated seconds) and
`ev`:

| `ev` | fields |
|---|---|
| `tx` | a frame went on the air: `node`, `dst` (−1 = broadcast), `kind` (data/ack), `type`, `bytes`, `dur` |
| `collision` / `corrupt` | a frame was lost at its intended receiver `node` because of interference / noise or fading: `src`, `type` |
| `mac_fail` | the MAC gave up: `node`, `dst`, `reason` |
| `gen` / `deliver` | the application generated packet `uid` at `src` / it arrived: `hops`, `delay` |
| `drop` | packet `uid` was dropped at `node`: `reason` |
| `ctrl_drop`, `ctrl_in`, `ctrl_out` | control traffic at the controller and sinks |
| `death` | node `node` ran out of energy |
| `event` | a named counter was incremented: `name` (scenario events, route repairs, attack drops…) |

`Tracer(path, kinds={"gen", "deliver", "drop"})` keeps only some record types.

### Probes and the event log

`Network.every(interval, fn)` calls `fn(network)` every `interval` simulated
seconds. A probe is for observing the run (custom metrics, logs,
visualisation). It must not change state, and it draws no random numbers, so
adding one does not change the results.

```python
from ssdwsn.sim import Network, SimConfig

net = Network(SimConfig.from_json("examples/scenarios/testbed_faults.json"), "link-quality", seed=1)
alive = []
net.every(10.0, lambda n: alive.append((n.sim.now, sum(1 for x in n.nodes if x.alive))))
summary = net.run()

for entry in net.events.log:      # what every scheduled event did
    print(entry)                  # {'t': 300.0, 'action': 'fail', 'nodes': [33, 39, 40, 41, 47], 'params': {...}}
```

`net.events.log` has one entry per firing, with the nodes the event actually
acted on, and an entry with `"end": True` when an event with a `duration` is
undone.

## Interpreting results

Run every controller on the same seeds (the default) and read the **paired**
differences: they remove the variation that both controllers share, so they
detect smaller effects. In `testbed_faults.json` with five seeds, for example,
link-quality routing with path repair and shortest-path routing deliver
0.828 ± 0.050 and 0.838 ± 0.043 of the data. The paired difference is
−0.010 ± 0.028, which is not significant: on this grid, neither proposal is
more resilient. Five seeds are a minimum. Add seeds until the confidence
intervals are narrow enough to answer your question.
