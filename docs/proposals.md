# Evaluating a new proposal

This page is the workflow for adding your own solution (a routing metric, a
controller algorithm, a flow-table policy, a report-tuning loop, a node-side
mechanism or a learning agent) and comparing it fairly with the baselines.

## Built-in controllers

| name | routing |
|---|---|
| `shortest-path` | minimum hop count: the classic SDN-WISE Dijkstra with unit weights |
| `link-quality` | minimum ETX, predicted from the reported RSSI with the 802.15.4 PER model |
| `energy-aware` | ETX weighted by the residual energy of the forwarding node |
| `ssdwsn-weighted` | the emulator's link weight (`Graph.addEdge`) with the corrected cost transform |
| `adaptive-report` | ETX routing plus a control loop that tunes each node's report interval: an example of a parameter-tuning proposal |
| `llm` | ETX routing; a language model tunes report and beacon intervals, aggregation and node costs every minute ([LLM controller](llm.md)) |

`python -m ssdwsn.sim list` prints the controllers and node classes that are
registered, including those loaded with `--plugin`.

## 1. Write the controller

A controller is a class registered under a name. Override only what your
proposal changes: the rest keeps the SDN-WISE behaviour.

```python
# my_proposal.py
from ssdwsn.sim import Controller, register_controller

@register_controller("my-proposal")
class MyProposal(Controller):
    alpha = 1.0                      # parameters become attributes
    control_interval = 30.0          # on_interval() runs every 30 s

    def link_cost(self, u, v):       # the routing metric used by Dijkstra
        node = self.view.node(v)
        energy = node.energy_fraction if node is not None else 1.0
        return self.view.etx(u, v) * (1 + self.alpha * (1 - energy))

    def on_interval(self):           # a periodic optimisation
        for n in self.view.sensor_nodes():
            self.api.set_report_interval(n, 20.0)
```

`examples/my_controller.py` is a complete, commented example: load-balanced
routing that re-plans the routes of the busiest relays.

| method | called when | default |
|---|---|---|
| `link_cost(u, v)` | Dijkstra needs the cost of link u→v | `1` (hop count) |
| `compute_route(src, dst)` | a route is needed | Dijkstra on `link_cost` over the view |
| `on_request(node, packet)` | a node had a flow-table miss | `compute_route`, then `api.install_path` |
| `on_report(node)` | the view was updated from a node's REPORT | — |
| `on_interval()` | every `control_interval` s | — |
| `on_node_lost(node)` | a node stopped reporting for 3.5 report intervals | — |
| `on_start()` | the network starts | — |

Set `repair_paths = True` to re-route installed paths as soon as a report
shows that one of their links is gone. The SDN-WISE baseline only reacts to
table misses.

### What the controller knows and can do

The controller is realistic on purpose:

* **`self.view`** is built only from the REPORT packets that reached a sink. It
  is stale and incomplete exactly as a real controller's would be: `view.node(i)`
  (hops, energy, position, last report), `view.rssi(u, v)`, `view.prr(u, v)`,
  `view.etx(u, v)`, `view.successors(u)`, `view.shortest_path(src, dst, cost)`.
* **`self.api`** sends every action **in-band**, as source-routed CONFIG
  packets or SDN-WISE OPEN_PATH. Those packets cost airtime and energy and can
  be lost: `install_path(path)`, `install_rule(node, entry)`,
  `remove_rule(node)`, `set_report_interval(node, s)`,
  `set_beacon_interval(node, s)`, `set_aggregator(node, on)`.
* `self.api.oracle()` returns the ground-truth network. Use it only for
  upper-bound baselines or debugging, never in a proposal.

The full reference is in [SIMULATOR.md](SIMULATOR.md#what-a-controller-can-see-selfview-networkview).

## 2. Check one run

```bash
python -m ssdwsn.sim run -c examples/scenarios/grid49.json --plugin my_proposal.py \
    --controllers my-proposal --seeds 1
```

Then look at it. A replay shows what your controller actually did: where the
frames went, which routes it installed and when packets were lost.

```bash
python -m ssdwsn.sim replay -c examples/scenarios/grid49.json --plugin my_proposal.py \
    --controller my-proposal --seed 1 -o my_proposal.html
```

## 3. Compare with the baselines

```bash
python -m ssdwsn.sim run -c examples/scenarios/grid49.json --plugin my_proposal.py \
    --controllers link-quality my-proposal --seeds 1 2 3 4 5 6 7 8 9 10 -j 8 -o results/mine
```

* The **first** controller is the baseline. Every other one is compared with
  it seed by seed, with common random numbers: the same topology, shadowing
  and traffic for both.
* Read the paired differences. A `*` means the 95 % confidence interval of
  the difference excludes zero.
* Pass parameters through the scenario,
  `"controller_params": {"my-proposal": {"alpha": 2}}`, or sweep them:

```bash
python -m ssdwsn.sim sweep -c examples/scenarios/grid49.json --plugin my_proposal.py \
    --param controller_params.my-proposal.alpha --values 0 0.5 1 2 \
    --controllers my-proposal --seeds 1 2 3 4 5 -j 8 -o alpha.csv
```

## 4. Stress it on the test bed

A proposal that wins on a quiet network may lose when nodes fail or are
attacked. Run it on `testbed_faults.json`, or add `events` to your own
scenario (see [testbed.md](testbed.md)):

```bash
python -m ssdwsn.sim replay -c examples/scenarios/testbed_faults.json --plugin my_proposal.py \
    --controller my-proposal --seed 1 --experiment --controllers shortest-path my-proposal \
    --seeds 1 2 3 4 5 -j 10 --video my_proposal.mp4
```

This records the replay, runs the full comparison for its results card, and
exports a video you can put in a talk.

## 5. Report it

State in your paper:

* the scenario file (it is saved as `config.json` next to the results), the
  seeds and the simulated time;
* the mean ± 95 % CI and the paired differences, not single runs;
* the model's limits that matter for your claim, listed in
  [SIMULATOR.md](SIMULATOR.md#assumptions-and-limitations).

## Node-side proposals

Some proposals change what the nodes do rather than what the controller
decides: parent selection, aggregation, link estimation, duty cycling. The
data plane is `ssdwsn.sim.node.SimNode`, registered as `sdn-wise`. Subclass
it, override what your proposal changes and register the subclass under a
name. The tools then treat it as they treat a controller.

```python
# my_node.py
from ssdwsn.sim import SimNode, register_node

@register_node("my-node")
class MyNode(SimNode):
    margin = 0.5                     # parameters are class attributes

    def _select_parent(self):        # e.g. a new parent selection
        ...
```

| override | called when |
|---|---|
| `_select_parent()` | the neighbour table changed: choose the parent on the beacon tree |
| `make_report()` | a REPORT is due: build it |
| `_aggregate(report)` | an aggregator node merges a report |
| `on_mac_sent(frame, ok, reason)` | a transmission finished (`frame.retries`, failure reason) |
| `on_overhear(frame, rssi)` | a frame for another node was heard (needs `overhears = True`) |
| `_reset_state()` | the node boots or reboots: volatile state goes here |

Compare node classes with `--nodes`, as you compare controllers with
`--controllers`. The first one is the baseline:

```bash
python -m ssdwsn.sim run -c examples/scenarios/dynamic_links.json --plugin examples/my_node.py \
    --controllers link-quality --nodes sdn-wise etx-parent --seeds 1 2 3 4 5 -j 4
```

`examples/my_node.py` is a complete example. Each node measures how many
transmissions its frames need on each link (the ETX), picks the parent with
the lowest hops + ETX, and leaves a failing parent after one failed frame
instead of three. On `dynamic_links`, where links change and nodes move:

```
metric          sdn-wise                etx-parent
pdr             0.711 ± 0.079           0.689 ± 0.099
report_pdr      0.822 ± 0.035           0.853 ± 0.021
delay_mean_ms   16.1 ± 5.3              13.8 ± 3.7
control_frames  6607 ± 2246             5616 ± 346

paired difference vs sdn-wise (mean ± 95% CI over seeds, * = significant):
  pdr                    etx-parent: -0.022 ± 0.029
  report_pdr             etx-parent: +0.031 ± 0.016*
  delay_mean_ms          etx-parent: -2.4 ± 2.6
  control_frames         etx-parent: -992 ± 2058
```

The proposal delivers significantly more reports to the controller, which is
what it targets. Data delivery, delay and control traffic do not change
significantly. On the static `grid49` and `testbed_faults` it makes no
significant difference, as expected.

* With several controllers and several node classes, every combination runs,
  and the columns are named `controller+node`.
* The scenario keys `"nodes": ["sdn-wise", "my-node"]` and
  `"node_params": {"my-node": {"margin": 1}}` do the same from a file.
  `--set node_params.my-node.margin=1` sets a parameter and
  `sweep --param node_params.my-node.margin` sweeps it. A misspelt
  parameter is an error, not a silent default.
* `replay --node my-node` records your data plane, and
  `replay --experiment --nodes sdn-wise my-node` adds the comparison card.
* In Python: `Network(cfg, controller, node_class="my-node")`.

## Learning-based proposals

`ssdwsn.sim.env.SDWSNEnv` has the Gymnasium interface without depending on
Gymnasium: `reset(seed)` returns `(obs, info)` and `step(action)` returns
`(obs, reward, terminated, truncated, info)`. Each step advances the network
by `step_interval` simulated seconds. Observations come from the controller's
view, and actions are executed in-band.

```python
from ssdwsn.sim import SimConfig
from ssdwsn.sim.env import SDWSNEnv

env = SDWSNEnv(SimConfig.from_json("examples/scenarios/grid49.json"),
               base_controller="link-quality", step_interval=20)
obs, info = env.reset(seed=1)
obs, reward, terminated, truncated, info = env.step({"report_interval": {3: 20.0}})
```

See `examples/rl_random_agent.py` and the [RL section](SIMULATOR.md#learning-based-controllers-ssdwsnsimenvsdwsnenv)
of the reference for the observation, action and reward definitions.

For multi-agent learning, `ssdwsn.sim.marl.MultiAgentSDWSNEnv` gives each
controller of a multi-controller network its own agent, with PettingZoo's
parallel API and a reward for its own region. See
`examples/marl_independent_agents.py` and
[one learning agent per controller](agents.md#one-learning-agent-per-controller).

A language model fits the same loop: the `llm` controller turns the view
into a prompt and the model's answer into checked in-band actions, with
decision latency and a response cache that makes runs reproducible. See
[LLM controller](llm.md).

## Control-plane proposals

Controller placement, view synchronisation and failover are proposals too.
The `control_plane` section runs one controller per group of sinks
([the model](SIMULATOR.md#several-controllers-control_plane)), and a sweep
compares the settings on the same seeds:

```bash
python -m ssdwsn.sim sweep -c examples/scenarios/multi_controller.json \
    --param control_plane.sync_interval --values 10 0 60 -j 4
```

Inside a controller, `self.domain` is its domain, `self.connected_sinks()`
the sinks it serves now, `NodeView.origin` the domain each node in its view
came from, and `on_sync(peer, nodes)` is called after each east-west update.
A new synchronisation or failover policy goes in a `Network` subclass, by
overriding `_sync_timer`, `delegate` or `_failover`.

A policy that coordinates the controllers, such as load balancing, sink
assignment or region-wide duty cycles, is a **supervisor**: a class with a
`decide(obs)` method, registered with `register_supervisor`
([Agents above the controllers](agents.md)). Compare it with the best fixed
setting, not only with no supervisor: in the example scenario, the `rules`
supervisor beats the defaults but loses to good settings fixed from the
start.
[The test-bed guide](testbed.md#several-controllers) shows what one
controller per sink and failover change during a regional outage.
