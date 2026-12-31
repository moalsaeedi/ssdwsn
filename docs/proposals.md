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

`python -m ssdwsn.sim list` prints the controllers that are registered,
including those loaded with `--plugin`.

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

The data plane is `ssdwsn.sim.node.SimNode`. For a new parent selection,
aggregation scheme or passive link estimator, subclass it and override
methods such as `_select_parent`, `make_report`, `_aggregate` or `on_overhear`
(with `overhears = True`). Then run
`Network(cfg, controller, node_class=MyNode)`.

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
