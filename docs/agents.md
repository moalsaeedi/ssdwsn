# Agents above and inside the controllers

With several controllers (see
[the reference](SIMULATOR.md#several-controllers-control_plane)), agents can
sit at two levels:

* **Inside each controller**, one agent per region. It can be a language
  model (the [`llm` controller](llm.md#several-agents)) or a learning agent
  trained in the [multi-agent environment](#one-learning-agent-per-controller).
* **Above the controllers**, one supervisor for the whole network. It can be
  rules, a language model or your own code. Most of this page is about it.

The two levels combine: for example, an `llm` supervisor above `llm`
controllers.

## The supervisor

The controllers run the fast loop: they handle every report and every flow
request. A **supervisor** runs a slow loop above them. Every few minutes it
reads one summary row per controller and sends policies back over the
east-west link.

```text
            supervisor  (every interval: one row per controller -> policies)
          /     |      \
   controller 0 ... controller n   (every report and flow request)
        |               |
     sinks + their regions of nodes  (in-band CONFIG, reports, requests)
```

The supervisor can be:

* `rules`, a fixed policy, as a baseline;
* `llm`, a language model, with the backends, cache, latency and guardrails
  of the [`llm` controller](llm.md);
* your own class or a Python function.

It also works with one controller: it then tunes that controller and its
whole network.

### Run it

```json
"control_plane": {"domains": "per_sink", "supervisor": "rules",
                  "supervisor_params": {"interval": 60}}
```

```bash
python -m ssdwsn.sim sweep -c examples/scenarios/multi_controller.json \
    --param control_plane.supervisor --values null rules -j 5
python -m ssdwsn.sim llm-prompt -c examples/scenarios/multi_controller.json --supervisor --at 600
python -m ssdwsn.sim list          # the registered supervisors, after the controllers and node classes
```

`llm-prompt --supervisor` runs the scenario up to `--at` and prints the
prompt of the language-model supervisor's last decision. It calls no model.

### What the supervisor sees

Only what the controllers know. There is no ground truth: it never sees how
many packets were generated, only how many arrived. Each row covers the
time since the previous decision:

| field | |
|---|---|
| `up`, `sinks` | whether the controller is up, and the sinks it serves now |
| `nodes` | its region: the nodes whose reports reach it |
| `reports`, `expected_reports` | reports received, and the number the region would send at its report interval with no loss (a node that joined during the window counts from when it joined) |
| `requests` | flow requests it handled |
| `data_at_sinks` | data packets its sinks received (what the application behind a sink sees) |
| `nodes_lost` | nodes it dropped from its view after they fell silent |
| `battery_mean_pct`, `battery_min_pct` | from the reports of its region |
| `params`, `region` | its tunable parameters and the region-wide settings in force |

The counts of a controller that is down are `None`: it reports nothing.

### What the supervisor can do

| action | effect |
|---|---|
| `{"op": "set_param", "domain": D, "param": P, "value": V}` | change a parameter the controller class lists in `TUNABLE`: `repair_paths` on every built-in controller, `alpha` on `energy-aware`, `min_interval` / `max_interval` on `adaptive-report` |
| `{"op": "set_report_interval", "domain": D, "seconds": S}` | every node of the region reports every S s |
| `{"op": "set_beacon_interval", "domain": D, "seconds": S}` | every node of the region beacons every S s |
| `{"op": "set_aggregation", "domain": D, "on": B}` | every node of the region aggregates the reports it forwards |
| `{"op": "assign_sink", "sink": S, "domain": D}` | controller D serves sink S, and the region behind it, from now on |

`D` is a domain number, or `"all"` for every controller.

* **Delivery.** An action leaves the supervisor `decision_delay` after the
  decision (0 for `rules`; the model's latency for `llm`). It reaches the
  controller after the east-west `sync_delay`. A controller that is down
  loses it (`supervisor_actions_lost`).
* **Region settings travel in-band.** The controller sends one CONFIG per
  node of its region, spaced by `region_spacing` (50 ms) to avoid a burst.
  Nodes that join the region later get the setting at their first report.
  A CONFIG can be lost like any other packet.
* **Guardrails.** Every action is checked: the op, the domain, the
  parameter, the type and the range. A rejected action is counted with its
  reason, and the `llm` supervisor sees the reasons in its next prompt.
* **Sink assignment.** `assign_sink` is permanent: the sink stays with its
  new controller, also after an outage, until the next `assign_sink`. The
  built-in `failover` moves sinks only while their controller is down.

### The `rules` supervisor

A fixed policy to compare against. Every `interval` (60 s):

1. The sinks of a controller that is down move to the live controller with
   the fewest sinks, and move back when it recovers.
2. A region that received less than `1 − report_loss` (75%) of its expected
   reports gets `repair_paths` and `fast_beacon` (15 s) beacons. The
   beacons return to the scenario's value once the loss falls below half of
   that threshold.
3. A region whose weakest node is below `low_battery_pct` (30%) reports
   every `slow_report` (60) s.

#### Results

`multi_controller.json`: 100 nodes, 4 sinks, one controller per sink, 6 dB
time-varying shadowing, controller 0 down from 300 to 600 s, `link-quality`,
5 seeds. Paired differences on the same seeds; `*` = significant.

| | `pdr` | `report_pdr` | control frames | radio energy (J) | delay (ms) |
|---|---|---|---|---|---|
| no supervisor | 0.744 ± 0.025 | 0.858 ± 0.013 | 13391 ± 1290 | 0.992 ± 0.070 | 7.47 ± 0.60 |
| `rules` | 0.798 ± 0.019 | 0.8604 ± 0.0078 | 15291 ± 2205 | 1.040 ± 0.091 | 11.4 ± 2.7 |
| `rules` − none | **+0.053 ± 0.022\*** | +0.0020 ± 0.0099 | +1899 ± 1362\* | +0.048 ± 0.048 | +3.9 ± 2.6\* |
| fixed from the start: `repair_paths`, 15 s beacons, `failover` | 0.8467 ± 0.0089 | 0.897 ± 0.011 | 16687 ± 1186 | 1.048 ± 0.044 | 11.8 ± 3.2 |
| `rules` − fixed | **−0.049 ± 0.017\*** | −0.036 ± 0.011\* | −1397 ± 1449 | −0.009 ± 0.054 | −0.4 ± 2.8 |

With one controller and no outage, the rules made 1.2 ± 2.0 changes per run
and changed nothing significantly (`pdr` +0.025 ± 0.042). Against the same
fixed settings: `pdr` −0.070 ± 0.042\*, control frames −3800 ± 2773\*.

What this shows:

* The rules beat doing nothing, mostly by taking over the sinks of the
  controller that is down and turning on path repair.
* They lose to the same settings fixed from the start. They act only after
  reports go missing, and they slow the beacons down again once the loss
  clears. They do send fewer control frames.
* So **compare a supervisor with the best fixed setting**, not only with the
  defaults. A sweep over the fixed settings finds that setting; the
  supervisor has to beat it to be worth its control traffic.

### The `llm` supervisor

```json
"control_plane": {"domains": "per_sink", "supervisor": "llm",
                  "supervisor_params": {"backend": "openai", "url": "http://127.0.0.1:8080/v1",
                                        "model": "<model>", "interval": 300,
                                        "cache_dir": "llm_cache"}}
```

* **Parameters.** It takes the model parameters of the `llm` controller:
  `backend`, `url`, `model`, `api_key_env`, `temperature`, `max_tokens`,
  `seed`, `timeout_s`, `response_format`, `decision_delay`, `cache_dir`,
  `offline` and `on_error` (see [Parameters](llm.md#parameters)). It adds `interval`
  (300 s), `max_actions` (16) and `objective`.
* **Calls.** It makes one call per decision, whatever the number of
  controllers. With 4 controllers, the system prompt and the message
  together are about 2 KB.
* **Feedback.** Its prompt ends with the outcome of its previous decision:
  applied, unchanged, rejected (with the first reasons) and lost.
* **Metrics.** They are `supervisor_llm_calls`, `supervisor_llm_cache_hits`,
  `supervisor_llm_errors`, `supervisor_llm_input_tokens`,
  `supervisor_llm_output_tokens` and `supervisor_llm_wall_s`.

The supervisor and the controllers can both be language models
(`--controllers llm` with `"supervisor": "llm"`). That gives a two-level
hierarchy of agents: one per region, and one above them.

### Write your own

```python
from ssdwsn.sim import Network, SimConfig, Supervisor, register_supervisor

@register_supervisor("save-energy")
class SaveEnergy(Supervisor):
    """Regions whose weakest battery is below half report every 60 s."""
    interval = 120.0
    threshold_pct = 50          # a parameter: "supervisor_params": {"threshold_pct": 40}

    def decide(self, obs):
        return [{"op": "set_report_interval", "domain": r["domain"], "seconds": 60}
                for r in obs["domains"]
                if r["up"] and r["battery_min_pct"] is not None
                and r["battery_min_pct"] < self.threshold_pct
                and r["region"].get("report_interval") != 60]
```

Select it with `"supervisor": "save-energy"`. Load the file with `--plugin`, as
for a controller. Or pass a function straight to the network:

```python
net = Network(cfg, "link-quality", seed=1, supervisor=lambda obs: [...])
```

* **New actions.** Add an entry to `ACTIONS` and a method
  `_do_<op>(action)` that returns `None` when applied, `"no change"`, or the
  reason it was refused.
* **What it sees.** Override `observe()` to change what the supervisor
  is given.
* **New tunable parameters.** A controller class declares them in
  `TUNABLE`: `{"name": bool}` or `{"name": (low, high)}`.
* **Results.** The supervisor's own numbers go in `extra_metrics()`.
  `net.supervisor.decisions` lists every decision with its applied,
  unchanged, rejected and lost actions, and a trace records each one as
  `supervisor_action`.

Summary keys: `supervisor`, `supervisor_decisions`,
`supervisor_actions_applied`, `supervisor_actions_rejected`,
`supervisor_actions_unchanged`, `supervisor_actions_lost`,
`supervisor_parse_failures`, `supervisor_skipped`.

## One learning agent per controller

`ssdwsn.sim.marl.MultiAgentSDWSNEnv` is a multi-agent environment with
PettingZoo's parallel API, without depending on PettingZoo. Each control
domain is one agent: the decision logic of that domain's controller.

```python
from ssdwsn.sim import SimConfig
from ssdwsn.sim.marl import MultiAgentSDWSNEnv

env = MultiAgentSDWSNEnv(SimConfig.from_json("examples/scenarios/multi_controller.json"),
                         base_controller="link-quality", step_interval=60, reward="local")
obs, infos = env.reset(seed=1)              # dicts keyed by agent: "controller_0" ... "controller_3"
while env.agents:
    actions = {a: policy(a, obs[a]) for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
```

`examples/marl_independent_agents.py` trains one ε-greedy bandit per
controller. Each picks its region's report interval from its own reward:

```bash
python examples/marl_independent_agents.py      # 3 episodes of 600 s, about 30 s
```

* **Observation.** The same as in the single-agent
  [`SDWSNEnv`](SIMULATOR.md#learning-based-controllers-ssdwsnsimenvsdwsnenv),
  built from that agent's controller's view: its own region from reports,
  the rest from its peers' east-west updates. `obs["own"]` adds a mask of
  the agent's region, the nodes whose reports reach it
  (`env.own_nodes(agent)`).
* **Action.** The `SDWSNEnv` format: `report_interval`, `beacon_interval`,
  `aggregator`, `node_cost`, `reroute`, or a callable `f(api, view)`. The
  agent's controller carries it out in-band.
  * With `own_nodes_only` (default true), settings for nodes of other
    regions are ignored and counted in `infos[agent]["ignored"]`.
  * `node_cost` changes only the agent's own routing, so it may name any
    node.
* **Reward.** One of three:
  * `"local"` (default): the delivery ratio of the data generated in the
    agent's region during the step, minus `w_energy` (0.05) × radio mJ per
    node of the region. A node belongs to the region of the sink it
    reports to.
  * `"shared"`: every agent gets the network-wide reward of `SDWSNEnv`.
  * A function `reward(env, agent, region, network)`. `region` holds the
    region's `generated`, `delivered`, `comm_energy_j` and `nodes` for the
    step; `network` holds the counter deltas of `SDWSNEnv`.
* **Info.** `infos[agent]` gives `domain`, `up`, `sinks`, `own_nodes`,
  `known_nodes`, the region counts in `local`, and `ignored`.
* **Episode.** It ends at `episode_time` (default `sim_time`). Then
  `env.agents` is empty, and `truncations` is true for every agent.

Scale the energy weight to the step length. 0.05 per mJ suits 10 s steps;
over 60 s steps each node spends about 60 mJ on its radio, and the energy
term swamps delivery. The example uses 0.01.

With `control_plane.domains = "single"`, the environment has one agent, and
its observation is that of `SDWSNEnv`. A `controller_outage` event leaves an
agent in place: its controller is down, so it hears nothing and its actions
have no effect until the controller recovers (`infos[agent]["up"]`).

## Tests

`tests/test_marl.py` checks the parallel API, that the regions are disjoint
and match the masks, the local and shared rewards, that an agent acts on its
own region only, that the same seed gives the same episode, and the
one-domain case.

`tests/test_supervisor.py` checks:

* that each action is delivered after the east-west delay, and each
  guardrail;
* that a region setting reaches the nodes of that region only, in-band;
* that `assign_sink` moves the region, and that a controller that is down
  loses its actions;
* that `rules` takes over and returns the sinks of a controller that is down;
* the `llm` supervisor's prompt, actions and counts;
* the CLI checks and `list`;
* a supervisor with one controller.
