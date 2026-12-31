# A language model as the controller

The `llm` controller lets a language model run the network's slow control
loop. Routes are computed as in `link-quality` (minimum ETX). Every
`control_interval` seconds of simulated time, the controller describes the
network to the model, as it sees it from node reports. It then applies the
actions the model returns:

```
node reports ──> controller view ──prompt──> model ──JSON──> checked actions ──CONFIG packets──> nodes
                                                                  │
                                                 rejected and counted if invalid
```

Use it to test whether a model can tune an SD-WSN, and to compare it on the
same seeds with the built-in controllers, your own controllers and the RL
environment.

## Run it

Start a model server, then run the example scenario. It compares
`link-quality` with `llm` on the 49-node grid over 3 seeds:

```bash
python -m ssdwsn.sim run -c examples/scenarios/llm_grid49.json -o results/llm
```

The scenario points at `http://127.0.0.1:8080/v1`, the default address of
llama.cpp's `llama-server`. For another server, override the backend settings
with `--set`:

| model server | settings |
|---|---|
| llama.cpp: `llama-server -m model.gguf --port 8080` | the defaults |
| Ollama (`ollama serve`) | `--set controller_params.llm.url=http://127.0.0.1:11434/v1 --set controller_params.llm.model=<model>` |
| vLLM, LM Studio, or another server with the OpenAI chat-completions API | `url` = the API base, `model` = the served model name |
| a hosted OpenAI-compatible API | `url`, `model`, and `api_key_env` = the name of the environment variable that holds the key |
| the Anthropic API | `--set controller_params.llm.backend=anthropic --set controller_params.llm.model=<model>`, with the key in `ANTHROPIC_API_KEY` |

A key is read from the environment and sent only to the configured `url`.
It is never written to the cache or the results.

To try the loop without a model, set `backend` to `none`: the controller then
never acts and routes exactly like `link-quality`.

## What the model sees

`llm-prompt` prints the prompt of a decision without calling a model:

```bash
python -m ssdwsn.sim llm-prompt -c examples/scenarios/llm_grid49.json --at 300
```

```
=== system prompt ===
You are the control plane of a software-defined wireless sensor network (SDN-WISE over
IEEE 802.15.4). The routing engine installs minimum-ETX routes; every 60 s you may tune the network.
Goal: deliver as many data packets as possible, with as little energy and control traffic as possible.
Reply with one JSON object and nothing else: {"actions": [...], "reason": "<one short sentence>"}
Actions (at most 8; [] when nothing should change):
  {"op": "set_report_interval", "node": N, "seconds": S}  S in [5, 65]. Longer saves energy ...
  {"op": "set_beacon_interval", "node": N, "seconds": S}  S in [5, 65]. Shorter repairs ...
  {"op": "set_aggregator", "node": N, "on": true|false}  N merges the reports it forwards ...
  {"op": "set_node_cost", "node": N, "factor": F}  F in [1, 10]. Routes avoid nodes with ...
  {"op": "reroute", "node": N}  N drops its routes; its next packets get new ones.
...

=== user message (seed 1) ===
Time 300 s. Your actions take effect about 2 s after this message.

Network as the controller sees it (from node reports):
  sinks [24]; sensor nodes known 48
  in the last 60 s: 91 reports, 0 flow requests, nodes lost none
  routes installed so far: 37
  battery: mean 79%, lowest 79%
  your previous decision (t=240 s): 0 applied, 0 rejected

Nodes (most troubled first; 40 of 48 listed):
id hops energy_% report_s reports age_s requests up_prr neighbours aggregator cost
21 2 79 30 2 3 0 1.00 5 0 1
...
```

Everything in the prompt comes from the controller's view: the reports that
reached it, the flow requests it handled and the settings it applied. Nothing
comes from the simulator's ground truth. Nodes are listed with the most
troubled first: those with stale reports, weak links towards the sink, a low
battery or flow requests. `prompt_nodes` limits the list, which keeps
prompts of large networks short.

## What the model can do

| action | effect | in-band |
|---|---|---|
| `set_report_interval` | how often a node reports | a CONFIG packet |
| `set_beacon_interval` | how often a node beacons | a CONFIG packet |
| `set_aggregator` | the node merges the reports it forwards | a CONFIG packet |
| `set_node_cost` | multiplies the cost of routing through a node; installed routes through it are recomputed | OPEN_PATH or CONFIG packets for the new routes |
| `reroute` | the node drops its routes and asks for new ones | a CONFIG packet |

**Guardrails.** An action is rejected and counted, and never reaches the
network, when:

* its op is not one of these;
* its node is not an integer, is unknown to the controller, or is a sink;
* a value is out of range or of the wrong type;
* it comes after the first `max_actions` actions of a decision.

A setting the model repeats is not sent again. An answer that contains no
JSON `actions` list counts as a parse failure, and the network keeps its
settings. With `response_format: "json_schema"`, servers that support
constrained decoding (llama.cpp and vLLM, for example) can only produce
answers in the action format. If a server rejects `response_format`, set it
to `json_object` or `none`.

## Time and reproducibility

**Decision latency.** Simulated time stops while the model answers, so a
decision takes effect `decision_delay` seconds later (default 2 s). With
`"measured"`, the delay is the model's real response time, recorded in the
cache, so a replay from the cache stays identical. A decision that is still
pending when the next one is due is skipped and counted. No decision is made
when it could not take effect before the end of the run.

**Cache.** Every answer is stored in `cache_dir` (default
`~/.cache/ssdwsn/llm`; the example scenario uses `llm_cache/`). The file is
named by a hash of the prompt and the backend, model, temperature,
`max_tokens`, seed and response format. Running a seed again replays the same
answers, so the run is identical even if the model is not deterministic.
Parallel runs (`-j`) can share a cache. With `offline: true`, a prompt that
is not in the cache is an error, which proves that a published result came
from the published cache:

```bash
python -m ssdwsn.sim run -c examples/scenarios/llm_grid49.json --set controller_params.llm.offline=true
```

**Errors.** With `on_error: "raise"` (the default), a failed model call stops
the run with the server's error. With `"skip"`, the network keeps its
settings and the failure is counted.

## Parameters

Set them in the scenario's `controller_params.llm`, or with
`--set controller_params.llm.<name>=<value>`. A misspelt name is an error.

| parameter | default | |
|---|---|---|
| `backend` | `openai` | `openai`, `anthropic`, `none`, or a name registered with `register_llm_backend` |
| `url` | the backend's | API base URL |
| `model` | none | model name; required by `anthropic` |
| `api_key_env` | none (`anthropic`: `ANTHROPIC_API_KEY`) | environment variable that holds the API key |
| `temperature`, `seed` | 0, 0 | sampling; `null` leaves them out of the request |
| `max_tokens` | 400 | longest answer |
| `response_format` | `json_schema` | `openai` backend: `json_schema`, `json_object` or `none` |
| `timeout_s` | 120 | wall-clock limit of one call |
| `control_interval` | 60 | seconds between decisions |
| `decision_delay` | 2.0 | seconds from a decision to its first packet, or `"measured"` |
| `max_actions` | 8 | actions per decision |
| `prompt_nodes` | 40 | nodes listed in the prompt |
| `objective` | delivery, then energy and control traffic | the goal sentence in the system prompt |
| `min_report_interval`, `max_report_interval` | 5, 65 | the range offered for `set_report_interval` (a CONFIG packet carries at most 65.535 s) |
| `min_beacon_interval`, `max_beacon_interval` | 5, 65 | the same for beacons |
| `max_node_cost` | 10 | the largest `set_node_cost` factor |
| `cache_dir` | `~/.cache/ssdwsn/llm` | `""` turns the cache off |
| `offline` | false | only replay cached answers |
| `on_error` | `raise` | or `skip` |

## Results

Each run adds these numbers to its summary, `runs.csv` and `summary.csv`:

| metric | |
|---|---|
| `llm_decisions` | decisions made |
| `llm_calls`, `llm_cache_hits` | answers from the model and from the cache |
| `llm_actions_applied`, `llm_actions_rejected`, `llm_actions_unchanged` | what the guardrails did with the actions |
| `llm_parse_failures`, `llm_errors`, `llm_skipped` | answers without actions, failed calls, decisions skipped while one was pending |
| `llm_input_tokens`, `llm_output_tokens`, `llm_wall_s` | cost and time of the model calls (cache hits add nothing) |

With `--trace DIR`, every decision is also written to the trace as an
`llm_decision` record with the answer, the applied actions and the rejected
ones with their reasons.

**Cost.** A run makes about `sim_time / control_interval` calls per seed:
9 for the example scenario, so 27 for its three seeds. A 49-node prompt is
about 3 KB of text (roughly 1,000 tokens).

## Several agents

With several controllers (`control_plane.domains` set to `"per_sink"` or to
groups of sinks, see the [reference](SIMULATOR.md#several-controllers-control_plane)),
every domain gets its own `llm` agent:

```bash
python -m ssdwsn.sim run -c examples/scenarios/multi_controller.json --controllers llm
python -m ssdwsn.sim llm-prompt -c examples/scenarios/multi_controller.json --at 300 --domain 2
```

* Each agent hears its own region directly and the rest through the
  east-west updates of its peers. Its prompt says which controller it is and
  which sinks it serves, and gives each node's domain.
* An action on a node of another region is carried out by that region's
  controller, through its own sinks.
* The agents share state through their views; they do not exchange
  messages. To make them negotiate, subclass `LLMController` and use
  `on_sync(peer, nodes)`, or give the instances a shared object.
* Each decision costs one model call per agent. The `llm_*` metrics are
  summed over the agents.

A language model can also supervise the controllers from above, whatever
they are, with one call per decision for the whole network:
`"control_plane": {"supervisor": "llm"}`. See
[Agents above the controllers](agents.md#the-llm-supervisor).

## Change it

Subclass `LLMController` and register the subclass under a new name, as for
any controller:

```python
from ssdwsn.sim import LLMController, register_controller

@register_controller("llm-energy")
class EnergyLLM(LLMController):
    objective = "keep every node alive as long as possible, then deliver data"

    # a new action: an entry in ACTIONS and a method _act_<name>
    ACTIONS = dict(LLMController.ACTIONS, sleep_node=
        '{"op": "sleep_node", "node": N}  N stops reporting for {max_report_interval:g} s.')

    def _act_sleep_node(self, a):
        n, why = self._node(a)              # the same node checks as the built-in actions
        if why:
            return why                      # rejected, with the reason
        self.api.set_report_interval(n, self.max_report_interval)
        return None                         # applied
```

* `system_prompt()`, `build_prompt()` and `node_rows()` build the prompt.
  Override them to change what the model is told.
* `register_llm_backend(name)` adds a backend: a subclass of `LLMBackend`
  whose `complete(system, user, schema)` returns `(text, usage)`.
* From Python, `backend` can be a function `fn(system, user) -> str`, for
  example a scripted policy or a model loaded in the same process:
  `Network(cfg, LLMController(backend=fn), seed=1)`. Function answers are
  not cached.

## Tests

`tests/test_llm.py` checks:

* the delay between a decision and its effect, the in-band delivery of the
  settings, and every guardrail;
* parse failures and skipped decisions;
* that a model that never acts reproduces `link-quality` exactly;
* the `openai` and `anthropic` backends, against local servers that answer
  like each API: the request format, the keys and the token counts;
* the cache, the offline replay and error handling;
* the CLI.

The tests use no real model. How well a particular model controls the
network is what you measure with it. On the related repair benchmark
([research tracks](research.md)), a 0.5 B-parameter local model passed
40–55% of episodes, against 87–90% for the rule-based and RL agents.
