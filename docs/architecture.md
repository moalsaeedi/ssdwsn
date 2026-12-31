# Architecture

## The two ways to run SSDWSN

| | discrete-event simulator `ssdwsn.sim` | real-time emulator `ssdwsn/main.py` |
|---|---|---|
| time | simulated: a 20-minute scenario runs in seconds | wall clock: results depend on the host's load |
| radios | IEEE 802.15.4 PHY and MAC models | Linux `mac802154_hwsim` virtual radios, one process per node |
| repeatability | the same seed gives the same result, bit for bit | not repeatable |
| requirements | Python ≥ 3.9, standard library only, any OS | Linux, root, the kernel module, about 180 pinned Python packages (PyTorch among them) |
| interface | command line, Python API, HTML replay player | web UI at `localhost:4455`, TensorBoard |
| for | evaluating and comparing proposals, test-bed experiments, papers | demonstrating the system and the DRL controllers live |

Both use the same SDN-WISE packet, flow-entry, window and action classes
(`ssdwsn/openflow/`), so rules and packets are byte-compatible.

## Simulator modules

```mermaid
flowchart LR
    CLI["__main__.py<br/>list · run · sweep · replay · llm-prompt"] --> EXP["experiment.py<br/>seeds × controllers, CIs, paired tests"]
    CLI --> REP["replay.py<br/>recorder, player, video"]
    EXP --> NET
    REP --> NET
    CFG["config.py<br/>SimConfig (JSON scenario)"] --> NET["network.py<br/>Network: builds and runs one scenario"]
    NET --> ENG["engine.py<br/>event kernel, named RNG streams"]
    NET --> NODE["node.py + flowtable.py<br/>SDN-WISE data plane"]
    NET --> CTRL["controller.py<br/>NetworkView · ControllerAPI · controllers<br/>(one per control domain)"]
    NET --> EVT["events.py<br/>faults, attacks, jammers"]
    NET --> DYN["dynamics.py<br/>fading links, mobility"]
    NET --> TRF["traffic.py"]
    NODE --> MAC["mac.py<br/>CSMA/CA · LPL"]
    MAC --> CH["channel.py<br/>shared medium, SINR"]
    CH --> RAD["radio.py<br/>path loss, BER/PER"]
    NODE --> EN["energy.py"]
    NET --> MET["metrics.py + trace.py"]
    ENV["env.py + marl.py<br/>single- and multi-agent RL envs"] --> NET
    LLM["llm.py<br/>language-model controller"] --> CTRL
    SUP["supervisor.py<br/>supervisor agent"] --> CTRL
```

| module | role |
|---|---|
| `engine.py` | event heap with FIFO tie-breaking; every random component draws from its own named stream, `random.Random("ssdwsn:<seed>:<name>")` |
| `config.py` | the scenario dataclasses; every field has a unit and a default; unknown keys are rejected |
| `topology.py` | grid, random and file topologies (including the emulator's saved topologies) |
| `radio.py` | path-loss models, shadowing and fading, the 802.15.4 O-QPSK BER and PER |
| `channel.py` | the shared medium: who hears which frame, at what SINR, chunk by chunk |
| `mac.py` | unslotted CSMA/CA with ACKs and retries, and ContikiMAC-style low-power listening |
| `energy.py` | per-state radio and MCU energy, battery, harvesting |
| `node.py` | the SDN-WISE node: beacons, reports, aggregation, requests, flow-table forwarding |
| `flowtable.py` | the flow table with the full window semantics, timeouts and capacity |
| `controller.py` | `NetworkView` (built from reports only), `ControllerAPI` (in-band actions), the built-in controllers and the registry |
| `traffic.py` | periodic, Poisson and burst traffic |
| `dynamics.py` | Gauss-Markov shadowing and random-waypoint mobility |
| `events.py` | scheduled faults, attacks, jammers, link degradation, controller outages |
| `network.py` | assembles one scenario, runs it, and provides `every()` probes; with several controllers, the east-west link, delegation and failover |
| `metrics.py`, `trace.py` | per-packet records, counters, the summary; JSON Lines traces |
| `experiment.py` | parallel runs over seeds and controllers, mean ± CI, paired comparison, sweeps |
| `replay.py`, `replay_viewer.html` | the replay recorder, the HTML player and the video export |
| `env.py` | the reinforcement-learning environment (one agent: the controller) |
| `marl.py` | the multi-agent environment: one agent per controller, PettingZoo's parallel API |
| `llm.py` | the `llm` controller: prompts from the view, guardrails, decision latency, the response cache and the model backends |
| `supervisor.py` | the supervisor above the controllers: its observation, the checked actions and their delivery, the `rules` and `llm` supervisors and the registry |

### What happens in one run

1. `Network(cfg, controller, seed)` builds the topology, the nodes, the
   channel, the controller, the traffic, the dynamics and the event
   scheduler. Each one gets its own random stream.
2. Nodes start sending beacons and reports. Reports reach the controller
   through a sink, and the controller builds its `NetworkView` from them.
3. From the end of the warm-up, the application generates data. A packet that
   misses in a flow table is buffered while the node sends a REQUEST. The
   controller answers in-band with OPEN_PATH or CONFIG packets that install
   rules.
4. Every frame goes through the MAC and the shared channel, which decides,
   with the SINR of each chunk of the frame, whether each receiver decodes it.
5. Scheduled events fire at their times, and probes (`every`) observe the
   network without changing it.
6. At `sim_time`, `metrics.py` builds the summary: delivery, delay, energy,
   lifetime, overhead, MAC and PHY counters and losses by cause.

### Why the results are trustworthy

* **Determinism.** No wall clock and no global random state. The same seed
  gives the same result, and the tests check this.
* **Common random numbers.** Named streams make two controllers with the same
  seed see the same topology, shadowing and traffic. Paired comparisons then
  measure the effect of the controller alone.
* **A realistic controller.** It sees only what reports tell it and acts
  only in-band, so control overhead and stale views count against a proposal
  as they would on hardware.
* **Validation.** The PHY is tested against closed forms. A replay of an
  ns-3.41 lr-wpan study matches its data delivery to three decimals
  ([NS3_CROSSCHECK.md](../validation/simulator/NS3_CROSSCHECK.md)).

## The emulator

| path | role |
|---|---|
| `ssdwsn/main.py` | starts the network: one process per node, sinks, controllers |
| `ssdwsn/data/` | the node: interfaces on `wpan` devices, neighbours, battery, sensors |
| `ssdwsn/ctrl/` | the controllers (ATCP, NSFP, RPLS, DRLIR, RLSDWSN, MP_ATCNSF) and the network graph |
| `ssdwsn/app/` | the DRL agents (PyTorch Lightning), datasets and routing helpers |
| `ssdwsn/openflow/` | SDN-WISE packets, flow entries, windows, actions, statistics (shared with the simulator) |
| `ssdwsn/util/plot/` | the web UI (aiohttp and Socket.IO, port 4455) |
| `ssdwsn/util/mode.py` | `SSDWSN_MODE` enhanced/legacy and seeding |

See [emulator.md](emulator.md).

## Repository layout

| path | content |
|---|---|
| `ssdwsn/` | the package: emulator, shared SDN-WISE classes and `ssdwsn.sim` |
| `examples/` | scenarios, an example proposal (`my_controller.py`), single- and multi-agent RL loops |
| `tests/` | the simulator's test suite (`python -m pytest tests`) |
| `docs/` | this documentation and its media |
| `outputs/` | results of the published experiments, saved topologies, logs |
| `validation/` | ns-3 cross-validation, calibration, protocol-fidelity studies, audits of the original code |
| `agent-repair-benchmark/` | SDWSN-RepairBench: a benchmark for agents that repair a network |
| `swarmsd-wsn/` | SwarmSD-WSN: co-control of mobile robots and the network |

The last three are research tracks with their own fast simulators and
results: see [research.md](research.md).
