# SSDWSN documentation

| page | for |
|---|---|
| [Getting started](getting-started.md) | install, a first experiment, a first replay |
| [Test bed](testbed.md) | crashes, regional failures, jammers, controller outages, several controllers and failover, attackers, mobility, harvesting; traces, probes and the event log |
| [Evaluating a proposal](proposals.md) | writing a controller or a node-side mechanism, comparing it with the baselines, stress-testing it, reporting it |
| [Replay player](replay.md) | the HTML player, what it shows, and video export |
| [LLM controller](llm.md) | a language model as the controller: model servers, what the model sees and can do, latency, caching, guardrails |
| [Agents](agents.md) | a supervisor above the controllers (what it sees and can do, the rules and language-model supervisors, writing your own); the multi-agent RL environment, one agent per controller |
| [Reference](SIMULATOR.md) | the PHY, MAC, energy, dynamics and data-plane models, every metric, scale and run time, the scenario format, validation, assumptions and limits |
| [Architecture](architecture.md) | simulator and emulator compared, the module map, what happens in a run, the repository layout |
| [Emulator](emulator.md) | the real-time emulator and its web UI: requirements, install, modes |
| [Research tracks and validation](research.md) | RepairBench, SwarmSD-WSN, fastsim, the ns-3 cross-validation and the audit |

## Videos

| | |
|---|---|
| [`cli.mp4`](media/cli.mp4) | the command line: list controllers, node classes and supervisors, run an experiment, record a replay (22 s) |
| [`player.mp4`](media/player.mp4) | using the replay player: play, speed, seek, results (30 s) |
| [`testbed_faults.mp4`](media/testbed_faults.mp4) | a test-bed run: regional crash, pulsed jammer, controller outage, selective forwarding (73 s) |
| [`dynamic_links.mp4`](media/dynamic_links.mp4) | walking nodes and time-varying links |
| [`lpl_grid49.mp4`](media/lpl_grid49.mp4) | ContikiMAC-style low-power listening |

`cli.mp4` renders a real terminal session, with the long waits shortened.
`player.mp4` records a scripted browser session on a player. The three
scenario videos were exported with `python -m ssdwsn.sim replay --video`.
