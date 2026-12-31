# SSDWSN: Scalable Software-Defined Wireless Sensor Networks

SSDWSN is a simulator, test bed and emulator for software-defined wireless
sensor networks (SDN-WISE over IEEE 802.15.4). Use it to build a new routing
metric, controller algorithm, flow-table policy or learning agent, compare it
fairly with the baselines, and see how it behaves when nodes crash, jammers
switch on or attackers drop traffic.

<p align="center">
  <a href="docs/media/testbed_faults.mp4"><img src="docs/media/testbed_faults.gif" width="900" alt="Replay of a test-bed run: a regional crash, then a pulsed jammer"></a><br>
  <sub>A test-bed run in the replay player: five nodes crash at 300 s and reboot, then a pulsed jammer switches on. <a href="docs/media/testbed_faults.mp4">Full video (73 s)</a></sub>
</p>

## Two ways to run it

* **`ssdwsn.sim`**: a deterministic discrete-event simulator and test bed.
  It runs on any OS with Python ≥ 3.9 and only the standard library, needs no
  root and no radio hardware, and gives the same result for the same seed. A
  20-minute, 49-node scenario runs in about ten seconds on one core. **Start here.**
* **The real-time emulator** (`ssdwsn/main.py`): one Linux process per node on
  virtual 802.15.4 radios, with a web UI and the paper's DRL controllers. It
  needs root and the `mac802154_hwsim` kernel module. See
  [docs/emulator.md](docs/emulator.md).

Both share the SDN-WISE packet, flow-entry and action classes, so rules and
packets are byte-compatible.

## Quick start

```bash
git clone https://github.com/moalsaeedi/ssdwsn.git && cd ssdwsn
pip install -e .                                          # or: export PYTHONPATH=$PWD

python -m ssdwsn.sim list                                 # registered controllers and node classes
python -m ssdwsn.sim run -c examples/scenarios/grid49.json --seeds 1 2 3 -j 3
python -m ssdwsn.sim replay -c examples/scenarios/testbed_faults.json \
    --controller link-quality --seed 1 -o replay.html     # open replay.html in a browser
```

<p align="center">
  <a href="docs/media/cli.mp4"><img src="docs/media/cli.gif" width="760" alt="Terminal session"></a>
</p>

`run` evaluates every controller on every seed with common random numbers. It
prints the mean ± 95 % CI of each metric and the paired difference against the
first controller, marking significant ones with `*`.

## Evaluate your own proposal

```python
# my_proposal.py
from ssdwsn.sim import Controller, register_controller

@register_controller("my-proposal")
class MyProposal(Controller):
    alpha = 1.0

    def link_cost(self, u, v):               # the routing metric
        node = self.view.node(v)             # the view is built from REPORT packets only
        energy = node.energy_fraction if node is not None else 1.0
        return self.view.etx(u, v) * (1 + self.alpha * (1 - energy))
```

```bash
python -m ssdwsn.sim run -c examples/scenarios/testbed_faults.json --plugin my_proposal.py \
    --controllers link-quality my-proposal --seeds 1 2 3 4 5 6 7 8 9 10 -j 8 -o results/mine
```

The controller sees only what the nodes report and acts only in-band, through
CONFIG and OPEN_PATH packets that cost airtime and can be lost, as on real
hardware. A node-side proposal (parent selection, aggregation, link
estimation) is a `SimNode` subclass registered with `register_node` and
compared with `--nodes sdn-wise my-node`; `examples/my_node.py` is a worked
example. See [docs/proposals.md](docs/proposals.md).

## What is modelled

| area | |
|---|---|
| PHY | path-loss models, static, time-correlated and per-frame shadowing, chunk-wise SINR with the O-QPSK bit error rate, co-channel rejection, half duplex |
| MAC | unslotted 802.15.4 CSMA/CA with ACKs and retries, or ContikiMAC-style low-power listening with phase lock |
| data plane | SDN-WISE beacons, reports, aggregation, requests, OPEN_PATH and CONFIG, a windowed flow table with timeouts |
| control plane | a report-based network view, in-band actions, plug-in controllers, path repair, one or several controllers (east-west view updates, delegation, failover), a Gymnasium-style RL environment, a language-model controller |
| energy | MICAz radio and MCU state currents, battery, constant or solar harvesting, lifetime |
| dynamics | Gauss-Markov fading links, random-waypoint mobility |
| test bed | node crashes and reboots, regional failures, controller outages, pulsed jammers, link degradation, blackhole, selective-forwarding and sinkhole attackers |
| observation | 40+ metrics, JSON Lines packet traces, probes, an event log, sweeps, the HTML replay player and video export |
| validation | the PHY against closed forms; data delivery matches an ns-3.41 lr-wpan study to three decimals ([cross-check](validation/simulator/NS3_CROSSCHECK.md)) |
| scale | no fixed node limit; measured from 100 to 1000 nodes: 5 simulated minutes of 1000 nodes take 3–10 minutes on one core, depending on the control traffic ([scale and run time](docs/SIMULATOR.md#scale-and-run-time)) |

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | install, a first experiment, a first replay |
| [Test bed](docs/testbed.md) | faults, attacks, jamming, mobility, harvesting, traces and probes |
| [Evaluating a proposal](docs/proposals.md) | from a first run to a paper |
| [Replay player](docs/replay.md) | the interface and video export |
| [LLM controller](docs/llm.md) | a language model (local or hosted) as the controller |
| [Agents](docs/agents.md) | a supervisor above several controllers (rules, a language model or your own), and one learning agent per controller |
| [Reference](docs/SIMULATOR.md) | every model, metric and limit |
| [Architecture](docs/architecture.md) | the module map and the repository layout |
| [Emulator](docs/emulator.md) | the real-time emulator and its web UI |
| [Research tracks](docs/research.md) | RepairBench, SwarmSD-WSN, fastsim and the validation studies |

```bash
python -m pytest tests          # the simulator's test suite
```

## Publication

M. Alsaeedi, M. M. Mohamad and A. Al-Roubaiey, "SSDWSN: A Scalable
Software-Defined Wireless Sensor Networks," *IEEE Access*, vol. 12,
pp. 21787–21806, 2024, doi:
[10.1109/ACCESS.2024.3362353](https://doi.org/10.1109/ACCESS.2024.3362353).
Citation metadata is in [CITATION.cff](CITATION.cff).

## License

GPL-3.0. See [LICENSE](LICENSE).
