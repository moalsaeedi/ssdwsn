# Getting started with `ssdwsn.sim`

`ssdwsn.sim` is the discrete-event simulator and test bed of this repository.
It runs on any OS with Python ≥ 3.9, needs no root and no kernel radio
modules, and uses only the standard library. The same seed always gives the
same result.

<p align="center">
  <a href="media/cli.mp4"><img src="media/cli.gif" width="880" alt="Terminal session: list controllers, run an experiment, record a replay"></a><br>
  <sub>The command line in 22 seconds (real output, waits shortened): <a href="media/cli.mp4">MP4</a></sub>
</p>

## 1. Install

```bash
git clone https://github.com/moalsaeedi/ssdwsn.git
cd ssdwsn
pip install -e .          # or, without installing: export PYTHONPATH=$PWD
```

After `pip install -e .`, the command `ssdwsn-sim` is the same as
`python -m ssdwsn.sim`.

Optional extras:

| extra | for | install |
|---|---|---|
| `test` | the test suite | `pip install -e ".[test]"` |
| `rl` | numpy arrays in the RL environment | `pip install -e ".[rl]"` |
| `video` | MP4 export of replays | `pip install -e ".[video]"`, then `playwright install chromium`, and `ffmpeg` on `PATH` |

The real-time emulator has its own, much heavier requirements: see
[emulator.md](emulator.md).

## 2. Run a first experiment

```bash
python -m ssdwsn.sim list                                   # registered controllers and node classes
python -m ssdwsn.sim run -c examples/scenarios/grid49.json --seeds 1 2 3 -j 3
```

`run` evaluates every controller of the scenario on every seed. Each run uses
common random numbers: two controllers with the same seed see the same
topology, shadowing and traffic. The output has two parts.

```
metric                   shortest-path           link-quality            energy-aware
pdr                      0.97988 ± 0.00496       0.97949 ± 0.00074       0.97949 ± 0.00074
delay_mean_ms            9.0 ± 2.1               11.0 ± 4.8              11.0 ± 4.8
throughput_bps           1505.6 ± 5.6            1504.8 ± 2.2            1504.8 ± 2.2
energy_comm_mean_j       0.79 ± 0.17             0.80 ± 0.16             0.80 ± 0.16
control_frames           3139 ± 490              3155 ± 481              3155 ± 481
...
paired difference vs shortest-path (mean ± 95% CI over seeds, * = significant):
  pdr                    link-quality: -0.0004 ± 0.0054   energy-aware: -0.0004 ± 0.0054
  delay_mean_ms          link-quality: +2.0 ± 3.0   energy-aware: +2.0 ± 3.0
  energy_comm_mean_j     link-quality: +0.013 ± 0.012*   energy-aware: +0.013 ± 0.012*
  control_frames         link-quality: +16 ± 30   energy-aware: +16 ± 30
```

* The table gives the mean over seeds ± the 95 % confidence interval
  (Student t) for each metric and controller.
* The paired differences compare each controller with the first one (the
  baseline) seed by seed. `*` marks a difference whose 95 % CI excludes zero.
  Pairing removes the seed-to-seed variation that both controllers share, so
  it detects smaller effects than comparing the two means. Here, both ETX
  controllers spend 0.013 ± 0.012 J more radio energy per node than
  shortest-path; no other difference is significant with three seeds.
* Link-quality and energy-aware routing give identical results here, and
  that is a property of the scenario. Routes are computed when a node misses
  in its flow table. In `grid49` that happens soon after the start, while
  every node still has almost the same energy, and traffic every 5 s keeps
  the rules alive afterwards. With `--set protocol.rule_hard_timeout=60`,
  routes are recomputed every minute and the two controllers differ.

Add `-o results/grid49` to write `runs.csv`, `summary.csv`, `summary.json`,
`summary.txt`, `config.json` and per-run time series.

## 3. Watch a run

```bash
python -m ssdwsn.sim replay -c examples/scenarios/testbed_faults.json \
    --controller link-quality --seed 1 -o replay.html
```

Open `replay.html` in a browser. It is one self-contained file that plays the
run back: frames on the air, node crashes, the jammer, the controller outage
and the attackers, with live delivery counters. Add `--experiment -j 8` for the
result table of all controllers and seeds, and `--video replay.mp4` for a
video. See [replay.md](replay.md).

<p align="center"><img src="media/player.png" width="880" alt="The replay player"></p>

## 4. Change the scenario

A scenario is a JSON file (`examples/scenarios/`). Every field is documented,
with its unit and default, in [`ssdwsn/sim/config.py`](../ssdwsn/sim/config.py).
Unknown keys are rejected, so a typo raises an error instead of silently
running the defaults.

Override any value from the command line:

```bash
python -m ssdwsn.sim run -c examples/scenarios/random100.json \
    --set topology.nodes=150 --set traffic.interval=2 --seeds 1 2 3 4 5 -j 5
```

| scenario | what it studies |
|---|---|
| `grid49.json` | baseline comparison on a 7 × 7 grid |
| `random100.json` | 100 random nodes, four controllers, ten seeds |
| `lifetime.json` | battery lifetime (first and half node death) |
| `emulator_topo25.json` | a topology saved by the emulator's web UI |
| `lpl_grid49.json` | ContikiMAC-style low-power listening |
| `dynamic_links.json` | time-varying links and walking nodes |
| `testbed_faults.json` | regional crash, pulsed jammer, controller outage, selective forwarding |
| `llm_grid49.json` | a language model as the controller, against `link-quality` (needs a model server: see [LLM controller](llm.md)) |
| `multi_controller.json` | one controller per sink, a regional controller outage, failover ([several controllers](testbed.md#several-controllers)) |

All of them send beacons and reports every 30 s (`protocol.beacon_interval`,
`protocol.report_interval`). The simulator's default is 5 s, which costs
four to six times as many control frames in these scenarios and makes larger networks collapse:
see [Scale and run time](SIMULATOR.md#scale-and-run-time).

## 5. Sweeps, traces and the Python API

Sweep one parameter (every value × controller × seed) into a long-format CSV:

```bash
python -m ssdwsn.sim sweep -c examples/scenarios/grid49.json --param traffic.interval \
    --values 1 2 5 10 --controllers shortest-path link-quality --seeds 1 2 3 -j 8 -o sweep.csv
```

The values share the seeds, so the sweep also prints each value's paired
difference against the first one.

Write a JSON Lines packet trace per run with `run --trace traces/`. The record
types are listed in [testbed.md](testbed.md#observing-a-run).

From Python:

```python
from ssdwsn.sim import Network, SimConfig, run_experiment

cfg = SimConfig.from_json("examples/scenarios/grid49.json")
summary = Network(cfg, "link-quality", seed=1).run()        # one run -> dict of metrics
runs, stats = run_experiment(cfg, ["shortest-path", "link-quality"], seeds=range(1, 11), jobs=4)
print(stats["link-quality"]["pdr"])                          # {'mean': ..., 'ci95': ..., ...}
```

## 6. Run the tests

```bash
python -m pytest tests
```

The tests check determinism, the PHY against closed forms, the ns-3
cross-check, the MAC, the test-bed events and the replay player (the browser
test is skipped when Playwright is not installed).

## Next

* [testbed.md](testbed.md): faults, attacks, jamming, mobility and harvesting.
* [proposals.md](proposals.md): write your own controller and compare it fairly.
* [SIMULATOR.md](SIMULATOR.md): the models, the metrics and their limits.
