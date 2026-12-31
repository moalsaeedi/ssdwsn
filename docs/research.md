# Research tracks and validation

Besides the emulator and `ssdwsn.sim`, the repository holds research tracks
built on a separate, faster, epoch-level simulator, plus the studies that
checked the models. Each directory has its own README with the full protocol
and its results. This page is a map.

| directory | what it is | entry points |
|---|---|---|
| [`agent-repair-benchmark/`](../agent-repair-benchmark/README.md) | **SDWSN-RepairBench (Track F).** A benchmark for agents (rule-based, RL, LLM) that repair a faulty network through a typed action API with guardrails, evidence checks and rollback. Six fault families at three severities, compound faults, both reporting semantics labelled | `run_screening.py`, `run_confirmatory.py`; results in `RESULTS.md`, `LLM_RESULTS.md` |
| `agent-repair-benchmark/platform/` | **fastsim**, the epoch-level platform simulator used by the tracks, with an opt-in packet-level protocol layer (`protocol_fidelity=True`) | `fastsim/`, its tests |
| [`swarmsd-wsn/`](../swarmsd-wsn/README.md) | **SwarmSD-WSN (Track I).** Co-control of ground robots and the network: coverage tasks, relay placement, localisation drift, stuck robots, with the Track F actions plus motion | `run_screening.py`, `run_harder.py`, `run_confirmatory.py`; `RESULTS.md` |
| [`validation/`](../validation/README.md) | How far the models can be trusted: an ns-3.41 cross-validation of fastsim, calibration, a protocol-fidelity layer and reruns, an audit of the original emulator code, and an adapter that runs the tracks' interfaces on the original classes | `crossval/`, `calibration/`, `protocol_rerun/`, `integration/` |
| [`validation/simulator/`](../validation/simulator/NS3_CROSSCHECK.md) | The cross-check of **`ssdwsn.sim`** against the ns-3 study: data PDR matches to three decimals in all six cells | `run_ns3_crosscheck.py`, `NS3_CROSSCHECK.md` |
| [`validation/enhanced-ssdwsn/`](../validation/enhanced-ssdwsn/README.md) | A self-contained reimplementation of the fixes for the defects found in the audit (`DEFECT_FIXES.md`), with legacy and enhanced modes side by side | its tests |
| `outputs/results/` | The results behind the published paper: one directory per controller (ATCP, DRLIR, MP_ATCNSF, NSFP, RLSDWSN, RPLS, SDWISE) and `RESULTS_ANALYSIS.ipynb` | the notebook |

## Which simulator should I use?

* **`ssdwsn.sim`** for anything that depends on what happens on the air:
  routing metrics, controller algorithms, flow-table policies, MAC and duty
  cycling, collisions, energy per frame, faults and attacks at packet level.
  It is the one this documentation describes.
* **fastsim** (in `agent-repair-benchmark/platform`) for very large numbers of
  episodes at the level of network epochs, e.g. training and screening
  repair agents. Its own README and `validation/` state its limits.
* **The emulator** to demonstrate the system live, or to run the original DRL
  controllers in real time.

## Running their tests

The code uses only the standard library. Two suites are written as pytest
functions and need `pytest`; the others are `unittest` suites:

```bash
(cd agent-repair-benchmark/platform && python3 -m pytest tests)          # 43 tests
(cd swarmsd-wsn && python3 -m pytest tests)                              # 18 tests
(cd agent-repair-benchmark && python3 -m unittest discover -s tests)     # 52 tests
(cd validation/integration && python3 -m unittest discover -s tests)     # 33 tests
(cd validation/enhanced-ssdwsn && python3 -m unittest discover -s tests) # 29 tests
```

Several validation scripts locate the tracks by relative path. Keep the
directories where they are.
