# Platform fast simulator skeleton

Pure standard library, seeded discrete-event surrogate for SSDWSN. See
REPORT.md for the audit, design, validation limits and experiment matrix.

Run tests (pytest if available, otherwise the manual runner in REPORT.md):

    python3 -m pytest tests -q

Quick run:

    python3 -c "import sys; sys.path.insert(0,'.'); from fastsim import *; topo=load_ssdwsn_topology('../../../mp-atcnsf/ssdwsn/outputs/topo/sim_topo100.json'); print(Simulator(topo, SimConfig(seed=5)).run().metrics)"

Action space v2, opt in with `SimConfig(action_space_version=2)`:
working report aggregation with suppression and freshness cost,
distance-dependent link loss with retries, relay processing queues so
congestion binds, and controller-state age metrics. Default v1
preserves original behaviour for existing track results. See REPORT.md
Section 10 and `run_v2_checks.py`.
