# Platform fast simulator skeleton

Pure standard library, seeded discrete-event surrogate for SSDWSN. See
REPORT.md for the audit, design, validation limits and experiment matrix.

Run tests (pytest if available, otherwise the manual runner in REPORT.md):

    python3 -m pytest tests -q

Quick run:

    python3 -c "import sys; sys.path.insert(0,'.'); from fastsim import *; topo=load_ssdwsn_topology('../../validation/crossval/topologies/sim_topo100.json'); print(Simulator(topo, SimConfig(seed=5)).run().metrics)"

Action space v2, opt in with `SimConfig(action_space_version=2)`:
working report aggregation with suppression and freshness cost,
distance-dependent link loss with retries, relay processing queues so
congestion binds, and controller-state age metrics. Default v1
preserves original behaviour for existing track results. See REPORT.md
Section 10 and `run_v2_checks.py`.

Protocol-fidelity layer, opt in with `SimConfig(protocol_fidelity=True)`
(and optionally `protocol=ProtocolConfig(...)`): frame sizes and headers,
IEEE 802.15.4 unslotted CSMA/CA with CCA, collisions and SINR capture,
ACK retries with duplicate suppression, 6LoWPAN fragmentation and
IPHC header compression, RPL Trickle DIO / DIS / DAO control traffic
with parent repair, OpenFlow 1.3 packet-in/flow-mod bytes and latency,
and ContikiMAC-style duty cycling with CC2420 datasheet radio-state
energy. Default off preserves v1/v2 behaviour and metrics exactly.
See `../../validation/PROTOCOL_FIDELITY_LAYER.md` for parameter sources,
validation, sensitivity results and limitations, and
`run_protocol_sensitivity.py` / `results/protocol_sensitivity.json`.
