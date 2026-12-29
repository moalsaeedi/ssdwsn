# Track I SwarmSD-WSN prototype

Wave 3, ground robots.

Epoch simulator (10 s epochs, 600 s episodes) aligned with platform
v2 mechanisms and Track F typed actions, extended with kinematic
ground robots. Simplified and labelled: no physics, no hardware
claim, propulsion and radio parameters are modelling choices needing
sensitivity sweeps.

Composition: 90 static motes + 10 robots screening (225+25 scale
spot-check), 25 coverage tasks, dynamic communication graph,
propulsion plus radio energy in one budget, localisation drift with
estimated versus true pose, stuck robot, Track F faults (link loss,
node death, controller partition, faulty telemetry, energy hotspot,
rule corruption) plus stuck robot and localisation drift.

Typed co-control: move, reroute, reporting interval, aggregation,
quarantine, telemetry refresh, abstain, rollback (pose and rules
restored, spent energy counted, partial with unrestored count).
Guardrails block collision, partition-predicting moves, critical
relay quarantine, energy floor and budget breach, logging prevented
harmful actions separately. Equal total energy and controller-packet
caps for every agent.

Agents: do-nothing, static relay placement, decoupled motion plus
network repair (decisive baseline), joint co-control rule, tabular RL
macro-action entrant trained on seen layouts with disjoint seeds
(labelled tabular, not PPO).

Run: `python3 run_screening.py` (800 episodes + 10 scale, about
2 minutes). Harder gate: `python3 run_harder.py` (8000 episodes,
checkpointed tiers core/guardoff/propulsion/scale250, fresh paired
seeds, 10 repeats, compound faults, propulsion sweep, guardrails-off
ablation, full 250 subset). Tests: `tests/test_swarm.py`, 13 tests.
Results in `results/`, verdict in `RESULTS.md`: proceed to
confirmatory protocol, reliability plus efficiency at 100 nodes,
efficiency-only at 250 fixed-area.
Both reporting semantics labelled in every row,
action_space_version=2.

Confirmatory: `python3 run_confirmatory.py` (12800 episodes,
checkpointed per tier, fresh seed base 240000, estimated-graph
guardrails, fixed-density 250/500 with scaled tasks, linear
actor-critic learned entrant labelled not PPO, propulsion sweep,
ablations, oracle; optional LLM subset not run). Cross-check:
`python3 cross_replay.py` (independent kinematic replay, downgraded
from cross-simulator validation, ARGoS/Webots unavailable).
Verdict in RESULTS.md: proceed standalone narrowed, H1 to H8 pass
with stated downgrades.

Protocol-fidelity sensitivity: frozen epoch snapshots replayed as
packet traffic in the platform protocol layer, with scripts and
summaries in `../validation/protocol_rerun/` and limits stated in
`../validation/README.md`. The epoch model itself has no packets;
absolute protocol-layer numbers are not deployment predictions.
