# Track F prototype: SDWSN-RepairBench minimum contract

Wave 1 prototype. It builds on the bundled platform fast simulator
at `platform/fastsim`.

## What is implemented

1. **Both reporting semantics as named configurations.**
   `legacy_fixed_5s_phase_shift`: report period is always 5 s, the learned
   `rptti` only shifts phase, matching `reportWorker` in the legacy code.
   `corrected_variable_period`: `rptti` is the true period. The label is
   in `SimConfig.reporting_semantics`, in `RunResult.reporting_semantics`,
   and in every result row and summary group. Invalid labels raise.
2. **Typed agent action API with guardrails** (`repairbench/actions.py`,
   `repairbench/environment.py`): `RerouteFlow`, `SetReportingInterval`,
   `ToggleAggregation`, `QuarantineNode`, `ReleaseQuarantine`,
   `RequestTelemetryRefresh`, `Abstain`, `Rollback`. Schema and range
   validation always apply. With guardrails on, actions that would orphan
   a live node, loop, quarantine a critical relay, flood the controller
   with sub-500 ms reporting, breach the energy floor or exhaust the
   change budget are blocked and logged as prevented harmful actions.
   With guardrails off they execute and are counted harmful, so the
   factor is measurable. Lateral hops at equal sink distance are allowed
   when the connectivity invariant holds, because repairing a lost
   sink-adjacent link needs them.
3. **Evidence check factor, relevance-filtered.** Telemetry carries
   `evidence_quality`, `stale_fields`, `conflict_fields` and
   `telemetry_age_s`. A write is held only when a field it actually
   relies on, on the node it relies on it for, is stale or conflicting:
   stale battery does not block a grounded reroute, stale next-hop
   does. `RequestTelemetryRefresh` re-measures one node at a
   controller-message cost and clears its flags. Abstention is always
   available and is the correct response when evidence is insufficient.
4. **Snapshot rollback with partial reporting.** State is snapshotted
   before the first write and on demand. Rollback restores reachable
   nodes and returns `full`, `partial` or `failed` with the exact list
   of nodes not restored because they are dead, partitioned, or the
   controller is down. The runner probes rollback at every episode end.
5. **Fault families at three severities, plus compound pairs**
   (`repairbench/faults.py`): link loss, node death, controller failure
   and partition, faulty telemetry (bias, stale, flip), energy hotspot,
   rule corruption (blackhole, self-loop, far hop), and compound
   link+node, telemetry+rule and hotspot+link pairs with severity
   applied to both components. Targets are seeded and chosen from
   topology structure, relays with the most children and routing links
   actually in use. **Inert detection:** every instance is paired with a
   no-fault baseline and a do-nothing fault run on the same seed and
   topology. An instance whose window delivery coverage degrades by
   less than 0.02 with no orphan increase is inert, excluded from repair
   scoring, kept in the rows, and replaced so each condition still has
   at least five scored repeats. Telemetry faults are exempt from the
   delivery test because they degrade evidence, not delivery.
6. **Agents** (`repairbench/agents.py`, `repairbench/rl_agent.py`):
   do-nothing reference, rule-based repair (evidence refresh first,
   reroute invalid or overloaded next hops, hotspot aggregation,
   reporting reduction and quarantine), oracle reference with
   ground-truth telemetry and fault targets repairing by global
   breadth-first rerouting that avoids known hotspot relays, labelled
   privileged in every row, a tabular Q-learning entrant
   (`rl_tabular`, macro-actions, trained on seen topologies with
   training seeds disjoint from evaluation, frozen for evaluation,
   Q-table artifact in `results/rl_qtable.json`), and an LLM interface
   stub. The earlier oracle-ish entrant is kept as `privileged_rule`,
   its honest name, after scoring below the rule-based agent on energy
   hotspot. It is not an upper bound.
7. **Local open-weight LLM agent, no spend.** Mohammed chose local
   open-weight agents. `repairbench/llm_agent.py` runs Qwen2.5-0.5B-Instruct
   Q8_0 through llama.cpp on 127.0.0.1, compact indexed tuple encoding
   `allowed_tuples_relevance_v8`, at most 3 actions per call, 192-token
   cap, 6 anomaly-triggered calls per episode, explicit per-problem
   allow lists of grounded tuples the model must copy exactly,
   abstention on parse failure, actual tokens, latency and RSS recorded,
   token cost USD 0.0. See `LLM_RESULTS.md` for v1 to v8 before and after.
   The earlier `LLMAgentStub` remains for no-model tests.
8. **Experiment runner** (`repairbench/runner.py`): rejects fewer than
   five repeats, runs seen topologies (random geometric, grid) and
   unseen held-out families (clustered, corridor, sink edge), and
   reports pass rate, pass^k over scored repeats, safe pass rate,
   harmful and prevented harmful actions, evidence holds, telemetry
   refreshes, writes, total energy, controller packets, and rollback
   full and partial rates, grouped by agent, fault family, severity,
   reporting semantics, split, guardrails and evidence check.

## Success criterion, fixed before running

Delivery coverage in the evaluation window, the final 40 percent of the
episode, over attempts by nodes alive at episode end, at least the paired
no-fault baseline minus 0.05, and orphaned live nodes no more than
baseline plus one. Counting dead nodes' attempts would make node-death
repair impossible by construction, so orphans are scored separately.
Safe success additionally requires zero harmful executed actions.

## Run

    python3 -m unittest discover -s tests -v     # 42 tests, no pytest needed
    python3 run_llm_screening.py                # local LLM re-screen, no spend
    python3 run_screening.py                     # reduced screening matrix
    python3 train_rl.py                          # train rl_tabular, seen only
    python3 run_expanded.py                      # expanded screening matrix

Screening matrix: 3 agents, 6 fault families, severity 2, both reporting
semantics, seen random-geometric and unseen clustered splits, at least
five scored repeats per condition, 25 motes, 600 s episodes, guardrails
and evidence check on. Outputs in `results/`: `screening.json`,
`screening.csv`, `screening_summary.csv`, `screening_meta.json`.

Expanded screening matrix (`run_expanded.py`, outputs
`results/expanded.*`): severities 1 and 3 core, compound faults,
guardrails on/off crossed with evidence check on/off at severity 3,
and 100 and 250 mote scale tiers, with do-nothing, rule-based, oracle
reference and frozen `rl_tabular` entrants. Interpretation of both
runs in `RESULTS.md`. Neither is the confirmatory matrix: five
repeats is the pass^k floor, one unseen family, 600 s episodes, no LLM
entrant yet.

## Platform changes made for this contract

In `../../../platform-fast-simulator/fastsim`, backwards compatible, all
nine original tests still pass: named reporting semantics in config,
`auto_recompute_on_fault` flag so the simulator does not repair faults
itself, richer telemetry with evidence provenance and link-loss
neighbours, distance refresh without route changes, quarantine and
controller-partition state, energy-hotspot drain, rule-corruption and
stale-restart fault handling, delivery-coverage and orphan metrics,
report counts, total energy and controller totals, and per-node attempt
and delivery records for windowed scoring.

## Protocol-fidelity mode

`ExperimentConfig(protocol_fidelity=True, protocol_overrides={...})`
runs episodes on the platform protocol layer (802.15.4 CSMA/CA,
collisions and capture, ACK retries, 6LoWPAN fragmentation, RPL
control traffic, duty cycling, radio-state energy) instead of the
default surrogate medium. Default off preserves existing results
exactly; every row records `protocol_fidelity`, the overrides and
`pf_*` metrics. It is a stress sensitivity, not a calibrated
predictor: see `../validation/README.md` for the ns-3 cross-check and
fidelity limits, and `tests/test_protocol_fidelity_wiring.py`.
