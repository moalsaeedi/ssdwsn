# Track I SwarmSD-WSN artifact pack, local only

Prepared 28 December 2026. No GitHub push, no submission. Branch push
waits for Mohammed approval after confirmatory results, per his
28 December 2026 decision, and licence settlement, see
LICENCE_PLACEHOLDER.md.

## What this is

Software-defined mobile sensor swarms: static motes plus 10 percent
ground robots, one typed interface co-controlling motion or relay
placement, routing, reporting interval, aggregation, quarantine,
telemetry refresh, abstention and rollback, under propulsion plus
radio energy, congestion, stale or faulty telemetry, injected faults
and collision or connectivity safety. Epoch abstraction, kinematic
robots, no physics, no hardware, no sim-to-real claim.

Confirmatory headline, frozen protocol, fresh seed base 240000,
12800 of 12880 protocol episodes completed, optional LLM subset
80 episodes not run: 100-node primary core co-control pass 0.829
against decoupled 0.721, paired difference +0.107, cluster-bootstrap
interval 0.071 to 0.146, pass^10 conditions 36/56 against 28/56,
energy per task ratio mean 0.876, zero executed harmful actions and
zero collisions for co-control under estimated-graph guardrails.
Controller overhead lower pooled, reversed under legacy semantics,
+0.109 legacy against -0.501 corrected. Fixed-density 250 and 500
nodes retain relative separation, paired pass +0.092 and +0.050,
while absolute pass collapses to 0.442 and 0.283. Reliability
advantage is targeted-death specific, random death difference 0.00.
Linear actor-critic entrant, not PPO, collapsed to joint macro-action
and matched co-control exactly. Cross-simulator sanity downgraded to
independent kinematic replay, ARGoS and Webots unavailable.

## Layout

- `papers/track-i-swarmsd/main.tex`, manuscript draft, placeholders
  for authorship and declarations, abstract currently 320 words and
  must be cut to at most 250 before either journal.
- `papers/track-i-swarmsd/CONFIRMATORY_PROTOCOL.md`, frozen protocol.
- `tracks/I-swarm-robotics/REPORT.md`, literature gate.
- `tracks/I-swarm-robotics/prototype/`, simulator, runners, tests,
  results. `RESULTS.md` is the results record, screening, harder
  tier and confirmatory, with downgrades stated.
- `artifact/INVENTORY.md` and `INVENTORY.sha256`, file inventory
  with SHA-256 hashes, 61 files, about 27.5 MB, mostly raw result
  JSON. Recompute before any push.
- `artifact/VENUE_RECOMMENDATION.md`, venue comparison with sources
  checked 28 December 2026.
- `artifact/BRANCH_PLAN.md`, proposed branch structure, not executed.
- `artifact/LICENCE_PLACEHOLDER.md`, licence decision pending.
- `artifact/BLOCKERS.md`, blockers before submission or public release.

## Reproduction

Environment used: Python 3.12.3, NumPy 1.26.4, standard library
otherwise. No PyTorch. Actor-critic is NumPy linear function
approximation, labelled actor-critic, never PPO. Tabular Q-learning
labelled tabular.

From `tracks/I-swarm-robotics/prototype/`:

```bash
# Tests, 18 tests, pytest style. Verified 28 December 2026 by direct
# invocation, 18 passed, because pytest is not installed on this VM.
python3 -m pytest tests -q
# If pytest unavailable:
python3 -c "import tests.test_swarm as t; [getattr(t,k)() for k in dir(t) if k.startswith('test_')]; print('ok')"

# Screening, 800 episodes plus 10 scale, about 2 minutes
python3 run_screening.py

# Harder gate, 8000 episodes, checkpointed tiers
python3 run_harder.py

# Confirmatory, 12800 episodes, checkpointed per tier, fresh seed
# base 240000. Optional LLM subset not run.
python3 run_confirmatory.py

# Independent kinematic replay cross-check, downgraded from
# cross-simulator validation
python3 cross_replay.py
```

Verify hashes before trusting a copy:

```bash
cd ~/workspace/research/ssdwsn-program
sha256sum -c papers/track-i-swarmsd/artifact/INVENTORY.sha256
```

Seeds: screening paired seeds, harder gate fresh base 120000,
confirmatory fresh base 240000 offset 37, cross-replay base 250000.
Both reporting semantics labelled in every row, legacy fixed 5 s
phase shift and corrected variable period, action_space_version=2.
Equal caps every agent, 26000 mC per node, 90 controller packets
per node per episode.

## Claim limits, do not remove

- No hardware, physics, channel-realism or sim-to-real claim.
- Propulsion 900 mC/m central, sweep 225 to 3600 mC/m, is an
  unanchored sensitivity span until a datasheet or peer-reviewed
  measurement is cited. No single-value energy claim.
- Scale claim is relative separation under collapsing absolute pass.
- Reliability advantage is targeted-death specific.
- Learned entrant is not an independent challenger, it collapsed to
  the joint macro-action.
- Cross-check is kinematic replay code cross-check, not
  cross-simulator validation, collision occurrence not preserved
  for decoupled.
- Estimated-graph guardrails are not a safety proof, 6 co-control
  harmful actions at 250 nodes, 8 decoupled harmful missed on core.
