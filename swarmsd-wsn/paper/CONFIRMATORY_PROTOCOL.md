# Track I SwarmSD-WSN confirmatory protocol

Frozen before confirmatory data collection, 28 December 2026. Local only,
nothing pushed to GitHub, no submission authorised by this protocol.
Screening and harder-tier gate results are preliminary and must not be
cited as confirmatory results. Any change after confirmatory data are
inspected requires a dated amendment and a fresh untouched seed block for
every affected claim.

## 1. Claim under test

Software-defined mobile sensor swarms in which one typed interface
co-controls ground-robot motion or relay placement, next-hop routing,
reporting interval, aggregation, quarantine, telemetry refresh, abstention
and rollback can repair injected network and mobility faults more reliably
and efficiently than decoupled motion plus network repair, at equal total
energy and controller-packet caps.

Novelty is the conjunction and evaluation discipline only. Communication
aware planning, task allocation under restricted communication, mobile
coverage, software-defined mobile routing, multi-agent reinforcement
learning coordination, and safety or connectivity control are already
covered individually in the verified literature in
`tracks/I-swarm-robotics/REPORT.md` and must be cited as prior art.

Composition is sensor network first: static motes plus 10 percent ground
robots. No hardware, physics, channel-realism or sim-to-real claim is made.

## 2. Preliminary evidence motivating confirmation

Screening, severity 2, 90 static motes plus 10 robots, 800 episodes:
decoupled and co-control tied on pass at 0.975, co-control energy per
task 30399 mC against 33128 mC, controller packets per delivered reading
1.413 against 1.595, zero collisions and zero executed harmful actions
under guardrails.

Harder gate, fresh seeds base 120000, 10 repeats, severity 3 singles and
compounds, 2800 core episodes: co-control pass 0.843 against decoupled
0.757, paired difference +0.086, 95 percent interval half-width 0.023,
48 wins, 0 losses, 512 ties in 560 pairs. Energy per task ratio mean
0.882, median 0.897. Controller packets per delivered reading 1.500
against 1.692 pooled, with an honest semantics split: corrected 1.198
against 1.693, legacy 1.803 against 1.691, because the legacy reporting
interval is phase only. Pass^10 conditions 32/56 against 28/56.

Scale 250 in the harder gate tied on pass at 0.964 for both decisive
agents and was efficiency only, energy per task 73123 against 76506 mC,
ratio mean 0.957. That tier used a fixed 200 by 200 m field and 25 tasks,
so it was a density increase with redundancy ceiling, not fixed-density
area scaling. No scale reliability claim is carried into confirmation.
Section 7 replaces it.

## 3. Frozen hypotheses

Primary comparison throughout is co-control minus decoupled, paired on
identical scenario seeds, fault instances, semantics, split and caps.

- H1, reliability: on the primary core, co-control pass rate exceeds
  decoupled by at least 0.030, the minimum important difference, with the
  lower bound of the paired 95 percent cluster-bootstrap interval above 0.
  Preliminary difference was +0.086.
- H2, all-repeats reliability: co-control pass^10 condition fraction
  exceeds decoupled, and pass^5 estimator from 10 repeats is reported
  beside it. No merged score.
- H3, efficiency: co-control mean energy per completed task ratio to
  decoupled is at most 0.95 on the primary core, interval excluding 1.
  Preliminary mean ratio was 0.882.
- H4, controller overhead: co-control controller packets per delivered
  reading is lower pooled, reported separately by semantics. A legacy
  reversal is an acceptable pre-stated outcome and must be reported, not
  pooled away. Preliminary pooled difference was -0.192, corrected
  favourable, legacy unfavourable.
- H5, safety gate: under estimated-graph guardrails, executed harmful
  actions and collisions are zero for co-control on the primary core.
  Any nonzero count fails the safety gate regardless of pass rate.
- H6, scale: under fixed-density scaling with scaled tasks at 250 and
  500 total nodes, co-control is non-inferior on pass within 0.020 and
  superior on energy per task ratio below 1. A pass tie with efficiency
  gain supports an efficiency-at-scale claim only.
- H7, guardrail realism: replacing the true-graph partition check with
  the estimated-graph guardrail in Section 8 does not reduce co-control
  pass by more than 0.030 against the true-graph diagnostic subset, and
  does not introduce executed harmful actions or collisions.
- H8, propulsion robustness: the sign of the paired pass difference and
  energy ratio advantage is preserved across the propulsion sweep in
  Section 9. Advantage growing with propulsion cost is acceptable,
  advantage existing only at the central value is not.
- H9, learned entrant: a stronger learned entrant, Section 6, trained
  only on seen layouts, is reported against co-control and decoupled on
  identical conditions. No hypothesis that it wins is frozen. Its role
  is to prevent a weak-baseline objection.
- H10, cross-simulator sanity: motion, collision and coverage ordering
  of decoupled against co-control trajectories is qualitatively preserved
  in an independent simulator subset, Section 10. This is a sanity
  check, not physical validation.

## 4. Endpoints

Pass definition, frozen: coverage at least 0.90, packet delivery ratio
at least 0.90, zero collisions, zero executed harmful actions, within
equal caps of 26000 mC per node total energy and 90 controller packets
per node per episode. Caps are identical for every agent in a condition.
Budget refusals are counted and reported, never silently dropped.

Primary endpoints, in order, no merged score:

1. Paired pass-rate difference, co-control minus decoupled, primary core.
2. Pass^10 and pass^5 estimator condition fractions.
3. Energy per completed task, paired ratio and difference, including
   propulsion, radio, control and idle energy.
4. Controller packets per delivered reading, pooled and by semantics.
5. Executed harmful actions and collisions, safety gate counts.

Secondary endpoints: coverage, packet delivery ratio, task completion,
worst-region coverage, prevented harmful actions, evidence holds,
rollback full, partial with exact unrestored count, or failed, recovery
epoch, partition epochs, age of information or controller-state age where
instrumented, queue drops, localisation error, budget refusals, Jain
fairness of task service and residual energy, learned-entrant training
cost, and language model tokens, latency and parse failures if the
optional subset runs.

Every row labels reporting semantics, legacy fixed 5 s phase shift or
corrected variable period, split, scale tier, field size, task count,
propulsion value, guardrail variant, fault family, severity, seed and
action_space_version. Rows missing any label are excluded and counted.

## 5. Agents

- do_nothing: no motion, no network repair.
- static_relay: static relay placement driving, then network repair.
  Placement guardrail interventions are reported separately from repair
  interventions.
- decoupled: nearest uncovered task motion heuristic, then Track F style
  rule-based network repair, no joint scoring. Decisive baseline.
- co_control: joint scoring of motion targets on coverage, connectivity,
  propulsion cost and partition risk, plus reporting, aggregation,
  rerouting, quarantine, refresh, abstention and rollback through the
  typed interface.
- learned: stronger learned entrant, Section 6.
- oracle_reference, subset only: privileged true pose and fault labels.
  Labelled reference, not a proven upper bound.
- llm_local, optional subset only: local Qwen2.5-0.5B through the typed
  interface, no spend, tokens and latency reported. Optional because
  local latency dominates and it is not needed for H1 to H8.

Tabular Q-learning from screening may be retained as a labelled secondary
reference. It must not be described as PPO. Its harder-gate pass was
0.696 with 486 budget refusals and worst controller overhead, which is
why a stronger entrant is required.

## 6. Stronger learned entrant

A small function-approximation actor-critic over the same macro-action
interface, implemented and unit-tested before training, with clipped
policy updates in the PPO style only if the implementation is audited
against that description, otherwise labelled actor-critic. No PyTorch is
installed on the current VM, so a NumPy implementation or a separately
approved environment is required. The label in every row must match the
implementation actually run.

Frozen rules: training on seen random-geometric layouts only, training
seeds disjoint from screening, harder gate and confirmatory seeds,
training episode budget and wall time reported, hyperparameters selected
on a validation seed block disjoint from confirmatory seeds, policy
frozen and hashed before confirmatory evaluation, unseen clustered
layouts never used for training or selection. If the learned entrant
fails to train to at least tabular reference performance on validation,
that failure is reported and tabular remains the learned reference. The
confirmatory matrix does not wait on repeated retraining.

## 7. Matrix and fixed-density scaling

Fault families: link loss, targeted node death, controller partition,
faulty telemetry, energy hotspot, rule corruption, stuck robot,
localisation drift. Compounds: link plus node, node plus hotspot,
drift plus link, drift plus node, partition plus stuck, telemetry plus
rule. Both semantics and both splits, seen random-geometric and unseen
clustered, in every tier unless stated. Ten repeats per core condition.

Fixed-density scaling, primary: node density, robot fraction 10 percent
and tasks per node 0.25 are held constant, field area scales with node
count.

| Total nodes | Static plus robots | Field side | Tasks |
|---:|---:|---:|---:|
| 100 | 90 plus 10 | 200.0 m | 25 |
| 250 | 225 plus 25 | 316.2 m | 63 |
| 500 | 450 plus 50 | 447.2 m | 125 |

Task counts are 25, 63 and 125, the nearest integers to 0.25 per node.
Radio range, robot speed 0.6 m/s, epoch 10 s and episode 600 s are held
constant, so hop count and travel time grow with scale. That growth is
the scale effect under test and must be discussed, not normalised away.
Caps scale per node as in Section 4.

Fixed-area density stress, secondary and labelled: 250 nodes in the
200 by 200 m field with 25 tasks, replicating the harder-gate caveat.
Results from this tier support density statements only.

Matrix, scored episodes:

| Tier | Design | Agents | Episodes |
|---|---|---:|---:|
| Primary core 100 | 8 severity 3 singles plus 6 compounds, 2 semantics, 2 splits, 10 repeats | 5 | 2800 |
| Severity 2 singles 100 | 8 singles, 2 semantics, 2 splits, 10 repeats | 5 | 1600 |
| Fixed-density scale 250 and 500 | 6 discriminating conditions, 2 semantics, 2 splits, 10 repeats, per scale | 4 | 1920 |
| Fixed-area 250 stress | 6 conditions, 2 semantics, 2 splits, 5 repeats | 2 | 240 |
| Guardrails off | primary core conditions, 10 repeats | 2 | 1120 |
| True-graph diagnostic | primary core conditions, 5 repeats | 2 | 560 |
| Propulsion sweep | 4 discriminating conditions, 5 values, 2 semantics, 2 splits, 10 repeats | 3 | 2400 |
| Death-mode sensitivity | targeted against random death, severities 2 and 3, 2 semantics, 2 splits, 10 repeats | 3 | 480 |
| Ablations | 6 ablations, 6 conditions, 2 semantics, 2 splits, 5 repeats | 2 | 1440 |
| Oracle subset | 6 conditions, 2 semantics, 2 splits, 10 repeats | 1 | 240 |
| Optional LLM subset | 4 conditions, 2 semantics, 2 splits, 5 repeats | 1 | 80 |
| Total |  |  | 12880 |

Six discriminating scale conditions: targeted node death, link plus
node, node plus hotspot, drift plus node, partition plus stuck,
telemetry plus rule. Ceiling families, stuck, telemetry, drift and
partition singles, and floor-ish families, hotspot, link and drift plus
link, are retained in the primary core for completeness and reported
per cell. They must not be dropped after inspection.

Ablations: no motion actions, no network actions, no evidence check, no
rollback, aggregation off, perfect localisation. Guardrails off is its
own tier. Propulsion excluded is diagnostic only, never headline.

## 8. Estimated-graph guardrail

The harder gate partition check used the true graph. That is not
deployable and is demoted to a diagnostic subset. Primary confirmatory
guardrails use only the controller estimated graph: last reported pose
with localisation uncertainty, last reported neighbour lists with
freshness, and flow-rule state. A move is blocked when the estimated
graph predicts partition, collision course within the near-miss margin,
critical relay quarantine, energy-floor breach or budget breach.
Uncertainty widens the safety margin by a frozen factor selected on
validation seeds, never on confirmatory seeds.

Evidence check is relevance filtered: stale fields block only writes
that rely on them, partition bridging after telemetry refresh is exempt,
as in the harder gate. Evidence holds are counted per agent. The blunt
hold variant that failed the drift plus partition pilot at 0.1 against
decoupled 1.0 is disclosed as policy iteration before the harder gate
and is not reintroduced.

Report for H7: pass, executed harmful, collisions, prevented harmful
and evidence holds for estimated against true-graph guardrails on
identical seeds. If estimated guardrails block most useful moves, pass
falls toward do-nothing, or holds approach all writes, the kill
criteria in Section 12 apply.

## 9. Propulsion parameter justification

Central value 900 mC per metre at robot speed 0.6 m/s is a modelling
choice. Energy in millijoules requires a stated bus voltage. At an
assumed 5 V bus, 900 mC/m is 4.5 J/m, or 2.7 W propulsion power at
0.6 m/s. The sweep 225, 450, 900, 1800, 3600 mC/m corresponds to
0.675, 1.35, 2.7, 5.4 and 10.8 W at 5 V and 0.6 m/s, spanning small
ground robots from efficient to heavily loaded. Before confirmatory
collection, at least one manufacturer datasheet or peer-reviewed
measurement for a comparable small ground robot must be cited in the
manuscript to anchor this range, or the manuscript must state plainly
that the range is an unanchored sensitivity span and limit claims to
robustness across it. No single-value energy claim is permitted.

Harder-gate sweep, preliminary: co-control pass 0.863, 0.850, 0.850,
0.850, 0.825 across the five values against decoupled 0.713 at every
value, paired energy ratio mean improving 0.905 to 0.715 as propulsion
rises. Static placement hit the energy cap at 3600 mC/m. Confirmatory
sweep repeats this design on fresh seeds with estimated guardrails.

Radio, idle, sensing and turning costs are modelling choices of the
same status. Turning cost, if added, is a protocol amendment before
collection, with its own sensitivity value.

## 10. Cross-simulator sanity subset

Thirty scenarios, 10 per scale at 100, 250 and 500 total nodes or the
largest feasible subset, replayed in ARGoS or Webots for motion,
collision and coverage only. Compare sign of coverage difference,
collision occurrence and task completion ordering between decoupled and
co-control trajectories. Network metrics, energy and controller overhead
are not cross-validated by this subset and must not be described as
validated. If neither simulator can be installed locally without spend,
report that blocker, downgrade to an independent kinematic replay script
with separate collision code, and label it code cross-check, not
cross-simulator validation. No hardware claim in any case.

## 11. Seeds, statistics and runtime

Fresh confirmatory seed base 240000, disjoint from screening, harder
gate base 120000, pilots, learned-entrant training and validation.
Seeds are paired across agents within a condition and listed in the
results metadata. Inert fault instances, where the fault cannot affect
any pass criterion, are detected by a frozen rule, counted, replaced
from a pre-listed reserve seed block, and reported per family. Ceiling
and floor cells are retained and flagged, not replaced.

Inference: paired differences with cluster bootstrap over scenario
seeds, 95 percent intervals, wins, losses and ties reported for pass
and energy ratio. Holm correction across the primary endpoint family
H1 to H4. Per-cell reporting for every fault family, semantics and
split. No merged score, no pooling across semantics for controller
overhead without the split beside it.

Runtime grounded in measured harder-gate rates: primary core 2800
episodes in 287.4 s, about 0.10 s per episode at 100 nodes, scale 250
fixed-area 1680 episodes in 457.5 s, about 0.27 s per episode.
Fixed-density 250 and 500 will be slower per episode because field,
tasks and hop counts grow. Planning estimate for 12880 episodes is
about 1 to 2 hours single-core for simulation tiers, plus learned
entrant training, plus optional LLM subset at local latency, plus
cross-simulator setup. Checkpoint per tier, resume-safe, progress log
with completed cells. Reduction order if time binds: optional LLM
subset first, oracle subset second, ablations to 5 repeats already
frozen, never primary core, scale or guardrail tiers below 10 repeats.

## 12. Kill and downgrade criteria

Kill standalone and fold mobile scenarios into Track F if any holds on
confirmatory data:

- H1 fails: paired pass difference below 0.030 or interval includes 0,
  and H3 efficiency also fails. Efficiency alone supports a narrower
  efficiency paper, stated as such.
- Motion actions never beat static relay placement at equal caps.
- Estimated-graph guardrails introduce executed harmful actions or
  collisions, or block so many moves that co-control pass falls to
  within 0.020 of do-nothing.
- Localisation drift makes evidence holds block nearly all writes in
  drift conditions.
- Propulsion sweep reverses the advantage, showing it was an artefact
  of the central value.
- Fixed-density scale pass collapses for both decisive agents with no
  efficiency separation, limiting claims to 100 nodes.
- A verified source is found joining the full conjunction in Section 1.

Downgrade, do not kill, if: scale is efficiency only, legacy controller
overhead reverses, learned entrant beats co-control, or cross-simulator
subset cannot run. Each downgrade is written into abstract and
conclusion, not buried in limitations.

## 13. Manuscript and artifact rules

Manuscript skeleton is `main.tex` in this directory. Preliminary
screening and harder-gate numbers are labelled preliminary wherever
they appear. Confirmatory numbers replace them only from the frozen
matrix. Authorship, affiliations, funding, competing interests and
data availability are placeholders to be confirmed by Mohammed per
paper. Nothing is assumed from other papers. No GitHub push until
confirmatory results are in and Mohammed approves branches, per his
28 December 2026 decision. Licence must be settled before public
artifact release.
