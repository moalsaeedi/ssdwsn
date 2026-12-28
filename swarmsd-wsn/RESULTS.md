# Track I SwarmSD-WSN screening results

Run 28 December 2026, local only, no GitHub push. Screening gate, not
manuscript claim: 800 episodes, 8 fault families (Track F six plus
stuck robot, localisation drift), severity 2, both reporting
semantics labelled every row, seen random-geometric and unseen
clustered, 5 repeats per condition, paired seeds, 90 static motes +
10 ground robots, 600 s episodes, equal total energy cap
(2.6M mC) and controller cap (9000 packets) for every agent.
Plus 250-node spot-check (225+25), 10 episodes. Wall 113.5 s.
Pass: coverage at least 0.90, PDR at least 0.90, zero collisions,
zero executed harmful actions. Raw rows `results/screening.json/csv`,
summary `results/screening_summary.csv`.

## Headline, pooled

| Agent | Pass | Coverage | PDR | Energy/task mC | Ctrl/delivered | Harmful | Prevented |
|---|---|---|---|---|---|---|---|
| do_nothing | 0.713 | 0.919 | 0.875 | 45830 | 2.364 | 0 | 0 |
| static_relay | 0.800 | 0.898 | 0.903 | 88053 | 1.844 | 0 | 242 |
| decoupled | 0.975 | 0.986 | 0.989 | 33128 | 1.595 | 0 | 64 |
| co_control | 0.975 | 0.991 | 0.988 | 30399 | 1.413 | 0 | 36 |
| rl_tabular | 0.963 | 0.979 | 0.986 | 30310 | 1.537 | 0 | 20 |

Pass^5 = 1 in 28/32 conditions for both decoupled and co-control
(failures concentrate link loss and energy hotspot, 2/4 each).
Rollback full 140/160, partial 20/160 (stuck robot) for both.
Zero collisions and zero executed harmful actions everywhere under
guardrails. Seen pass 1.000, unseen 0.950 for both decisive agents.

## Decisive comparison, paired co-control minus decoupled, 160 pairs

- Pass: tied exactly, 0 wins, 0 losses. Co-control does **not** beat
  decoupled on pass rate at screening severity.
- Coverage +0.0054 (36 wins, 4 losses, 120 ties), PDR -0.0007.
- Energy per task -2730 mC, about 8.2% lower (107 wins, 53 losses).
- Controller per delivered -0.183 pooled, but split by semantics:
  corrected 1.126 vs 1.596 (co-control wins, slow reporting works),
  legacy 1.699 vs 1.594 (co-control loses, interval is phase only and
  its narrower aggregation suppresses less). Honest semantics effect,
  consistent with platform finding.
- Prevented harmful actions 36 vs 64, fewer guardrail interventions.

## What the data supports and does not

Motion matters: static relay placement pass 0.800 at 2.7x energy per
task, do-nothing fails controller partition and rule corruption
completely (0/20 each), mobile repair restores both to 20/20.
Co-control efficiency win at equal pass and equal caps is real but
modest. Several families are ceiling or inert at severity 2:
do-nothing passes node death, stuck robot and localisation drift
20/20, so those families do not discriminate yet. RL tabular is
competitive on energy but lower pass, labelled tabular not PPO.
250-node spot-check: both agents pass 5/5, coverage 1.0, co-control
energy per task mixed by semantics. Scale claim is spot-check only.

Limits: epoch abstraction, no physics or hardware, propulsion
900 mC/m and radio parameters are modelling choices, guardrail
partition check uses true graph, localisation drift currently does
not bite because evidence holds plus refresh neutralise it, static
relay placement guardrail interventions (242 prevented) partly
reflect placement driving, not repair.

## Verdict: conditional proceed to harder tier, not manuscript

Kill criterion was co-control not beating decoupled at equal energy
and controller budget. It ties on pass and beats on energy per task
and pooled controller overhead, so standalone is not killed, but the
win is efficiency, not reliability, and several families are inert.
Next gate before any paper claim: severity 3 and compound faults
(partition+stuck, drift+link loss), discriminating node-death and
drift instances, propulsion sensitivity sweep, guardrails-off
ablation, 10 repeats, 250-node full subset. If co-control still only
ties pass at harder tier, frame as efficiency result or fold mobile
scenarios into Track F per REPORT.md kill criteria.

## Harder-tier gate, 28 December 2026

Fresh seeds base 120000, disjoint from screening and pilots, paired
across agents, both semantics, seen/unseen, 10 repeats per
condition, equal energy/controller caps per condition
(26000 mC/node, 90 packets/node). Harder mode: targeted node death
(task-unique/high-degree relays, random death was inert), drift
execution error (navigation from estimated pose), severity-scaled
telemetry, relevance-filtered evidence hold (partition bridging
exempt after refresh; blunt hold failed drift+partition pilot
0.1 vs decoupled 1.0, relevance filter restored 1.0, disclosed
policy iteration before this fresh-seed matrix). Screening defaults
unchanged and sampled screening rows reproduce exactly. 13 tests
pass. Raw rows `results/harder_*.json/csv`, summary
`results/harder_summary.csv`, paired stats `results/harder_meta.json`,
runner `run_harder.py`. Total 8000 episodes.

### Core, 90+10, severity-3 singles (8) + compounds (6), 2800 eps

| Agent | Pass | Coverage | PDR | Energy/task mC | Ctrl/delivered | Harmful | Prevented |
|---|---|---|---|---|---|---|---|
| do_nothing | 0.421 | 0.821 | 0.767 | 96498 | 2.835 | 0 | 0 |
| static_relay | 0.521 | 0.777 | 0.799 | 181555 | 2.190 | 0 | 730 |
| decoupled | 0.757 | 0.945 | 0.965 | 39402 | 1.692 | 0 | 672 |
| co_control | 0.843 | 0.962 | 0.965 | 33813 | 1.500 | 0 | 306 |
| rl_tabular | 0.696 | 0.925 | 0.948 | 33629 | 1.805 | 0 | 40 |

Paired co-control minus decoupled, 560 pairs: pass +0.086
(95% CI half-width 0.023), 48 wins, 0 losses, 512 ties; coverage
+0.0165; PDR -0.0006; energy/task ratio mean 0.882, median 0.897,
433/560 wins; controller/delivered -0.192 pooled, split semantics
corrected 1.198 vs 1.693, legacy 1.803 vs 1.691 (legacy interval
phase-only, co-control loses controller overhead there, honest
semantics effect). Pass^10 conditions 32/56 co-control vs 28/56
decoupled. Seen pass 0.929 vs 0.829, unseen 0.757 vs 0.686.
Rollback co-control full 480/560, partial 80 (stuck compounds).
Zero collisions/harmful under guardrails.

Per condition pass do/dec/co: link 0.5/0.6/0.6, targeted node
death 0.65/0.75/1.0, stuck 1/1/1, hotspot 0.45/0.45/0.45,
rule 0/1/1, telemetry 1/1/1, drift 1/1/1, partition 0/1/1,
link+node (sev2) 0.3/0.6/0.75, node+hotspot 0.05/0.1/0.6,
drift+link 0.6/0.6/0.6, drift+node 0.35/0.5/0.8,
partition+stuck 0/1/1, telemetry+rule 0/1/1. Reliability win
concentrates where motion must restore coverage under compound
loss; ceiling families remain stuck/telemetry/drift/partition
singles, floor-ish hotspot/link/drift+link for all agents.

### Guardrails-off ablation, 1120 eps

Pass falls decoupled 0.757 to 0.671, co-control 0.843 to 0.782.
Executed harmful 216 decoupled vs 128 co-control, collisions
130 vs 76, prevented 0 by construction (on: 672 vs 306 prevented).
Guardrails are load-bearing for safety pass criterion; co-control
attempts fewer harmful actions even unguarded, paired pass diff
+0.111, 80 wins, 18 losses.

### Propulsion sensitivity, 2400 eps, 4 discriminating conditions

225/450/900/1800/3600 mC/m, static/decoupled/co-control.
Co-control pass 0.863/0.850/0.850/0.850/0.825 vs decoupled
0.713 at every value (decoupled moves regardless, cap never binds),
static 0.287. Paired energy ratio mean improves with propulsion:
0.905/0.882/0.843/0.779/0.715. Propulsion share at 3600:
co 0.337, decoupled 0.512, static 0.761. Static placement hits
energy cap at 3600 (budget refusals inflated by placement loop,
count not comparable). Co-control advantage is not an artefact of
900 mC/m choice; it grows as propulsion dominates.

### Scale 250, 225+25, core conditions, 1680 eps

Pass tied exactly 0.964 both decisive agents, 0 wins/losses,
coverage/PDR tied, energy/task 73123 vs 76506 mC, ratio mean
0.957, median 0.924, controller/delivered 1.400 vs 1.584,
do-nothing 0.679. Efficiency-only at 250. Caveat: fixed 200x200
field and 25 tasks, so 250 is density increase with redundancy
ceiling, not fixed-density area scaling. Manuscript protocol
must use fixed-density scaling and task count scaling before any
scale reliability claim.

## Verdict: proceed to manuscript protocol, reliability plus efficiency

Harder tier breaks screening tie at 100 nodes: co-control beats
decoupled on pass (+0.086, no paired losses), coverage, energy
and pooled controller overhead at equal caps, across semantics,
splits, propulsion range and guardrails-off. At 250 fixed-area it
is efficiency-only. Do not fold into Track F; frame as
reliability under compound coverage loss plus efficiency, with
scale claim limited until fixed-density protocol. Manuscript
protocol requirements: fixed-density 100/250/500, scaled tasks,
PPO or stronger learned entrant beside tabular RL (RL budget
refusals 486, controller overhead worst), LLM subset optional,
cross-simulator motion sanity, propulsion parameter justification,
guardrail estimated-graph variant (current partition check uses
true graph), targeted-death sensitivity to random death.

## Confirmatory matrix, 28 December 2026

Frozen protocol `papers/track-i-swarmsd/CONFIRMATORY_PROTOCOL.md`.
Fresh seed base 240000, offset 37 to avoid implementation pilot seeds,
paired across agents, estimated-graph guardrails primary, fixed-density
scale with scaled tasks, both semantics labelled every row. Completed
12800 of 12880 protocol episodes, 99.4 percent. Optional LLM subset
80 episodes not run, per protocol reduction order and local latency.
All other tiers complete at frozen counts. Runner
`run_confirmatory.py`, checkpointed per tier, raw rows
`results/confirmatory_<tier>.json/csv`, summary
`results/confirmatory_summary.csv`, paired cluster-bootstrap and Holm
analysis `results/confirmatory_meta.json`. Tests 18 pass.

Implementation choices recorded before matrix completion: fault counts
for targeted death, rule corruption and stuck robots scale with node
count at fixed density, link-loss radius and partition position scale
with field, hotspot count does not scale because sink neighbourhood
size is invariant at fixed density and scaling it decapitates the
gateway at 250 nodes. Cluster spread scales with field. Learned
entrant is linear actor-critic, not PPO, trained 360 seen-layout
episodes per candidate, hyperparameters selected on disjoint
validation seeds, selected lr 0.15, validation pass 0.9167 against
tabular 0.800, weights hash
1b0ab4face6514f5b9ea77c13c8fd0d7d13f7f6a0fbfcc85ab050263bef402ab.

### Primary core, 100 nodes, 2800 episodes

| Agent | Pass | Coverage | PDR | Energy/task mC | Ctrl/delivered | Harmful | Collisions | Pass^10 |
|---|---|---|---|---|---|---|---|---|
| do_nothing | 0.389 | 0.829 | 0.777 | 85476 | 2.780 | 0 | 0 | 12/56 |
| static_relay | 0.482 | 0.785 | 0.811 | 161040 | 2.134 | 0 | 0 | 18/56 |
| decoupled | 0.721 | 0.940 | 0.959 | 40654 | 1.705 | 8 | 0 | 28/56 |
| co_control | 0.829 | 0.957 | 0.959 | 34299 | 1.509 | 0 | 0 | 36/56 |
| learned_actor_critic | 0.829 | 0.957 | 0.959 | 34299 | 1.509 | 0 | 0 | 36/56 |

Paired co-control minus decoupled, 560 pairs, cluster bootstrap over
scenario seeds: pass +0.107, 95 percent interval 0.071 to 0.146,
62 wins, 2 losses, 496 ties, Holm-adjusted p 0.002 across H1 to H4.
Pass^5 estimator 0.673 against 0.511. Energy per task ratio mean
0.876, median 0.896, interval 0.850 to 0.881. Controller packets per
delivered reading difference -0.196 pooled, interval -0.202 to
-0.190, with pre-stated semantics split: corrected -0.501, legacy
+0.109. Legacy reversal is reported, not pooled away. H1, H2, H3,
H4 and H5 pass. Reliability gain concentrates in targeted node death
pass 1.00 against 0.45, drift plus node 0.95 against 0.60, node plus
hotspot 0.70 against 0.40, link plus node 0.60 against 0.35.
Ceiling families remain partition, stuck, drift and telemetry plus
rule at 1.00 for both decisive agents. Floor-ish families remain
hotspot, link and drift plus link.

Learned entrant caveat: actor-critic rows are identical to co-control
on all 560 primary pairs. The learned policy collapses to the joint
macro-action, so it validates that joint macro-action is learnable
and beats tabular validation, but it is not an independent challenger
to co-control. H9 is reported with that downgrade.

### Scale, fixed density, scaled tasks

250 nodes, 225 plus 25, 316.2 m field, 63 tasks, 960 episodes:
co-control pass 0.442 against decoupled 0.350, paired +0.092,
interval 0.042 to 0.142, energy ratio mean 0.719, controller
difference -0.245. Co-control executed harmful actions 6, collisions
0. 500 nodes, 450 plus 50, 447.2 m field, 125 tasks, 960 episodes:
co-control pass 0.283 against decoupled 0.233, paired +0.050,
interval 0.017 to 0.092, energy ratio mean 0.677, controller
difference -0.306, co-control harmful 0, decoupled harmful 4.
H6 non-inferiority and efficiency pass, but absolute pass collapses
with scale for both agents, do-nothing 0.033 at 250 and 0 at 500,
and several 500-node conditions are floor for both. Scale claim is
relative reliability plus efficiency separation under collapsing
absolute performance, not scalable absolute reliability. Fixed-area
250 stress, labelled density only: co-control pass 0.983 against
decoupled 1.000, energy ratio 0.955.

### Guardrails, propulsion, death mode, ablations, oracle

Estimated against true-graph guardrails on identical seeds, 280 pairs
per agent: co-control pass identical 0.850, harmful and collisions
zero under both, prevented 138 estimated against 128 true. H7 passes
for co-control. Decoupled pass identical 0.743, but estimated
guardrails miss 8 executed harmful actions that true-graph guardrails
prevent, collisions zero. Guardrails off: co-control pass 0.782,
harmful 110, collisions 66; decoupled pass 0.643, harmful 202,
collisions 162. Guardrails remain load-bearing.

Propulsion sweep 225 to 3600 mC/m, 2400 episodes: paired pass
difference +0.225 to +0.238 at every value, energy ratio mean
improving 0.889 to 0.663. H8 passes. Propulsion range remains an
unanchored sensitivity span in the manuscript, no single-value energy
claim. Static relay budget refusals 99516 across propulsion tier,
placement loop at high propulsion, count not comparable.

Death-mode sensitivity: targeted death paired pass difference +0.55
at severities 2 and 3, random death difference 0.00 at both, energy
ratio about 0.89. Reliability advantage is targeted-death specific;
random death is ceiling on pass and efficiency only. This bounds the
claim and must be stated.

Ablations, discriminating conditions, co-control ablated against
decoupled pass 0.650: no motion 0.417, no network 0.633, no evidence
0.900, no rollback 0.900, aggregation off 0.883, perfect localisation
0.900. Motion is load-bearing, network actions contribute, evidence
check and rollback do not improve pass in this subset. Rollback is
end-of-episode in this simulator, so no-rollback mainly saves rollback
propulsion energy. Aggregation off costs pass and energy ratio.
Oracle reference pass 0.883 on discriminating conditions against
co-control 0.875 on the same conditions in primary core, energy per
task similar. Oracle is a reference, not a proven upper bound.

Severity 2 singles, 1600 episodes: co-control pass 0.950 against
decoupled 0.881, paired +0.069, energy ratio 0.908.

### Cross-simulator sanity, downgraded

ARGoS and Webots are not installed and no apt package is available
on this VM. The binary named argos on PATH is an unrelated connector
CLI. Per protocol, downgraded to independent kinematic replay code
cross-check, not cross-simulator validation. Thirty scenarios, 10 per
scale, decoupled and co-control paired, seeds base 250000. Coverage
difference sign agreement 27/30. Simulator collisions zero for both
agents; replay with simultaneous linear interpolation between epoch
positions finds 28 collision substeps for decoupled and 0 for
co-control. Collision occurrence is therefore not preserved for
decoupled, because the epoch simulator moves robots sequentially
while replay interpolates simultaneously. Ordering, co-control no
worse, is preserved. H10 is downgraded, not passed as validation.
Network, energy and controller metrics are not cross-validated.

### Verdict against gates

Proceed standalone, narrowed. H1 to H8 pass as frozen, with legacy
controller reversal, scale absolute collapse, targeted-death
specificity, learned-policy collapse to joint macro-action, and
cross-simulator downgrade written into abstract and conclusion.
Kill criteria do not trigger: pass and efficiency both hold, motion
beats static relay placement, estimated guardrails introduce no
co-control harm on primary core and do not block useful moves,
propulsion sweep does not reverse, fixed-density scale retains
separation. No GitHub push until Mohammed approves branches.
