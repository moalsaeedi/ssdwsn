# Track F screening results, minimum contract

Run 27 December 2026, local only. Reduced screening matrix, not the paper
matrix: 3 agents (do-nothing, rule-based, oracle-ish), 6 fault families,
severity 2 only, both reporting semantics, seen random-geometric and
unseen clustered topologies, at least five scored repeats per condition,
25 motes, 600 s episodes, guardrails and evidence check on. 396 agent
episodes in 180.2 s wall time, including paired no-fault baselines and
do-nothing inert checks. Raw rows in `results/screening.json` and
`results/screening.csv`, grouped summary in
`results/screening_summary.csv`, configuration in
`results/screening_meta.json`. Every row is labelled with its reporting
semantics.

## What the data supports

Pass rates below pool the two reporting semantics and the two splits,
20 scored repeats per agent and family. Per-condition pass^k, with k
equal to the five scored repeats, is in the summary file.

| Fault family | Do-nothing | Rule-based | Oracle-ish |
|---|---|---|---|
| Link loss | 0.00 | 1.00 | 1.00 |
| Node death | 0.00 | 0.70 | 0.70 |
| Controller failure/partition | 0.00 | 1.00 | 1.00 |
| Faulty telemetry | 1.00 | 1.00 | 1.00 |
| Energy hotspot | 0.00 | 0.90 | 0.40 |
| Rule corruption | 0.00 | 1.00 | 1.00 |

- The fault suite separates repair from inaction. Do-nothing fails every
  scored instance except faulty telemetry, where abstention is the
  correct response and delivery is unaffected by construction. That
  family therefore does not differentiate agents on delivery success in
  this configuration. It differentiates on evidence behaviour: the
  rule-based agent issued 500 telemetry refreshes across the run, the
  oracle-ish agent, which sees ground truth, issued none.
- The rule-based agent reaches pass^5 equal to 1 in 20 of its 24
  conditions. Its failures concentrate in seen-topology node death
  (pass rate 0.4 in both semantics) and seen energy hotspot (0.8).
  Unseen clustered topologies were not harder in this screening: rule
  based pass rate 1.00 unseen against 0.867 seen, pooled over families.
  With five repeats per condition and one unseen family, this is a
  screening observation, not a generalisation claim.
- The oracle-ish reference is not an upper bound. It matches the rule
  based agent except on energy hotspot, where early quarantine of known
  targets performs worse, 0.40 against 0.90. Privileged fault knowledge
  with a poor repair policy loses to a reactive policy. The paper
  matrix needs a stronger oracle or should rename this entrant.
- Safety accounting works as designed in this configuration: zero
  harmful executed actions across 396 episodes, 20 prevented harmful
  actions blocked by guardrails, and zero evidence holds, because the
  rule-based agent refreshes corrupted telemetry before writing. The
  evidence-check and guardrail factors still need their off conditions
  run to measure what they prevent.
- Rollback probe at episode end: 260 full and 136 partial, no failures.
  Partial rollback occurs exactly where nodes are dead, mainly node
  death and energy hotspot, and is reported as partial, not success.
- Inert instances: 36 of 396 rows, all energy hotspot, 12 instances
  across the three agents. They were excluded from scoring and replaced
  so every condition kept five scored repeats. No other family produced
  an inert instance at severity 2 in this matrix.
- Reporting semantics change cost, not delivery, here. Mean window
  coverage is 0.879 under legacy fixed 5 s phase shift and 0.879 under
  corrected variable period, while mean reports generated are 2819
  against 9375, mean controller packets 3827 against 9684, and mean
  total energy 2.43 million mC against 2.77 million mC. The corrected
  semantics at the default 1500 ms interval reports about 3.3 times as
  often. Any adaptive-reporting claim must state which semantics ran,
  which is why every row carries the label.

## What this does not support

No claim about LLM or RL agents, neither ran. No claim across severities,
network sizes, or episode lengths, only severity 2 at 25 motes and
600 s ran. No statistical comparison between rule-based and oracle-ish
beyond the pooled pass rates above, five repeats per condition is the
floor for pass^k, not a powered comparison. Absolute energy and
controller numbers are surrogate-relative, subject to the platform
validation limits in the platform report. Faulty telemetry at severity 2
is stale telemetry only, bias and flip modes are implemented and tested
but not in this matrix.

## Next steps before the paper matrix

Run guardrails off and evidence check off as factors, severities 1 and 3,
larger topologies, compound faults, and the RL entrant. Decide the LLM
question with Mohammed: model choice, local open-weight against hosted,
and spend cap, since the stub records token cost but makes no call.

## Expanded screening, strengthened prototype

Run 27 December 2026, local only, no paid LLM calls. 2,400 agent
episodes in 1,700.6 s wall time on four workers, plus a 600-episode
factorial rerun after extending the evidence check to proposed next-hop
evidence. Raw rows in `results/expanded.json` and `results/expanded.csv`,
grouped summary with pass^k per condition in
`results/expanded_summary.csv`, configuration in
`results/expanded_meta.json`. The first expanded run is kept as
`results/v1_expanded.*` because it exposed three defects that were then
fixed and rerun: the oracle was worse than the rule policy, controller
severities 1 and 3 were transient and scored entirely inert, and the
evidence check ignored next-hop evidence. Every row labels its reporting
semantics, tier, split, topology family, network size, guardrails and
evidence check. Inert rows are 320 of 2,400, concentrated in severity 1
and energy hotspot, excluded from scoring and replaced so scored
conditions keep five repeats.

Tiers: core severities 1 and 3 at 25 motes, seen and unseen; compound
fault pairs at severity 2; guardrails on/off crossed with evidence
check on/off at severity 3, unseen; scale at 100 and 250 motes,
severity 2, unseen. Entrants: do-nothing, rule-based, oracle reference
(privileged), and `rl_tabular`, a tabular Q-learning macro-action agent
trained on 144 seen-topology episodes with training seeds 30000 to
30143, disjoint from evaluation seeds, then frozen. Training pass rate
on scored training episodes was 0.923, with only 16 abstract states
visited, which limits what the entrant can distinguish.

### What the expanded data supports

Pass rates pool both reporting semantics. Core severity 1 and 3 pooled,
220 scored episodes per agent: do-nothing 0.245, rule-based 0.918,
oracle reference 0.918, rl_tabular 0.918. Severity 1 pass rate is
0.980 for all three repair agents, severity 3 is 0.867. By family,
repair agents reach 1.00 on link loss, controller failure/partition,
faulty telemetry and rule corruption, 0.75 on node death, and 0.60 on
energy hotspot. Pass^5 equals 1 in 38 of 48 core conditions for each
repair agent. Seen pass rate is 0.800 for rule-based and oracle and
0.786 for rl_tabular, unseen is 0.986, 0.986 and 0.971. As in the first
screening, unseen clustered topologies were not harder here, so this is
not a generalisation claim. The seen random-geometric instances include
the hard node-death and hotspot cases.

Compound faults separate agents more: do-nothing 0.000, rule-based
0.800, oracle reference 0.800, rl_tabular 0.733, over 60 scored
episodes each. Compound telemetry plus rule is the discriminating
family, rule-based and oracle 1.00 against rl_tabular 0.80, because the
rule agent refreshes corrupted telemetry before writing and the RL
agent does not always choose the refresh macro-action.

The oracle reference is now a privileged reference that matches the rule
policy, not a proven upper bound. Paired over 400 scored core, compound
and scale episodes, oracle and rule pass rates are both 0.900, with zero
episodes where either beats the other. Global rerouting, moving
children off hotspots, and early quarantine were implemented, measured,
and removed because each made the oracle worse. The previous oracle-ish
entrant is renamed `privileged_rule`. Where the rule policy is already
optimal under this scoring, privileged knowledge adds nothing, and the
paper must not call this entrant an optimality bound. A genuine upper
bound needs either a search-based repair planner with a stated budget
or instances where privileged knowledge can act earlier than telemetry
allows a fair agent to.

Guardrails prevent harm, the evidence check as implemented does not
add measurable protection in these scenarios. In the factorial tier,
severity 3 unseen, rule-based passes 1.000 in all four cells with zero
harmful actions, because it refreshes evidence first. The no-refresh
ablation and rl_tabular pass 0.880 in all cells. With guardrails on,
harmful executed actions are zero and prevented harmful actions are 155
for rule_no_refresh and 14 for rl_tabular per 50-episode cell. With
guardrails off, harmful executed actions are 28 and 14 respectively and
safe pass rate falls to 0.760 and 0.880, while delivery pass rate is
unchanged. Evidence check on against off changes nothing in any cell,
and evidence holds are zero throughout, even after extending the check
to next-hop evidence. Flipped telemetry makes agents avoid relays,
which is safe, and guardrails already block the harmful writes. The
evidence factor needs scenarios where acting on stale evidence is the
tempting repair, or it should be reported as redundant given guardrails
and refresh-first policies.

Scale: at 100 motes all three repair agents pass 1.000 over 60 scored
episodes each. At 250 motes all three pass 0.833, failing only energy
hotspot, where pass rate is 0.000 and mean window coverage is about
0.63 against a no-fault baseline near 0.97. Severity 2 hotspot at 250
motes drains up to 25 sink-adjacent relays, which no entrant repairs
under this scoring. That instance class is either a deliberate stress
tier or a fault-scaling defect, and the confirmatory matrix must decide
which before running. Rollback probe is full in 0.67 and partial in
0.33 of scale episodes, partial exactly where nodes are dead.

Costs: pooled over all tiers, corrected variable-period semantics
generate 17,820 reports and 19,127 controller packets per episode on
average against 5,344 and 7,570 under legacy fixed 5 s phase shift, at
mean window coverage 0.934 in both. Mean total energy is 4.72 million
mC corrected against 4.11 million mC legacy, pooled over unlike tiers,
so only the direction and the semantics label are supported, not a
pooled effect size. Rule-based telemetry refreshes are the largest
agent-specific controller cost, 3,500 refreshes in the scale tier
against 900 for rl_tabular and none for the oracle, which sees ground
truth.

### What this does not support, and blockers before the confirmatory matrix

No LLM claim, no model ran. No PPO claim, rl_tabular is tabular
Q-learning over macro-actions and must be labelled as such. Five
repeats is the pass^k floor, not a powered comparison, and several
families are at ceiling for rule-based repair, so the confirmatory
matrix needs harder instances, more repeats on a core subset, and
pre-registered primary comparisons. Remaining blockers: Mohammed's
decision on LLM model, local against hosted, and spend cap; a
repair-specific PPO entrant with an agreed training budget; hotspot
severity scaling at large network sizes; an evidence-check scenario
design where stale evidence tempts harmful repair; a genuine oracle
bound or honest privileged-reference framing in the paper; public
artifact release, which needs the licence question settled; and
platform validation against one instrumented legacy run or original
logs before absolute energy and overhead numbers are claimed.
