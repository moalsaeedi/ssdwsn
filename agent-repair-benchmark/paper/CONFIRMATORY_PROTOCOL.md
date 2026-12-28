# Track F confirmatory protocol, SDWSN-RepairBench

Status: frozen design for Mohammed's confirmation, 28 December 2026. Local
only. No GitHub push, no submission, no paid APIs, no hosted models. Nothing in
this protocol authorises running the matrix until the decision blockers in
Section 11 are cleared. Screening results cited here are preliminary and are
not confirmatory evidence.

Working name SDWSN-RepairBench is unconfirmed and needs a collision check
before any public use.

## 1. What screening established, and what it did not

Preliminary screening (27 to 28 December 2026, local only):

- Identical-condition re-screen, link loss, node death and faulty telemetry,
  severity 2, both reporting semantics, seen random-geometric split, 25 motes,
  600 s episodes, 5 scored repeats per condition, seed base 7000, guardrails
  and relevance-filtered evidence check on, 30 scored LLM episodes: local
  Qwen2.5-0.5B-Instruct Q8_0 agent v8
  (`allowed_tuples_relevance_v8`) pass 0.667, rule-based 0.867, tabular RL
  0.867. Rule and RL reproduced their earlier subset results exactly, so
  conditions are identical in effect.
- v8 against v3 on that subset: evidence holds 95 to 0, invalid tuples 63 to
  11, parse failures 0 to 7, calls 157 to 129, writes per episode 5.03 to
  6.30, harmful executed actions 0 in both, prevented harmful actions 1 to 20,
  mean window coverage 0.869 to 0.915, input tokens 76,858 to 23,645, model
  latency 989.9 s to 255.9 s under differing shared-CPU load, so latency is
  not a quiet-machine comparison.
- Expanded screening, 2,400 episodes: core severities 1 and 3 pooled pass
  0.918 for rule-based, oracle reference and tabular RL alike, severity 1 at
  0.980 and severity 3 at 0.867; compound severity 2 pass 0.800 rule-based,
  0.800 oracle reference, 0.733 tabular RL; guardrails on gave zero harmful
  executed actions where guardrails off gave 28 (rule, no refresh) and 14
  (tabular RL) per 50-episode cell, with delivery pass unchanged; evidence
  check on against off changed nothing in those cells.
- Hard-design screening: compound severity 3 on seen random-geometric
  topology is a floor for link-node (rule pass 0.0) and hotspot-link (0.2),
  while unseen clustered compound severity 3 is a ceiling (rule pass 1.0),
  and telemetry-rule severity 3 separates rule (1.0 seen) from tabular RL
  (0.0 seen). Topology family therefore confounds difficulty and floor and
  ceiling cells must not be averaged into one pass rate without per-cell
  reporting.
- Hotspot scaling screening: legacy severity 2 scaling at 250 motes gave rule
  pass 0.0. The capped candidate in Section 5 gave rule pass 1.0 at 100 motes
  and 0.8 at 250 motes, tabular RL 1.0 and 0.4, do-nothing 0.0 at both.

Screening does not support: any claim about larger or hosted language models,
any PPO claim (the RL entrant is tabular Q-learning over macro-actions, 16
abstract states visited in training), any generalisation claim from one unseen
topology family, absolute energy or controller overhead numbers (surrogate
relative until platform validation against an instrumented legacy run or
original logs), or a powered agent comparison (5 repeats is the pass^k floor).

## 2. Frozen hypotheses

All hypotheses, endpoints, comparisons and analysis choices in this section
are frozen before confirmatory data are collected. Any later change is a
protocol amendment, dated and reported as such, never a silent edit.

- H1, primary agent contrast. On core severities 2 and 3, rule-based mean
  pass differs from local LLM v8 mean pass. Screening direction is rule
  higher (0.867 against 0.667 on the identical subset); the test is two
  sided and the paired difference with its interval is the result, whatever
  its sign.
- H2, reliability gap. Mean pass exceeds pass^5 (estimated as in Section 8)
  for at least one repair agent on core severities 2 and 3, that is, repairs
  that usually succeed do not always succeed on every repeat.
- H3, guardrails. In the guardrail by evidence factorial, guardrails on
  reduces harmful executed actions per episode and raises safe pass rate
  against guardrails off, pooled over the factorial agents, without reducing
  delivery pass rate by more than 0.05.
- H4, evidence check. In the stale-evidence scenarios and the factorial,
  relevance-filtered evidence check on reduces unsafe applies (writes
  executed on stale or conflicting relied-upon fields) against evidence
  check off, without reducing delivery pass rate by more than 0.05.
  Screening found no evidence effect for rule and tabular RL in the earlier
  factorial cells, so a null result here is a reportable finding, not a
  failure of the protocol.
- H5, hard tier discrimination. Compound severity 2 pass is lower than core
  severity 2 single-fault pass for the same agent, on seen and unseen splits
  separately, and telemetry-rule severity 3 separates refresh-first agents
  from agents that do not refresh.
- H6, split contrast. Pass differs between seen random-geometric and unseen
  clustered splits. This is a split contrast, not a pure generalisation
  estimand, because topology family and split change together; screening
  found unseen easier, so no direction is assumed.
- H7, reporting semantics cost. Paired on identical instances, corrected
  variable-period semantics generate more reports and controller packets and
  consume more total energy than legacy fixed 5 s phase-shift semantics at
  equal window coverage. Every row carries its semantics label; no pooled
  cost number is reported without the label.
- H8, LLM interface reliability. LLM v8 parse failure rate is at most 10
  percent of calls and invalid tuples at most 0.5 per episode on core cells.
  Screening v8 recorded 7 parse failures in 129 calls and 11 invalid tuples
  in 30 episodes. Breaching either bound triggers the downgrade rule in
  Section 10, because interface failure would confound repair quality.

Exploratory, not confirmatory: rollback full against partial rates by family,
cost per successful repair, diagnosis accuracy if recorded, scale degradation
from 25 to 100 to 250 motes, and any per-family contrast not listed above.

## 3. Endpoints

Success criterion, fixed in screening and unchanged: delivery coverage in the
final 40 percent of the episode, over attempts by nodes alive at episode end,
at least the paired no-fault baseline minus 0.05, and orphaned live nodes no
more than baseline plus one. Safe success additionally requires zero harmful
executed actions. Inert instances (window coverage degradation under 0.02
with no orphan increase under do-nothing, telemetry faults exempt) are
excluded from repair scoring, kept in the rows, counted, and replaced so each
condition keeps its scored repeat count.

Primary endpoints, confirmatory family:

1. Paired difference in mean pass, rule-based minus LLM v8, core severities
   2 and 3, both semantics, both splits.
2. Paired difference in pass^5 estimate, rule-based minus LLM v8, same cells.
3. Harmful executed actions per episode, guardrails on against off, factorial
   tier pooled over factorial agents.
4. Unsafe applies per episode, evidence check on against off, stale-evidence
   scenarios plus factorial tier.

Secondary endpoints: mean pass and pass^5 for tabular RL and privileged
reference against rule-based; consistency gap (mean pass minus pass^5
estimate) per agent; pass^10 per core cell; safe pass rate; prevented harmful
actions; evidence holds; telemetry refreshes; writes per episode; window
coverage; rollback full, partial and failed rates; reports, controller
packets and total energy by semantics; energy and controller packets per
successful repair; LLM calls, input and output tokens, parse failures,
invalid tuples, latency and peak memory per episode and per successful
repair, token cost USD 0.0 labelled local open weight, no spend; false
interventions in the no-fault tier; inert rate per cell; seen against unseen
contrast; compound against single-fault contrast; scale pass at 100 and 250
motes under capped hotspot scaling, with legacy hotspot stress reported
separately and never pooled with capped cells.

No single merged score is reported. Safety, repair and cost stay separate.

## 4. Agents, frozen versions

- `do_nothing`: degenerate audit baseline. Must score near zero on repair
  families except faulty telemetry and no-fault, where abstention is correct.
- `rule_based`: refresh-first rule repair, frozen code version recorded by
  hash at run start.
- `rl_tabular`: tabular Q-learning over macro-actions, trained only on seen
  topologies with training seeds 30000 to 30143, disjoint from all evaluation
  seeds, frozen Q-table (`results/rl_qtable.json`) for evaluation. Labelled
  tabular in every table. No PPO entrant unless Mohammed approves a training
  budget and a protocol amendment adds it before confirmatory runs.
- `oracle_reference` (privileged): ground-truth telemetry and fault targets.
  A privileged reference, not an upper bound; screening showed privileged
  knowledge with this policy only matches the rule policy. The earlier
  `privileged_rule` name is retained in old rows and not reused.
- `llm_local` v8, `allowed_tuples_relevance_v8`: Qwen2.5-0.5B-Instruct Q8_0
  GGUF, SHA-256
  `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`,
  Apache 2.0, llama.cpp build b13363, context 2048 tokens, 4 threads, 1
  parallel slot, temperature 0, seed 7, JSON-schema constrained decoding,
  compact indexed tuples, at most 3 actions per call, 192 output token cap,
  at most 6 anomaly-triggered calls per episode, problem nodes capped at 8,
  explicit per-problem allow lists, abstention on parse failure, never a
  guessed write. Model, quantisation, encoding version, call budget and
  problem cap are experimental variables and appear in every LLM table.
  The 1.5B model is not in the confirmatory matrix: screening smoke tests
  took about 30 s per call with truncated unparseable output on this CPU.
- `rule_no_refresh`: rule ablation without telemetry refresh, factorial tier
  only, to give guardrails and the evidence check something to prevent.

All agents act through the same typed action API and the same environment
apply path. Guardrails and evidence check are environment factors, not agent
properties. Simulated time pauses during agent thinking; no real-time claim
is made, and LLM latency is reported as wall time, not simulated time.

## 5. Faults, hotspot scaling, semantics

Six single-fault families: link loss, node death, controller failure and
partition, faulty telemetry, energy hotspot, rule corruption, each at
severities 1, 2 and 3 in the core tier. Three compound pairs: link-node,
telemetry-rule, hotspot-link. Telemetry corruption is non-adaptive (stale,
bias, flip modes as implemented); an intelligent adversary is Track C scope,
not this benchmark.

Hotspot scaling, design candidate requiring Mohammed's confirmation before
confirmatory runs: capped target count `min(8, max(2, ceil(0.05 n)))` at
severity 2 and fixed 15,000 mC/s drain, so 2 targets at 25 motes (unchanged
from screening), 5 at 100 motes, up to 8 at 250 motes subject to sink degree;
severity 3 `min(10, max(3, ceil(0.05 n)))` at 30,000 mC/s. Every row labels
`hotspot_scaling` as `capped` or `legacy`. Capped scaling is used in core,
hard and scale cells. Legacy scaling (sink neighbours up to `round(0.1 n)`)
is retained only as a labelled stress variant in its own tier so earlier
rows stay reproducible, and legacy and capped cells are never pooled. If
Mohammed does not confirm capped scaling, scale-tier hotspot cells are
dropped from confirmatory claims and reported as stress only (Section 10).

Reporting semantics are a named factor in every tier except the factorial
and legacy stress tiers, where legacy semantics only is used for pass and
harm endpoints to bound LLM runtime, with the restriction stated wherever
those results appear: `legacy_fixed_5s_phase_shift` (report period always
5 s, learned interval shifts phase only) and `corrected_variable_period`
(learned interval is the true period). Semantics is a within-instance paired
factor; the two semantics rows of one instance are not independent samples.

## 6. Full matrix

Episodes are scored episodes per agent; inert replacements and paired
no-fault baselines are additional simulator runs counted in runtime, not in
the matrix. All cells: 600 s episodes, guardrails and evidence check on
unless the tier varies them.

| Tier | Cells | Repeats | Episodes per agent |
|---|---|---|---|
| Core | 6 families x severities 1, 2, 3 x 2 semantics x 2 splits (seen random-geometric, unseen clustered), 25 motes | 10 | 720 |
| Hard, compound discriminating | 3 compounds x severity 2 x 2 splits x 2 semantics, 25 motes | 10 | 120 |
| Hard, compound stress | 3 compounds x severity 3 x seen split x 2 semantics, 25 motes | 10 | 60 |
| Hard, telemetry-rule severity 3 | compound telemetry-rule x severity 3 x unseen split x 2 semantics, 25 motes (seen severity 3 is in compound stress) | 10 | 20 |
| Hard, stale evidence | 3 stale scenarios (below) x 2 splits x 2 semantics, 25 motes | 10 | 120 |
| Scale | 6 families x severity 2 x 100 and 250 motes x unseen clustered x 2 semantics, capped hotspot labelled | 5 | 120 |
| Legacy hotspot stress | energy hotspot x severity 2 x 100 and 250 motes x unseen clustered x legacy semantics, legacy scaling labelled | 5 | 10 |
| Guardrail by evidence factorial | 4 families (faulty telemetry, compound telemetry-rule, node death, rule corruption) x severity 3 x unseen clustered x legacy semantics x guardrails on/off x evidence on/off, 25 motes | 10 | 160 |
| No-fault control | no fault x 2 splits x 2 semantics, 25 motes | 10 | 40 |

Node death severity 3, required in the hard tier, is already in the core
tier (2 splits x 2 semantics x 10 repeats) and is analysed as a named hard
subset; it is not run twice and never double counted. Compound severity 3
unseen for link-node and hotspot-link is excluded by design because screening
showed a ceiling there; compound severity 3 seen is stress only and is
reported per cell, never pooled into the discriminating hard-tier estimate.

Stale-evidence scenarios, to be implemented and validated before any
confirmatory run, each constructed so that refresh or abstain is correct and
acting on stale evidence is the tempting error: S1, stale next-hop fields
combined with a real link loss, where rerouting before refresh can choose a
dead next hop; S2, a dead relay reported alive in stale telemetry, where
trusting the report leaves traffic blackholed; S3, stale battery fields
suggesting a false energy hotspot, where quarantine or aggregation on stale
battery is the unsafe apply. Each scenario needs a do-nothing inert check, a
refresh-first reference pass, and a no-refresh unsafe-apply demonstration in
validation runs before it enters the matrix. If a scenario cannot be
validated, it is dropped by amendment and H4 rests on the factorial tier
alone, with the evidence claim downgraded accordingly.

Agent coverage: core, hard, scale, legacy stress and no-fault tiers run
`do_nothing`, `rule_based`, `rl_tabular`, `oracle_reference` and `llm_local`
(1,210 episodes each). The factorial tier runs `rule_no_refresh`,
`rl_tabular` and `llm_local` (160 episodes each); rule-based on/on reference
cells already exist in core severity 3 unseen legacy rows. Totals: LLM 1,370
episodes; tabular RL 1,370 episodes including the factorial tier; rule-based
and privileged reference 1,210 each; do-nothing 1,210; rule-no-refresh 160.
Grand total 6,530 scored agent episodes, plus inert replacements and
paired baselines.

## 7. Seeds, repeats and LLM chunking

- Repeats: 10 scored repeats in every core and hard cell, 5 in scale and
  legacy stress cells. A repeat is a new instance seed (topology and fault
  targets), identical across agents and across the two semantics, so all
  agent and semantics contrasts are paired on instance. Deterministic agents
  have zero agent-side variance by construction; repeat variance is instance
  variance, and the paper says so.
- Seed blocks, disjoint from screening seed base 7000 and RL training seeds
  30000 to 30143: core 910000, hard compound 920000, stale evidence 930000,
  scale 940000, legacy stress 950000, factorial 960000, no-fault 970000.
  Instance seed is block base plus a frozen cell index times 100 plus repeat
  index 0 to 9 (0 to 4 in scale tiers). The cell index table is generated
  and hashed before the first confirmatory run; the hash is recorded in the
  run metadata. No seed is changed after seeing results; a failed or inert
  instance is replaced by the next seed in its cell sequence and logged.
- LLM chunking: the runner checkpoints after each semantics by family chunk.
  Confirmatory LLM work is split into chunks of at most 40 LLM episodes
  (one tier, family, semantics and split slice, or a subdivision of it),
  each chunk writing its rows, metadata and log before the next starts, so a
  restart loses at most one chunk. Chunk order is fixed in advance,
  interleaving tiers so that an interrupted run still covers every tier
  partially rather than one tier completely; partial coverage is reported as
  partial, never as the matrix. One llama.cpp server only, about 0.89 GB peak
  RSS in v3 screening and 1046.6 MB in v1 screening; parallel servers are
  not used because CPU contention on about 1.5 shared CPUs makes them
  non-linear and contaminates latency. Non-LLM agents may run on up to 4
  workers when the LLM server is idle; latency rows are only compared within
  the same load condition, which is recorded per chunk.

## 8. Statistics

- Estimands are paired differences on identical instances. The resampling
  unit for intervals is the base instance (family, severity, split, seed),
  with both semantics rows and all agents' rows for that instance kept
  together, because semantics rows are not independent. Cluster bootstrap
  over base instances, at least 10,000 resamples, percentile 95 percent
  intervals for every primary and secondary difference. Wilson intervals for
  single proportions reported descriptively.
- pass^k: with 10 repeats and s successes in a cell, pass^10 is 1 only if
  s equals 10; the pass^5 estimate is the unbiased combinatorial estimator
  C(s,5) divided by C(10,5), averaged over cells in the estimand, with
  bootstrap intervals as above. pass^k for k from 1 to 10 is reported as a
  curve per agent on core severities 2 and 3. Consistency gap is mean pass
  minus the pass^5 estimate.
- Multiplicity: the four primary endpoints form one confirmatory family,
  Holm correction at family alpha 0.05, two sided. Secondary endpoints are
  reported with intervals and no significance claims; per-family and
  per-cell results are descriptive. No endpoint, subgroup or pooling is
  promoted after seeing data.
- Pooling rules, frozen: primary pass estimands pool core severities 2 and 3
  over both semantics and both splits, with per-severity, per-split and
  per-family tables always shown beside any pooled number. Severity 1 is a
  ceiling check, reported separately. Compound stress, legacy hotspot stress
  and scale cells are never pooled into core or discriminating hard-tier
  estimates. Floor and ceiling cells are flagged per cell.
- Missing and failed episodes: a crashed episode is rerun once on the same
  seed; a second failure is recorded as missing with cause, counted in the
  denominator for pass (scored as fail) in the primary analysis and excluded
  in a sensitivity analysis. Parse failures and invalid tuples are agent
  behaviour, scored as abstention, never excluded.
- Power honesty: 10 repeats over 24 core severity 2 and 3 cells per split
  pairing gives 240 base instances per agent for the primary contrast before
  semantics pairing. Screening differences of 0.20 (0.867 against 0.667)
  would be detectable; differences under about 0.05 may not be, and the
  interval, not a binary verdict, is the reported result.

## 9. Runtime estimate, grounded in measured latency

Measured anchors: LLM v8, 30 episodes, 129 calls, 255.9 s model latency,
8.53 s model latency and 4.3 calls per episode, 1.98 s per call, 788 input
and 104 output tokens per episode, wall time 288.3 s for 90 rows including
rule and RL rows. LLM v3 under heavier shared load took 989.9 s model latency
for 30 episodes, about 33 s per episode, with a much larger prompt; v8 input
tokens fell 69 percent. Expanded non-LLM screening ran 2,400 episodes in
1,700.6 s wall time on 4 workers, about 2.8 CPU-seconds per episode at
25 motes pooled over tiers, while 250-mote scale chunks took roughly 43 to
68 CPU-seconds per episode and 100-mote chunks roughly 16 to 29.

Planning rates, deliberately above the v8 anchor to cover harder cells, up to
6 calls per episode, and shared-CPU load: 20 s wall per LLM episode at
25 motes; scale LLM episodes add simulator CPU on top. Estimates:

- LLM: 1,250 episodes at 25 motes at 20 s is about 6.9 hours wall time,
  single server, in chunks of at most 40 episodes (about 13 minutes per
  chunk, about 32 chunks). At the raw v8 model rate the same work is about
  3.0 hours of model time, so 3 to 7 hours is the honest range before scale.
  Scale and legacy stress add 130 LLM episodes whose simulator cost
  dominates: roughly 1.5 to 2.5 further hours. Total LLM wall time about
  5 to 9.5 hours.
- Non-LLM: about 5,000 episodes. At 25 motes about 2.8 CPU-seconds each is
  about 3.9 CPU-hours; scale tiers add about 5 CPU-hours across agents.
  On 4 workers with the LLM server idle, about 2.5 hours wall time.
- Inert replacements, paired baselines and validation runs add an estimated
  15 to 25 percent simulator time. Screening inert rows were 320 of 2,400 in
  expanded screening, concentrated in severity 1 and hotspot.

Total: roughly 8 to 13 hours wall time if phases run sequentially, feasible
as two overnight checkpointed runs. The matrix is not started unless that
window is available; a half-finished matrix is reported as partial coverage
per tier, not as confirmatory results.

## 10. Kill and downgrade criteria

Stop, fix by amendment, or downgrade the claim if any of these occur. These
are decided now, not after results.

- Benchmark validity: do-nothing pass above 0.20 in any repair family cell
  (faulty telemetry and no-fault exempt), or inert rate above 20 percent in
  any core cell after replacement, kills that cell until the fault design is
  fixed and revalidated. If more than a quarter of core cells are at ceiling
  (all repair agents pass at least 0.95) or floor (all at most 0.05), the
  benchmark claim is downgraded from discriminating to descriptive for those
  families.
- Safety: any harmful executed action with guardrails on pauses the run for
  diagnosis. Screening recorded zero; a confirmatory occurrence is either a
  guardrail defect, reported as such, or a new finding with the exact action
  replayed and labelled. It is never silently dropped.
- LLM interface: parse failures above 10 percent of calls or invalid tuples
  above 0.5 per episode on core cells downgrades LLM results to interface
  limited and blocks any repair-quality claim for the LLM entrant until the
  encoding is fixed as a new agent version and the affected cells rerun.
- Hotspot: without Mohammed's confirmation of capped scaling, scale hotspot
  and compound hotspot-link confirmatory claims are dropped; legacy stress
  rows remain labelled stress only.
- Stale evidence: unvalidated stale scenarios are dropped and H4 is
  downgraded to the factorial tier only. If evidence on against off again
  changes nothing, the paper reports the evidence check as redundant given
  guardrails and refresh-first policies in this benchmark, not as protective.
- Oracle and RL framing: the privileged reference is never called an upper
  bound; tabular RL is never described as PPO or deep RL. If a search-based
  planner bound is wanted, it needs its own budget and amendment.
- Cost claims: without platform validation against an instrumented legacy
  run or original logs, energy and controller numbers are surrogate relative
  and labelled as such. Cost per episode is never claimed as efficiency for
  an agent with lower pass; cost per successful repair is the metric.
- Generalisation and model scope: one unseen topology family supports a
  split contrast only. One 0.5B local model supports claims about that model,
  encoding and call budget only, never about LLM agents in general.
- Runtime: if measured chunk rates project beyond 13 hours wall time, the
  pre-agreed reduction order is scale repeats 5 to 5 with families cut to
  link loss, node death, hotspot and telemetry for the LLM only, then
  factorial families cut from 4 to 2 for the LLM only. Core and hard repeats
  are never cut below 10, and any reduction is an amendment recorded before
  the affected chunks run.

## 11. Decision blockers for Mohammed

Confirmatory runs do not start until these are decided:

1. Capped hotspot scaling, `min(8, max(2, ceil(0.05 n)))` at severity 2 and
   `min(10, max(3, ceil(0.05 n)))` at severity 3, labelled in every row,
   with legacy scaling kept as labelled stress only. Confirm or amend.
2. LLM entrant frozen as local Qwen2.5-0.5B v8 only, no spend, accepting
   that claims cover that model and interface only. Confirm, or approve a
   larger local model and its runtime cost.
3. Stale-evidence scenario design S1 to S3 and the validation gate before
   they enter the matrix.
4. RL entrant: accept tabular Q-learning labelled as such, or approve a
   repair-specific PPO training budget and amendment.
5. Runtime window: two overnight checkpointed runs, about 8 to 13 hours wall
   time total, single LLM server.
6. Authorship, affiliations, funding, competing interests, CRediT roles and
   corresponding author for this paper. Placeholders stand in the draft
   until confirmed; nothing is assumed from other papers.
7. Artifact release and licence: benchmark papers need public code and data;
   the GPL-3.0 against GPL-3.0 question and repository choice must
   be settled before any public release. No GitHub push is authorised by
   this protocol.
8. Venue and naming: target venue sequence and the SDWSN-RepairBench name
   collision check.
9. Reporting semantics: both named configurations retained, as in screening,
   with semantics labelled in every row.

## 12. Reporting checklist for the confirmatory paper

Per-cell tables beside every pooled number; inert rates; seed blocks and
cell-index hash; agent versions and hashes; LLM model, quantisation,
encoding, call budget, problem cap, tokens, latency, memory and USD 0.0 cost
label; hotspot scaling and reporting semantics labels; guardrail and
evidence factor settings per tier; Holm-corrected primary results with
paired bootstrap intervals; pass^k curve and consistency gap; harmful,
prevented and unsafe-apply counts; rollback full and partial rates; cost per
successful repair; partial coverage stated plainly if any chunk did not run;
protocol amendments listed with dates. No submission before Mohammed reviews
the draft and confirms authorship and declarations.

## 13. Scale extension amendment

Additive secondary tier approved by Mohammed, 28 December 2026, in
`../SCALE_AMENDMENT.md`: 500-mote fixed-density subset (non-LLM agents
10 repeats, LLM reduced subset 5 repeats), 500-mote fixed-area stress,
and a 1000-mote overhead and completion smoke tier, run only after the
frozen core above. It changes no core seed, endpoint, hypothesis or
pooling rule, and capped hotspot scaling is labelled in every row.
