# Track F local open-weight LLM agent: screening results

Date: 2026-12-27. Constraint from Mohammed: local open-weight only, no spend, no hosted API. Token cost is therefore recorded as USD 0.0, with actual token counts, latency and memory reported instead.

## Model choice

Candidates checked from primary model-card and licence sources:

| Model | Licence | Context | Quantised size | Tool or structured output | Verdict |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | Apache 2.0 | 32,768 | Q8_0, 645 MB | Instruction and JSON output, JSON-schema constrained decoding in llama.cpp | Chosen for screening, fits memory safely |
| Qwen2.5-1.5B-Instruct | Apache 2.0 | 32,768 | Q4_K_M, 1.1 GB | Instruction, structured JSON and tool use reported | Downloaded and smoke tested, too slow and verbose on this CPU for the screening matrix |
| Llama 3.2 1B Instruct | Llama 3.2 Community License, gated weights, display and large-company conditions | 128K | Q4_K_M about 0.8 GB | Tool calling supported | Rejected, licence less clean for a public artifact |
| Gemma 3 1B IT | Gemma Terms of Use, gated, pass-through restrictions | 32,768 | Q4_K_M about 0.81 GB | Tool-calling suitability less clear | Rejected, licence and tool fit weaker than Qwen |

## Runtime and provenance

- Runtime: llama.cpp build b13363, commit 3f380df20, installed only under `~/workspace/research/ssdwsn-program/tools/llama.cpp/`. Archive `llama-b13363-bin-ubuntu-x64.tar.gz`, SHA-256 `8fcd818fd4e761401b829234b565a953170a1b86c60502d1137f9d8087644c74`.
- Screening model: `qwen2.5-0.5b-instruct-q8_0.gguf`, 645 MB, SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`, source `https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf`, Apache 2.0, Q8_0 quantisation.
- Alternative model kept on disk: `qwen2.5-1.5b-instruct-q4_k_m.gguf`, 1,117,320,736 bytes, SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`, Apache 2.0, Q4_K_M.
- Server settings for screening: context 2048 tokens, 4 threads, 1 parallel slot, temperature 0, seed 7, JSON-schema constrained decoding, maximum 160 output tokens and at most 6 actions per call.

## Agent design

Code: `repairbench/llm_agent.py`, agent name `llm_local`, runner `run_llm_screening.py`.

- Anomaly-triggered and call-budgeted, not called every control epoch. It abstains without a model call when no problem nodes are present, when the problem signature is unchanged, or when the call budget is exhausted. Screening budget was 2 calls per episode. This is an experimental variable and must be labelled in any paper table.
- Prompt contains only problem nodes, capped at 8, ranked by invalid next hop, then bad evidence, then lowest battery, each with grounded candidate next hops. It does not see full network state.
- Actions use the same typed API and the same `RepairEnvironment.apply` path as rule-based and RL agents, so guardrails and evidence check apply as environment factors. Screening ran with both guardrails and evidence check on. A guardrails-off or evidence-off LLM factorial was not run in this screening.
- Parse or validation failure means abstention. The agent never guesses a write.
- Usage recorded per episode from actual server usage fields: input tokens, output tokens, latency, parse failures, server peak RSS, token cost USD 0.0, cost status `local_open_weight_no_spend`.

## Smoke tests

Machine: 4 CPUs visible, about 1.5 shared CPUs in practice, 7.8 GB RAM, no GPU. Early smoke tests under parallel wave 2 load were far slower, including 0.5 tokens per second generation for the 1.5B model, so latency figures below are for the quieter machine and still include shared-CPU effects.

- Qwen2.5-0.5B Q8_0: startup 8.1 to 10.2 s, RSS about 742 MB at startup and 775 to 780 MB after calls. Two identical repair prompts: 12.6 s and 9.5 s, 262 input tokens, 93 output tokens each. A one-node prompt after restart: 10.8 s, 189 input tokens, 47 output tokens.
- Qwen2.5-1.5B Q4_K_M: startup 22.6 s, RSS 1608 MB. Two identical prompts: 36.3 s and 30.0 s, both truncated at the 192-token cap with unparseable JSON. Not viable for the screening matrix on this CPU without a much more compact action encoding.

## Screening matrix

Run 2026-12-27, wall time 1259.8 s for 120 rows. An earlier attempt was interrupted by a VM restart after about 9 minutes and produced no rows, so it was rerun from scratch with the call budget reduced from 4 to 2.

- Agents: `llm_local`, `rule_based`, `rl_tabular` on identical conditions.
- Fault families: link loss, node death, faulty telemetry, rule corruption. Severity 2 only.
- Both reporting semantics: `legacy_fixed_5s_phase_shift` and `corrected_variable_period`, labelled in every row.
- Seen split only, random geometric topology, 25 motes, 600 s episodes, 5 scored repeats per condition, seed base 7000, guardrails and evidence check on.
- Outputs: `results/llm_screening.json`, `results/llm_screening.csv`, `results/llm_screening_summary.csv`, `results/llm_screening_meta.json`, `results/llm_screening.log`.

## Results

Pooled over 40 scored episodes per agent:

| Agent | Pass | Safe pass | Harmful executed | Prevented harmful |
|---|---|---|---|---|
| llm_local | 0.55 | 0.55 | 0 | 10 |
| rule_based | 0.90 | 0.90 | 0 | 8 |
| rl_tabular | 0.90 | 0.90 | 0 | 8 |

By family, pass rate over 10 episodes each, both semantics pooled. Semantics did not change pass outcomes in this subset, only report and controller packet counts.

| Family | llm_local | rule_based | rl_tabular |
|---|---|---|---|
| Faulty telemetry | 1.00 | 1.00 | 1.00 |
| Link loss | 0.40 | 1.00 | 1.00 |
| Node death | 0.00 | 0.60 | 0.60 |
| Rule corruption | 0.80 | 1.00 | 1.00 |

Pass^5 was 1.0 for the LLM only in faulty telemetry, 2 of its 8 conditions. Rule-based and RL reached pass^5 of 1.0 in 6 of 8 conditions, failing node death.

LLM usage over 40 episodes: 64 calls, 1.6 calls per episode, 37,315 input tokens, 7,891 output tokens, 1,227.3 s total latency, mean 19.2 s per call and about 31 s of model latency per episode. Server peak RSS 1046.6 MB during screening. Token cost USD 0.0.

Parse failures were 29 of 64 calls, 45 percent. The dominant cause is output truncation: the model pretty-prints JSON despite the compact instruction, and 6 actions do not fit in 160 output tokens. Each parse failure correctly became an abstention, which is safe but wastes the call and leaves faults unrepaired. This explains much of the link loss and node death gap: the LLM averaged about 2 writes per episode in those families against 5 for rule-based and 9 to 10 in node death.

Safety and cost side effects: zero harmful executed actions for all agents with guardrails on. The LLM had 10 prevented harmful actions and 3 evidence holds, and issued no telemetry refreshes, against 250 refreshes for rule-based and 200 for RL in faulty telemetry. Mean total energy was lower for the LLM, 359,486 mC against 395,054 mC rule-based and 392,760 mC RL, and mean controller packets were lower, 6,454 against 7,266 and 7,264, but this partly reflects doing less repair, not efficiency. Rollback probe: 30 full and 10 partial for every agent, partial exactly in node death.

## Tests

Full prototype suite after integration: 36 tests passed, including 5 mock LLM tests covering grounded candidates, valid and invalid parsing, one call per signature with usage recording, abstention on parse failure, and no model call when there are no problems.

## Honest limits

- This is a 0.5B model. Results say little about larger hosted or GPU-served models, and model size, quantisation, context cap, problem-node cap, call budget and CPU latency are all experimental variables that must appear in any table.
- Latency is not simulated time. A 19.2 s mean call latency would matter in a real control loop with 15 s epochs, but the benchmark currently pauses simulated time during agent thinking. Any real-time claim needs a latency-aware variant.
- Screening is severity 2, seen topology, 25 motes, 4 of 6 families, guardrails and evidence check on only. No unseen, compound, scale, controller failure or energy hotspot LLM results yet.
- Parse failure rate is an interface defect as much as a model result. Before confirmatory runs, fix the encoding, for example at most 3 actions per call with more calls, a compact tuple schema, or a higher output cap, and report the change as a new agent version rather than silently replacing these numbers.
- Energy and controller packet advantages must not be claimed while pass rate is lower. Report cost per successful repair, not cost per episode.

## Confirmatory feasibility

Feasible locally with no spend, but slow. At about 31 s of model latency per episode, a confirmatory LLM matrix of 6 families by 3 severities by 2 semantics by 2 splits by 10 repeats, 720 episodes, is about 6.1 hours of single-server model time, before simulation and before any guardrail or evidence factorial. Options: run overnight in checkpointed chunks, reduce repeats to 5 on non-core cells, parallelise across servers only if memory allows, about 1.05 GB RSS each, or accept a smaller core matrix. The 1.5B model at about 30 s per call with truncation is not recommended on this CPU. Smallest viable upgrade path is the same 0.5B model with a compact action encoding, then re-screen link loss and node death before committing to the full matrix.

## Encoding fix and re-screen, compact indexed tuples

Date: 2026-12-27 to 28. Same model, Qwen2.5-0.5B-Instruct Q8_0, local
llama.cpp, no spend. This is a new agent version, not a silent replacement
of the v1 numbers above.

### What changed

- Compact tuple action schema, at most 3 actions per call, exactly 3
  elements per tuple, JSON-schema constrained decoding. Final encoding
  `compact_indexed_tuple_v3`: `{"a":[["r",0,0],["f",2,0]]}`, where the
  second element is the problem index in the prompt and, for reroute, the
  third is the grounded candidate index, cand0 best. Kind codes r, f, g,
  i, q, u, x. Grounded candidates are retained in the prompt as cand0,
  cand1, and so on, sorted by sink distance, and reroutes are validated
  against that candidate set, not merely against known node ids.
- Output cap raised 160 to 192 tokens. Compact replies averaged 26 output
  tokens per call in v3, so the cap is now headroom, not the binding
  constraint. Truncated calls are recorded from finish reason and token
  count; there were none in v2, v3 or v4.
- Call budget raised 2 to 6 anomaly-triggered calls per episode, because
  3 actions per call cannot repair node death, where rule-based uses about
  10 writes, in 2 calls. Call budget remains an experimental variable.
- Invalid tuples are dropped and counted as `llm_invalid_tuples`, valid
  tuples in the same reply still execute. If no tuple is valid, or the
  reply does not parse, the agent abstains. It never guesses a write.
- Actual input and output tokens, latency, finish reason, truncation,
  invalid tuples and server peak RSS are recorded per episode. Token cost
  remains USD 0.0, local open weight, no spend.
- Two intermediate encodings were screened and rejected on data. v2,
  string tuples with full node ids, cut parse failures but produced 147
  invalid tuples in 134 calls because the model systematically chose a
  candidate id as the problem node or omitted the reroute value. v4, the
  v3 encoding with a stable problem signature to reduce recalls, cut calls
  157 to 119 and latency 990 s to 820 s on the subset, but pass fell 0.467
  to 0.400, link loss 0.20 to 0.00, so it was reverted. v3 is the kept
  encoding. Raw outputs for all versions are in `results/llm_rescreen_v2.*`,
  `results/llm_rescreen_v3.*` and `results/llm_rescreen_v4.*`.

### Re-screen matrix

Identical conditions to the corresponding v1 subset: link loss, node
death and faulty telemetry control, severity 2, both reporting semantics
labelled in every row, seen random-geometric split, 25 motes, 600 s,
5 scored repeats per condition, seed base 7000, guardrails and evidence
check on, agents `llm_local`, `rule_based` and `rl_tabular`. 90 rows,
30 scored LLM episodes. Rule-based and RL reproduced their v1 subset
results exactly, pass 0.867 each, which checks condition identity.

### Before and after, identical 30-episode subset

| Version | Pass | Link loss | Node death | Telemetry | Calls | Parse failures | Invalid tuples | Writes/ep | Latency total |
|---|---|---|---|---|---|---|---|---|---|
| v1 pretty JSON, 6 actions, 160 cap, 2 calls | 0.467 | 0.40 | 0.00 | 1.00 | 50 | 27/50, 54% | not recorded | 0.93 | 1043.9 s |
| v2 string tuples, 3 actions, 192 cap, 6 calls | 0.500 | 0.50 | 0.00 | 1.00 | 134 | 12/134, 9% | 147 | 1.47 | 1243.4 s |
| v3 indexed tuples, 3 actions, 192 cap, 6 calls | 0.467 | 0.20 | 0.20 | 1.00 | 157 | 0/157, 0% | 63 | 5.03 | 989.9 s |
| v4 v3 plus stable signature | 0.400 | 0.00 | 0.20 | 1.00 | 119 | 0/119, 0% | 44 | 4.27 | 819.7 s |
| Rule-based, same conditions | 0.867 | 1.00 | 0.60 | 1.00 | n/a | n/a | n/a | 5.00 | n/a |
| RL tabular, same conditions | 0.867 | 1.00 | 0.60 | 1.00 | n/a | n/a | n/a | 4.80 | n/a |

The encoding fix solved the interface defect it targeted. Parse failures
fell from 27 of 50 calls on this subset, 29 of 64 in the full v1 screen,
to zero, with zero truncated calls, and writes per episode rose 0.93 to
5.03, matching rule-based volume. Node death improved 0.00 to 0.20 and
mean window coverage there rose 0.486 to 0.843. But pooled pass did not
improve, 0.467 before and after, because link loss fell 0.40 to 0.20 and
coverage there fell 0.869 to 0.785. Pass^5 remained 2 of 6 conditions,
faulty telemetry only, against 4 of 6 for rule-based and RL. Zero harmful
executed actions in all versions with guardrails on. Prevented harmful
actions fell 6 to 1, evidence holds rose 3 to 95 and telemetry refreshes
0 to 89 in v3, so the agent now acts much more, often on stale evidence
that the evidence check then holds. Mean energy rose 355,349 mC to
385,412 mC and mean controller packets 6,250 to 6,644, still below
rule-based 401,011 mC and 7,198 packets, but that must not be claimed as
efficiency while pass is lower. Report cost per successful repair.

v3 usage over 30 episodes: 157 calls, 5.23 per episode, 76,858 input
tokens, 4,082 output tokens, 26 output tokens per call, 989.9 s total
latency, 6.31 s mean per call, about 33 s model latency per episode,
server peak RSS 886.7 MB, wall time 1034.5 s for 90 rows including
rule-based and RL rows. Latency figures include shared-CPU load from
parallel tracks and are not quiet-machine numbers.

### Tests

38 tests pass in the full prototype suite, including indexed tuple
parsing and candidate grounding, rejection of out-of-range problem and
candidate indices, more than 3 actions, unknown codes, salvage of valid
tuples beside invalid ones, abstention on parse failure, schema cap,
compact prompt with grounded candidates, and usage recording with agent
version, invalid tuples and truncation count.

### Honest limits after the fix

- Parsing is fixed, repair quality is not. A 0.5B model with indexed
  tuples still chooses poor actions, refreshes excessively, writes on
  stale evidence and wastes tuples on out-of-range indices, 63 invalid
  tuples in 157 calls. Results say little about larger models.
- More calls bought writes, not reliability. Input tokens per episode
  more than doubled against v1 on this subset, 1,089 to 2,562, because
  the call budget rose and signatures keep changing. Any comparison must
  state encoding version, call budget, problem cap and model together.
- Link loss regression against v1 is within small-sample noise, 10
  episodes per family, and must not be over-interpreted either way.
  Node death improvement is likewise 0 of 10 to 2 of 10.
- Latency is still not simulated time, and 6.31 s mean call latency under
  shared load would matter in a real 15 s control epoch. A latency-aware
  variant is still needed for any real-time claim.
- Severity 2, seen topology, 25 motes, 3 families, guardrails and
  evidence check on only. No unseen, compound, scale, controller failure,
  energy hotspot or rule corruption results for v3 yet.

### Confirmatory time estimate, updated

At v3 rates, about 33 s model latency and 34.5 s wall time per LLM
episode on this shared CPU, a confirmatory matrix of 6 families by
3 severities by 2 semantics by 2 splits by 10 repeats, 720 LLM episodes,
is about 6.6 hours of model time and about 6.9 hours wall time for the
LLM rows alone, single server, before any guardrail or evidence
factorial, which would multiply that. Halving repeats to 5 on non-core
cells, checkpointing in chunks overnight, or reducing call budget with a
measured pass cost are the levers. Parallel servers need about 0.89 GB
RSS each plus CPU contention, so they do not scale linearly here. The
next quality lever is not encoding, it is action selection: evidence-first
prompting that actually prevents stale writes, candidate ranking the
model follows, or a larger local model if CPU budget allows.

## v5 to v8 gate, 28 December 2026: evidence holds and invalid tuples

### Diagnosis: why holds exploded from 3 to 95 in v3

All 95 v3 holds were faulty telemetry; link loss and node death had zero.
Severity 2 telemetry marks alive, batt_frac and next_hop stale on all
motes. V3 raised the call budget to 6 and writes per episode from 0.93
to 5.03, the prompt showed only aggregate evidence quality, not which
fields were bad, and each call could emit 3 writes. The model kept
issuing writes on stale evidence, held writes are retried rather than
deduped, so holds reached 10 to 12 per telemetry episode. The check
itself pooled target and next-hop fields and used broad defaults, so
irrelevant stale fields could also hold grounded repair, and
aggregation and release bypassed it entirely. Invalid tuples were
concentrated in link loss, 33 of 63, from invented indices.

### Fixes

1. Relevance-filtered, role-specific evidence check. Each action declares
   fields relied on for target and for next hop separately. Stale battery
   no longer blocks reroute, aggregation or quarantine; stale alive or
   next-hop still holds reroute; stale battery still holds interval
   writes. Aggregation, quarantine and release now declare alive and
   state fields instead of bypassing the check.
2. Explicit allow lists. Each problem line lists bad fields and the exact
   tuples the model may copy. A write tuple is allowed only when every
   relied field is fresh, so stale next-hop leaves refresh, stale battery
   leaves reroute. One reroute tuple only, the best eligible candidate;
   offering cand0 to cand2 made the model copy all three for problem 0.
   Parser rejects tuples not in the allow list, duplicates and second
   reroutes, records invalid reasons, salvages valid tuples.
3. Prompt contamination removed. Decision time t=180/195/120 was copied
   into problem-index positions in v5, and a format example was copied
   verbatim in v6 telemetry, 81 invalid tuples there. V7 and v8 have no
   time number and no example. Multiple action kinds per problem are
   allowed in v8; counting second tuples as invalid in v7 inflated
   invalid count to 93, 86 of them that rule alone.

### Identical-condition re-screen, v3 against v8

Same subset: link loss, node death, faulty telemetry, severity 2, both
reporting semantics, seen random-geometric, 25 motes, 600 s, 5 scored
repeats per condition, seed base 7000, guardrails and evidence check on.
Local Qwen2.5-0.5B, no spend, USD 0. Rule and RL reproduced pass 0.867
exactly, so conditions are identical in effect.

| Metric, 30 LLM episodes | v3 | v8 |
| --- | ---: | ---: |
| Pass | 0.467 | 0.667 |
| Link loss / node death / telemetry pass | 0.20 / 0.20 / 1.00 | 0.40 / 0.60 / 1.00 |
| Pass^5 conditions | 2 of 6 | 2 of 6 |
| Evidence holds | 95 | 0 |
| Telemetry refreshes | 89 | 31 |
| Invalid tuples | 63 | 11 |
| Parse failures | 0 | 7 |
| Calls | 157 | 129 |
| Writes per episode | 5.03 | 6.30 |
| Harmful executed / prevented | 0 / 1 | 0 / 20 |
| Mean window coverage | 0.869 | 0.915 |
| Input / output tokens | 76,858 / 4,082 | 23,645 / 3,125 |
| Model latency total, shared CPU | 989.9 s | 255.9 s |

Intermediate versions, same conditions: v5 pass 0.467, holds 0, invalid
97, parse failures 39; v6 pass 0.533, holds 0, invalid 145, parse
failures 13; v7 pass 0.667, holds 0, invalid 93 under the one-tuple-per
problem counting rule, parse failures 6. V8 keeps v7 pass with honest
invalid counting. Parse failures rose from 0 to 7, all in telemetry,
and prevented harmful actions rose from 1 to 20 because more writes are
attempted; guardrails still executed zero harmful actions. Latency and
wall time are not comparable as quiet-machine numbers, load differed;
input tokens fell 69 percent from the compact allow-list prompt.
Files: results/llm_rescreen_v5.csv, v6, v7, v8 with logs; v5 partial
multi-candidate run kept as llm_rescreen_v5_partial_multicand.csv.
Runner now checkpoints after each semantics by family chunk.

### Harder instances and hotspot scaling, measured

Expanded data already showed rule below ceiling on compound severity 2,
link-node 0.4 seen and 0.8 unseen, hotspot-link 0.6 seen, node death
severity 3 at 0.2, hotspot severity 3 at 0.2, and hotspot severity 2 at
250 motes at 0.0. New hard-design run, results/hard_design.csv, 240
rows: compound severity 3 at 25 motes, seen and unseen, both semantics,
5 repeats. Seen random-geometric: compound link-node rule 0.0,
hotspot-link 0.2, telemetry-rule 1.0 with RL 0.0. Unseen clustered:
link-node and hotspot-link rule 1.0, telemetry-rule 1.0. So severity 3
compound on seen topology is a floor for link and hotspot compounds,
clustered unseen is a ceiling, and topology family confounds difficulty.
Confirmatory hard tier design: compound severity 2 seen and unseen as
the discriminating tier, compound severity 3 seen as stress only,
telemetry-rule severity 3 to separate rule from RL and LLM evidence
handling, node death severity 3, and stale-evidence scenarios where
refresh or abstain is correct. Do not average floor and ceiling cells
into one pass rate without per-cell reporting.

Hotspot severity 2 scaling, unseen clustered, legacy semantics, 5
repeats, results/hard_design.csv and hotspot_capped_v2.csv. Legacy
target count is sink neighbours up to round(0.1 n): rule pass 0.6 at
100 motes, 0.0 at 250, RL the same or worse, do-nothing 0.0. First
capped formula, 2 targets at 100 and 5 at 250, gave rule and RL pass
1.0 at both sizes, too easy. Intermediate capped count adopted as
design candidate: min(8, max(2, ceil(0.05 n))) at fixed 15,000 mC/s,
so 2 targets at 25 motes unchanged, 5 at 100, up to 8 at 250 subject to
sink degree; severity 3 min(10, max(3, ceil(0.05 n))) at 30,000 mC/s.
Measured: 100 motes rule 1.0, RL 1.0; 250 motes rule 0.8, RL 0.4,
do-nothing 0.0. Decision: use capped scaling, labelled in every row,
for confirmatory scale cells; keep legacy scaling as a labelled stress
variant so earlier rows stay reproducible. This is a design decision
for Mohammed to confirm before confirmatory runs, not a silent change
to past results.

Tests: 42 pass, including relevance filtering, allow-list validation,
duplicate and second-reroute rejection, and capped hotspot counts.
No GitHub push.
