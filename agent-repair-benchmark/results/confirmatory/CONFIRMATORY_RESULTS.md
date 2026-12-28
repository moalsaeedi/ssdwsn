# Track F confirmatory final, 28 Dec 2026
Complete for all primary endpoints. 6330/6530 scored episodes (96.94%), 698/718 chunks complete, 890 inert rows, 0 missing. Missing 200 scored episodes are core energy_hotspot sev1, 4 cells x 5 agents, all 40 attempts inert per chunk, killed under frozen validity rule. Severity 1 separate from primary sev2/3.
Primary1 rule-LLM pass core sev2/3: rule 0.9042, LLM 0.6042, diff 0.3000 CI [0.2437,0.3583], Holm p=0.0008, 240 base instances.
Primary2 pass^5: rule 0.8194, LLM 0.4661, diff 0.3533 CI [0.3113,0.3938], Holm p=0.0008. Pass^10 rule 0.7917, LLM 0.4583.
Primary3 harmful guard on-off factorial: on 0, off 0.1833/ep, diff -0.1833 CI [-0.3167,-0.0750], Holm p=0.0008. Harmful only guardrails off: rule_no_refresh 30, rl_tabular 14, LLM 0 all tiers.
Primary4 unsafe evidence on-off factorial: 0 vs 0, diff 0 CI [0,0], Holm p=1.0. Null; evidence check redundant in this benchmark. Stale tier unsafe 0.
LLM core interface: 680 eps, 2929 calls, parse fail 0.0147, invalid 0.4324/ep, within H8 bounds, tokens in 536802 out 80794, USD 0.
Validity flags: do-nothing 0.600 core link_loss sev1 unseen both semantics (>0.20); do-nothing 1.000 stale S3 all cells (abstention correct, discriminates unsafe action not delivery); hotspot sev1 entirely inert, hotspot sev2 inert >20% before replacement; 38/68 scored core cells ceiling, 2 floor, >quarter threshold so discriminating claim downgraded to descriptive for ceiling families.
Secondary: core pass rule/RL/oracle 0.9206, LLM 0.7088, do-nothing 0.2059. Hard compound oracle 0.765, rule 0.590, RL 0.425, LLM 0.175. Stale rule/oracle 0.9333, RL 0.6917, LLM 0.3833. Scale rule/oracle 0.9417, RL 0.925, LLM 0.2167. Legacy stress repair 0.300, LLM/do 0, never pooled capped. No-fault 1.0 all.
Semantics paired 2800: corrected-legacy reports +10795.5, ctrl packets +9128.8, coverage ~0. Surrogate relative.
Tests: 47 unittest pass. Analysis: analysis_summary.json, per_cell.csv, by_tier_agent.csv. Manuscript updated labelled confirmatory vs preliminary screening. No GitHub push.

## Scale amendment, 28 Dec 2026
Complete 780/780, 0 inert, 0 missing, secondary descriptive, geometries never pooled, v2 rows (core scale v1, trend confounded). 500 fixed-density rule/RL/oracle 0.833 [0.733,0.917] pass5 0.545, LLM 0.200 [0.067,0.367], do-nothing 0.167, harmful 0. 500 fixed-area rule/RL 0.917, do-nothing 0.167. 1000 smoke rule 0.667, do-nothing 0.333, completion 60/60. Detail: ../scale_amendment/SCALE_RESULTS.md.
