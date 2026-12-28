# Track F artifact pack, local review copy

Status: prepared for Mohammed review, 28 December 2026. No GitHub push, no
public release, no submission authorised by this pack.

## Contents
- Manuscript: `../main.tex`, review-ready draft with placeholders.
- Protocol: `../CONFIRMATORY_PROTOCOL.md`, frozen hypotheses, endpoints,
  seeds, statistics, validity and kill or downgrade rules.
- Code: `../../../tracks/F-agent-repair-benchmark/prototype/repairbench/`
  plus runners `run_confirmatory.py`, `run_scale_amendment.py`,
  `analyse_confirmatory.py`, `analyse_scale_amendment.py`,
  `run_screening.py`, `run_expanded.py`, `run_llm_screening.py`,
  `train_rl.py`.
- Platform dependency: `../../../tracks/platform-fast-simulator/fastsim/`.
  The branch must include or vendor this dependency with its version noted,
  core scale tier action space v1, scale amendment v2.
- Results: prototype `results/confirmatory/CONFIRMATORY_RESULTS.md`,
  `analysis_summary.json`, `per_cell.csv`, `by_tier_agent.csv`, chunks;
  `results/scale_amendment/SCALE_RESULTS.md`, `analysis_summary.json`,
  `group_stats.csv`, `paired_vs_rule.csv`, `per_cell.csv`.
- Screening provenance: `RESULTS.md`, `LLM_RESULTS.md`, screening and
  expanded result files, labelled preliminary, never pooled with
  confirmatory rows.
- Tests: five test files in prototype `tests/`; confirmatory report records
  47 unittest tests passing. Re-run before any push.
- RL artifact: `results/rl_qtable.json` and `rl_training_log.json`, tabular
  Q-learning, training seeds 30000 to 30143 disjoint from evaluation.
- LLM: Qwen2.5-0.5B-Instruct Q8_0, Apache 2.0 weights, local llama.cpp,
  no hosted API, token cost USD 0. Model file is not redistributed in this
  pack; reproduction instructions must state source, quantisation and
  checksum from LLM_RESULTS.md.

## Reproduction, from prototype directory
Tests first:
`python3 -m unittest discover -s tests -v`

Confirmatory matrix, checkpointed and resume-safe, capped hotspot labelled,
legacy stress separate. Full run is multi-hour, LLM chunks dominate:
`python3 run_confirmatory.py --workers 4`
Non-LLM subset check:
`python3 run_confirmatory.py --workers 4 --skip-llm --max-cells 1`
Analysis:
`python3 analyse_confirmatory.py`

Scale amendment, secondary descriptive, geometries never pooled:
`python3 run_scale_amendment.py --workers 4`
`python3 analyse_scale_amendment.py`

Warning: runners write into `results/`; copy the tree or use a fresh branch
checkout before re-running so archived confirmatory rows are not overwritten.
Seeds are frozen in the protocol and run metadata; do not change seeds after
seeing results. Inert instances are replaced by next seed in cell sequence
and logged.

## Headline confirmatory numbers
6330/6530 scored, missing 200 inert hotspot severity 1. Core sev2/3 rule
pass 0.9042, LLM 0.6042, diff 0.3000 CI [0.2437,0.3583]; pass^5 rule
0.8194, LLM 0.4661, diff 0.3533 CI [0.3113,0.3938]; guardrails harmful
0 versus 0.1833/ep off; evidence unsafe applies 0 versus 0 null.
Scale 500 fixed-density rule/RL/oracle 0.833, LLM 0.200, do-nothing 0.167;
1000 smoke rule 0.667, do-nothing 0.333. Validity flags in manuscript and
result files downgrade ceiling families to descriptive.

## Licence
PLACEHOLDER pending Mohammed decision: repository LICENSE is GPL-3.0 while
CITATION.cff states GPL-3.0. No licence file is asserted here.
