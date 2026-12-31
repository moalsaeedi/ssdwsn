#!/usr/bin/env python3
"""Reduced screening matrix for the Track F minimum contract.

3 agents x 6 fault families x severity 2 x 2 reporting semantics x
seen/unseen split x 5 repeats = 360 agent episodes, plus paired
no-fault baselines and do-nothing inert checks (cached per instance).
25 motes, 600 s episodes. This is a screening run, not the confirmatory matrix.
"""
import json
import time
from pathlib import Path

from repairbench import ExperimentConfig, ExperimentRunner
from repairbench.runner import write_results

HERE = Path(__file__).resolve().parent


def main():
    config = ExperimentConfig(repeats=5, severities=(2,), n_motes=25,
                              sim_time=600.0)
    runner = ExperimentRunner(config)
    start = time.time()
    rows = runner.run()
    summary = runner.summarise(rows)
    write_results(rows, summary, HERE / "results")
    meta = {"episodes": len(rows), "wall_time_s": round(time.time() - start, 1),
            "config": {"agents": config.agents, "families": config.families,
                       "severities": config.severities,
                       "reporting_semantics": config.reporting_semantics,
                       "splits": config.splits, "repeats": config.repeats,
                       "n_motes": config.n_motes, "sim_time_s": config.sim_time,
                       "guardrails": config.guardrails,
                       "evidence_check": config.evidence_check}}
    (HERE / "results" / "screening_meta.json").write_text(
        json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    for s in summary:
        print(s["agent"], s["fault_family"], s["reporting_semantics"],
              s["split"], "pass_rate", s["pass_rate"], "pass_k", s["pass_k"],
              "k", s["k"], "inert", s["inert_repeats"],
              "cov", s["mean_window_coverage"],
              "harm", s["mean_harmful_actions"],
              "rb_partial", s["rollback_partial_rate"])


if __name__ == "__main__":
    main()
