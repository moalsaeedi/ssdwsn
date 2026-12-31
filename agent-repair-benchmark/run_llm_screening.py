"""Bounded local-LLM screening, no hosted API, no spend.

Subset: link loss, node death, faulty telemetry, rule corruption at
severity 2, both reporting semantics, seen random-geometric split,
five scored repeats per condition, agents llm_local, rule_based and
rl_tabular on identical conditions. Guardrails and evidence check on.
LLM call budget per episode is an experimental variable, default 4
anomaly-triggered calls. Outputs results/llm_screening.* and prints a
pooled comparison. Use --families/--splits to shrink further if CPU
latency requires it, and record any shrink in LLM_RESULTS.md.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from repairbench.llm_agent import AGENT_VERSION, LlamaServerClient
from repairbench.runner import ExperimentConfig, ExperimentRunner, write_results

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="link_loss,node_death,"
                    "faulty_telemetry")
    ap.add_argument("--splits", default="seen:random_geometric")
    ap.add_argument("--semantics", default="legacy_fixed_5s_phase_shift,"
                    "corrected_variable_period")
    ap.add_argument("--severity", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-calls", type=int, default=6)
    ap.add_argument("--seed-base", type=int, default=7000)
    ap.add_argument("--prefix", default="llm_rescreen_v8")
    ap.add_argument("--label", default="llm_rescreen_v8")
    args = ap.parse_args()

    splits = tuple(tuple(s.split(":")) for s in args.splits.split(","))
    cfg = ExperimentConfig(
        agents=("llm_local", "rule_based", "rl_tabular"),
        families=tuple(args.families.split(",")),
        severities=(args.severity,),
        reporting_semantics=tuple(args.semantics.split(",")),
        splits=splits, repeats=args.repeats, label=args.label,
        rl_qtable_path=str(HERE / "results" / "rl_qtable.json"),
        llm_max_calls=args.max_calls, seed_base=args.seed_base)
    start = time.time()
    rows = []
    try:
        # Chunk by semantics and family, writing after each chunk, so
        # a killed long run on a shared CPU keeps completed conditions.
        for sem in cfg.reporting_semantics:
            for fam in cfg.families:
                chunk_cfg = ExperimentConfig(
                    agents=cfg.agents, families=(fam,),
                    severities=cfg.severities,
                    reporting_semantics=(sem,), splits=cfg.splits,
                    repeats=cfg.repeats, label=cfg.label,
                    rl_qtable_path=cfg.rl_qtable_path,
                    llm_max_calls=cfg.llm_max_calls,
                    seed_base=cfg.seed_base,
                    hotspot_scaling=cfg.hotspot_scaling)
                rows.extend(ExperimentRunner(chunk_cfg).run())
                write_results(rows, ExperimentRunner.summarise(rows),
                              HERE / "results", prefix=args.prefix)
                print("chunk done", sem, fam, "rows", len(rows),
                      "elapsed_s", round(time.time() - start, 1),
                      flush=True)
    finally:
        client = LlamaServerClient._shared
        if client:
            print(f"llama-server startup_s={client.startup_s} "
                  f"peak_rss_mb={client.peak_rss_mb:.1f}")
            client.stop()
    summary = ExperimentRunner.summarise(rows)
    write_results(rows, summary, HERE / "results", prefix=args.prefix)
    meta = {"wall_s": round(time.time() - start, 1), "rows": len(rows),
            "families": cfg.families, "severity": args.severity,
            "semantics": cfg.reporting_semantics, "splits": splits,
            "repeats": args.repeats, "llm_max_calls": args.max_calls,
            "llm_agent_version": AGENT_VERSION,
            "llm_max_actions_per_call": 3, "llm_max_tokens": 192,
            "seed_base": args.seed_base}
    (HERE / "results" / f"{args.prefix}_meta.json").write_text(
        json.dumps(meta, indent=1, default=str))
    print(json.dumps(meta, default=str))
    for agent in cfg.agents:
        scored = [r for r in rows if r["agent"] == agent
                  and r["scoring_success"] is not None]
        if not scored:
            continue
        print(agent, "n=", len(scored),
              "pass=", round(statistics.mean(
                  r["scoring_success"] for r in scored), 3),
              "safe=", round(statistics.mean(
                  r["safe_success"] for r in scored), 3),
              "harmful=", sum(r["harmful_actions"] for r in scored),
              "prevented=", sum(r["prevented_harmful_actions"]
                                for r in scored))
        if agent == "llm_local":
            print(" llm calls=", sum(r.get("llm_calls", 0) for r in rows
                                     if r["agent"] == agent),
                  "parse_failures=", sum(r.get("llm_parse_failures", 0)
                                         for r in rows
                                         if r["agent"] == agent),
                  "input_tokens=", sum(r.get("llm_input_tokens", 0)
                                       for r in rows if r["agent"] == agent),
                  "output_tokens=", sum(r.get("llm_output_tokens", 0)
                                        for r in rows if r["agent"] == agent),
                  "latency_s_total=", round(sum(
                      r.get("llm_latency_s_total", 0) for r in rows
                      if r["agent"] == agent), 1))


if __name__ == "__main__":
    main()
