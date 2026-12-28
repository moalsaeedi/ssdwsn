"""Hard-instance and hotspot-scaling design screening.

Two questions, measured rather than asserted:
1. Which instances keep rule-based repair below ceiling, so the
   confirmatory matrix discriminates entrants? Compound severity 3
   families at 25 motes, seen and unseen, both semantics.
2. Hotspot severity scaling at scale: legacy target count against the
   capped sublinear count, severity 2, 100 and 250 motes, unseen
   clustered, legacy semantics, rule / RL / do-nothing.

Checkpointed per chunk to results/hard_design.json so a long run on a
shared CPU can resume by inspection. Five scored repeats per condition.
"""
import json
import time
from pathlib import Path

from repairbench import ExperimentConfig, ExperimentRunner
from repairbench.runner import write_results

HERE = Path(__file__).resolve().parent
RL = str(HERE / "results" / "rl_qtable.json")


def chunks():
    yield "hard_compound_sev3", ExperimentConfig(
        agents=("do_nothing", "rule_based", "rl_tabular"),
        families=("compound_link_node", "compound_hotspot_link",
                  "compound_telemetry_rule"),
        severities=(3,),
        splits=(("seen", "random_geometric"), ("unseen", "clustered")),
        repeats=5, n_motes=25, label="hard_compound_sev3",
        rl_qtable_path=RL, seed_base=11000, hotspot_scaling="capped")
    for n in (100, 250):
        for scaling in ("legacy", "capped"):
            yield f"hotspot_{n}_{scaling}", ExperimentConfig(
                agents=("do_nothing", "rule_based", "rl_tabular"),
                families=("energy_hotspot",), severities=(2,),
                reporting_semantics=("legacy_fixed_5s_phase_shift",),
                splits=(("unseen", "clustered"),),
                repeats=5, n_motes=n, label=f"hotspot_{n}_{scaling}",
                rl_qtable_path=RL, seed_base=9000,
                hotspot_scaling=scaling)


def main():
    rows = []
    start = time.time()
    for name, cfg in chunks():
        t0 = time.time()
        chunk_rows = ExperimentRunner(cfg).run()
        rows.extend(chunk_rows)
        summary = ExperimentRunner.summarise(rows)
        write_results(rows, summary, HERE / "results", prefix="hard_design")
        print(name, "rows", len(chunk_rows),
              "chunk_s", round(time.time() - t0, 1),
              "total_s", round(time.time() - start, 1), flush=True)
    meta = {"wall_s": round(time.time() - start, 1), "rows": len(rows)}
    (HERE / "results" / "hard_design_meta.json").write_text(
        json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
