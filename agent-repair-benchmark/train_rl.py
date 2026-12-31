#!/usr/bin/env python3
"""Train the tabular Q-learning entrant on seen topologies only.

Training seeds (30000+) are disjoint from evaluation seeds (1000+,
5000+, 7000+). Seen families only: random_geometric and grid. The
Q-table artifact is results/rl_qtable.json with training metadata.
No paid calls, local compute only.
"""
import json
import time
from pathlib import Path

from repairbench import ExperimentConfig, ExperimentRunner
from fastsim.config import REPORTING_SEMANTICS
from repairbench.faults import FAMILIES

HERE = Path(__file__).resolve().parent
EPISODES = 144


def main():
    qtable = HERE / "results" / "rl_qtable.json"
    if qtable.exists():
        qtable.unlink()  # retrain from scratch, reproducibly
    config = ExperimentConfig(repeats=5, n_motes=25, sim_time=600.0,
                              label="rl_training", rl_training=True,
                              rl_qtable_path=str(qtable))
    runner = ExperimentRunner(config)
    start = time.time()
    rows = []
    for i in range(EPISODES):
        family = FAMILIES[i % len(FAMILIES)]
        severity = 1 + (i // len(FAMILIES)) % 3
        semantics = REPORTING_SEMANTICS[i % 2]
        topo_family = ("random_geometric", "grid")[i % 2]
        seed = 30000 + i
        row = runner.run_episode("rl_tabular", family, severity, semantics,
                                 "seen", topo_family, seed)
        rows.append(row)
    # Stamp training metadata into the artifact.
    data = json.loads(qtable.read_text())
    data["training_meta"] = {
        "episodes": EPISODES, "seed_range": [30000, 30000 + EPISODES - 1],
        "splits": "seen only (random_geometric, grid)",
        "families": list(FAMILIES), "severities": [1, 2, 3],
        "reporting_semantics": list(REPORTING_SEMANTICS),
        "n_motes": 25, "sim_time_s": 600,
        "guardrails": True, "evidence_check": True,
        "alpha": 0.2, "gamma": 0.9,
        "epsilon": "0.5 decaying by 0.97 per episode, floor 0.05",
        "wall_time_s": round(time.time() - start, 1),
        "training_pass_rate_scored": round(
            sum(r["scoring_success"] for r in rows
                if r["scoring_success"] is not None)
            / max(sum(1 for r in rows if r["scoring_success"] is not None), 1), 3),
    }
    qtable.write_text(json.dumps(data, indent=2))
    log = HERE / "results" / "rl_training_log.json"
    log.write_text(json.dumps({"rows": rows, "meta": data["training_meta"]},
                              indent=2))
    print(json.dumps(data["training_meta"], indent=2))
    print("q_states", len(data["q"]), "episodes_trained",
          data["episodes_trained"])


if __name__ == "__main__":
    main()
