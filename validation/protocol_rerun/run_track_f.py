"""Track F protocol-fidelity sensitivity rerun (29 Dec 2026).

Fixed paired instance set, no inert replacement: core families, severities
2 and 3, seen/unseen splits, both reporting semantics, 5 seeds per base
cell taken from the confirmatory seed blocks (attempts 0..4). Agents
do_nothing, rule_based, rl_tabular (frozen Q-table). Each instance runs in
surrogate mode (protocol_fidelity=False, action_space_version=1, exactly
the confirmatory configuration) and protocol-fidelity mode
(SimConfig(protocol_fidelity=True), default ProtocolConfig). LLM agent
skipped: local model calls are the costly arm and the rule/RL/do-nothing
ordering is the surrogate conclusion under test.

Success uses the original criterion within each mode: final-40-percent
window coverage at least the paired no-fault baseline (same mode) minus
0.05 and orphaned live nodes at most baseline plus one. Inert instances
are retained and reported; pass is reported raw over all instances,
scored over mode-specific non-inert instances, and over the common
non-inert subset.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROG = HERE.parents[1]
F_PROTO = next((c for c in (HERE.parents[1] / "agent-repair-benchmark",
                            PROG / "tracks" / "F-agent-repair-benchmark" / "prototype")
                if (c / "repairbench").is_dir()),
               PROG / "tracks" / "F-agent-repair-benchmark" / "prototype")
sys.path.insert(0, str(F_PROTO))

FAMILIES = ("link_loss", "node_death", "controller_failure_partition",
            "faulty_telemetry", "energy_hotspot", "rule_corruption")
SEMS = ("legacy_fixed_5s_phase_shift", "corrected_variable_period")
SPLITS = (("seen", "random_geometric"), ("unseen", "clustered"))
AGENTS = ("do_nothing", "rule_based", "rl_tabular")
REPEATS = 5


def seed_bases():
    """Confirmatory core seed_base per (family, severity, split)."""
    sys.path.insert(0, str(F_PROTO))
    from run_confirmatory import build_cells
    out = {}
    for c in build_cells():
        if c["tier"] == "core" and c["severity"] in (2, 3):
            out[(c["family"], c["severity"], c["split"])] = c["seed_base"]
    return out


def run_base_cell(args):
    family, severity, split, topo_family, seed_base = args
    from repairbench.runner import ExperimentConfig, ExperimentRunner
    rows = []
    for pf in (False, True):
        for sem in SEMS:
            cfg = ExperimentConfig(
                agents=AGENTS, families=(family,), severities=(severity,),
                reporting_semantics=(sem,), splits=((split, topo_family),),
                repeats=REPEATS, n_motes=25, guardrails=True,
                evidence_check=True, seed_base=seed_base, label="core_pf_rerun",
                rl_qtable_path=str(F_PROTO / "results" / "rl_qtable.json"),
                hotspot_scaling="capped", protocol_fidelity=pf)
            runner = ExperimentRunner(cfg)
            for rep in range(REPEATS):
                seed = seed_base + rep
                for agent in AGENTS:
                    row = runner.run_episode(agent, family, severity, sem,
                                             split, topo_family, seed)
                    row["mode"] = "protocol_fidelity" if pf else "surrogate"
                    row["rep"] = rep
                    rows.append(row)
    return rows


def main():
    bases = seed_bases()
    tasks = [(fam, sev, split, topo, bases[(fam, sev, split)])
             for fam in FAMILIES for sev in (2, 3)
             for split, topo in SPLITS]
    assert len(tasks) == 24, len(tasks)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, part in enumerate(ex.map(run_base_cell, tasks)):
            rows.extend(part)
            print(f"base cell {i + 1}/24 done, rows={len(rows)}, "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
    out = HERE / "track_f_rows.json"
    out.write_text(json.dumps(
        {"design": {"families": FAMILIES, "severities": [2, 3],
                    "splits": SPLITS, "semantics": SEMS, "agents": AGENTS,
                    "repeats": REPEATS, "seed_bases": {
                        "|".join(map(str, k)): v for k, v in bases.items()},
                    "wall_s": round(time.time() - t0, 1)},
         "rows": rows}, indent=1))
    print(f"wrote {out} rows={len(rows)} wall={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
