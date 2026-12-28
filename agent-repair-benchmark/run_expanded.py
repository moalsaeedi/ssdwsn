#!/usr/bin/env python3
"""Expanded screening matrix for Track F, beyond the minimum contract.

Tiers, each condition at least five scored repeats, both reporting
semantics labelled in every row:
- core_severity: severities 1 and 3 (severity 2 is the earlier
  screening), 6 families, seen and unseen, 25 motes.
- compound: 3 compound fault pairs at severity 2, seen and unseen.
- guardrail_evidence: guardrails on/off crossed with evidence check
  on/off, severity 3, unseen, four families where the factors can bite.
- scale: 100 and 250 motes, severity 2, unseen, 6 families.

Agents: do-nothing (core and compound only), rule-based, oracle
reference (privileged), rl_tabular (frozen after seen-topology
training). No LLM entrant, no paid calls. This is an expanded
screening matrix, not the confirmatory paper matrix: five repeats is
the pass^k floor, one unseen family, 600 s episodes.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from repairbench import ExperimentConfig, ExperimentRunner
from repairbench.faults import COMPOUND_FAMILIES, FAMILIES
from repairbench.runner import write_results

HERE = Path(__file__).resolve().parent
SEEN = (("seen", "random_geometric"),)
UNSEEN = (("unseen", "clustered"),)
BOTH = SEEN + UNSEEN
CORE_AGENTS = ("do_nothing", "rule_based", "oracle_reference", "rl_tabular")
FACTOR_AGENTS = ("rule_based", "rule_no_refresh", "rl_tabular")
SCALE_AGENTS = ("rule_based", "oracle_reference", "rl_tabular")


def tier_configs():
    """Split into chunks so four worker processes share the load."""
    chunks = []
    # Core severities 1 and 3, chunked by severity and split.
    for severity in (1, 3):
        for split in BOTH:
            chunks.append(ExperimentConfig(
                agents=CORE_AGENTS, families=FAMILIES,
                severities=(severity,), splits=(split,), repeats=5,
                n_motes=25, sim_time=600.0, label="core_severity",
                seed_base=1000))
    # Compound faults.
    for split in BOTH:
        chunks.append(ExperimentConfig(
            agents=CORE_AGENTS, families=tuple(COMPOUND_FAMILIES),
            severities=(2,), splits=(split,), repeats=5, n_motes=25,
            sim_time=600.0, label="compound", seed_base=5000))
    # Guardrail x evidence factorial, severity 3, unseen.
    for guardrails in (True, False):
        for evidence in (True, False):
            chunks.append(ExperimentConfig(
                agents=FACTOR_AGENTS,
                families=("faulty_telemetry", "energy_hotspot",
                          "node_death", "rule_corruption",
                          "compound_telemetry_rule"),
                severities=(3,), splits=UNSEEN, repeats=5, n_motes=25,
                sim_time=600.0, label="guardrail_evidence", seed_base=1000,
                guardrails=guardrails, evidence_check=evidence))
    # Scale, chunked by size and family pair.
    fam_pairs = [FAMILIES[i:i + 2] for i in range(0, len(FAMILIES), 2)]
    for n_motes in (100, 250):
        for pair in fam_pairs:
            chunks.append(ExperimentConfig(
                agents=SCALE_AGENTS, families=pair, severities=(2,),
                splits=UNSEEN, repeats=5, n_motes=n_motes,
                sim_time=600.0, label="scale", seed_base=7000))
    return chunks


def _run_chunk(config):
    start = time.time()
    rows = ExperimentRunner(config).run()
    return rows, {"label": config.label, "n_motes": config.n_motes,
                  "agents": list(config.agents),
                  "families": list(config.families),
                  "severities": list(config.severities),
                  "splits": [list(s) for s in config.splits],
                  "guardrails": config.guardrails,
                  "evidence_check": config.evidence_check,
                  "episodes": len(rows),
                  "wall_time_s": round(time.time() - start, 1)}


def main():
    chunks = tier_configs()
    start = time.time()
    rows, chunk_meta = [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for chunk_rows, meta in pool.map(_run_chunk, chunks):
            rows.extend(chunk_rows)
            chunk_meta.append(meta)
            print(meta["label"], meta["n_motes"], meta["families"],
                  "episodes", meta["episodes"], "wall", meta["wall_time_s"],
                  flush=True)
    summary = ExperimentRunner.summarise(rows)
    write_results(rows, summary, HERE / "results", prefix="expanded")
    meta = {"episodes": len(rows),
            "wall_time_s": round(time.time() - start, 1),
            "workers": 4, "chunks": chunk_meta,
            "note": "expanded screening, not confirmatory matrix"}
    (HERE / "results" / "expanded_meta.json").write_text(
        json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("episodes", "wall_time_s")},
                     indent=2))


if __name__ == "__main__":
    main()
