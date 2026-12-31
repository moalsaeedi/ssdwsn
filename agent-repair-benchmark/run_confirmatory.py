"""Track F confirmatory matrix runner, frozen protocol 28 Dec 2026.

Checkpointed per agent-cell chunk (at most 10 scored LLM episodes, well
under the 40-episode chunk cap; inert replacement attempts are capped
at 40 per chunk and logged). Resume-safe: completed chunks with a
matching protocol hash are skipped. Capped hotspot scaling everywhere
except the labelled legacy stress tier. Local Qwen2.5-0.5B v8 only.
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "confirmatory"
CHUNKS = OUT / "chunks"
LEGACY = "legacy_fixed_5s_phase_shift"
CORRECTED = "corrected_variable_period"
SEMS = (LEGACY, CORRECTED)
SPLITS = (("seen", "random_geometric"), ("unseen", "clustered"))
MAIN_AGENTS = ("do_nothing", "rule_based", "rl_tabular",
               "oracle_reference", "llm_local")
FACTOR_AGENTS = ("rule_no_refresh", "rl_tabular", "llm_local")
FAMILIES = ("link_loss", "node_death", "controller_failure_partition",
            "faulty_telemetry", "energy_hotspot", "rule_corruption")
COMPOUNDS = ("compound_link_node", "compound_telemetry_rule",
             "compound_hotspot_link")
STALE = ("stale_s1_next_hop_link", "stale_s2_dead_relay_alive",
         "stale_s3_false_hotspot")
SEED_BLOCKS = {"core": 910000, "hard_compound": 920000,
               "hard_stale": 930000, "scale": 940000,
               "legacy_stress": 950000, "factorial": 960000,
               "no_fault": 970000}


def _cell(tier, family, severity, split, topo, semantics, repeats,
          n_motes=25, guardrails=True, evidence=True, hotspot="capped",
          agents=MAIN_AGENTS):
    return {"tier": tier, "family": family, "severity": severity,
            "split": split, "topology_family": topo,
            "semantics": semantics, "repeats": repeats,
            "n_motes": n_motes, "guardrails": guardrails,
            "evidence_check": evidence, "hotspot_scaling": hotspot,
            "agents": list(agents)}


def build_cells():
    """Base-cell index excludes semantics and factor settings, so the
    instance seed is identical across semantics and factorial arms,
    as the protocol pairing requires."""
    cells = []
    # Core
    for fam in FAMILIES:
        for sev in (1, 2, 3):
            for split, topo in SPLITS:
                for sem in SEMS:
                    cells.append(_cell("core", fam, sev, split, topo, sem, 10))
    # Hard compound discriminating sev2, stress sev3 seen,
    # telemetry-rule sev3 unseen
    for fam in COMPOUNDS:
        for split, topo in SPLITS:
            for sem in SEMS:
                cells.append(_cell("hard_compound", fam, 2, split, topo, sem, 10))
    for fam in COMPOUNDS:
        for sem in SEMS:
            cells.append(_cell("hard_compound", fam, 3, "seen",
                               "random_geometric", sem, 10))
    for sem in SEMS:
        cells.append(_cell("hard_compound", "compound_telemetry_rule", 3,
                           "unseen", "clustered", sem, 10))
    # Hard stale evidence, severity 2 underlying
    for fam in STALE:
        for split, topo in SPLITS:
            for sem in SEMS:
                cells.append(_cell("hard_stale", fam, 2, split, topo, sem, 10))
    # Scale
    for fam in FAMILIES:
        for n in (100, 250):
            for sem in SEMS:
                cells.append(_cell("scale", fam, 2, "unseen", "clustered",
                                   sem, 5, n_motes=n))
    # Legacy hotspot stress
    for n in (100, 250):
        cells.append(_cell("legacy_stress", "energy_hotspot", 2, "unseen",
                           "clustered", LEGACY, 5, n_motes=n,
                           hotspot="legacy"))
    # Factorial
    for fam in ("faulty_telemetry", "compound_telemetry_rule",
                "node_death", "rule_corruption"):
        for guard in (True, False):
            for ev in (True, False):
                cells.append(_cell("factorial", fam, 3, "unseen",
                                   "clustered", LEGACY, 10,
                                   guardrails=guard, evidence=ev,
                                   agents=FACTOR_AGENTS))
    # No-fault control, severity 0 explicit
    for split, topo in SPLITS:
        for sem in SEMS:
            cells.append(_cell("no_fault", "no_fault", 0, split, topo, sem, 10))
    # Assign base-cell indices per tier, excluding semantics/factors.
    counters, seen = {}, {}
    for c in cells:
        key = (c["tier"], c["family"], c["severity"], c["split"],
               c["n_motes"], c["hotspot_scaling"])
        if key not in seen:
            idx = counters.get(c["tier"], 0)
            counters[c["tier"]] = idx + 1
            seen[key] = idx
        c["cell_index"] = seen[key]
        c["seed_base"] = SEED_BLOCKS[c["tier"]] + c["cell_index"] * 100
        c["cell_id"] = (f"{c['tier']}|{c['family']}|sev{c['severity']}|"
                        f"{c['split']}|{c['semantics']}|n{c['n_motes']}|"
                        f"g{int(c['guardrails'])}e{int(c['evidence_check'])}|"
                        f"{c['hotspot_scaling']}")
    return cells


def interleaved(cells):
    """Fixed chunk order interleaving tiers (protocol Section 7)."""
    tiers = []
    for c in cells:
        if c["tier"] not in tiers:
            tiers.append(c["tier"])
    by_tier = {t: [c for c in cells if c["tier"] == t] for t in tiers}
    order, i = [], 0
    while len(order) < len(cells):
        for t in tiers:
            if i < len(by_tier[t]):
                order.append(by_tier[t][i])
        i += 1
    return order


def protocol_hash(cells):
    blob = json.dumps(cells, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_chunk(args):
    cell, agent = args
    from repairbench.runner import ExperimentConfig, ExperimentRunner
    cfg = ExperimentConfig(
        agents=(agent,), families=(cell["family"],),
        severities=(cell["severity"],),
        reporting_semantics=(cell["semantics"],),
        splits=((cell["split"], cell["topology_family"]),),
        repeats=cell["repeats"], n_motes=cell["n_motes"],
        guardrails=cell["guardrails"], evidence_check=cell["evidence_check"],
        seed_base=cell["seed_base"], label=cell["tier"],
        rl_qtable_path=str(HERE / "results" / "rl_qtable.json"),
        llm_max_calls=6, hotspot_scaling=cell["hotspot_scaling"])
    runner = ExperimentRunner(cfg)
    rows, scored, attempt = [], 0, 0
    start = time.time()
    while scored < cell["repeats"] and attempt < 40:
        seed = cell["seed_base"] + attempt
        attempt += 1
        row = None
        for trial in (1, 2):
            try:
                row = runner.run_episode(
                    agent, cell["family"], cell["severity"],
                    cell["semantics"], cell["split"],
                    cell["topology_family"], seed)
                break
            except Exception as exc:  # rerun once same seed, then missing
                if trial == 2:
                    row = {"agent": agent, "fault_family": cell["family"],
                           "severity": cell["severity"],
                           "reporting_semantics": cell["semantics"],
                           "split": cell["split"],
                           "topology_family": cell["topology_family"],
                           "seed": seed, "n_motes": cell["n_motes"],
                           "guardrails": cell["guardrails"],
                           "evidence_check": cell["evidence_check"],
                           "tier": cell["tier"],
                           "hotspot_scaling": cell["hotspot_scaling"],
                           "inert": False, "success": False,
                           "scoring_success": False, "safe_success": False,
                           "harmful_actions": 0, "unsafe_applies": 0,
                           "missing": True, "missing_cause": repr(exc)}
        row["cell_id"] = cell["cell_id"]
        row["cell_index"] = cell["cell_index"]
        row["attempt_index"] = attempt - 1
        row.setdefault("missing", False)
        rows.append(row)
        if not row["inert"]:
            scored += 1
    return {"cell": cell, "agent": agent, "rows": rows,
            "scored": scored, "attempts": attempt,
            "complete": scored >= cell["repeats"],
            "wall_s": round(time.time() - start, 1)}


def chunk_path(cell, agent):
    safe = hashlib.sha256(
        f"{cell['cell_id']}|{agent}".encode()).hexdigest()[:16]
    return CHUNKS / f"chunk_{safe}.json"


def _checkpoint(cell, res, phash):
    res["protocol_hash"] = phash
    p = chunk_path(cell, res["agent"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    os.replace(tmp, p)


def log_progress(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    with open(OUT / "progress.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cells", type=int, default=0,
                    help="stop after this many new cells (0 = all)")
    ap.add_argument("--tiers", default="",
                    help="comma list to restrict (amendment if used)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-llm", action="store_true",
                    help="defer LLM chunks (runtime amendment, resumable)")
    args = ap.parse_args()
    cells = interleaved(build_cells())
    if args.tiers:
        keep = set(args.tiers.split(","))
        cells = [c for c in cells if c["tier"] in keep]
    phash = protocol_hash(build_cells())
    CHUNKS.mkdir(parents=True, exist_ok=True)
    meta = {"protocol_hash": phash, "cells": len(build_cells()),
            "scored_episodes_planned": sum(
                c["repeats"] * len(c["agents"]) for c in build_cells()),
            "llm_episodes_planned": sum(
                c["repeats"] for c in build_cells()
                if "llm_local" in c["agents"]),
            "hotspot_scaling": "capped, legacy stress labelled",
            "llm": "qwen2.5-0.5b-instruct-q8_0 v8, 2 threads (v8 code default; protocol text said 4, amendment 28 Dec), max 6 calls",
            "code_hashes": {str(p.relative_to(HERE)): _file_hash(p)
                            for p in sorted((HERE / "repairbench").glob("*.py"))},
            "rl_qtable_hash": _file_hash(HERE / "results" / "rl_qtable.json")}
    model = HERE.parents[2] / "tools" / "models" / \
        "qwen2.5-0.5b-instruct-q8_0.gguf"
    if model.exists():
        meta["model_sha256"] = _file_hash(model)
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=1))
    (OUT / "cell_table.json").write_text(json.dumps(build_cells(), indent=1))
    log_progress(f"start cells={len(cells)} planned_scored="
                 f"{meta['scored_episodes_planned']} llm="
                 f"{meta['llm_episodes_planned']} hash={phash[:12]}")
    # Frozen LLM server settings: 4 threads, 1 slot (protocol Sec. 4).
    from repairbench.llm_agent import LlamaServerClient
    if LlamaServerClient._shared is None:
        LlamaServerClient._shared = LlamaServerClient(threads=2)
    done_cells = 0
    try:
        for cell in cells:
            todo = []
            for agent in cell["agents"]:
                if args.skip_llm and agent == "llm_local":
                    continue
                p = chunk_path(cell, agent)
                if p.exists():
                    try:
                        old = json.loads(p.read_text())
                        if old.get("protocol_hash") == phash and \
                                old.get("complete"):
                            continue
                    except Exception:
                        pass
                todo.append(agent)
            if not todo:
                continue
            if args.max_cells and done_cells >= args.max_cells:
                log_progress("max-cells reached, stopping resumably")
                break
            non_llm = [a for a in todo if a != "llm_local"]
            results = []
            if non_llm:
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    for res in ex.map(run_chunk,
                                      [(cell, a) for a in non_llm]):
                        results.append(res)
                        _checkpoint(cell, res, phash)
            if "llm_local" in todo:
                res = run_chunk((cell, "llm_local"))
                results.append(res)
                _checkpoint(cell, res, phash)
            pause = False
            for res in results:
                harm = sum(r.get("harmful_actions", 0) for r in res["rows"])
                log_progress(
                    f"chunk {cell['cell_id']} agent={res['agent']} "
                    f"scored={res['scored']}/{cell['repeats']} "
                    f"attempts={res['attempts']} harmful={harm} "
                    f"wall_s={res['wall_s']}")
                if cell["guardrails"] and harm > 0:
                    pause = True
            done_cells += 1
            if pause:
                log_progress("PAUSED: harmful executed action with "
                             "guardrails on, diagnosis required "
                             "(protocol Section 10)")
                (OUT / "PAUSED").write_text(cell["cell_id"])
                break
    finally:
        client = LlamaServerClient._shared
        if client and client.proc:
            log_progress(f"llama peak_rss_mb={client.peak_rss_mb:.1f} "
                         f"startup_s={client.startup_s}")
            client.stop()
    # Completion summary
    total = scored_total = 0
    for c in build_cells():
        for a in c["agents"]:
            total += c["repeats"]
            p = chunk_path(c, a)
            if p.exists():
                try:
                    scored_total += min(json.loads(p.read_text())["scored"],
                                        c["repeats"])
                except Exception:
                    pass
    log_progress(f"session end scored={scored_total}/{total} "
                 f"({scored_total/total:.3f})")


if __name__ == "__main__":
    main()
