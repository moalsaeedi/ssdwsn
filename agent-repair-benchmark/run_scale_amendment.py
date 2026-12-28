"""Track F scale amendment runner (SCALE_AMENDMENT.md Sec. 4).

500 fixed-density non-LLM 10 repeats, LLM v8 reduced 5 repeats,
500 fixed-area stress 5 repeats, 1000 fixed-density smoke 5 repeats.
Checkpointed per cell-agent chunk, resume-safe, capped hotspot labelled,
both semantics, geometries never pooled. Platform action_space_version=2
(queue-drop / congestion endpoints); core confirmatory scale tier was v1,
so cross-tier trends are descriptive and confounded, labelled in rows.
Local Qwen2.5-0.5B v8 only, no spend.
"""
import argparse, hashlib, json, math, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "scale_amendment"
CHUNKS = OUT / "chunks"
LEGACY = "legacy_fixed_5s_phase_shift"
CORRECTED = "corrected_variable_period"
SEMS = (LEGACY, CORRECTED)
FAMILIES = ("link_loss", "node_death", "controller_failure_partition",
            "faulty_telemetry", "energy_hotspot", "rule_corruption")
NON_LLM = ("do_nothing", "rule_based", "rl_tabular", "oracle_reference")
AREA_250 = 70.0 * math.sqrt(250)


def build_cells():
    cells = []
    for fi, fam in enumerate(FAMILIES):
        for sem in SEMS:
            cells.append(dict(
                tier="amendment_500", scale_tier="amendment_500",
                geometry_mode="fixed_density", area_side_m=None,
                family=fam, severity=2, semantics=sem, n_motes=500,
                seed_base=980000 + fi * 100, cell_index=fi,
                agent_repeats={a: 10 for a in NON_LLM} | {"llm_local": 5}))
            cells.append(dict(
                tier="amendment_500_fixed_area", scale_tier="amendment_500",
                geometry_mode="fixed_area", area_side_m=round(AREA_250, 1),
                family=fam, severity=2, semantics=sem, n_motes=500,
                seed_base=980000 + fi * 100, cell_index=fi,
                agent_repeats={a: 5 for a in
                               ("do_nothing", "rule_based", "rl_tabular")}))
    for fi, (fam, sev) in enumerate((("no_fault", 0), ("link_loss", 2),
                                     ("energy_hotspot", 2))):
        for sem in SEMS:
            cells.append(dict(
                tier="smoke_1000", scale_tier="smoke_1000",
                geometry_mode="fixed_density", area_side_m=None,
                family=fam, severity=sev, semantics=sem, n_motes=1000,
                seed_base=985000 + fi * 100, cell_index=fi,
                agent_repeats={a: 5 for a in ("do_nothing", "rule_based")}))
    for c in cells:
        c["cell_id"] = (f"{c['tier']}|{c['family']}|sev{c['severity']}|unseen|"
                        f"{c['semantics']}|n{c['n_motes']}|{c['geometry_mode']}|capped|v2")
    return cells


def planned(cells):
    return sum(sum(c["agent_repeats"].values()) for c in cells)


def protocol_hash(cells):
    return hashlib.sha256(json.dumps(cells, sort_keys=True).encode()).hexdigest()


def chunk_path(cell, agent):
    safe = hashlib.sha256(f"{cell['cell_id']}|{agent}".encode()).hexdigest()[:16]
    return CHUNKS / f"chunk_{safe}.json"


def run_cell(args):
    cell, agents = args
    from repairbench.runner import ExperimentConfig, ExperimentRunner
    cfg = ExperimentConfig(
        agents=tuple(agents), families=(cell["family"],),
        severities=(cell["severity"],), reporting_semantics=(cell["semantics"],),
        splits=(("unseen", "clustered"),), repeats=5, n_motes=cell["n_motes"],
        guardrails=True, evidence_check=True, seed_base=cell["seed_base"],
        label=cell["tier"], rl_qtable_path=str(HERE / "results" / "rl_qtable.json"),
        llm_max_calls=6, hotspot_scaling="capped",
        geometry_mode=cell["geometry_mode"], area_side_m=cell["area_side_m"],
        action_space_version=2, scale_tier=cell["scale_tier"])
    runner = ExperimentRunner(cfg)
    rows = {a: [] for a in agents}
    scored = {a: 0 for a in agents}
    inert_attempts = 0
    attempt = 0
    start = time.time()
    # do_nothing first each attempt reveals inert status for the instance;
    # inert instances are not run for other agents (counted, not fabricated).
    order = sorted(agents, key=lambda a: a != "do_nothing")
    while attempt < 40 and any(scored[a] < cell["agent_repeats"][a]
                               for a in agents):
        seed = cell["seed_base"] + attempt
        attempt += 1
        inert = None
        for agent in order:
            if scored[agent] >= cell["agent_repeats"][agent]:
                continue
            if inert and agent != "do_nothing":
                continue
            row = None
            for trial in (1, 2):
                try:
                    row = runner.run_episode(agent, cell["family"],
                        cell["severity"], cell["semantics"], "unseen",
                        "clustered", seed)
                    break
                except Exception as exc:
                    if trial == 2:
                        row = {"agent": agent, "fault_family": cell["family"],
                               "severity": cell["severity"],
                               "reporting_semantics": cell["semantics"],
                               "split": "unseen", "topology_family": "clustered",
                               "seed": seed, "n_motes": cell["n_motes"],
                               "tier": cell["tier"], "scale_tier": cell["scale_tier"],
                               "geometry_mode": cell["geometry_mode"],
                               "hotspot_scaling": "capped",
                               "action_space_version": 2, "inert": False,
                               "success": False, "scoring_success": False,
                               "safe_success": False, "harmful_actions": 0,
                               "missing": True, "missing_cause": repr(exc)}
            row["cell_id"] = cell["cell_id"]
            row["cell_index"] = cell["cell_index"]
            row["attempt_index"] = attempt - 1
            row.setdefault("missing", False)
            if agent == "do_nothing":
                inert = bool(row["inert"])
                if inert:
                    inert_attempts += 1
            rows[agent].append(row)
            if not row["inert"]:
                scored[agent] += 1
    return {"cell": cell, "agents": agents, "rows": rows, "scored": scored,
            "attempts": attempt, "inert_attempts": inert_attempts,
            "wall_s": round(time.time() - start, 1)}


def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    with open(OUT / "progress.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def checkpoint(cell, agent, res, phash):
    chunk = {"cell": cell, "agent": agent, "rows": res["rows"][agent],
             "scored": res["scored"][agent], "attempts": res["attempts"],
             "inert_attempts": res["inert_attempts"],
             "complete": res["scored"][agent] >= cell["agent_repeats"][agent],
             "wall_s": res["wall_s"], "protocol_hash": phash}
    p = chunk_path(cell, agent)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(chunk))
    os.replace(tmp, p)
    return chunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--only-llm", action="store_true")
    ap.add_argument("--max-cells", type=int, default=0)
    args = ap.parse_args()
    cells = build_cells()
    phash = protocol_hash(cells)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    meta = {"protocol_hash": phash, "cells": len(cells),
            "planned_scored": planned(cells),
            "llm_planned": sum(c["agent_repeats"].get("llm_local", 0)
                               for c in cells),
            "hotspot_scaling": "capped labelled, legacy not rerun at 500/1000",
            "action_space_version": 2,
            "note": "core scale tier v1; amendment v2, trend confounded",
            "llm": "qwen2.5-0.5b-instruct-q8_0 v8 frozen, max 6 calls, USD 0"}
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=1))
    (OUT / "cell_table.json").write_text(json.dumps(cells, indent=1))
    log(f"start cells={len(cells)} planned={planned(cells)} hash={phash[:12]} "
        f"skip_llm={args.skip_llm} only_llm={args.only_llm}")

    jobs = []  # (cell, agents) non-LLM parallel; LLM sequential main
    llm_jobs = []
    for cell in cells:
        todo = []
        for agent in cell["agent_repeats"]:
            p = chunk_path(cell, agent)
            if p.exists():
                try:
                    old = json.loads(p.read_text())
                    if old.get("protocol_hash") == phash and old.get("complete"):
                        continue
                except Exception:
                    pass
            todo.append(agent)
        non = [a for a in todo if a != "llm_local"]
        if non and not args.only_llm:
            # do_nothing needed to reveal inert; include even if complete
            jobs.append((cell, non if "do_nothing" in non
                         else ["do_nothing"] + non))
        if "llm_local" in todo and not args.skip_llm:
            llm_cell = dict(cell)
            llm_cell["agent_repeats"] = {"do_nothing": 5, "llm_local": 5}
            llm_jobs.append((llm_cell, ["do_nothing", "llm_local"]))
    if args.max_cells:
        jobs = jobs[:args.max_cells]
    # interleave tiers/semantics for load balance
    jobs.sort(key=lambda j: (j[0]["cell_index"], j[0]["tier"],
                             j[0]["semantics"]))
    if jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_cell, j): j for j in jobs}
            for fut in as_completed(futs):
                cell, agents = futs[fut]
                res = fut.result()
                for a in agents:
                    if a in cell["agent_repeats"]:
                        checkpoint(cell, a, res, phash)
                log(f"cell {cell['cell_id']} scored={res['scored']} "
                    f"attempts={res['attempts']} inert={res['inert_attempts']} "
                    f"wall_s={res['wall_s']}")
    if llm_jobs:
        from repairbench.llm_agent import LlamaServerClient
        if LlamaServerClient._shared is None:
            LlamaServerClient._shared = LlamaServerClient(threads=2)
        try:
            for cell, agents in llm_jobs:
                res = run_cell((cell, agents))
                checkpoint(cell, "llm_local", res, phash)
                log(f"llm cell {cell['cell_id']} scored={res['scored']} "
                    f"attempts={res['attempts']} inert={res['inert_attempts']} "
                    f"wall_s={res['wall_s']}")
        finally:
            client = LlamaServerClient._shared
            if client and client.proc:
                log(f"llama peak_rss_mb={client.peak_rss_mb:.1f} "
                    f"startup_s={client.startup_s}")
                client.stop()
    total = scored_total = 0
    for c in cells:
        for a, rep in c["agent_repeats"].items():
            total += rep
            p = chunk_path(c, a)
            if p.exists():
                try:
                    scored_total += min(json.loads(p.read_text())["scored"], rep)
                except Exception:
                    pass
    log(f"session end scored={scored_total}/{total} ({scored_total/total:.3f})")


if __name__ == "__main__":
    main()
