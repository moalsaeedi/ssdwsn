"""Analyse Track F scale amendment. Descriptive secondary only,
geometries never pooled, cluster bootstrap over base instances
(family, seed) keeping semantics together."""
import csv, json, math, random, statistics
from collections import defaultdict
from pathlib import Path
from math import comb

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "scale_amendment"
RNG = random.Random(20261228)
NBOOT = 2000


def load():
    rows, chunks = [], []
    for p in sorted((OUT / "chunks").glob("chunk_*.json")):
        c = json.loads(p.read_text())
        chunks.append(c)
        rows.extend(c["rows"])
    return rows, chunks


def scored(rows):
    return [r for r in rows if not r.get("inert") and not r.get("missing")
            and r.get("scoring_success") is not None]


def pass5(succ):
    n, s = len(succ), sum(succ)
    if n < 5:
        return None
    return comb(s, 5) / comb(n, 5) if s >= 5 else 0.0


def boot_mean_ci(units):
    """units: list of lists of values (cluster). Returns mean, lo, hi."""
    flat = [v for u in units for v in u]
    if not flat:
        return None, None, None
    mean = statistics.mean(flat)
    if len(units) < 2:
        return mean, mean, mean
    boots = []
    for _ in range(NBOOT):
        sample = [units[RNG.randrange(len(units))] for _ in units]
        vals = [v for u in sample for v in u]
        boots.append(statistics.mean(vals))
    boots.sort()
    return mean, boots[int(0.025 * NBOOT)], boots[int(0.975 * NBOOT) - 1]


def group_stats(rows):
    """Per (tier, geometry, semantics, agent) and pooled-semantics variant
    kept separate by geometry. Semantics pooled only within geometry,
    labelled pooled_semantics."""
    out = []
    keys = set()
    for r in rows:
        keys.add((r["tier"], r["geometry_mode"], r["reporting_semantics"], r["agent"]))
        keys.add((r["tier"], r["geometry_mode"], "pooled_semantics", r["agent"]))
    for tier, geo, sem, agent in sorted(keys):
        grp = [r for r in rows if r["tier"] == tier and r["geometry_mode"] == geo
               and r["agent"] == agent
               and (sem == "pooled_semantics" or r["reporting_semantics"] == sem)]
        if not grp:
            continue
        units = defaultdict(list)
        for r in grp:
            units[(r["fault_family"], r["seed"])].append(
                1.0 if r["scoring_success"] else 0.0)
        mean, lo, hi = boot_mean_ci(list(units.values()))
        # pass5 per family x semantics cell, averaged
        cells = defaultdict(list)
        for r in grp:
            cells[(r["fault_family"], r["reporting_semantics"])].append(
                bool(r["scoring_success"]))
        p5 = [pass5(v) for v in cells.values()]
        p5 = [x for x in p5 if x is not None]
        succ = [r for r in grp if r["scoring_success"]]
        out.append({
            "tier": tier, "geometry_mode": geo, "semantics": sem,
            "agent": agent, "n_scored": len(grp),
            "pass": round(mean, 4), "pass_ci_lo": round(lo, 4),
            "pass_ci_hi": round(hi, 4),
            "pass5_cell_mean": round(statistics.mean(p5), 4) if p5 else None,
            "safe_pass": round(statistics.mean(
                [r["safe_success"] for r in grp]), 4),
            "harmful_total": sum(r.get("harmful_actions", 0) for r in grp),
            "prevented_total": sum(r.get("prevented_harmful_actions", 0) for r in grp),
            "mean_coverage": round(statistics.mean(
                [r["window_coverage"] for r in grp]), 4),
            "mean_baseline_coverage": round(statistics.mean(
                [r["baseline_window_coverage"] for r in grp]), 4),
            "rollback_full_rate": round(statistics.mean(
                [r["rollback_probe_status"] == "full" for r in grp]), 4),
            "rollback_partial_rate": round(statistics.mean(
                [r["rollback_probe_status"] == "partial" for r in grp]), 4),
            "mean_ctrl_packets": round(statistics.mean(
                [r["ctrl_total_packets"] for r in grp]), 1),
            "mean_ctrl_per_mote": round(statistics.mean(
                [r["ctrl_total_packets"] / r["n_motes"] for r in grp]), 2),
            "mean_energy_mc": round(statistics.mean(
                [r["total_energy_mc"] for r in grp]), 1),
            "mean_energy_per_mote_mc": round(statistics.mean(
                [r["total_energy_mc"] / r["n_motes"] for r in grp]), 1),
            "energy_per_success_mc": round(
                sum(r["total_energy_mc"] for r in grp) / len(succ), 1) if succ else None,
            "ctrl_per_success": round(
                sum(r["ctrl_total_packets"] for r in grp) / len(succ), 1) if succ else None,
            "mean_queue_drops": round(statistics.mean(
                [r.get("queue_drops", 0) for r in grp]), 1),
            "mean_reports": round(statistics.mean(
                [r["reports_generated"] for r in grp]), 1),
        })
    return out


def paired_vs_rule(rows):
    out = []
    idx = {(r["tier"], r["geometry_mode"], r["reporting_semantics"],
            r["fault_family"], r["seed"], r["agent"]): r for r in rows}
    agents = sorted({r["agent"] for r in rows} - {"rule_based"})
    for tier in sorted({r["tier"] for r in rows}):
        for geo in sorted({r["geometry_mode"] for r in rows}):
            for agent in agents:
                units = defaultdict(list)
                for r in rows:
                    if r["agent"] != agent or r["tier"] != tier or r["geometry_mode"] != geo:
                        continue
                    k = (tier, geo, r["reporting_semantics"], r["fault_family"],
                         r["seed"], "rule_based")
                    if k in idx:
                        units[(r["fault_family"], r["seed"])].append(
                            (1.0 if r["scoring_success"] else 0.0)
                            - (1.0 if idx[k]["scoring_success"] else 0.0))
                if not units:
                    continue
                mean, lo, hi = boot_mean_ci(list(units.values()))
                out.append({"tier": tier, "geometry_mode": geo, "agent": agent,
                            "vs": "rule_based", "n_pairs": sum(len(u) for u in units.values()),
                            "pass_diff": round(mean, 4),
                            "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)})
    return out


def per_cell(rows, chunks):
    inert = {}
    for c in chunks:
        inert[(c["cell"]["cell_id"], c["agent"])] = c.get("inert_attempts", 0)
    out = []
    cells = defaultdict(list)
    for r in rows:
        cells[(r["cell_id"], r["agent"])].append(r)
    for (cid, agent), grp in sorted(cells.items()):
        succ = [bool(r["scoring_success"]) for r in grp]
        out.append({"cell_id": cid, "agent": agent, "n_scored": len(grp),
                    "pass": round(statistics.mean(succ), 4),
                    "pass5": pass5(succ),
                    "harmful": sum(r.get("harmful_actions", 0) for r in grp),
                    "mean_coverage": round(statistics.mean(
                        [r["window_coverage"] for r in grp]), 4),
                    "inert_attempts_cell": inert.get((cid, agent), 0),
                    "ceiling": statistics.mean(succ) == 1.0,
                    "floor": statistics.mean(succ) == 0.0})
    return out


def main():
    rows_all, chunks = load()
    rows = scored(rows_all)
    summary = {
        "planned_scored": 780, "scored": len(rows),
        "rows_total": len(rows_all),
        "inert_rows": sum(1 for r in rows_all if r.get("inert")),
        "missing": sum(1 for r in rows_all if r.get("missing")),
        "chunks": len(chunks),
        "chunks_complete": sum(1 for c in chunks if c.get("complete")),
        "group_stats": group_stats(rows),
        "paired_vs_rule": paired_vs_rule(rows),
        "per_cell": per_cell(rows, chunks),
    }
    llm = [r for r in rows if r["agent"] == "llm_local"]
    if llm:
        summary["llm"] = {
            "n": len(llm),
            "calls": sum(r.get("llm_calls", 0) for r in llm),
            "input_tokens": sum(r.get("llm_input_tokens", 0) for r in llm),
            "output_tokens": sum(r.get("llm_output_tokens", 0) for r in llm),
            "parse_failures": sum(r.get("llm_parse_failures", 0) for r in llm),
            "invalid_tuples": sum(r.get("llm_invalid_tuples", 0) for r in llm),
            "latency_s_total": round(sum(r.get("llm_latency_s_total", 0) for r in llm), 1),
            "cost_usd": 0.0}
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=1))
    for name, data in (("group_stats", summary["group_stats"]),
                       ("paired_vs_rule", summary["paired_vs_rule"]),
                       ("per_cell", summary["per_cell"])):
        if data:
            with open(OUT / f"{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader(); w.writerows(data)
    print(json.dumps({k: summary[k] for k in
                      ("planned_scored", "scored", "inert_rows", "missing",
                       "chunks", "chunks_complete")}, indent=1))
    for g in summary["group_stats"]:
        if g["semantics"] == "pooled_semantics":
            print(g["tier"], g["geometry_mode"], g["agent"], "n", g["n_scored"],
                  "pass", g["pass"], f"[{g['pass_ci_lo']},{g['pass_ci_hi']}]",
                  "pass5", g["pass5_cell_mean"], "harm", g["harmful_total"],
                  "cov", g["mean_coverage"], "ctrl/mote", g["mean_ctrl_per_mote"],
                  "queue", g["mean_queue_drops"])
    for p in summary["paired_vs_rule"]:
        print("paired", p)
    if "llm" in summary:
        print("llm", summary["llm"])


if __name__ == "__main__":
    main()
