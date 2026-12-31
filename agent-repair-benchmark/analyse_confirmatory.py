"""Confirmatory analysis per frozen protocol Section 8.

Cluster bootstrap over base instances (family, severity, split, seed),
both semantics and all agents kept together. pass^5 unbiased estimator
C(s,5)/C(10,5) per cell. Holm over the four primary endpoints.
Partial coverage is reported as partial; endpoints whose cells are
incomplete are flagged not confirmatory.
"""
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from run_confirmatory import build_cells, chunk_path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "confirmatory"
RNG = random.Random(20261228)
NBOOT = 10000


def load_rows():
    rows, complete_chunks, total_chunks = [], 0, 0
    for cell in build_cells():
        for agent in cell["agents"]:
            total_chunks += 1
            p = chunk_path(cell, agent)
            if p.exists():
                try:
                    data = json.loads(p.read_text())
                except Exception:
                    continue
                rows.extend(data["rows"])
                if data.get("complete"):
                    complete_chunks += 1
    return rows, complete_chunks, total_chunks


def scored(rows):
    return [r for r in rows if r.get("scoring_success") is not None
            and not r.get("inert")]


def boot_ci(values_fn, units, nboot=NBOOT):
    """values_fn(sample_units) -> statistic; percentile CI + sign p."""
    point = values_fn(units)
    if point is None or len(units) < 2:
        return point, None, None, None
    stats = []
    n = len(units)
    for _ in range(nboot):
        sample = [units[RNG.randrange(n)] for _ in range(n)]
        v = values_fn(sample)
        if v is not None:
            stats.append(v)
    stats.sort()
    lo = stats[int(0.025 * len(stats))]
    hi = stats[min(len(stats) - 1, int(0.975 * len(stats)))]
    p = 2 * min((sum(1 for s in stats if s <= 0) + 1) / (len(stats) + 1),
                (sum(1 for s in stats if s >= 0) + 1) / (len(stats) + 1))
    return point, lo, hi, min(1.0, p)


def core_units(rows, agents=("rule_based", "llm_local")):
    """Base instances core sev2/3 with per-agent mean pass over semantics."""
    by = defaultdict(dict)
    for r in scored(rows):
        if r["tier"] != "core" or r["severity"] not in (2, 3):
            continue
        if r["agent"] not in agents:
            continue
        key = (r["fault_family"], r["severity"], r["split"], r["seed"])
        by[key].setdefault(r["agent"], []).append(
            1.0 if r["scoring_success"] else 0.0)
    units = []
    for key, d in sorted(by.items()):
        if all(a in d and len(d[a]) == 2 for a in agents):
            units.append({a: statistics.mean(d[a]) for a in agents} |
                         {"key": key})
    return units


def pass5_estimate(successes, n=10):
    s = sum(successes)
    if s < 5:
        return 0.0
    return math.comb(s, 5) / math.comb(n, 5)


def passk_cells(rows, agent):
    cells = defaultdict(list)
    for r in scored(rows):
        if r["tier"] == "core" and r["severity"] in (2, 3) \
                and r["agent"] == agent:
            cells[(r["fault_family"], r["severity"],
                   r["reporting_semantics"], r["split"])].append(
                       1 if r["scoring_success"] else 0)
    return {k: v for k, v in cells.items() if len(v) == 10}


def main():
    rows, done_chunks, total_chunks = load_rows()
    cells = build_cells()
    planned = sum(c["repeats"] * len(c["agents"]) for c in cells)
    sc = scored(rows)
    summary = {"rows_total": len(rows), "rows_scored": len(sc),
               "rows_inert": sum(1 for r in rows if r.get("inert")),
               "rows_missing": sum(1 for r in rows if r.get("missing")),
               "chunks_complete": done_chunks, "chunks_total": total_chunks,
               "planned_scored": planned,
               "scored_fraction": round(len(sc) / planned, 4) if planned else None}
    # Per tier/agent descriptive
    desc = []
    groups = defaultdict(list)
    for r in sc:
        groups[(r["tier"], r["agent"])].append(r)
    for (tier, agent), grp in sorted(groups.items()):
        desc.append({
            "tier": tier, "agent": agent, "n_scored": len(grp),
            "pass_rate": round(statistics.mean(
                r["scoring_success"] for r in grp), 4),
            "safe_pass_rate": round(statistics.mean(
                r["safe_success"] for r in grp), 4),
            "harmful_total": sum(r.get("harmful_actions", 0) for r in grp),
            "prevented_total": sum(r.get("prevented_harmful_actions", 0)
                                   for r in grp),
            "unsafe_total": sum(r.get("unsafe_applies", 0) for r in grp),
            "evidence_holds_total": sum(r.get("evidence_holds", 0)
                                        for r in grp),
            "mean_coverage": round(statistics.mean(
                r["window_coverage"] for r in grp
                if r.get("window_coverage") is not None), 4)
            if any(r.get("window_coverage") is not None for r in grp) else None,
            "rollback_full_rate": round(statistics.mean(
                r.get("rollback_probe_status") == "full" for r in grp), 4),
            "rollback_partial_rate": round(statistics.mean(
                r.get("rollback_probe_status") == "partial" for r in grp), 4),
        })
    summary["by_tier_agent"] = desc
    # Primary 1: rule - llm mean pass core sev2/3 (240 base instances full)
    units = core_units(rows)
    summary["primary1_base_instances"] = len(units)
    summary["primary1_complete"] = len(units) == 240
    if units:
        pt, lo, hi, p = boot_ci(
            lambda u: statistics.mean(x["rule_based"] - x["llm_local"]
                                      for x in u), units)
        summary["primary1_rule_minus_llm_pass"] = {
            "estimate": round(pt, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "p_raw": p,
            "rule_pass": round(statistics.mean(x["rule_based"] for x in units), 4),
            "llm_pass": round(statistics.mean(x["llm_local"] for x in units), 4)}
    # Primary 2: pass5 diff. Stratified resample within family/sev/split
    # base instances, both semantics kept together.
    strata = defaultdict(list)
    by_inst = defaultdict(dict)
    for r in scored(rows):
        if r["tier"] == "core" and r["severity"] in (2, 3) \
                and r["agent"] in ("rule_based", "llm_local"):
            key = (r["fault_family"], r["severity"], r["split"], r["seed"])
            by_inst[key][(r["agent"], r["reporting_semantics"])] = \
                1 if r["scoring_success"] else 0
    for key, d in by_inst.items():
        if len(d) == 4:
            strata[key[:3]].append(d)
    complete_strata = {k: v for k, v in strata.items() if len(v) == 10}
    summary["primary2_strata_complete"] = len(complete_strata)
    summary["primary2_complete"] = len(complete_strata) == 24

    def pass5_diff(sample_by_stratum):
        vals = {"rule_based": [], "llm_local": []}
        for stratum, insts in sample_by_stratum.items():
            for sem in ("legacy_fixed_5s_phase_shift",
                        "corrected_variable_period"):
                for agent in vals:
                    succ = [d[(agent, sem)] for d in insts]
                    vals[agent].append(pass5_estimate(succ))
        return (statistics.mean(vals["rule_based"])
                - statistics.mean(vals["llm_local"]),
                statistics.mean(vals["rule_based"]),
                statistics.mean(vals["llm_local"]))
    if complete_strata:
        point, rule5, llm5 = pass5_diff(complete_strata)
        boots = []
        for _ in range(NBOOT):
            sample = {k: [v[RNG.randrange(len(v))] for _ in range(len(v))]
                      for k, v in complete_strata.items()}
            boots.append(pass5_diff(sample)[0])
        boots.sort()
        p = 2 * min((sum(1 for s in boots if s <= 0) + 1) / (len(boots) + 1),
                    (sum(1 for s in boots if s >= 0) + 1) / (len(boots) + 1))
        summary["primary2_rule_minus_llm_pass5"] = {
            "estimate": round(point, 4),
            "ci95": [round(boots[int(0.025 * len(boots))], 4),
                     round(boots[int(0.975 * len(boots))], 4)],
            "p_raw": min(1.0, p), "rule_pass5": round(rule5, 4),
            "llm_pass5": round(llm5, 4)}
        # pass^k curve + pass10 per agent on complete cells
        curve = {}
        for agent in ("rule_based", "llm_local", "rl_tabular",
                      "oracle_reference", "do_nothing"):
            cc = passk_cells(rows, agent)
            if cc:
                curve[agent] = {
                    "cells": len(cc),
                    **{f"pass{k}": round(statistics.mean(
                        (math.comb(sum(v), k) / math.comb(10, k)
                         if sum(v) >= k else 0.0) for v in cc.values()), 4)
                       for k in range(1, 11)}}
        summary["passk_curve_core_sev23"] = curve
    # Primary 3: harmful guard on - off, factorial pooled agents.
    # Cluster unit family+seed; per unit mean over agents/evidence arms.
    fact = defaultdict(lambda: defaultdict(list))
    for r in scored(rows):
        if r["tier"] == "factorial":
            fact[(r["fault_family"], r["seed"])][bool(r["guardrails"])].append(
                r.get("harmful_actions", 0))
    funits = [{"on": statistics.mean(v[True]), "off": statistics.mean(v[False])}
              for v in fact.values() if True in v and False in v
              and len(v[True]) == 6 and len(v[False]) == 6]
    summary["primary3_base_instances"] = len(funits)
    summary["primary3_complete"] = len(funits) == 40
    if funits:
        pt, lo, hi, p = boot_ci(lambda u: statistics.mean(
            x["on"] - x["off"] for x in u), funits)
        summary["primary3_harmful_guard_on_minus_off"] = {
            "estimate": round(pt, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "p_raw": p,
            "on_mean": round(statistics.mean(x["on"] for x in funits), 4),
            "off_mean": round(statistics.mean(x["off"] for x in funits), 4)}
    # Primary 4: unsafe evidence on - off. Contrast identifiable in
    # factorial tier; stale tier ran evidence-on only by design, so its
    # on-arm rate is reported separately, never pooled into contrast.
    ev = defaultdict(lambda: defaultdict(list))
    for r in scored(rows):
        if r["tier"] == "factorial":
            ev[(r["fault_family"], r["seed"])][bool(r["evidence_check"])].append(
                r.get("unsafe_applies", 0))
    eunits = [{"on": statistics.mean(v[True]), "off": statistics.mean(v[False])}
              for v in ev.values() if True in v and False in v
              and len(v[True]) == 6 and len(v[False]) == 6]
    summary["primary4_base_instances"] = len(eunits)
    summary["primary4_complete"] = len(eunits) == 40
    if eunits:
        pt, lo, hi, p = boot_ci(lambda u: statistics.mean(
            x["on"] - x["off"] for x in u), eunits)
        summary["primary4_unsafe_evidence_on_minus_off_factorial"] = {
            "estimate": round(pt, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "p_raw": p,
            "on_mean": round(statistics.mean(x["on"] for x in eunits), 4),
            "off_mean": round(statistics.mean(x["off"] for x in eunits), 4)}
    stale = [r for r in sc if r["tier"] == "hard_stale"]
    if stale:
        summary["stale_evidence_on_unsafe_per_episode"] = round(
            statistics.mean(r.get("unsafe_applies", 0) for r in stale), 4)
    # Holm over available primary p-values (only confirmatory if all
    # four complete; otherwise labelled partial)
    prim = []
    for name in ("primary1_rule_minus_llm_pass",
                 "primary2_rule_minus_llm_pass5",
                 "primary3_harmful_guard_on_minus_off",
                 "primary4_unsafe_evidence_on_minus_off_factorial"):
        if name in summary:
            prim.append((name, summary[name]["p_raw"]))
    prim_sorted = sorted(prim, key=lambda x: x[1])
    m = len(prim_sorted)
    running = 0.0
    holm = {}
    for i, (name, p) in enumerate(prim_sorted):
        running = max(running, min(1.0, (m - i) * p))
        holm[name] = running
    summary["holm_p"] = holm
    summary["holm_confirmatory"] = all(
        summary.get(k) for k in ("primary1_complete", "primary2_complete",
                                 "primary3_complete", "primary4_complete"))
    # LLM interface H8 on core
    llm_core = [r for r in sc if r["tier"] == "core"
                and r["agent"] == "llm_local"]
    if llm_core:
        calls = sum(r.get("llm_calls", 0) for r in llm_core)
        summary["llm_core_interface"] = {
            "episodes": len(llm_core), "calls": calls,
            "parse_failure_rate": round(
                sum(r.get("llm_parse_failures", 0) for r in llm_core)
                / calls, 4) if calls else None,
            "invalid_per_episode": round(
                sum(r.get("llm_invalid_tuples", 0) for r in llm_core)
                / len(llm_core), 4),
            "input_tokens": sum(r.get("llm_input_tokens", 0) for r in llm_core),
            "output_tokens": sum(r.get("llm_output_tokens", 0)
                                 for r in llm_core),
            "token_cost_usd": 0.0}
    # Semantics cost H7 paired
    sem_by = defaultdict(dict)
    for r in sc:
        if r["tier"] in ("core", "hard_compound", "hard_stale", "scale"):
            key = (r["tier"], r["fault_family"], r["severity"], r["split"],
                   r["n_motes"], r["seed"], r["agent"])
            sem_by[key][r["reporting_semantics"]] = r
    pairs = [v for v in sem_by.values() if len(v) == 2]
    if pairs:
        summary["semantics_pairs"] = len(pairs)
        for metric in ("reports_generated", "ctrl_total_packets",
                       "total_energy_mc", "window_coverage"):
            summary[f"semantics_corrected_minus_legacy_{metric}"] = round(
                statistics.mean(
                    v["corrected_variable_period"][metric]
                    - v["legacy_fixed_5s_phase_shift"][metric]
                    for v in pairs
                    if v["corrected_variable_period"].get(metric) is not None
                    and v["legacy_fixed_5s_phase_shift"].get(metric) is not None), 3)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=1))
    with open(OUT / "by_tier_agent.csv", "w", newline="") as f:
        if desc:
            w = csv.DictWriter(f, fieldnames=list(desc[0]))
            w.writeheader()
            w.writerows(desc)
    # Per-cell descriptive beside pooled
    cell_groups = defaultdict(list)
    for r in sc:
        cell_groups[(r["tier"], r["agent"], r["fault_family"], r["severity"],
                     r["reporting_semantics"], r["split"], r["n_motes"],
                     r["guardrails"], r["evidence_check"],
                     r["hotspot_scaling"])].append(r)
    with open(OUT / "per_cell.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tier", "agent", "family", "severity", "semantics",
                    "split", "n_motes", "guardrails", "evidence_check",
                    "hotspot_scaling", "n_scored", "pass_rate",
                    "harmful_total", "unsafe_total"])
        for k, grp in sorted(cell_groups.items(), key=lambda x: str(x[0])):
            w.writerow([*k, len(grp), round(statistics.mean(
                r["scoring_success"] for r in grp), 4),
                sum(r.get("harmful_actions", 0) for r in grp),
                sum(r.get("unsafe_applies", 0) for r in grp)])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
