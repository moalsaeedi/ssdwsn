"""Paired analysis for the calibrated rerun.

Cluster bootstrap over base instances (semantics rows of one base
instance resample together), percentile 95% intervals, 4000 replicates.
Pass contrasts also get exact McNemar p-values on discordant pairs;
continuous contrasts get Wilcoxon signed-rank p-values where defined.
"""
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RNG = random.Random(20261229)
B = 4000


def boot_ci(cluster_values):
    flat = [v for c in cluster_values for v in c]
    mean = statistics.mean(flat)
    n = len(cluster_values)
    stats = []
    for _ in range(B):
        vals = []
        for _ in range(n):
            vals.extend(cluster_values[RNG.randrange(n)])
        stats.append(statistics.mean(vals))
    stats.sort()
    return mean, stats[int(0.025 * B)], stats[int(0.975 * B) - 1]


def mcnemar_exact(pairs):
    """pairs: list of (a,b) booleans. Exact two-sided p."""
    from math import comb
    b = sum(1 for a, bb in pairs if a and not bb)
    c = sum(1 for a, bb in pairs if bb and not a)
    n = b + c
    if n == 0:
        return {"discordant_a_only": b, "discordant_b_only": c, "p": 1.0}
    k = min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"discordant_a_only": b, "discordant_b_only": c,
            "p": round(p, 6)}


def wilcoxon_p(diffs):
    nz = [d for d in diffs if d != 0]
    if len(nz) < 6:
        return None
    try:
        from scipy.stats import wilcoxon
        return round(float(wilcoxon(nz).pvalue), 6)
    except Exception:
        return None


def contrast(idx, a, b, metric, cluster_key):
    clusters = {}
    pairs = []
    diffs = []
    for inst, ra in idx[a].items():
        if inst not in idx[b]:
            continue
        rb = idx[b][inst]
        d = float(ra[metric]) - float(rb[metric])
        diffs.append(d)
        clusters.setdefault(cluster_key(inst), []).append(d)
        if metric in ("success", "pf_pass_proxy"):
            pairs.append((bool(ra[metric]), bool(rb[metric])))
    mean, lo, hi = boot_ci(list(clusters.values()))
    out = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
           "n_instances": len(diffs), "n_clusters": len(clusters),
           "wins": sum(1 for d in diffs if d > 0),
           "losses": sum(1 for d in diffs if d < 0),
           "ties": sum(1 for d in diffs if d == 0)}
    if pairs:
        out["mcnemar"] = mcnemar_exact(pairs)
    else:
        out["wilcoxon_p"] = wilcoxon_p(diffs)
    return out


def analyse_f():
    RNG.seed(20261229)
    data = json.loads((HERE / "track_f_rows.json").read_text())
    rows = data["rows"]
    idx = {}
    for r in rows:
        inst = (r["fault_family"], r["severity"], r["split"],
                r["reporting_semantics"], r["seed"])
        idx.setdefault(r["arm"], {})[inst] = r
    arms = list(idx)
    out = {"design": data["design"], "n_rows": len(rows), "arms": {}}
    for arm in arms:
        rs = list(idx[arm].values())
        scored = [r for r in rs if not r["inert"]]
        fam_pass = {}
        for fam in sorted({r["fault_family"] for r in rs}):
            frs = [r for r in rs if r["fault_family"] == fam]
            fam_pass[fam] = {
                "n": len(frs),
                "pass_raw": round(statistics.mean(
                    r["success"] for r in frs), 4),
                "window_coverage": round(statistics.mean(
                    r["window_coverage"] for r in frs), 4)}
        out["arms"][arm] = {
            "n": len(rs), "inert": len(rs) - len(scored),
            "pass_raw": round(statistics.mean(r["success"] for r in rs), 4),
            "pass_scored": round(statistics.mean(
                r["success"] for r in scored), 4) if scored else None,
            "window_coverage": round(statistics.mean(
                r["window_coverage"] for r in rs), 4),
            "baseline_window_coverage": round(statistics.mean(
                r["baseline_window_coverage"] for r in rs), 4),
            "pdr": round(statistics.mean(r["pdr"] for r in rs), 4),
            "orphaned": round(statistics.mean(
                r["orphaned_live_nodes"] for r in rs), 3),
            "ctrl_packets": round(statistics.mean(
                r["ctrl_total_packets"] for r in rs), 1),
            "energy_mc_median": round(statistics.median(
                r["total_energy_mc"] for r in rs), 1),
            "energy_mc_mean_excl_hotspot": round(statistics.mean(
                r["total_energy_mc"] for r in rs
                if r["fault_family"] != "energy_hotspot"), 1),
            "writes_per_ep": round(statistics.mean(
                r["writes"] for r in rs), 2),
            "true_harmful_per_ep": round(statistics.mean(
                r["true_harmful_executed"] for r in rs), 4),
            "true_prevented_per_ep": round(statistics.mean(
                r["true_prevented"] for r in rs), 3),
            "pf_parent_repairs_per_ep": round(statistics.mean(
                r.get("pf_parent_repairs") or 0 for r in rs), 2),
            "pf_dio_tx_per_ep": round(statistics.mean(
                r.get("pf_dio_tx") or 0 for r in rs), 1),
            "pf_dao_tx_per_ep": round(statistics.mean(
                r.get("pf_dao_tx") or 0 for r in rs), 1),
            "pf_dis_tx_per_ep": round(statistics.mean(
                r.get("pf_dis_tx") or 0 for r in rs), 1),
            "reports_delivered_frac": round(
                sum(r["reports_delivered"] for r in rs)
                / max(1, sum(r["reports_generated"] for r in rs)), 4),
            "by_family": fam_pass,
        }
        if any("telemetry_obs_age_mean_s" in r for r in rs):
            trs = [r for r in rs if "telemetry_obs_age_mean_s" in r]
            out["arms"][arm]["telemetry"] = {
                "obs_age_mean_s": round(statistics.mean(
                    r["telemetry_obs_age_mean_s"] for r in trs), 2),
                "refresh_attempts_per_ep": round(statistics.mean(
                    r["telemetry_refresh_attempts"] for r in trs), 2),
                "refresh_successes_per_ep": round(statistics.mean(
                    r["telemetry_refresh_successes"] for r in trs), 2),
                "refresh_ctrl_packets_per_ep": round(statistics.mean(
                    r["telemetry_refresh_ctrl_packets"] for r in trs), 1),
            }
    pairs = [("rule_omniscient", "do_nothing"),
             ("rpl_only", "do_nothing"),
             ("rule_costly", "do_nothing"),
             ("rule_costly", "rule_omniscient"),
             ("rule_rpl_costly", "rpl_only"),
             ("rule_rpl_costly", "rule_costly"),
             ("rule_rpl_costly", "do_nothing"),
             ("rule_omniscient", "rpl_only")]
    out["contrasts"] = {}
    for a, b in pairs:
        if a not in idx or b not in idx:
            continue
        for metric in ("success", "window_coverage", "pdr",
                       "ctrl_total_packets", "orphaned_live_nodes"):
            out["contrasts"][f"{a}_minus_{b}:{metric}"] = contrast(
                idx, a, b, metric,
                lambda inst: inst[:3] + (inst[4],))
    (HERE / "track_f_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items()
                           if kk != "by_family"}
                      for k, v in out["arms"].items()}, indent=1))
    for k, v in out["contrasts"].items():
        if ":success" in k or ":window_coverage" in k:
            print(k, v)


def analyse_i():
    RNG.seed(20261229)
    data = json.loads((HERE / "track_i_rows.json").read_text())
    rows = data["rows"]
    idx = {}
    for r in rows:
        inst = (r["fault"], r["severity"], r["split"],
                r["semantics"], r["seed"])
        key = r["agent"] + ("_rpl" if r["rpl_self_healing"] else "_norpl")
        idx.setdefault(key, {})[inst] = r
    out = {"design": data["design"], "n_rows": len(rows), "arms": {}}
    for arm, insts in idx.items():
        rs = list(insts.values())
        out["arms"][arm] = {
            "n": len(rs),
            "epoch_pass": round(statistics.mean(
                r["epoch"]["passed"] for r in rs), 4),
            "epoch_coverage": round(statistics.mean(
                r["epoch"]["coverage"] for r in rs), 4),
            "epoch_pdr": round(statistics.mean(
                r["epoch"]["pdr"] for r in rs), 4),
            "epoch_ctrl_packets": round(statistics.mean(
                r["epoch"]["ctrl_packets"] for r in rs), 1),
            "epoch_energy_mc": round(statistics.mean(
                r["epoch"]["energy_mc"] for r in rs), 1),
            "epoch_propulsion_mc": round(statistics.mean(
                r["epoch"]["propulsion_mc"] for r in rs), 1),
            "pf_pass_proxy": round(statistics.mean(
                r["pf_pass_proxy"] for r in rs), 4),
            "pf_coverage": round(statistics.mean(
                r["pf_coverage"] for r in rs), 4),
            "pf_pdr": round(statistics.mean(r["pf_pdr"] for r in rs), 4),
            "pf_ctrl_per_120s": round(statistics.mean(
                r["pf_ctrl_packets_per_120s"] for r in rs), 1),
            "pf_energy_mc_per_120s": round(statistics.mean(
                r["pf_energy_mc_per_120s"] for r in rs), 1),
            "pf_parent_repairs_per_120s": round(statistics.mean(
                r["pf_parent_repairs_per_120s"] for r in rs), 2),
        }
    pairs = [("co_control_norpl", "decoupled_norpl"),
             ("co_control_rpl", "decoupled_rpl"),
             ("co_control_rpl", "do_nothing_rpl"),
             ("decoupled_rpl", "do_nothing_rpl"),
             ("decoupled_rpl", "decoupled_norpl"),
             ("co_control_rpl", "co_control_norpl"),
             ("co_control_costly_rpl", "co_control_rpl"),
             ("decoupled_costly_rpl", "decoupled_rpl"),
             ("co_control_costly_rpl", "decoupled_costly_rpl")]
    out["contrasts"] = {}
    for a, b in pairs:
        if a not in idx or b not in idx:
            continue
        for metric in ("pf_pass_proxy", "pf_coverage", "pf_pdr",
                       "pf_ctrl_packets_per_120s",
                       "pf_energy_mc_per_120s"):
            out["contrasts"][f"{a}_minus_{b}:{metric}"] = contrast(
                idx, a, b, metric,
                lambda inst: inst[:3] + (inst[4],))
    (HERE / "track_i_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["arms"], indent=1))
    for k, v in out["contrasts"].items():
        print(k, v)


if __name__ == "__main__":
    which = sys.argv[1:] or ["f", "i"]
    if "f" in which:
        analyse_f()
    if "i" in which:
        analyse_i()
