"""Paired analysis for the protocol-fidelity rerun. Cluster bootstrap
over base instances (semantics share a topology and fault seed, so the
two semantics rows of one base instance resample together)."""
import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RNG = random.Random(20261229)
B = 4000


def boot_ci(cluster_values):
    """cluster_values: list of lists of paired differences (one list per
    cluster). Returns (mean, lo, hi) percentile bootstrap over clusters,
    statistic = mean over all values in resampled clusters."""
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


def fmt(mean, lo, hi, nd=3):
    return f"{mean:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def analyse_f():
    RNG.seed(20261229)
    data = json.loads((HERE / "track_f_rows.json").read_text())
    rows = data["rows"]
    # index[(mode, agent)][instance] = row ; instance includes semantics
    idx = {}
    for r in rows:
        inst = (r["fault_family"], r["severity"], r["split"],
                r["reporting_semantics"], r["seed"])
        idx.setdefault((r["mode"], r["agent"]), {})[inst] = r
    agents = ("do_nothing", "rule_based", "rl_tabular")
    out = {"design": data["design"], "n_rows": len(rows), "modes": {}}
    for mode in ("surrogate", "protocol_fidelity"):
        m = {}
        for agent in agents:
            rs = list(idx[(mode, agent)].values())
            scored = [r for r in rs if not r["inert"]]
            m[agent] = {
                "n": len(rs), "inert": len(rs) - len(scored),
                "pass_raw": round(statistics.mean(r["success"] for r in rs), 4),
                "pass_scored": round(statistics.mean(
                    r["success"] for r in scored), 4) if scored else None,
                "n_scored": len(scored),
                "window_coverage": round(statistics.mean(
                    r["window_coverage"] for r in rs), 4),
                "baseline_window_coverage": round(statistics.mean(
                    r["baseline_window_coverage"] for r in rs), 4),
                "pdr": round(statistics.mean(r["pdr"] for r in rs), 4),
                "ctrl_packets": round(statistics.mean(
                    r["ctrl_total_packets"] for r in rs), 1),
                "energy_mc": round(statistics.mean(
                    r["total_energy_mc"] for r in rs), 1),
                "energy_mc_median": round(statistics.median(
                    r["total_energy_mc"] for r in rs), 1),
                "energy_mc_excl_hotspot": round(statistics.mean(
                    r["total_energy_mc"] for r in rs
                    if r["fault_family"] != "energy_hotspot"), 1),
                "harmful_per_ep": round(statistics.mean(
                    r["harmful_actions"] for r in rs), 4),
                "prevented_per_ep": round(statistics.mean(
                    r["prevented_harmful_actions"] for r in rs), 3),
                "writes_per_ep": round(statistics.mean(
                    r["writes"] for r in rs), 2),
                "reports_delivered_frac": round(
                    sum(r["reports_delivered"] for r in rs)
                    / max(1, sum(r["reports_generated"] for r in rs)), 4),
            }
            for sem in ("legacy_fixed_5s_phase_shift",
                        "corrected_variable_period"):
                srs = [r for r in rs if r["reporting_semantics"] == sem]
                m[agent][sem] = {
                    "pass_raw": round(statistics.mean(
                        r["success"] for r in srs), 4),
                    "pdr": round(statistics.mean(r["pdr"] for r in srs), 4),
                    "ctrl_packets": round(statistics.mean(
                        r["ctrl_total_packets"] for r in srs), 1),
                    "energy_mc": round(statistics.mean(
                        r["total_energy_mc"] for r in srs), 1),
                    "reports_delivered_frac": round(
                        sum(r["reports_delivered"] for r in srs)
                        / max(1, sum(r["reports_generated"] for r in srs)), 4),
                }
        # paired contrasts within mode, clustered by base instance
        contrasts = {}
        for a, b in (("rule_based", "do_nothing"), ("rl_tabular", "do_nothing"),
                     ("rule_based", "rl_tabular")):
            for metric in ("success", "window_coverage", "pdr",
                           "ctrl_total_packets", "total_energy_mc",
                           "harmful_actions"):
                clusters = {}
                for inst, ra in idx[(mode, a)].items():
                    rb = idx[(mode, b)][inst]
                    base = inst[:3] + (inst[4],)
                    clusters.setdefault(base, []).append(
                        float(ra[metric]) - float(rb[metric]))
                mean, lo, hi = boot_ci(list(clusters.values()))
                contrasts[f"{a}_minus_{b}:{metric}"] = {
                    "mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
                    "n_instances": sum(len(c) for c in clusters.values()),
                    "n_clusters": len(clusters)}
        m["contrasts"] = contrasts
        out["modes"][mode] = m
    # common non-inert subset pass, and mode change per agent (paired)
    common = {}
    for agent in agents:
        insts = [inst for inst in idx[("surrogate", agent)]
                 if not idx[("surrogate", agent)][inst]["inert"]
                 and not idx[("protocol_fidelity", agent)][inst]["inert"]]
        common[agent] = {
            "n_common": len(insts),
            "pass_surrogate": round(statistics.mean(
                idx[("surrogate", agent)][i]["success"] for i in insts), 4),
            "pass_pf": round(statistics.mean(
                idx[("protocol_fidelity", agent)][i]["success"]
                for i in insts), 4),
        }
    out["common_noninert"] = common
    # difference-in-differences of pass contrasts, pf minus surrogate
    did = {}
    for a, b in (("rule_based", "do_nothing"), ("rl_tabular", "do_nothing"),
                 ("rule_based", "rl_tabular")):
        clusters = {}
        for inst in idx[("surrogate", a)]:
            d_pf = (idx[("protocol_fidelity", a)][inst]["success"]
                    - idx[("protocol_fidelity", b)][inst]["success"])
            d_su = (idx[("surrogate", a)][inst]["success"]
                    - idx[("surrogate", b)][inst]["success"])
            base = inst[:3] + (inst[4],)
            clusters.setdefault(base, []).append(float(d_pf - d_su))
        mean, lo, hi = boot_ci(list(clusters.values()))
        did[f"{a}_minus_{b}"] = {"mean": round(mean, 4),
                                 "ci95": [round(lo, 4), round(hi, 4)]}
    out["pass_contrast_change_pf_minus_surrogate"] = did
    # per-family pass raw by mode/agent (descriptive)
    fam = {}
    for r in rows:
        fam.setdefault((r["fault_family"], r["mode"], r["agent"]),
                       []).append(r["success"])
    out["pass_by_family"] = {
        "|".join(k): {"n": len(v), "pass_raw": round(statistics.mean(v), 3)}
        for k, v in sorted(fam.items())}
    (HERE / "track_f_summary.json").write_text(json.dumps(out, indent=1))
    return out


def analyse_i():
    RNG.seed(20261230)
    data = json.loads((HERE / "track_i_rows.json").read_text())
    rows = data["rows"]
    idx = {}
    for r in rows:
        inst = (r["fault"], r["severity"], r["semantics"], r["split"],
                r["seed"])
        idx.setdefault(r["agent"], {})[inst] = r
    out = {"design": data["design"], "n_rows": len(rows), "agents": {}}
    for agent in ("decoupled", "co_control"):
        rs = list(idx[agent].values())
        out["agents"][agent] = {
            "n": len(rs),
            "epoch_pass": round(statistics.mean(
                r["epoch"]["passed"] for r in rs), 4),
            "epoch_coverage": round(statistics.mean(
                r["epoch"]["coverage"] for r in rs), 4),
            "epoch_pdr": round(statistics.mean(
                r["epoch"]["pdr"] for r in rs), 4),
            "epoch_energy_mc": round(statistics.mean(
                r["epoch"]["energy_mc"] for r in rs)),
            "epoch_propulsion_mc": round(statistics.mean(
                r["epoch"]["propulsion_mc"] for r in rs)),
            "pf_pass_proxy": round(statistics.mean(
                r["pf_pass_proxy"] for r in rs), 4),
            "pf_coverage": round(statistics.mean(
                r["pf_coverage"] for r in rs), 4),
            "pf_pdr": round(statistics.mean(r["pf_pdr"] for r in rs), 4),
            "pf_energy_mc_per_120s": round(statistics.mean(
                r["pf_energy_mc_per_120s"] for r in rs), 1),
            "pf_ctrl_per_120s": round(statistics.mean(
                r["pf_ctrl_packets_per_120s"] for r in rs), 1),
            "harmful_total": sum(r["epoch"]["harmful"] for r in rs),
            "collisions_total": sum(r["epoch"]["collisions"] for r in rs),
        }
        for sem in ("legacy_fixed_5s_phase_shift",
                    "corrected_variable_period"):
            srs = [r for r in rs if r["semantics"] == sem]
            out["agents"][agent][sem] = {
                "epoch_pass": round(statistics.mean(
                    r["epoch"]["passed"] for r in srs), 4),
                "pf_pass_proxy": round(statistics.mean(
                    r["pf_pass_proxy"] for r in srs), 4),
                "pf_coverage": round(statistics.mean(
                    r["pf_coverage"] for r in srs), 4),
                "pf_pdr": round(statistics.mean(r["pf_pdr"] for r in srs), 4),
                "pf_ctrl_per_120s": round(statistics.mean(
                    r["pf_ctrl_packets_per_120s"] for r in srs), 1),
                "pf_energy_mc_per_120s": round(statistics.mean(
                    r["pf_energy_mc_per_120s"] for r in srs), 1),
            }
    # paired co minus decoupled, clustered by base scenario (semantics pair)
    metrics = {
        "epoch_pass": lambda r: float(r["epoch"]["passed"]),
        "epoch_coverage": lambda r: r["epoch"]["coverage"],
        "epoch_pdr": lambda r: r["epoch"]["pdr"],
        "epoch_energy_mc": lambda r: float(r["epoch"]["energy_mc"]),
        "epoch_energy_ratio": None,
        "pf_pass_proxy": lambda r: float(r["pf_pass_proxy"]),
        "pf_coverage": lambda r: r["pf_coverage"],
        "pf_pdr": lambda r: r["pf_pdr"],
        "pf_energy_mc_per_120s": lambda r: r["pf_energy_mc_per_120s"],
        "pf_energy_ratio": None,
        "pf_ctrl_per_120s": lambda r: r["pf_ctrl_packets_per_120s"],
        # combined proxy: epoch propulsion (whole episode) plus pf radio
        # energy scaled from 120 s snapshots to the 450 s post-fault window
        "combined_energy_proxy_mc": lambda r: (
            r["epoch"]["propulsion_mc"]
            + r["pf_energy_mc_per_120s"] * 450.0 / 120.0),
        "combined_energy_ratio": None,
    }
    contrasts = {}
    for name, fn in metrics.items():
        clusters = {}
        for inst, rc in idx["co_control"].items():
            rd = idx["decoupled"][inst]
            if name == "epoch_energy_ratio":
                v = rc["epoch"]["energy_mc"] / rd["epoch"]["energy_mc"]
            elif name == "pf_energy_ratio":
                v = (rc["pf_energy_mc_per_120s"]
                     / rd["pf_energy_mc_per_120s"])
            elif name == "combined_energy_ratio":
                num = (rc["epoch"]["propulsion_mc"]
                       + rc["pf_energy_mc_per_120s"] * 450.0 / 120.0)
                den = (rd["epoch"]["propulsion_mc"]
                       + rd["pf_energy_mc_per_120s"] * 450.0 / 120.0)
                v = num / den
            else:
                v = fn(rc) - fn(rd)
            base = (inst[0], inst[1], inst[3], inst[4])
            clusters.setdefault(base, []).append(v)
        mean, lo, hi = boot_ci(list(clusters.values()))
        flat = [v for c in clusters.values() for v in c]
        contrasts[name] = {
            "mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "median": round(statistics.median(flat), 4),
            "wins": sum(1 for v in flat if v > 0),
            "losses": sum(1 for v in flat if v < 0),
            "ties": sum(1 for v in flat if v == 0),
            "n_instances": len(flat), "n_clusters": len(clusters)}
    out["co_minus_decoupled"] = contrasts
    # per-condition descriptive
    cond = {}
    for r in rows:
        cond.setdefault((r["fault"], r["agent"]), []).append(r)
    out["by_condition"] = {
        "|".join(k): {
            "n": len(v),
            "epoch_pass": round(statistics.mean(
                r["epoch"]["passed"] for r in v), 3),
            "pf_pass_proxy": round(statistics.mean(
                r["pf_pass_proxy"] for r in v), 3),
            "pf_coverage": round(statistics.mean(
                r["pf_coverage"] for r in v), 3),
            "pf_pdr": round(statistics.mean(r["pf_pdr"] for r in v), 3)}
        for k, v in sorted(cond.items())}
    (HERE / "track_i_summary.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import sys
    if "f" in sys.argv:
        print(json.dumps(analyse_f(), indent=1))
    if "i" in sys.argv:
        print(json.dumps(analyse_i(), indent=1))
