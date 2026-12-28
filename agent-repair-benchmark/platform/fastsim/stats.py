"""Repeat harness statistics. No scipy dependency in the core path.

Rules enforced here, per programme requirements: at least five repeats per
condition, pass^k (all repeats succeed) reported beside averages, and
paired comparisons on common seeds.
"""
import math
import statistics


def mean_ci(values, confidence=0.95):
    """Mean with t-based CI. Returns (mean, lo, hi, n)."""
    vals = [v for v in values if v is not None]
    n = len(vals)
    if n == 0:
        return (None, None, None, 0)
    m = statistics.mean(vals)
    if n == 1:
        return (m, m, m, 1)
    sd = statistics.stdev(vals)
    # t critical values for 95% two-sided, df 1..30, then normal approx.
    t95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262,
           2.201, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101,
           2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052,
           2.048, 2.045, 2.042]
    tcrit = t95[n - 2] if n - 1 <= 30 else 1.96
    half = tcrit * sd / math.sqrt(n)
    return (m, m - half, m + half, n)


def pass_k(successes):
    """All-repeats success for one condition. successes: list of bool, len k."""
    return 1.0 if successes and all(successes) else 0.0


def summarise(runs, success_fn=None):
    """runs: list of RunResult for one condition, one per seed.
    Raises if fewer than five repeats, so underpowered cells cannot be
    reported by accident."""
    if len(runs) < 5:
        raise ValueError(f"need at least 5 repeats per condition, got {len(runs)}")
    keys = runs[0].metrics.keys()
    out = {k: mean_ci([r.metrics[k] for r in runs]) for k in keys
           if isinstance(runs[0].metrics[k], (int, float))}
    if success_fn is not None:
        succ = [bool(success_fn(r)) for r in runs]
        out["pass_rate"] = (statistics.mean(succ), None, None, len(succ))
        out[f"pass^{len(succ)}"] = (pass_k(succ), None, None, len(succ))
    return out


def paired_effect(baseline_runs, treatment_runs, metric):
    """Paired by seed: mean difference, 95% CI, Cohen dz, sign count.
    Use Wilcoxon signed-rank from scipy in analysis scripts for p-values,
    with Holm correction across metrics, see REPORT.md."""
    base = {r.seed: r.metrics[metric] for r in baseline_runs}
    diffs = [r.metrics[metric] - base[r.seed] for r in treatment_runs
             if r.seed in base and r.metrics[metric] is not None
             and base[r.seed] is not None]
    if len(diffs) < 5:
        raise ValueError("need at least 5 paired seeds")
    m, lo, hi, n = mean_ci(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    return {"metric": metric, "n_pairs": n, "mean_diff": m, "ci95": (lo, hi),
            "cohen_dz": (m / sd if sd else None),
            "wins": sum(1 for d in diffs if d > 0),
            "losses": sum(1 for d in diffs if d < 0)}
