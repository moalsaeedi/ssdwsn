"""Multi-seed experiments with confidence intervals.

An experiment compares *variants*: every controller combined with every node
class (data plane), each run on the *same* seeds. A seed fixes the topology
(random deployments), shadowing, traffic arrivals and source selection, so the
comparison uses common random numbers and differences can be tested with a
paired t-test across seeds.

A variant is named after what the experiment varies: the controller (one node
class, the usual case), the node class (one controller), or
``controller+node`` (both).
"""

import csv
import importlib
import importlib.util
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from ssdwsn.sim.config import SimConfig
from ssdwsn.sim.network import Network
from ssdwsn.sim.trace import Tracer

# two-sided 95% Student-t critical values, df = 1..30
_T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t95(df):
    if df <= 0:
        return math.nan
    return _T95[df - 1] if df <= 30 else 1.96 + 2.4 / df


def mean_ci(values):
    vals = [v for v in values if isinstance(v, (int, float)) and not math.isnan(v)]
    n = len(vals)
    if n == 0:
        return math.nan, math.nan, math.nan, 0
    m = sum(vals) / n
    if n == 1:
        return m, 0.0, math.nan, 1
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    return m, sd, t95(n - 1) * sd / math.sqrt(n), n


def load_plugins(plugins):
    """Import modules (dotted names or .py paths) that register controllers or node classes."""
    for p in plugins or []:
        if p.endswith(".py") or os.path.sep in p:
            name = "ssdwsn_plugin_" + os.path.splitext(os.path.basename(p))[0]
            if name in sys.modules:
                continue
            spec = importlib.util.spec_from_file_location(name, p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        else:
            importlib.import_module(p)


def variant_name(controller, node, controllers, nodes):
    """The name of one compared variant (see the module docstring)."""
    if len(nodes) <= 1:
        return controller
    if len(controllers) <= 1:
        return node
    return "%s+%s" % (controller, node)


def variants(controllers, nodes):
    """``[(variant, controller, node)]`` in run order; the first is the baseline."""
    return [(variant_name(c, n, controllers, nodes), c, n) for c in controllers for n in nodes]


def variant_of(run):
    return run.get("variant") or run["controller"]


def _run_one(task):
    cfg_dict, variant, controller, node, seed, plugins, keep_series, trace_dir = task
    load_plugins(plugins)
    cfg = SimConfig.from_dict(cfg_dict)
    tracer = None
    if trace_dir:
        os.makedirs(trace_dir, exist_ok=True)
        tracer = Tracer(os.path.join(trace_dir, "%s_%s_seed%d.jsonl" % (cfg.name, variant, seed)))
    net = Network(cfg, controller, seed=seed, node_class=node, trace=tracer)
    try:
        summary = net.run()
    finally:
        if tracer is not None:
            tracer.close()
    summary["variant"] = variant
    return summary, (net.metrics.samples if keep_series else None)


def run_experiment(cfg, controllers=None, seeds=None, jobs=1, plugins=None, out_dir=None,
                   keep_series=True, progress=None, trace_dir=None, nodes=None):
    """Run ``controllers`` x ``nodes`` x ``seeds`` and return ``(runs, summary)``.

    ``nodes`` are node-class names (default: the scenario's ``nodes``).
    ``runs`` is a list of per-run metric dicts (with ``controller``, ``node``,
    ``variant`` and ``seed``), ``summary`` maps variant -> metric ->
    {mean, std, ci95, n}; the first variant is the baseline. With
    ``trace_dir`` every run writes a JSON Lines packet trace there (see
    ssdwsn.sim.trace).
    """
    if not isinstance(cfg, SimConfig):
        cfg = SimConfig.from_dict(cfg)
    controllers = list(controllers or cfg.controllers)
    nodes = list(nodes or cfg.nodes)
    seeds = list(seeds or cfg.seeds)
    load_plugins(plugins)
    cfg_dict = cfg.to_dict()
    arms = variants(controllers, nodes)
    tasks = [(cfg_dict, v, c, n, s, plugins, keep_series, trace_dir) for v, c, n in arms for s in seeds]
    results = []
    if jobs and jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for i, r in enumerate(ex.map(_run_one, tasks)):
                results.append(r)
                if progress:
                    progress(i + 1, len(tasks), r[0])
    else:
        for i, t in enumerate(tasks):
            r = _run_one(t)
            results.append(r)
            if progress:
                progress(i + 1, len(tasks), r[0])
    runs = [r[0] for r in results]
    summary = summarize(runs)
    if out_dir:
        write_results(out_dir, cfg, runs, summary, [r[1] for r in results] if keep_series else None,
                      baseline=arms[0][0])
    return runs, summary


def run_sweep(cfg, param, values, controllers=None, seeds=None, jobs=1, plugins=None, progress=None,
              nodes=None):
    """Repeat the experiment for every value of the configuration key ``param``
    (dotted, e.g. ``traffic.interval``). Returns ``[(value, runs, summary)]``."""
    if not isinstance(cfg, SimConfig):
        cfg = SimConfig.from_dict(cfg)
    out = []
    for v in values:
        c = cfg.copy(**{param: v})
        c.name = "%s_%s=%s" % (cfg.name, param, v)
        runs, summary = run_experiment(c, controllers, seeds, jobs=jobs, plugins=plugins,
                                       keep_series=False, progress=progress, nodes=nodes)
        for r in runs:
            r["sweep_param"], r["sweep_value"] = param, v
        out.append((v, runs, summary))
    return out


def sweep_paired(results, variant, metric):
    """Paired differences (value - first value) of ``metric`` for one variant over
    the seeds the sweep values share: ``{value: {"mean_diff", "ci95", "n", "significant"}}``."""
    def by_seed(runs):
        return {r["seed"]: r.get(metric) for r in runs if variant_of(r) == variant}
    first = by_seed(results[0][1])
    out = {}
    for v, runs, _ in results[1:]:
        cur = by_seed(runs)
        diffs = [cur[s] - first[s] for s in cur if s in first
                 and all(isinstance(x, (int, float)) and not math.isnan(x) for x in (cur[s], first[s]))]
        m, sd, ci, n = mean_ci(diffs)
        out[v] = {"mean_diff": m, "ci95": ci, "n": n, "significant": n >= 2 and not math.isnan(ci) and abs(m) > ci}
    return out


def write_sweep_csv(path, param, results, metrics=None):
    """Long-format CSV: param, value, controller, node, metric, mean, std, ci95, n."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["param", "value", "controller", "node", "metric", "mean", "std", "ci95", "n"])
        for v, runs, summary in results:
            parts = variant_parts(runs)
            for var, ms in summary.items():
                ctrl, node = parts.get(var, (var, ""))
                for m, st in sorted(ms.items()):
                    if metrics and m not in metrics:
                        continue
                    w.writerow([param, v, ctrl, node, m, st["mean"], st["std"], st["ci95"], st["n"]])


def variant_parts(runs):
    """variant -> (controller, node) of the runs."""
    return {variant_of(r): (r["controller"], r.get("node", "")) for r in runs}


def numeric_metrics(runs):
    keys = []
    for r in runs:
        for k, v in r.items():
            if k not in keys and isinstance(v, (int, float)) and not isinstance(v, bool) and k != "seed":
                keys.append(k)
    return keys


def summarize(runs):
    keys = numeric_metrics(runs)
    out = {}
    for c in dict.fromkeys(variant_of(r) for r in runs):
        rows = [r for r in runs if variant_of(r) == c]
        out[c] = {}
        for k in keys:
            m, sd, ci, n = mean_ci([r.get(k, math.nan) for r in rows])
            out[c][k] = {"mean": m, "std": sd, "ci95": ci, "n": n}
    return out


def paired_comparison(runs, baseline, metric):
    """Paired differences (variant - baseline variant) of ``metric`` over common seeds."""
    base = {r["seed"]: r.get(metric) for r in runs if variant_of(r) == baseline}
    res = {}
    for c in dict.fromkeys(variant_of(r) for r in runs):
        if c == baseline:
            continue
        diffs = [r.get(metric) - base[r["seed"]] for r in runs
                 if variant_of(r) == c and r["seed"] in base
                 and isinstance(r.get(metric), (int, float)) and isinstance(base[r["seed"]], (int, float))
                 and not math.isnan(r.get(metric)) and not math.isnan(base[r["seed"]])]
        m, sd, ci, n = mean_ci(diffs)
        significant = (n >= 2 and not math.isnan(ci) and abs(m) > ci)
        res[c] = {"mean_diff": m, "ci95": ci, "n": n, "significant": significant}
    return res


KEY_METRICS = ["pdr", "delay_mean_ms", "delay_p95_ms", "throughput_bps", "energy_mean_j",
               "energy_comm_mean_j", "energy_per_delivered_mj", "control_overhead_ratio",
               "control_frames", "first_node_death_s", "alive_fraction"]


def format_table(summary, metrics=None):
    metrics = [m for m in (metrics or KEY_METRICS) if any(m in v for v in summary.values())]
    ctrls = list(summary)
    w0 = max([len("metric")] + [len(m) for m in metrics])
    cols = [max(len(c), 22) for c in ctrls]
    lines = ["%-*s  %s" % (w0, "metric", "  ".join("%-*s" % (w, c) for w, c in zip(cols, ctrls)))]
    for m in metrics:
        stats = [summary[c].get(m) for c in ctrls]
        d = row_decimals((st["mean"], st["ci95"]) for st in stats if st is not None)
        cells = []
        for w, st in zip(cols, stats):
            if st is None or math.isnan(st["mean"]):
                cells.append("%-*s" % (w, "n/a"))
            else:
                cells.append("%-*s" % (w, fmt_ci(st["mean"], st["ci95"], decimals=d)))
        lines.append("%-*s  %s" % (w0, m, "  ".join(cells)))
    return "\n".join(lines)


def ci_decimals(mean, ci):
    """Decimal places that round ``ci`` to two significant digits (None without a CI)."""
    if ci is None or math.isnan(ci) or math.isnan(mean):
        return None
    if ci == 0:
        return 0 if float(mean).is_integer() else 3
    return min(6, max(0, 1 - math.floor(math.log10(abs(ci)))))


def row_decimals(pairs):
    """The decimal places for a row of ``(mean, ci)`` cells: the finest any cell needs,
    so that the values of one metric line up (``1470.0 ± 10.0  1477.9 ± 9.7``)."""
    ds = [d for d in (ci_decimals(m, c) for m, c in pairs) if d is not None]
    return max(ds) if ds else None


def fmt_ci(mean, ci, sign=False, decimals=None):
    """``mean ± ci`` with the interval rounded to two significant digits and the
    mean to the same decimal place (``0.9570 ± 0.0056``, ``10.5 ± 3.3``), or to
    ``decimals`` places when given."""
    if ci is None or math.isnan(ci):
        s = _fmt(mean)
        return ("+" + s) if sign and mean >= 0 else s
    d = ci_decimals(mean, ci) if decimals is None else decimals
    if round(mean, d) == 0:
        mean = 0.0          # no "-0.000"
    return "%s ± %.*f" % (("%+.*f" if sign else "%.*f") % (d, mean), d, ci)


def _fmt(v):
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1000:
        return "%.0f" % v
    if a >= 10:
        return "%.1f" % v
    if a >= 0.1:
        return "%.3f" % v
    return "%.4g" % v


def write_results(out_dir, cfg, runs, summary, series=None, baseline=None):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    keys = ["controller", "node", "seed"] + numeric_metrics(runs)
    with open(os.path.join(out_dir, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in runs:
            w.writerow(r)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["controller", "node", "metric", "mean", "std", "ci95", "n"])
        parts = variant_parts(runs)
        for c, ms in summary.items():
            ctrl, node = parts.get(c, (c, ""))
            for m, st in ms.items():
                w.writerow([ctrl, node, m, st["mean"], st["std"], st["ci95"], st["n"]])
    comparisons = {}
    if baseline is not None and len(summary) > 1:
        comparisons = {m: paired_comparison(runs, baseline, m) for m in KEY_METRICS}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"summary": summary, "baseline": baseline, "paired_vs_baseline": comparisons,
                   "variants": {v: {"controller": c, "node": n} for v, (c, n) in variant_parts(runs).items()}},
                  f, indent=2, default=lambda o: None)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(format_table(summary) + "\n")
    if series:
        sdir = os.path.join(out_dir, "timeseries")
        os.makedirs(sdir, exist_ok=True)
        for r, ser in zip(runs, series):
            if not ser:
                continue
            path = os.path.join(sdir, "%s_seed%s.csv" % (variant_of(r), r["seed"]))
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(ser[0]))
                w.writeheader()
                w.writerows(ser)
