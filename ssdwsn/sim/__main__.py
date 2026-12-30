"""Command line interface.

    python -m ssdwsn.sim list
    python -m ssdwsn.sim run  -c examples/scenarios/grid49.json
    python -m ssdwsn.sim run  -c scenario.json --controllers shortest-path my-proposal \\
                              --plugin examples/my_controller.py --seeds 1 2 3 4 5 -j 4 -o results/exp1
    python -m ssdwsn.sim run  --set topology.nodes=100 --set traffic.interval=2
"""

import argparse
import json
import math
import sys

from ssdwsn.sim.config import SimConfig, set_path
from ssdwsn.sim.controller import CONTROLLERS
from ssdwsn.sim.experiment import (KEY_METRICS, format_table, load_plugins, paired_comparison,
                                   run_experiment)


def _parse_value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ssdwsn.sim",
                                 description="Deterministic discrete-event SD-WSN simulator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ls = sub.add_parser("list", help="list registered controllers")
    ls.add_argument("--plugin", action="append", default=[], help="module or .py file registering controllers")

    run = sub.add_parser("run", help="run an experiment (controllers x seeds)")
    run.add_argument("-c", "--config", help="scenario JSON file")
    run.add_argument("--controllers", nargs="+", help="controllers to compare (first = baseline)")
    run.add_argument("--seeds", nargs="+", type=int, help="seeds")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="override a config value, e.g. --set traffic.interval=2")
    run.add_argument("--plugin", action="append", default=[], help="module or .py file registering controllers")
    run.add_argument("-j", "--jobs", type=int, default=1, help="parallel processes")
    run.add_argument("-o", "--out", help="output directory (csv/json results)")
    run.add_argument("--metrics", nargs="+", help="metrics to print")
    run.add_argument("--no-series", action="store_true", help="do not keep time series")
    args = ap.parse_args(argv)

    if args.cmd == "list":
        load_plugins(args.plugin)
        for name in sorted(CONTROLLERS):
            doc = (CONTROLLERS[name].__doc__ or "").strip().splitlines()
            print("%-18s %s" % (name, doc[0] if doc else ""))
        return 0

    cfg = SimConfig.from_json(args.config) if args.config else SimConfig()
    for kv in args.set:
        if "=" not in kv:
            ap.error("--set expects KEY=VALUE, got %r" % kv)
        k, v = kv.split("=", 1)
        set_path(cfg, k, _parse_value(v))
    cfg.validate()

    def progress(i, n, s):
        print("[%d/%d] %-18s seed=%-4s pdr=%.3f delay=%.1fms energy=%.3fJ (%.1fs)"
              % (i, n, s["controller"], s["seed"], s["pdr"], s["delay_mean_ms"],
                 s["energy_mean_j"], s.get("wall_time_s", math.nan)), file=sys.stderr)

    controllers = args.controllers or cfg.controllers
    runs, summary = run_experiment(cfg, controllers, args.seeds, jobs=args.jobs, plugins=args.plugin,
                                   out_dir=args.out, keep_series=not args.no_series, progress=progress)
    print(format_table(summary, args.metrics))
    if len(controllers) > 1:
        base = controllers[0]
        print("\npaired difference vs %s (mean ± 95%% CI over seeds, * = significant):" % base)
        for m in (args.metrics or ["pdr", "delay_mean_ms", "energy_mean_j", "control_frames"]):
            cmp = paired_comparison(runs, base, m)
            cells = ["%s: %+.4g ± %.3g%s" % (c, v["mean_diff"], v["ci95"] if not math.isnan(v["ci95"]) else 0,
                                             "*" if v["significant"] else "") for c, v in cmp.items()]
            print("  %-22s %s" % (m, "   ".join(cells)))
    if args.out:
        print("\nresults written to %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
