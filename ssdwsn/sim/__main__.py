"""Command line interface.

    python -m ssdwsn.sim list
    python -m ssdwsn.sim run  -c examples/scenarios/grid49.json
    python -m ssdwsn.sim run  -c scenario.json --controllers shortest-path my-proposal \\
                              --plugin examples/my_controller.py --seeds 1 2 3 4 5 -j 4 -o results/exp1
    python -m ssdwsn.sim run  --set topology.nodes=100 --set traffic.interval=2
    python -m ssdwsn.sim run  -c scenario.json --trace traces/      # JSONL packet traces
    python -m ssdwsn.sim sweep -c scenario.json --param traffic.interval --values 1 2 5 10 \
                               --controllers shortest-path link-quality -j 8 -o sweep.csv
    python -m ssdwsn.sim replay -c examples/scenarios/testbed_faults.json --controller link-quality \
                                --seed 1 -o replay.html --video replay.mp4 --experiment -j 8
"""

import argparse
import json
import math
import shlex
import sys

from ssdwsn.sim.config import SimConfig, set_path
from ssdwsn.sim.controller import CONTROLLERS
from ssdwsn.sim.experiment import (format_table, load_plugins, paired_comparison,
                                   run_experiment, run_sweep, write_sweep_csv)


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
    run.add_argument("--trace", metavar="DIR", help="write a JSON Lines packet trace per run to DIR")

    sw = sub.add_parser("sweep", help="repeat the experiment over values of one parameter")
    sw.add_argument("-c", "--config", help="scenario JSON file")
    sw.add_argument("--param", required=True, help="dotted configuration key, e.g. traffic.interval")
    sw.add_argument("--values", nargs="+", required=True, help="values (JSON literals)")
    sw.add_argument("--controllers", nargs="+", help="controllers to compare")
    sw.add_argument("--seeds", nargs="+", type=int, help="seeds")
    sw.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    sw.add_argument("--plugin", action="append", default=[], help="module or .py file registering controllers")
    sw.add_argument("-j", "--jobs", type=int, default=1, help="parallel processes")
    sw.add_argument("-o", "--out", help="CSV file (long format) for the results")
    sw.add_argument("--metrics", nargs="+", default=["pdr", "delay_mean_ms", "energy_mean_j"],
                    help="metrics to print")
    rp = sub.add_parser("replay", help="visual replay of one run: interactive HTML player, optional MP4")
    rp.add_argument("-c", "--config", help="scenario JSON file")
    rp.add_argument("--controller", help="controller to replay (default: the scenario's first)")
    rp.add_argument("--seed", type=int, help="seed to replay (default: the scenario's first)")
    rp.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    rp.add_argument("--plugin", action="append", default=[], help="module or .py file registering controllers")
    rp.add_argument("-o", "--out", help="HTML file (default: <scenario>_<controller>_seed<seed>.html)")
    rp.add_argument("--json", metavar="FILE", help="also save the replay data as JSON")
    rp.add_argument("--video", metavar="MP4", help="also render an MP4 (needs the playwright package and ffmpeg)")
    rp.add_argument("--video-seconds", type=float, default=60.0, help="length of the run in the video (s)")
    rp.add_argument("--fps", type=int, default=30, help="video frame rate")
    rp.add_argument("--chromium", metavar="PATH", help="Chromium binary for --video (default: playwright's)")
    rp.add_argument("--experiment", action="store_true",
                    help="also run controllers x seeds and add the result table")
    rp.add_argument("--controllers", nargs="+", help="controllers for --experiment (default: the scenario's)")
    rp.add_argument("--seeds", nargs="+", type=int, help="seeds for --experiment (default: the scenario's)")
    rp.add_argument("-j", "--jobs", type=int, default=1, help="parallel processes for --experiment")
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

    if args.cmd == "replay":
        return _replay(args, cfg, progress)
    controllers = args.controllers or cfg.controllers
    if args.cmd == "sweep":
        load_plugins(args.plugin)
        try:
            set_path(cfg.copy(), args.param, None)
        except (KeyError, AttributeError):
            ap.error("unknown configuration key %r" % args.param)
        values = [_parse_value(v) for v in args.values]
        results = run_sweep(cfg, args.param, values, controllers, args.seeds, jobs=args.jobs,
                            plugins=args.plugin, progress=progress)
        for m in args.metrics:
            print("\n%s vs %s" % (m, args.param))
            print("%-12s " % args.param + " ".join("%-24s" % c for c in controllers))
            for v, _, summary in results:
                cells = []
                for c in controllers:
                    st = summary.get(c, {}).get(m)
                    cells.append("%-24s" % ("n/a" if st is None else "%.4g ± %.3g" % (st["mean"], st["ci95"] if st["ci95"] == st["ci95"] else 0)))
                print("%-12s " % v + " ".join(cells))
        if args.out:
            write_sweep_csv(args.out, args.param, results)
            print("\nresults written to %s" % args.out)
        return 0
    runs, summary = run_experiment(cfg, controllers, args.seeds, jobs=args.jobs, plugins=args.plugin,
                                   out_dir=args.out, keep_series=not args.no_series, progress=progress,
                                   trace_dir=args.trace)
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
    if args.trace:
        print("packet traces written to %s" % args.trace)
    return 0


def _replay(args, cfg, progress):
    from ssdwsn.sim import replay

    load_plugins(args.plugin)
    controller = args.controller or cfg.controllers[0]
    if controller not in CONTROLLERS:
        print("unknown controller %r (known: %s)" % (controller, ", ".join(sorted(CONTROLLERS))), file=sys.stderr)
        return 2
    seed = args.seed if args.seed is not None else (cfg.seeds[0] if cfg.seeds else cfg.seed)
    cmd = ["python", "-m", "ssdwsn.sim", "replay"]
    if args.config:
        cmd += ["-c", args.config]
    cmd += ["--controller", controller, "--seed", str(seed)]
    for kv in args.set:
        cmd += ["--set", kv]
    print("recording %s / %s / seed %d ..." % (cfg.name, controller, seed), file=sys.stderr)
    data = replay.record(cfg, controller, seed, plugins=args.plugin, command=shlex.join(cmd))
    s = data["summary"]
    print("run: pdr=%.3f delay=%.1fms, %d frames, %d packets" % (s["pdr"], s["delay_mean_ms"], len(data["tx"]),
                                                                len(data["gen"])), file=sys.stderr)
    if args.experiment:
        data["experiment"] = replay.experiment_table(cfg, args.controllers, args.seeds, plugins=args.plugin,
                                                     jobs=args.jobs, progress=progress)
    out = args.out or "%s_%s_seed%d.html" % (cfg.name, controller, seed)
    replay.write_html(data, out)
    print("player written to %s (open it in a browser)" % out)
    if args.json:
        replay.write_json(data, args.json)
        print("replay data written to %s" % args.json)
    if args.video:
        def frames(i, n):
            print("  video frame %d/%d" % (i, n), file=sys.stderr)
        try:
            replay.render_video(out, args.video, seconds=args.video_seconds, fps=args.fps,
                                browser_path=args.chromium, progress=frames)
        except RuntimeError as e:
            print("video not written: %s" % e, file=sys.stderr)
            return 1
        print("video written to %s" % args.video)
    return 0


if __name__ == "__main__":
    sys.exit(main())
