"""Command line interface.

    python -m ssdwsn.sim list
    python -m ssdwsn.sim run  -c examples/scenarios/grid49.json
    python -m ssdwsn.sim run  -c scenario.json --controllers shortest-path my-proposal \\
                              --plugin examples/my_controller.py --seeds 1 2 3 4 5 -j 4 -o results/exp1
    python -m ssdwsn.sim run  --set topology.nodes=100 --set traffic.interval=2
    python -m ssdwsn.sim run  -c scenario.json --trace traces/      # JSONL packet traces
    python -m ssdwsn.sim run  -c scenario.json --controllers link-quality --nodes sdn-wise my-node \
                              --plugin examples/my_node.py           # compare node classes
    python -m ssdwsn.sim sweep -c scenario.json --param traffic.interval --values 1 2 5 10 \
                               --controllers shortest-path link-quality -j 8 -o sweep.csv
    python -m ssdwsn.sim replay -c examples/scenarios/testbed_faults.json --controller link-quality \
                                --seed 1 -o replay.html --video replay.mp4 --experiment -j 8
    python -m ssdwsn.sim llm-prompt -c examples/scenarios/llm_grid49.json --at 300   # what the model sees
    python -m ssdwsn.sim llm-prompt -c examples/scenarios/multi_controller.json --supervisor --at 600
"""

import argparse
import copy
import json
import math
import shlex
import shutil
import sys

from ssdwsn.sim.config import SimConfig, set_path
from ssdwsn.sim.controller import CONTROLLERS
from ssdwsn.sim.supervisor import SUPERVISORS
from ssdwsn.sim.experiment import (fmt_ci, format_table, load_plugins, paired_comparison, row_decimals,
                                   sweep_paired,
                                   run_experiment, run_sweep, variants, write_sweep_csv)
from ssdwsn.sim.node import NODES

PLUGIN_HELP = "module or .py file registering controllers or node classes"


def _summary_line(doc):
    """First sentence of a docstring's first paragraph, on one line."""
    para = " ".join((doc or "").strip().split("\n\n")[0].split())
    end = para.find(". ")
    return para if end < 0 else para[:end + 1]


def _parse_value(v):
    try:
        return json.loads(v)
    except ValueError:
        return v


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ssdwsn.sim",
                                 description="Deterministic discrete-event SD-WSN simulator")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ls = sub.add_parser("list", help="list registered controllers and node classes")
    ls.add_argument("--plugin", action="append", default=[], help=PLUGIN_HELP)

    run = sub.add_parser("run", help="run an experiment (controllers x seeds)")
    run.add_argument("-c", "--config", help="scenario JSON file")
    run.add_argument("--controllers", nargs="+", help="controllers to compare (first = baseline)")
    run.add_argument("--nodes", nargs="+", metavar="NODE_CLASS",
                     help="node classes (data planes) to compare (first = baseline; default: the scenario's)")
    run.add_argument("--seeds", nargs="+", type=int, help="seeds")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="override a config value, e.g. --set traffic.interval=2")
    run.add_argument("--plugin", action="append", default=[], help=PLUGIN_HELP)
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
    sw.add_argument("--nodes", nargs="+", metavar="NODE_CLASS", help="node classes to compare")
    sw.add_argument("--seeds", nargs="+", type=int, help="seeds")
    sw.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    sw.add_argument("--plugin", action="append", default=[], help=PLUGIN_HELP)
    sw.add_argument("-j", "--jobs", type=int, default=1, help="parallel processes")
    sw.add_argument("-o", "--out", help="CSV file (long format) for the results")
    sw.add_argument("--metrics", nargs="+", default=["pdr", "delay_mean_ms", "energy_mean_j"],
                    help="metrics to print")
    rp = sub.add_parser("replay", help="visual replay of one run: interactive HTML player, optional MP4")
    rp.add_argument("-c", "--config", help="scenario JSON file")
    rp.add_argument("--controller", help="controller to replay (default: the scenario's first)")
    rp.add_argument("--node", metavar="NODE_CLASS", help="node class to replay (default: the scenario's first)")
    rp.add_argument("--seed", type=int, help="seed to replay (default: the scenario's first)")
    rp.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    rp.add_argument("--plugin", action="append", default=[], help=PLUGIN_HELP)
    rp.add_argument("-o", "--out", help="HTML file (default: <scenario>_<controller>_seed<seed>.html)")
    rp.add_argument("--json", metavar="FILE", help="also save the replay data as JSON")
    rp.add_argument("--video", metavar="MP4", help="also render an MP4 (needs the playwright package and ffmpeg)")
    rp.add_argument("--video-seconds", type=float, default=60.0, help="length of the run in the video (s)")
    rp.add_argument("--fps", type=int, default=30, help="video frame rate")
    rp.add_argument("--video-width", type=int, help="scale the video to this width in pixels (default 1920)")
    rp.add_argument("--chromium", metavar="PATH", help="Chromium binary for --video (default: playwright's)")
    rp.add_argument("--experiment", action="store_true",
                    help="also run controllers x seeds and add the result table")
    rp.add_argument("--controllers", nargs="+", help="controllers for --experiment (default: the scenario's)")
    rp.add_argument("--nodes", nargs="+", metavar="NODE_CLASS",
                    help="node classes for --experiment (default: the scenario's)")
    rp.add_argument("--seeds", nargs="+", type=int, help="seeds for --experiment (default: the scenario's)")
    rp.add_argument("-j", "--jobs", type=int, default=1, help="parallel processes for --experiment")
    lp = sub.add_parser("llm-prompt", help="print the prompt the llm controller (or supervisor) sends at a decision")
    lp.add_argument("-c", "--config", help="scenario JSON file")
    lp.add_argument("--at", type=float, help="time (s): print the last decision at or before it "
                                             "(default: the first decision)")
    lp.add_argument("--seed", type=int, help="seed (default: the scenario's first)")
    lp.add_argument("--node", metavar="NODE_CLASS", help="node class (default: the scenario's first)")
    lp.add_argument("--domain", type=int, default=0, help="with several controllers: whose prompt (default 0)")
    lp.add_argument("--supervisor", action="store_true",
                    help="the llm supervisor's prompt, above the scenario's first controller")
    lp.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    lp.add_argument("--plugin", action="append", default=[], help=PLUGIN_HELP)
    args = ap.parse_args(argv)

    if args.cmd == "list":
        load_plugins(args.plugin)
        width = max(60, shutil.get_terminal_size((120, 24)).columns - 22)
        for title, registry in (("controllers", CONTROLLERS), ("node classes (data plane)", NODES),
                                ("supervisors (control_plane.supervisor)", SUPERVISORS)):
            print("%s%s:" % ("" if registry is CONTROLLERS else "\n", title))
            for name in sorted(registry):
                line = _summary_line(registry[name].__doc__)
                print("  %-18s %s" % (name, line if len(line) <= width else line[:width - 1].rstrip() + "…"))
        return 0

    cfg = SimConfig.from_json(args.config) if args.config else SimConfig()
    for kv in args.set:
        if "=" not in kv:
            ap.error("--set expects KEY=VALUE, got %r" % kv)
        k, v = kv.split("=", 1)
        try:
            set_path(cfg, k, _parse_value(v))
        except KeyError as e:
            ap.error(e.args[0])
    cfg.validate()
    load_plugins(args.plugin)
    if args.cmd == "replay":
        controllers = [args.controller or cfg.controllers[0]] + (args.controllers or cfg.controllers)
        nodes = [args.node or cfg.nodes[0]] + (args.nodes or cfg.nodes)
    elif args.cmd == "llm-prompt":
        controllers = [cfg.controllers[0]] if args.supervisor else ["llm"]
        nodes = [args.node or cfg.nodes[0]]
    else:
        controllers = args.controllers or cfg.controllers
        nodes = args.nodes or cfg.nodes
    problem = _check_names(controllers, nodes, cfg) or _check_params(cfg)
    if problem:
        ap.error(problem)

    def progress(i, n, s):
        print("[%d/%d] %-18s seed=%-4s pdr=%.3f delay=%.1fms energy=%.3fJ (%.1fs)"
              % (i, n, s.get("variant") or s["controller"], s["seed"], s["pdr"], s["delay_mean_ms"],
                 s["energy_mean_j"], s.get("wall_time_s", math.nan)), file=sys.stderr)

    if args.cmd == "replay":
        return _replay(args, cfg, progress)
    if args.cmd == "llm-prompt":
        return _llm_prompt(args, cfg, ap)
    names = [v for v, _, _ in variants(controllers, nodes)]
    if args.cmd == "sweep":
        values = [_parse_value(v) for v in args.values]
        trial = copy.deepcopy(cfg)
        try:
            set_path(trial, args.param, values[0])
        except KeyError:
            ap.error("unknown configuration key %r" % args.param)
        problem = _check_params(trial)
        if problem:
            ap.error(problem)
        results = run_sweep(cfg, args.param, values, controllers, args.seeds, jobs=args.jobs,
                            plugins=args.plugin, progress=progress, nodes=nodes)
        w = max(12, len(args.param), *(len(str(v)) for v in values))
        for m in args.metrics:
            print("\n%s vs %s" % (m, args.param))
            print("%-*s " % (w, args.param) + " ".join("%-24s" % c for c in names))
            for v, _, summary in results:
                cells = []
                stats = [summary.get(c, {}).get(m) for c in names]
                d = row_decimals((st["mean"], st["ci95"]) for st in stats if st is not None)
                for st in stats:
                    cells.append("%-24s" % ("n/a" if st is None else fmt_ci(st["mean"], st["ci95"], decimals=d)))
                print("%-*s " % (w, v) + " ".join(cells))
            if len(results) > 1:
                cmp = {c: sweep_paired(results, c, m) for c in names}
                rows = [(v, cmp[c][v]) for c in names for v, _, _ in results[1:] if cmp[c][v]["n"]]
                if rows:
                    d = row_decimals((x["mean_diff"], x["ci95"]) for _, x in rows)
                    print("paired difference vs %s=%s (* = significant):" % (args.param, results[0][0]))
                    for v, _, _ in results[1:]:
                        print("  %-*s " % (w - 2, v) + "   ".join(
                            "%s%s%s" % ("%s: " % c if len(names) > 1 else "",
                                        fmt_ci(cmp[c][v]["mean_diff"], cmp[c][v]["ci95"], sign=True, decimals=d),
                                        "*" if cmp[c][v]["significant"] else "")
                            for c in names if cmp[c][v]["n"]))
        if args.out:
            write_sweep_csv(args.out, args.param, results)
            print("\nresults written to %s" % args.out)
        return 0
    runs, summary = run_experiment(cfg, controllers, args.seeds, jobs=args.jobs, plugins=args.plugin,
                                   out_dir=args.out, keep_series=not args.no_series, progress=progress,
                                   trace_dir=args.trace, nodes=nodes)
    if len(nodes) == 1 and nodes[0] != "sdn-wise":
        print("node class: %s" % nodes[0])
    print(format_table(summary, args.metrics))
    if len(names) > 1:
        base = names[0]
        print("\npaired difference vs %s (mean ± 95%% CI over seeds, * = significant):" % base)
        # energy_comm_mean_j, not energy_mean_j: with an always-on radio the total is
        # dominated by idle listening, which does not depend on the controller
        for m in (args.metrics or ["pdr", "delay_mean_ms", "energy_comm_mean_j", "control_frames"]):
            cmp = paired_comparison(runs, base, m)
            d = row_decimals((v["mean_diff"], v["ci95"]) for v in cmp.values())
            cells = ["%s: %s%s" % (c, fmt_ci(v["mean_diff"], v["ci95"], sign=True, decimals=d),
                                   "*" if v["significant"] else "")
                     for c, v in cmp.items()]
            print("  %-22s %s" % (m, "   ".join(cells)))
    if args.out:
        print("\nresults written to %s" % args.out)
    if args.trace:
        print("packet traces written to %s" % args.trace)
    return 0


def _check_names(controllers, nodes, cfg=None):
    """An error message if a controller, node class or supervisor is not registered, else None."""
    sup = [cfg.control_plane.supervisor] if cfg is not None and cfg.control_plane.supervisor else []
    for kind, names, registry in (("controller", controllers, CONTROLLERS), ("node class", nodes, NODES),
                                  ("supervisor", sup, SUPERVISORS)):
        for name in names:
            if name not in registry:
                return "unknown %s %r (registered: %s; load yours with --plugin)" % (
                    kind, name, ", ".join(sorted(registry)))
    return None


def _check_params(cfg):
    """An error message if controller_params or node_params names a parameter
    that a registered controller or node class does not have, else None."""
    for kind, params_by_name, registry in (("controller", cfg.controller_params, CONTROLLERS),
                                           ("node class", cfg.node_params, NODES)):
        for name, params in sorted(params_by_name.items()):
            cls = registry.get(name)
            if cls is None:
                continue
            bad = sorted(k for k in params if k.startswith("_") or not hasattr(cls, k))
            if bad:
                return "%s %r has no parameter %s" % (kind, name, ", ".join(repr(k) for k in bad))
    sup = SUPERVISORS.get(cfg.control_plane.supervisor or "")
    if sup is not None:
        bad = sorted(k for k in cfg.control_plane.supervisor_params if k.startswith("_") or not hasattr(sup, k))
        if bad:
            return "supervisor %r has no parameter %s" % (sup.name, ", ".join(repr(k) for k in bad))
    return None


def _llm_prompt(args, cfg, ap):
    """Run the scenario with an llm controller (or supervisor) that records its prompts
    instead of calling a model, and print the prompt of the last decision at or before --at."""
    from ssdwsn.sim.llm import LLMController
    from ssdwsn.sim.network import Network
    from ssdwsn.sim.supervisor import LLMSupervisor
    prompts = []

    def record(system, user):
        prompts.append((system, user))
        return '{"actions": []}'
    if args.supervisor:
        cp = cfg.control_plane
        sup = LLMSupervisor(**dict(cp.supervisor_params if cp.supervisor == "llm" else {},
                                   backend=record, offline=False))
        ctrl, first, what = cfg.controllers[0], sup.interval, "interval"
    else:
        sup = None
        ctrl = LLMController(**dict(cfg.controller_params.get("llm", {}), backend=record, offline=False))
        first, what = ctrl.control_interval, "control_interval"
    at = first if args.at is None else args.at
    if not 0 < at <= cfg.sim_time:
        ap.error("--at must be in (0, sim_time = %g]" % cfg.sim_time)
    seed = cfg.seeds[0] if args.seed is None else args.seed
    Network(cfg, ctrl, seed=seed, node_class=args.node, supervisor=sup).run(until=at)
    if len(prompts) and "you are controller " in prompts[-1][1]:
        prompts = [p for p in prompts if p[1].split("you are controller ")[1].split()[0] == str(args.domain)]
    if not prompts:
        ap.error("no decision at or before %g s: the first is at %g s (%s), and none is made "
                 "when its actions would arrive after sim_time" % (at, first, what))
    system, user = prompts[-1]
    print("=== system prompt ===\n%s\n\n=== user message (seed %d) ===\n%s" % (system, seed, user))
    return 0


def _replay(args, cfg, progress):
    from ssdwsn.sim import replay

    controller = args.controller or cfg.controllers[0]
    node = args.node or cfg.nodes[0]
    seed = args.seed if args.seed is not None else (cfg.seeds[0] if cfg.seeds else cfg.seed)
    cmd = ["python", "-m", "ssdwsn.sim", "replay"]
    if args.config:
        cmd += ["-c", args.config]
    cmd += ["--controller", controller]
    if node != "sdn-wise":
        cmd += ["--node", node]
    cmd += ["--seed", str(seed)]
    for kv in args.set:
        cmd += ["--set", kv]
    for p in args.plugin:
        cmd += ["--plugin", p]
    arm = controller if node == "sdn-wise" else "%s+%s" % (controller, node)
    print("recording %s / %s / seed %d ..." % (cfg.name, arm, seed), file=sys.stderr)
    data = replay.record(cfg, controller, seed, plugins=args.plugin, command=shlex.join(cmd), node=node)
    s = data["summary"]
    print("run: pdr=%.3f delay=%.1fms, %d frames, %d packets" % (s["pdr"], s["delay_mean_ms"], len(data["tx"]),
                                                                len(data["gen"])), file=sys.stderr)
    if args.experiment:
        data["experiment"] = replay.experiment_table(cfg, args.controllers, args.seeds, plugins=args.plugin,
                                                     jobs=args.jobs, progress=progress, nodes=args.nodes)
    out = args.out or "%s_%s_seed%d.html" % (cfg.name, arm, seed)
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
                                browser_path=args.chromium, width=args.video_width, progress=frames)
        except RuntimeError as e:
            print("video not written: %s" % e, file=sys.stderr)
            return 1
        print("video written to %s" % args.video)
    return 0


if __name__ == "__main__":
    sys.exit(main())
