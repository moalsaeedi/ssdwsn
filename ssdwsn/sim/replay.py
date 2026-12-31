"""Visual replay of one simulation run.

``record`` runs a scenario once with a packet trace (see ``ssdwsn.sim.trace``)
and a state sampler. The result is a plain dict: positions, every frame put on
the air, every packet generated, delivered or dropped, node failures and
attacks, controller outages, jammers and degraded links, plus the run's
summary. Recording does not change the run: the summary is the one
``Network(cfg, controller, seed).run()`` returns.

``write_html`` turns the dict into one self-contained HTML file: an
interactive player (play, pause, seek, speed) for any browser, with no
server and no network access. ``render_video`` drives the same page in
headless Chromium and encodes an MP4 with ffmpeg; it needs the optional
``playwright`` Python package and ``ffmpeg`` on PATH.

Command line::

    python -m ssdwsn.sim replay -c examples/scenarios/testbed_faults.json \\
        --controller link-quality --seed 1 -o replay.html --video replay.mp4 --experiment -j 8
"""

import io
import json
import math
import os
import shutil
import subprocess

from ssdwsn.sim.config import SimConfig
from ssdwsn.sim.experiment import load_plugins, paired_comparison, run_experiment, variants
from ssdwsn.sim.network import Network
from ssdwsn.sim.trace import Tracer

VIEWER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "replay_viewer.html")
FORMAT = 1
TRACE_KINDS = ("tx", "gen", "deliver", "drop", "mac_fail", "death")
SUMMARY_KEYS = ("pdr", "delay_mean_ms", "delay_p95_ms", "report_pdr", "generated", "delivered",
                "energy_mean_j", "energy_comm_mean_j", "control_frames", "collisions", "radio_duty_cycle")
EXPERIMENT_METRICS = ("pdr", "report_pdr", "delay_mean_ms", "energy_comm_mean_j", "control_frames")

#: node states in ``data["states"]``
UP, FAILED, DEAD = 0, 1, 2


def _nodes_text(nodes, limit=8):
    nodes = list(nodes)
    if not nodes:
        return "no node"
    if len(nodes) == 1:
        return "node %d" % nodes[0]
    shown = ", ".join(str(i) for i in nodes[:limit])
    return "nodes " + shown + (", …" if len(nodes) > limit else "")


def _num(v):
    return ("%g" % v) if isinstance(v, (int, float)) else str(v)


def _clean(obj):
    """NaN and infinity become None so the data is strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


class _Recorder:
    """A ``Network.every`` probe: node, attack, controller and mobility state."""

    def __init__(self, net, interval):
        self.sim = net.sim
        self.state = [UP] * net.n
        self.attack = [None] * net.n
        self.ctrl_up = True
        self.states, self.attacks, self.controller = [], [], []
        self.mobile = list(getattr(net.dynamics, "mobile", []) or [])
        self.moves = []
        self.initial_positions = [[round(x, 2), round(y, 2)] for x, y in net.topology.positions]
        net.every(interval, self.sample)

    def sample(self, net):
        now = round(self.sim.now, 3)
        for i, nd in enumerate(net.nodes):
            s = UP if nd.alive else (FAILED if getattr(nd, "failed", False) else DEAD)
            if s != self.state[i]:
                self.state[i] = s
                self.states.append([now, i, s])
            a = nd.attack["type"] if getattr(nd, "attack", None) else None
            if a != self.attack[i]:
                self.attack[i] = a
                self.attacks.append([now, i, a])
        if net.controller_up != self.ctrl_up:
            self.ctrl_up = net.controller_up
            self.controller.append([now, bool(self.ctrl_up)])
        if self.mobile:
            pos = net.topology.positions
            self.moves.append([now] + [[round(pos[i][0], 2), round(pos[i][1], 2)] for i in self.mobile])


def _jam_radius(net, power_dbm):
    """Distance (m) at which a jammer is received at the radio's sensitivity."""
    radio = net.cfg.radio
    sens = radio.rx_sensitivity_dbm
    lo, hi = 0.0, 1.0
    while hi < 1e5 and power_dbm - net.links.loss_fn(hi, radio) >= sens:
        hi *= 2.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if power_dbm - net.links.loss_fn(max(mid, 1e-3), radio) >= sens:
            lo = mid
        else:
            hi = mid
    return round(lo, 1)


def _scenario_log(net, deaths):
    """Readable event log, timeline spans and map overlays from ``net.events.log``."""
    cfg = net.cfg
    fired = [(e["t"], dict(e["params"], action=e["action"]), e["nodes"])
             for e in net.events.log if not e.get("end")]
    end = float(cfg.sim_time)
    log = [[0.0, "boot", "network boots: beacons build the hop gradient, nodes report to the controller"]]
    if cfg.warmup > 0:
        log.append([float(cfg.warmup), "warmup", "warm-up over: measurement starts"])
    spans, overlays = [], {"jammers": [], "regions": [], "links": []}
    open_spans = []                     # (span, kind, set(nodes)) closed by recover / stop_attack

    def close(kind, nodes, t):
        for sp, k, ns in open_spans:
            if k == kind and ns & nodes and sp[1] > t:
                sp[1] = t

    for t, ev, nodes in fired:
        a, dur = ev["action"], ev.get("duration")
        stop = min(end, t + dur) if dur else end
        who = _nodes_text(nodes)
        if a == "fail":
            if "region" in ev:
                x, y, r = ev["region"]
                how = "regional crash at (%s, %s), r = %s m: " % (_num(x), _num(y), _num(r))
                overlays["regions"].append([t, stop, x, y, r])
            elif "busiest" in ev:
                how = "the %s busiest forwarders crash: " % ev["busiest"]
            elif "random" in ev:
                how = "random crash: "
            else:
                how = "crash: "
            log.append([t, "fail", how + who + (" fail for %s s" % _num(dur) if dur else " fail")])
            sp = [t, stop, "fail", "crash"]
            spans.append(sp)
            open_spans.append((sp, "fail", set(nodes)))
            if dur and t + dur <= end:
                log.append([t + dur, "recover", who + " reboot (cold start: flow tables and routes lost)"])
        elif a == "recover":
            log.append([t, "recover", who + " reboot"])
            spans.append([t, t, "recover", "reboot"])
            close("fail", set(nodes), t)
        elif a == "controller_outage":
            log.append([t, "outage", "controller unreachable%s: no new rules, reports lost"
                        % (" for %s s" % _num(dur) if dur else "")])
            spans.append([t, stop, "outage", "controller"])
            if dur and t + dur <= end:
                log.append([t + dur, "outage", "controller reachable again"])
        elif a == "jammer":
            x, y = ev["position"]
            p = float(ev.get("power_dbm", 0.0))
            period, on = ev.get("period"), ev.get("on_time")
            pulsed = bool(period and on and on < period)
            log.append([t, "jammer", "jammer at (%s, %s), %s dBm%s" % (
                _num(x), _num(y), _num(p), ", on %s s every %s s" % (_num(on), _num(period)) if pulsed else "")])
            spans.append([t, stop, "jammer", "jammer"])
            overlays["jammers"].append({"at": t, "end": stop, "x": x, "y": y, "power_dbm": p,
                                        "period": period if pulsed else None, "on_time": on if pulsed else None,
                                        "radius": _jam_radius(net, p)})
            if dur and t + dur <= end:
                log.append([t + dur, "jammer", "jammer off"])
        elif a == "degrade_link":
            i, j = (int(v) for v in ev["link"])
            log.append([t, "link", "link %d-%d attenuated by %s dB" % (i, j, _num(ev["loss_db"]))])
            spans.append([t, stop, "link", "link"])
            overlays["links"].append([t, stop, i, j, float(ev["loss_db"])])
            if dur and t + dur <= end:
                log.append([t + dur, "link", "link %d-%d restored" % (i, j)])
        elif a == "attack":
            kind = ev["type"]
            if kind == "selective_forwarding":
                what = "selective forwarding (%d%% drop)" % round(100 * float(ev.get("drop_probability", 0.5)))
            else:
                what = kind
            if "busiest" in ev:
                what += " by the %s busiest forwarders" % ev["busiest"]
            log.append([t, "attack", "%s: %s compromised" % (what, who)])
            sp = [t, stop, "attack", "attack"]
            spans.append(sp)
            open_spans.append((sp, "attack", set(nodes)))
            if dur and t + dur <= end:
                log.append([t + dur, "attack", "attack over: %s behave again" % who])
        elif a == "stop_attack":
            log.append([t, "attack", "attack over: %s behave again" % who])
            spans.append([t, t, "attack", "stop"])
            close("attack", set(nodes), t)
    for t, i in deaths:
        log.append([t, "death", "node %d battery depleted" % i])
    log.sort(key=lambda e: e[0])
    return log, spans, overlays


def record(cfg, controller=None, seed=None, plugins=None, sample_interval=0.5, experiment=False,
           jobs=1, progress=None, command=None, node=None):
    """Run ``cfg`` once and return the replay data (a JSON-serialisable dict).

    ``node`` is the node class (default: the scenario's first).
    ``experiment=True`` also runs the scenario's controllers x node classes x
    seeds (with ``jobs`` processes) and adds the result table shown at the end.
    """
    if not isinstance(cfg, SimConfig):
        cfg = SimConfig.from_dict(cfg)
    cfg.validate()
    load_plugins(plugins)
    controller = controller or cfg.controllers[0]
    node = node or cfg.nodes[0]
    if seed is None:
        seed = cfg.seeds[0] if cfg.seeds else cfg.seed
    buf = io.StringIO()
    net = Network(cfg, controller, seed=seed, node_class=node, trace=Tracer(buf, kinds=TRACE_KINDS))
    rec = _Recorder(net, sample_interval)
    summary = net.run()

    types, tidx = [], {}
    tx, gen, dlv, drops, macfail, deaths = [], [], [], [], [], []
    for line in buf.getvalue().splitlines():
        r = json.loads(line)
        ev, t = r["ev"], r["t"]
        if ev == "tx":
            if r.get("kind") == "ack":
                continue
            name = r.get("type", "other")
            if name not in tidx:
                tidx[name] = len(types)
                types.append(name)
            tx.append([round(t, 4), r["node"], r["dst"], tidx[name]])
        elif ev == "gen":
            gen.append([round(t, 4), r["src"]])
        elif ev == "deliver":
            dlv.append([round(t, 4), round(r["delay"] * 1000.0, 2), r["hops"]])
        elif ev == "drop":
            drops.append([round(t, 4), r["reason"], r.get("node", -1)])
        elif ev == "mac_fail":
            macfail.append([round(t, 4), r["node"]])
        elif ev == "death":
            deaths.append([round(t, 3), r["node"]])
    log, spans, overlays = _scenario_log(net, deaths)
    duty = cfg.mac.duty_cycle
    mac = "ContikiMAC-style LPL (%g ms wake-up)" % (cfg.mac.wakeup_interval_s * 1000) if duty == "lpl" \
        else "IEEE 802.15.4 CSMA/CA"
    data = {
        "format": FORMAT,
        "scenario": cfg.name,
        "description": cfg.description,
        "controller": controller,
        "controller_params": cfg.controller_params.get(controller, {}),
        "node": node,
        "node_params": cfg.node_params.get(node, {}),
        "seed": seed,
        "sim_time": float(cfg.sim_time),
        "warmup": float(cfg.warmup),
        "mac": mac,
        "positions": rec.initial_positions,
        "sinks": list(net.sinks),
        "types": types,
        "tx": tx, "gen": gen, "dlv": dlv, "drops": drops, "macfail": macfail,
        "states": rec.states, "attacks": rec.attacks, "controller_up": rec.controller,
        "mobile": rec.mobile, "moves": rec.moves,
        "log": log, "spans": spans, "overlays": overlays,
        "summary": {k: summary[k] for k in SUMMARY_KEYS if k in summary},
        "command": command,
    }
    if experiment:
        data["experiment"] = experiment_table(cfg, plugins=plugins, jobs=jobs, progress=progress)
    return _clean(data)


def experiment_table(cfg, controllers=None, seeds=None, plugins=None, jobs=1, progress=None,
                     metrics=EXPERIMENT_METRICS, nodes=None):
    """Mean ± 95% CI per variant (controller x node class) and the paired
    difference against the first one."""
    controllers = list(controllers or cfg.controllers)
    nodes = list(nodes or cfg.nodes)
    seeds = list(seeds or cfg.seeds)
    arms = variants(controllers, nodes)
    names = [v for v, _, _ in arms]
    runs, stats = run_experiment(cfg, controllers, seeds, jobs=jobs, plugins=plugins, keep_series=False,
                                 progress=progress, nodes=nodes)
    metrics = [m for m in metrics if m in stats[names[0]]]
    table = {v: {m: [stats[v][m]["mean"], stats[v][m]["ci95"]] for m in metrics} for v in names}
    paired = {}
    if len(names) > 1:
        for m in metrics:
            paired[m] = {v: [d["mean_diff"], d["ci95"], bool(d["significant"])]
                         for v, d in paired_comparison(runs, names[0], m).items()}

    def ctrl_label(c):
        return c + (" + repair" if cfg.controller_params.get(c, {}).get("repair_paths") else "")
    labels = {}
    for v, c, n in arms:
        if len(nodes) == 1:
            labels[v] = ctrl_label(c)
        elif len(controllers) == 1:
            labels[v] = n
        else:
            labels[v] = "%s / %s" % (ctrl_label(c), n)
    if len(nodes) == 1:
        unit = ["controller", "controllers"]
    elif len(controllers) == 1:
        unit = ["node class", "node classes"]
    else:
        unit = ["variant", "variants"]
    # "controllers" holds the variant names (the columns), as in format 1
    return _clean({"controllers": names, "labels": labels, "seeds": seeds, "metrics": metrics,
                   "table": table, "paired": paired, "unit": unit,
                   "arms": {v: [c, n] for v, c, n in arms}})


def write_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    return path


def write_html(data, path):
    """Write the self-contained interactive player for ``data`` to ``path``."""
    with open(VIEWER) as f:
        page = f.read()
    blob = json.dumps(data, separators=(",", ":"), allow_nan=False)
    blob = blob.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    marker = "/*REPLAY_DATA*/"
    if marker not in page:
        raise RuntimeError("replay viewer template is missing %s" % marker)
    arm = data["controller"]
    if data.get("node", "sdn-wise") != "sdn-wise":
        arm += " / " + data["node"]
    title = "ssdwsn.sim replay: %s, %s, seed %s" % (data["scenario"], arm, data["seed"])
    page = page.replace(marker, "window.REPLAY = " + blob + ";", 1)
    page = page.replace("<title>ssdwsn.sim replay</title>",
                        "<title>%s</title>" % title.replace("&", "&amp;").replace("<", "&lt;"), 1)
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        f.write(page)
    return path


def render_video(html_path, mp4_path, seconds=60.0, fps=30, intro=True, outro=True, browser_path=None,
                 crf=22, width=None, progress=None):
    """Render the player at ``html_path`` to an MP4 (1920x1080, or scaled to ``width`` pixels).

    The run is played at a constant speed that fits it in ``seconds``; a title
    card and the result card are added unless ``intro`` / ``outro`` are False.
    Needs ``pip install playwright`` (and ``playwright install chromium``, or
    ``browser_path`` / ``$SSDWSN_CHROMIUM`` pointing at a Chromium binary) and
    ``ffmpeg`` on PATH.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("render_video needs ffmpeg on PATH")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise RuntimeError("render_video needs the playwright package: pip install playwright && "
                           "playwright install chromium") from None
    browser_path = browser_path or os.environ.get("SSDWSN_CHROMIUM") or None
    url = "file://%s?render=1&fps=%d&seconds=%g&intro=%d&outro=%d" % (
        os.path.abspath(html_path), fps, seconds, int(bool(intro)), int(bool(outro)))
    d = os.path.dirname(os.path.abspath(mp4_path))
    os.makedirs(d, exist_ok=True)
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg",
           "-i", "-"] + (["-vf", "scale=%d:-2:flags=lanczos" % int(width)] if width else []) + [
           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", mp4_path]
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=browser_path) if browser_path else p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            page.wait_for_function("window.ready === true")
            if errors:
                raise RuntimeError("replay page failed: %s" % errors[0])
            total = page.evaluate("window.totalFrames")
            canvas = page.query_selector("#view")
            enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            try:
                for f in range(total):
                    page.evaluate("f => window.drawFrame(f)", f)
                    enc.stdin.write(canvas.screenshot(type="jpeg", quality=92))
                    if progress and (f % 300 == 0 or f == total - 1):
                        progress(f + 1, total)
            finally:
                enc.stdin.close()
                rc = enc.wait()
            if errors:
                raise RuntimeError("replay page failed: %s" % errors[0])
            if rc != 0:
                raise RuntimeError("ffmpeg exited with status %d" % rc)
        finally:
            browser.close()
    return mp4_path
