"""A supervisor agent above the controllers (hierarchical control).

The controllers run the fast loop: every report and every flow request. A
supervisor runs a slow loop over all of them. Every ``interval`` seconds it
reads one summary row per control domain, built from what the controllers
know, and sends them policies over the east-west link:

* ``set_param``: change a parameter that the controller class declares in
  ``TUNABLE``, such as ``repair_paths`` or the ``alpha`` of ``energy-aware``;
* ``set_report_interval``, ``set_beacon_interval``, ``set_aggregation``: a
  setting for every node of a region, sent in-band by that region's
  controller (and to nodes that join the region later);
* ``assign_sink``: a sink, with its region, moves to another controller
  (load balancing, or failover decided by the supervisor).

Built-in supervisors: ``rules`` (a fixed policy, a baseline) and ``llm`` (a
language model, with the cache, latency and guardrails of the ``llm``
controller). Subclass :class:`Supervisor` and override ``decide(obs)``, or
pass a function ``fn(obs) -> actions`` to ``Network(..., supervisor=fn)``.
See docs/agents.md.
"""

import json

from ssdwsn.sim.llm import LLMClient, parse_actions

SUPERVISORS = {}


def register_supervisor(name):
    """Class decorator: make a :class:`Supervisor` available as ``control_plane.supervisor``."""
    def deco(cls):
        if not (isinstance(cls, type) and issubclass(cls, Supervisor)):
            raise TypeError("register_supervisor expects a Supervisor subclass")
        cls.name = name
        SUPERVISORS[name] = cls
        return cls
    return deco


def get_supervisor(name):
    try:
        return SUPERVISORS[name]
    except KeyError:
        raise KeyError("unknown supervisor %r (registered: %s)" % (name, ", ".join(sorted(SUPERVISORS)))) from None


class Supervisor:
    """Base class: observation, guarded actions and their delivery. Override ``decide``."""

    name = None
    #: seconds between decisions
    interval = 300.0
    max_actions = 16

    #: action -> help line; a subclass adds one with an entry here and ``_do_<op>(action)``
    ACTIONS = {
        "set_param": '{"op": "set_param", "domain": D, "param": "<name>", "value": V}  '
                     'change a parameter listed under params for that controller',
        "set_report_interval": '{"op": "set_report_interval", "domain": D, "seconds": S}  '
                               'every node of the region reports every S s (5 to 65)',
        "set_beacon_interval": '{"op": "set_beacon_interval", "domain": D, "seconds": S}  '
                               'every node of the region beacons every S s (5 to 65)',
        "set_aggregation": '{"op": "set_aggregation", "domain": D, "on": true|false}  '
                           'every node of the region merges the reports it forwards',
        "assign_sink": '{"op": "assign_sink", "sink": S, "domain": D}  controller D serves sink S '
                       '(and its region) from now on',
    }
    #: the region setting each action changes
    _REGION = {"set_report_interval": ("report_interval", "seconds"),
               "set_beacon_interval": ("beacon_interval", "seconds"),
               "set_aggregation": ("aggregator", "on")}

    def __init__(self, **params):
        unknown = sorted(k for k in params if k.startswith("_") or not hasattr(type(self), k))
        if unknown:
            raise TypeError("%s: unknown supervisor parameter(s) %s; declare them as class attributes"
                            % (type(self).__name__, ", ".join(unknown)))
        self.params = params
        for k, v in params.items():
            setattr(self, k, v)
        self.net = None

    # -- wiring ----------------------------------------------------------------------
    def attach(self, network):
        self.net = network
        self.sim = network.sim
        self.decisions = []
        self.stats = {"decisions": 0, "applied": 0, "rejected": 0, "unchanged": 0, "lost": 0,
                      "parse_failures": 0, "skipped": 0}
        self._pending = False
        self._last, self._t_last = self._counters(), 0.0
        self.sim.schedule(self.interval, self._tick)
        self.on_start()

    def on_start(self):
        pass

    # -- what the supervisor knows -----------------------------------------------------
    def _counters(self):
        net = self.net
        return {"reports": [c.reports_received for c in net.controllers],
                "requests": [c.requests_handled for c in net.controllers],
                "lost": [c.nodes_lost for c in net.controllers],
                "sink_data": dict(net.sink_data)}

    def observe(self):
        """One row per control domain, from what its controller knows; the window
        is the time since the previous decision. A controller that is down
        reports nothing (its counts are None)."""
        net = self.net
        now = self.sim.now
        win = now - self._t_last
        cur = self._counters()
        p = net.cfg.protocol
        rows = []
        for d, c in enumerate(net.controllers):
            sinks = c.connected_sinks()
            row = {"domain": d, "up": net.domain_up[d], "sinks": sinks,
                   "params": {k: getattr(c, k) for k in sorted(c.TUNABLE)},
                   "region": dict(c.region_settings)}
            if net.domain_up[d]:
                own = [c.view.node(i) for i in c.view.own_nodes()]
                energy = [nv.energy_fraction for nv in own]
                rp = c.region_settings.get("report_interval", p.report_interval)
                # one report when a node joins, then one every rp seconds
                t0 = self._t_last
                expected = sum((now - max(t0, nv.joined)) / rp + (nv.joined > t0) for nv in own)
                row.update(
                    nodes=len(own),
                    reports=cur["reports"][d] - self._last["reports"][d],
                    expected_reports=round(expected),
                    requests=cur["requests"][d] - self._last["requests"][d],
                    data_at_sinks=sum(cur["sink_data"].get(s, 0) - self._last["sink_data"].get(s, 0) for s in sinks),
                    nodes_lost=cur["lost"][d] - self._last["lost"][d],
                    battery_mean_pct=round(100 * sum(energy) / len(energy)) if energy else None,
                    battery_min_pct=round(100 * min(energy)) if energy else None)
            else:
                row.update(nodes=None, reports=None, expected_reports=None, requests=None, data_at_sinks=None,
                           nodes_lost=None, battery_mean_pct=None, battery_min_pct=None)
            rows.append(row)
        self._last, self._t_last = cur, now
        return {"time": now, "window_s": win, "controller": net.controller.name,
                "report_interval": p.report_interval, "beacon_interval": p.beacon_interval, "domains": rows}

    # -- the loop ---------------------------------------------------------------------------
    def decide(self, obs):
        """Return a list of actions (see ACTIONS), or None to change nothing."""
        raise NotImplementedError

    def decision_delay_s(self):
        """Seconds from a decision to the moment its actions leave the supervisor."""
        return 0.0

    def _tick(self):
        self.sim.schedule(self.interval, self._tick)
        if self._pending:
            self.stats["skipped"] += 1
            return
        delay = self.decision_delay_s()
        if self.sim.now + delay >= self.net.cfg.sim_time:
            return
        obs = self.observe()
        self.stats["decisions"] += 1
        actions = self.decide(obs)
        record = {"t": self.sim.now, "actions": actions, "applied": [], "rejected": [], "unchanged": [], "lost": []}
        self.decisions.append(record)
        if not actions:
            return
        self._pending = True
        self.sim.schedule(delay, self._dispatch, record, actions)

    def _dispatch(self, record, actions):
        self._pending = False
        link = self.net.cfg.control_plane.sync_delay
        for k, a in enumerate(actions):
            why = self._check(a, k)
            if why is not None:
                self._outcome(record, a, why)
                continue
            targets = range(len(self.net.controllers)) if a.get("domain") == "all" else [a["domain"]]
            for d in targets:
                self.sim.schedule(link, self._deliver, record, dict(a, domain=d))

    def _check(self, a, k):
        if k >= self.max_actions:
            return "more than max_actions (%d)" % self.max_actions
        if not isinstance(a, dict) or a.get("op") not in self.ACTIONS:
            return "unknown op"
        d, n = a.get("domain"), len(self.net.controllers)
        if not (d == "all" or (isinstance(d, int) and not isinstance(d, bool) and 0 <= d < n)):
            return "domain must be 0 to %d or \"all\"" % (n - 1)
        if a["op"] == "assign_sink":
            if d == "all":
                return "assign_sink needs one domain"
            if a.get("sink") not in self.net.sinks:
                return "sink must be one of %s" % self.net.sinks
        return None

    def _deliver(self, record, a):
        if not self.net.domain_up[a["domain"]]:
            self._outcome(record, a, "lost: controller down")
            return
        self._outcome(record, a, getattr(self, "_do_" + a["op"])(a))

    def _outcome(self, record, a, why):
        if why is None:
            record["applied"].append(a)
            self.stats["applied"] += 1
        elif why == "no change":
            record["unchanged"].append(a)
            self.stats["unchanged"] += 1
        elif why.startswith("lost"):
            record["lost"].append(a)
            self.stats["lost"] += 1
        else:
            record["rejected"].append((a, why))
            self.stats["rejected"] += 1
        tr = self.net.tracer
        if tr is not None:
            tr.write("supervisor_action", action=a, outcome=why or "applied")

    # -- actions: None when applied, otherwise the reason ----------------------------------
    def _do_set_param(self, a):
        return self.net.controllers[a["domain"]].set_tunable(a.get("param"), a.get("value"))

    def _region(self, a):
        prop, field = self._REGION[a["op"]]
        return self.net.controllers[a["domain"]].set_region(prop, a.get(field))

    _do_set_report_interval = _do_set_beacon_interval = _do_set_aggregation = _region

    def _do_assign_sink(self, a):
        return self.net.assign_sink(a["sink"], a["domain"])

    # -- results ---------------------------------------------------------------------------------
    def extra_metrics(self):
        s = self.stats
        return {"supervisor_decisions": s["decisions"], "supervisor_actions_applied": s["applied"],
                "supervisor_actions_rejected": s["rejected"], "supervisor_actions_unchanged": s["unchanged"],
                "supervisor_actions_lost": s["lost"], "supervisor_parse_failures": s["parse_failures"],
                "supervisor_skipped": s["skipped"]}


class FunctionSupervisor(Supervisor):
    """``fn(obs) -> actions`` as a supervisor (from Python)."""

    fn = None

    def __init__(self, fn, **params):
        super().__init__(**params)
        self.fn = fn
        self.name = "function:" + getattr(fn, "__qualname__", type(fn).__name__)

    def decide(self, obs):
        return self.fn(obs)


@register_supervisor("rules")
class RuleSupervisor(Supervisor):
    """Fixed policy: repair regions that lose reports, slow down regions whose batteries run low, move the sinks of a controller that is down."""

    interval = 60.0
    #: fraction of the expected reports missing that marks a region as in trouble
    report_loss = 0.25
    #: beacon interval (s) for a region in trouble
    fast_beacon = 15.0
    #: below this battery level (%), the region reports every slow_report seconds
    low_battery_pct = 30
    slow_report = 60.0

    def on_start(self):
        self._moved = {}            # sink -> the controller it came from

    def decide(self, obs):
        acts = []
        rows = obs["domains"]
        live = [r for r in rows if r["up"]]
        for r in rows:
            d = r["domain"]
            if not r["up"]:
                if live and r["sinks"]:
                    target = min(live, key=lambda x: (len(x["sinks"]), x["domain"]))
                    for s in r["sinks"]:
                        acts.append({"op": "assign_sink", "sink": s, "domain": target["domain"]})
                        self._moved[s] = d
                continue
            for s, home in list(self._moved.items()):
                if home == d and s not in r["sinks"]:
                    acts.append({"op": "assign_sink", "sink": s, "domain": d})
                    del self._moved[s]
            missing = 1 - r["reports"] / r["expected_reports"] if r["expected_reports"] else 0.0
            fast = r["region"].get("beacon_interval") == self.fast_beacon
            if missing > self.report_loss:
                if r["params"].get("repair_paths") is False:
                    acts.append({"op": "set_param", "domain": d, "param": "repair_paths", "value": True})
                if not fast:
                    acts.append({"op": "set_beacon_interval", "domain": d, "seconds": self.fast_beacon})
            elif fast and missing < self.report_loss / 2:
                acts.append({"op": "set_beacon_interval", "domain": d, "seconds": obs["beacon_interval"]})
            low = r["battery_min_pct"] is not None and r["battery_min_pct"] < self.low_battery_pct
            if low and r["region"].get("report_interval") != self.slow_report:
                acts.append({"op": "set_report_interval", "domain": d, "seconds": self.slow_report})
        return acts


@register_supervisor("llm")
class LLMSupervisor(LLMClient, Supervisor):
    """A language model supervises the controllers: parameters, region settings, sink assignment (docs/agents.md)."""

    interval = 300.0
    objective = ("deliver as many data packets as possible, with as little energy and "
                 "control traffic as possible")

    def __init__(self, **params):
        super().__init__(**params)
        self._init_llm()

    def attach(self, network):
        super().attach(network)
        self.stats.update({k: 0 for k in self.CALL_STATS}, wall_s=0.0)
        self._wall = 0.0

    def decision_delay_s(self):
        return None if self.decision_delay == "measured" else self.decision_delay

    def system_prompt(self):
        n = len(self.net.controllers)
        lines = [
            "You supervise the %d controller%s of a software-defined wireless sensor network "
            "(SDN-WISE over IEEE 802.15.4). Each controller serves some sinks and the region of nodes "
            "that report through them; it handles every report and flow request itself. Every %g s you "
            "may set their policies." % (n, "" if n == 1 else "s", self.interval),
            "Goal: %s." % self.objective,
            "Reply with one JSON object and nothing else: "
            '{"actions": [...], "reason": "<one short sentence>"}',
            'Actions (at most %d; [] when nothing should change; D is a domain number or "all"):' % self.max_actions,
        ]
        lines += ["  " + h for h in self.ACTIONS.values()]
        lines.append("Each row covers the time since your previous decision: nodes in the region (they report "
                     "through its sinks), reports received / expected, flow requests handled, data packets "
                     "received at its sinks, nodes lost (silent too long), battery mean and minimum (%), the "
                     "controller's params and the region settings in force.")
        lines.append("A controller that is down receives nothing. Region settings travel in-band as "
                     "CONFIG packets and can be lost.")
        return "\n".join(lines)

    def action_schema(self):
        return {"type": "object", "required": ["actions"], "properties": {
            "actions": {"type": "array", "maxItems": self.max_actions, "items": {
                "type": "object", "required": ["op"], "properties": {
                    "op": {"type": "string", "enum": list(self.ACTIONS)},
                    "domain": {"type": ["integer", "string"]}, "sink": {"type": "integer"},
                    "param": {"type": "string"}, "value": {}, "seconds": {"type": "number"},
                    "on": {"type": "boolean"}}}},
            "reason": {"type": "string"}}}

    def build_prompt(self, obs):
        out = ["Time %.0f s; the last %.0f s per controller (defaults: reports every %g s, beacons every %g s):"
               % (obs["time"], obs["window_s"], obs["report_interval"], obs["beacon_interval"]),
               "domain up sinks nodes reports/expected requests data_at_sinks nodes_lost battery_mean% "
               "battery_min% params region"]
        for r in obs["domains"]:
            if r["up"]:
                out.append("%d yes %s %d %d/%d %d %d %d %s %s %s %s" % (
                    r["domain"], r["sinks"], r["nodes"], r["reports"], r["expected_reports"], r["requests"],
                    r["data_at_sinks"], r["nodes_lost"], r["battery_mean_pct"], r["battery_min_pct"],
                    json.dumps(r["params"], separators=(",", ":")), json.dumps(r["region"], separators=(",", ":"))))
            else:
                out.append("%d DOWN %s - - - - - - - %s %s" % (
                    r["domain"], r["sinks"], json.dumps(r["params"], separators=(",", ":")),
                    json.dumps(r["region"], separators=(",", ":"))))
        if self.decisions:
            d = self.decisions[-1]
            out.append("Your previous decision (t=%.0f s): %d applied, %d unchanged, %d rejected, %d lost%s"
                       % (d["t"], len(d["applied"]), len(d["unchanged"]), len(d["rejected"]), len(d["lost"]),
                          "".join("; %s: %s" % (json.dumps(a, separators=(",", ":")), why)
                                  for a, why in d["rejected"][:3])))
        return "\n".join(out)

    def decide(self, obs):
        answer = self._ask(self.system_prompt(), self.build_prompt(obs))
        if answer is None:
            return None
        text, wall_s, key, cached = answer
        self._wall = wall_s
        actions = parse_actions(text)
        if actions is None:
            self.stats["parse_failures"] += 1
        return actions

    def _tick(self):
        if self.decision_delay == "measured":
            # the delay is the model's response time, known only after the call
            self.sim.schedule(self.interval, self._tick)
            if self._pending or self.sim.now >= self.net.cfg.sim_time:
                self.stats["skipped"] += self._pending
                return
            obs = self.observe()
            self.stats["decisions"] += 1
            actions = self.decide(obs)
            record = {"t": self.sim.now, "actions": actions, "applied": [], "rejected": [], "unchanged": [],
                      "lost": []}
            self.decisions.append(record)
            if actions:
                self._pending = True
                self.sim.schedule(self._wall, self._dispatch, record, actions)
            return
        super()._tick()

    def extra_metrics(self):
        m = super().extra_metrics()
        s = self.stats
        m.update({"supervisor_llm_calls": s["calls"], "supervisor_llm_cache_hits": s["cache_hits"],
                  "supervisor_llm_errors": s["errors"], "supervisor_llm_input_tokens": s["input_tokens"],
                  "supervisor_llm_output_tokens": s["output_tokens"],
                  "supervisor_llm_wall_s": round(s["wall_s"], 3)})
        return m
