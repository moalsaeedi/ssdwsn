"""Scheduled scenario events for test-bed experiments: faults, attacks, interference.

``SimConfig.events`` is a list of objects, each with ``at`` (time, s) and
``action``. An optional ``duration`` (s) undoes the action afterwards.

Node selection (fail / recover / attack): ``nodes`` (list of indices),
``random`` (that many battery nodes, drawn from the ``events`` stream),
``busiest`` (the k battery nodes that have forwarded the most data so far,
a targeted attack or the worst-case failure) or ``region`` ``[x, y, radius]``
(every battery node in the disc, for correlated failures).
``include_sinks: true`` also allows sinks to be picked.

=====================  ===================================================================
``fail``               crash the nodes (RAM lost, battery kept)
``recover``            reboot crashed nodes
``controller_outage``  the controller is unreachable: packets to and from it are lost
                       (``"domain": d`` or a list: only those control domains)
``jammer``             a jammer at ``position`` ``[x, y]`` with ``power_dbm`` (default 0).
                       Optional ``period`` and ``on_time`` (s) make it pulse.
``degrade_link``       add ``loss_db`` to ``link`` ``[i, j]`` (both directions unless
                       ``symmetric: false``)
``attack``             compromised forwarders: ``type`` is ``blackhole``,
                       ``selective_forwarding`` (``drop_probability``, default 0.5) or
                       ``sinkhole`` (advertises hop count 0 and drops). ``control: true``
                       also drops reports and requests they forward.
``stop_attack``        the nodes behave again
=====================  ===================================================================

``EventScheduler.log`` records what each event did: one dict per firing with
``t``, ``action``, ``nodes`` (the nodes it acted on, empty for jammers, links
and outages) and ``params`` (the event's other fields), and one with
``"end": True`` when an event with a ``duration`` is undone.

Example::

    "events": [
      {"at": 300, "action": "fail", "region": [90, 90, 40], "duration": 120},
      {"at": 400, "action": "jammer", "position": [60, 60], "power_dbm": 5, "duration": 60},
      {"at": 500, "action": "attack", "type": "selective_forwarding", "random": 3,
       "drop_probability": 0.7}
    ]
"""

import math

from ssdwsn.sim.radio import dbm_to_mw

ACTIONS = ("fail", "recover", "controller_outage", "jammer", "degrade_link", "attack", "stop_attack")
ATTACKS = ("blackhole", "selective_forwarding", "sinkhole")


def validate_events(events):
    """Return a list of error strings for a ``SimConfig.events`` list."""
    errors = []
    for k, ev in enumerate(events or []):
        where = "events[%d]" % k
        if not isinstance(ev, dict):
            errors.append("%s must be an object" % where)
            continue
        if "at" not in ev or not isinstance(ev["at"], (int, float)) or ev["at"] < 0:
            errors.append("%s needs a time 'at' >= 0" % where)
        a = ev.get("action")
        if a not in ACTIONS:
            errors.append("%s: action must be one of %s" % (where, ", ".join(ACTIONS)))
            continue
        if a in ("fail", "recover", "attack", "stop_attack") and not any(k in ev for k in ("nodes", "random", "busiest", "region")):
            errors.append("%s: %s needs nodes, random, busiest or region" % (where, a))
        if a == "jammer" and len(ev.get("position", ())) != 2:
            errors.append("%s: jammer needs position [x, y]" % where)
        if a == "degrade_link" and (len(ev.get("link", ())) != 2 or "loss_db" not in ev):
            errors.append("%s: degrade_link needs link [i, j] and loss_db" % where)
        if a == "attack" and ev.get("type") not in ATTACKS:
            errors.append("%s: attack type must be one of %s" % (where, ", ".join(ATTACKS)))
        if "duration" in ev and (not isinstance(ev["duration"], (int, float)) or ev["duration"] <= 0):
            errors.append("%s: duration must be > 0" % where)
    return errors


class EventScheduler:
    def __init__(self, network):
        self.net = network
        self.sim = network.sim
        self.log = []                 # dicts: t, action, nodes, params (+ end)
        self._rng = None
        self._selected = []

    def start(self):
        for ev in self.net.cfg.events or []:
            self.sim.schedule_at(float(ev["at"]), self._fire, dict(ev))

    @property
    def rng(self):
        if self._rng is None:
            self._rng = self.sim.rng("events")
        return self._rng

    # ------------------------------------------------------------------
    def select(self, ev):
        net = self.net
        allow_sinks = ev.get("include_sinks", False)
        pool = [i for i in range(net.n) if allow_sinks or i not in net.sinks]
        if "nodes" in ev:
            nodes = [int(i) for i in ev["nodes"]]
            bad = [i for i in nodes if not 0 <= i < net.n]
            if bad:
                raise ValueError("event nodes out of range: %s" % bad)
            return nodes
        if "region" in ev:
            x, y, r = ev["region"]
            pos = net.topology.positions
            return [i for i in pool if math.hypot(pos[i][0] - x, pos[i][1] - y) <= r]
        if "busiest" in ev:
            k = int(ev["busiest"])
            alive = [i for i in pool if net.nodes[i].alive]
            return sorted(sorted(alive, key=lambda i: (-net.nodes[i].forwarded, i))[:k])
        k = min(int(ev["random"]), len(pool))
        return sorted(self.rng.sample(pool, k))

    def _select(self, ev):
        nodes = self.select(ev)
        self._selected = list(nodes)
        return nodes

    def _fire(self, ev):
        action = ev["action"]
        self._selected = []
        undo = getattr(self, "_do_" + action)(ev)
        entry = {"t": self.sim.now, "action": action, "nodes": self._selected,
                 "params": {k: v for k, v in ev.items() if k not in ("at", "action")}}
        self.log.append(entry)
        self.net.metrics.event("scenario:" + action)
        if ev.get("duration") and undo is not None:
            def end():
                undo()
                self.log.append({"t": self.sim.now, "action": action, "nodes": entry["nodes"],
                                 "params": entry["params"], "end": True})
            self.sim.schedule(float(ev["duration"]), end)

    # -- actions -------------------------------------------------------
    def _do_fail(self, ev):
        failed = [i for i in self._select(ev) if self.net.nodes[i].fail()]
        self._selected = failed

        def undo():
            for i in failed:
                self.net.nodes[i].recover()
        return undo

    def _do_recover(self, ev):
        for i in self._select(ev):
            self.net.nodes[i].recover()

    def _do_controller_outage(self, ev):
        net = self.net
        n = len(net.domain_up)
        dom = ev.get("domain")
        doms = list(range(n)) if dom is None else ([dom] if isinstance(dom, int) else list(dom))
        bad = [d for d in doms if not isinstance(d, int) or not 0 <= d < n]
        if bad:
            raise ValueError("controller_outage: domain %s out of range (%d control domains)" % (bad, n))
        down = [d for d in doms if net.domain_up[d]]
        for d in down:
            net.set_domain_up(d, False)

        def undo():
            for d in down:
                net.set_domain_up(d, True)
        return undo

    def _do_jammer(self, ev):
        net = self.net
        radio = net.cfg.radio
        x, y = ev["position"]
        p_dbm = float(ev.get("power_dbm", 0.0))
        powers = {}
        for i, (xi, yi) in enumerate(net.topology.positions):
            rx = p_dbm - net.links.loss_fn(math.hypot(xi - x, yi - y), radio)
            if rx >= net.links.floor:
                powers[i] = dbm_to_mw(rx)
        state = {"on": False, "active": True}

        def switch(on):
            if on != state["on"]:
                net.channel.external_interference(powers, on)
                state["on"] = on

        period, on_time = ev.get("period"), ev.get("on_time")
        if period and on_time and on_time < period:
            def pulse():
                if not state["active"]:
                    return
                switch(True)
                self.sim.schedule(on_time, switch, False)
                self.sim.schedule(period, pulse)
            pulse()
        else:
            switch(True)

        def undo():
            state["active"] = False
            switch(False)
        return undo

    def _do_degrade_link(self, ev):
        i, j = (int(v) for v in ev["link"])
        db = float(ev["loss_db"])
        pairs = [(i, j), (j, i)] if ev.get("symmetric", True) else [(i, j)]
        for a, b in pairs:
            self.net.links.attenuate(a, b, db)

        def undo():
            for a, b in pairs:
                self.net.links.attenuate(a, b, -db)
        return undo

    def _do_attack(self, ev):
        spec = {"type": ev["type"], "drop_probability": float(ev.get("drop_probability", 0.5)),
                "control": bool(ev.get("control", False))}
        nodes = self._select(ev)
        for i in nodes:
            self.net.nodes[i].attack = dict(spec)

        def undo():
            for i in nodes:
                self.net.nodes[i].attack = None
        return undo

    def _do_stop_attack(self, ev):
        for i in self._select(ev):
            self.net.nodes[i].attack = None
