"""Gym-style environment for learning-based controllers (DRL, bandits, ...).

The agent *is* the SDN controller's decision logic: every ``step_interval``
seconds of simulated time it receives an observation built from the
controller's (report-based) view and returns an action that is executed
in-band through :class:`~ssdwsn.sim.controller.ControllerAPI`.

The interface follows Gymnasium (``reset() -> (obs, info)``,
``step(a) -> (obs, reward, terminated, truncated, info)``) without depending
on it; wrap it with ``gymnasium.Env`` if you need spaces.  numpy is optional:
observations are numpy arrays when numpy is installed, nested lists otherwise.

Observation (``obs["nodes"]``, shape ``[N, len(FEATURES)]``, row = node index)::

    known, is_sink, energy_fraction, hops/DIST_MAX, degree/max_degree,
    mean_neighbour_prr, report_interval/base, age_of_last_report/base

Action: a dict with any of these keys (missing keys = no change)::

    "report_interval": sequence/dict  node -> seconds  (None entries skipped)
    "beacon_interval": sequence/dict  node -> seconds
    "aggregator":      sequence/dict  node -> bool
    "node_cost":       sequence/dict  node -> multiplicative cost (>0) applied to
                                      links *into* the node by the routing metric
    "reroute":         bool           remove installed rules so that new routes are
                                      computed with the new costs

or a callable ``action(api, view)`` for anything else.

Reward: ``reward_fn(env, delta) -> float``; ``delta`` holds the per-step
changes of the counters (generated, delivered, energy_j, comm_energy_j,
control_frames, dead).  The default is ``PDR_step - w_energy *
radio_energy_per_node_mJ - w_ctrl * control_frames_per_node`` (radio = TX/RX
energy: the MCU/idle-listening floor is not controllable by the agent).
"""

import math

from ssdwsn.sim.config import SimConfig
from ssdwsn.sim.controller import get_controller
from ssdwsn.sim.network import Network
from ssdwsn.sim.node import NO_ROUTE
from ssdwsn.util.constants import Constants as ct

FEATURES = ["known", "is_sink", "energy", "hops", "degree", "mean_prr", "report_interval", "report_age"]


def default_reward(env, d, w_energy=0.05, w_ctrl=0.01):
    pdr = d["delivered"] / d["generated"] if d["generated"] else 1.0
    n = max(1, env.network.n)
    return pdr - w_energy * 1000.0 * d["comm_energy_j"] / n - w_ctrl * d["control_frames"] / n


class SDWSNEnv:
    """Gymnasium-like environment around :class:`~ssdwsn.sim.network.Network`.

    >>> env = SDWSNEnv(SimConfig(), base_controller="link-quality", step_interval=10)
    >>> obs, info = env.reset(seed=1)
    >>> obs, r, term, trunc, info = env.step({"report_interval": [10.0] * env.n})
    """

    def __init__(self, cfg=None, base_controller="link-quality", step_interval=10.0,
                 reward_fn=None, episode_time=None, seed=None, use_numpy=True):
        self.cfg = (cfg or SimConfig()).validate()
        self.base_controller = base_controller
        self.step_interval = float(step_interval)
        self.reward_fn = reward_fn or default_reward
        self.episode_time = float(episode_time if episode_time is not None else self.cfg.sim_time)
        self.seed = self.cfg.seed if seed is None else seed
        self._np = None
        if use_numpy:
            try:
                import numpy
                self._np = numpy
            except ImportError:
                pass
        self.network = None
        self.n = None

    # ------------------------------------------------------------------
    def _make_controller(self):
        base = get_controller(self.base_controller) if isinstance(self.base_controller, str) \
            else self.base_controller

        class AgentController(base):
            name = "%s+agent" % base.name

            def on_start(self):
                super().on_start()
                self.node_cost = {}

            def link_cost(self, u, v):
                return super().link_cost(u, v) * self.node_cost.get(v, 1.0)

        params = self.cfg.controller_params.get(getattr(base, "name", ""), {})
        return AgentController(**params)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.seed = seed
        if self.cfg.control_plane.domains != "single":
            raise ValueError("SDWSNEnv drives one controller: use control_plane.domains = \"single\", "
                             "or ssdwsn.sim.marl.MultiAgentSDWSNEnv for one agent per controller")
        self.network = Network(self.cfg, self._make_controller(), seed=self.seed)
        self.n = self.network.n
        self.network.start()
        # run the warm-up without agent actions (topology discovery, first reports)
        self.network.sim.run(self.cfg.warmup if self.cfg.warmup > 0 else self.step_interval)
        self._last = self._counters()
        return self._observe(), self._info()

    @property
    def controller(self):
        return self.network.controller

    @property
    def now(self):
        return self.network.sim.now

    def step(self, action):
        if self.network is None:
            raise RuntimeError("call reset() first")
        self._apply(action)
        target = min(self.now + self.step_interval, self.episode_time)
        self.network.sim.run(target)
        cur = self._counters()
        delta = {k: cur[k] - self._last[k] for k in cur}
        self._last = cur
        reward = float(self.reward_fn(self, delta))
        terminated = self.network.sim.halted
        truncated = (not terminated) and self.now >= self.episode_time - 1e-9
        info = self._info()
        info["delta"] = delta
        return self._observe(), reward, terminated, truncated, info

    def summary(self):
        return self.network.summary()

    # ------------------------------------------------------------------
    def _items(self, value):
        if value is None:
            return []
        if isinstance(value, dict):
            return list(value.items())
        if self._np is not None and isinstance(value, self._np.ndarray):
            value = value.tolist()
        return list(enumerate(value))

    def _apply(self, action, ctrl=None, allowed=None):
        """Execute ``action`` through ``ctrl`` (default: the controller). With
        ``allowed`` (a set of nodes), the settings sent to other nodes are
        ignored (node_cost, which only changes ctrl's own routing, is not);
        returns how many were ignored."""
        if action is None:
            return 0
        ctrl = ctrl or self.controller
        api = ctrl.api
        if callable(action):
            action(api, ctrl.view)
            return 0
        unknown = set(action) - {"report_interval", "beacon_interval", "aggregator", "node_cost", "reroute"}
        if unknown:
            raise KeyError("unknown action keys: %s" % ", ".join(sorted(unknown)))
        known = ctrl.view.nodes
        ignored = 0

        def items(key, everywhere=False):
            nonlocal ignored
            for node, v in self._items(action.get(key)):
                if v is None:
                    continue
                if allowed is not None and not everywhere and int(node) not in allowed:
                    ignored += 1
                    continue
                yield int(node), v
        for node, s in items("report_interval"):
            if node in known and not known[node].is_sink:
                api.set_report_interval(node, float(s))
        for node, s in items("beacon_interval"):
            if node in known:
                api.set_beacon_interval(node, float(s))
        for node, on in items("aggregator"):
            if node in known and not known[node].is_sink:
                api.set_aggregator(node, bool(on))
        for node, c in items("node_cost", everywhere=True):
            ctrl.node_cost[node] = max(float(c), 1e-6)
        if action.get("reroute"):
            for node in list(known):
                if not known[node].is_sink and (allowed is None or node in allowed):
                    api.remove_rule(node)
        return ignored

    def _counters(self):
        m = self.network.metrics
        now = self.now
        energy = comm = 0.0
        for nd in self.network.nodes:
            if not nd.is_sink:
                nd.energy.update(now)
                energy += nd.energy.consumed
                comm += nd.energy.communication
        return {
            "generated": len(m.generated),
            "delivered": len(m.delivered),
            "energy_j": energy,
            "comm_energy_j": comm,
            "control_frames": sum(v for k, v in m.frames_all.items() if k not in ("data", "ack")),
            "dead": len(m.deaths),
        }

    def _observe(self, ctrl=None):
        net = self.network
        view = (ctrl or self.controller).view
        base = net.cfg.protocol.report_interval
        now = self.now
        degs = {i: len(view.successors(i)) for i in view.nodes}
        max_deg = max(degs.values(), default=1) or 1
        rows = []
        for i in range(net.n):
            nv = view.nodes.get(i)
            if nv is None:
                rows.append([0.0] * len(FEATURES))
                continue
            succ = view.successors(i)
            prr = [view.prr(i, j) for j in succ]
            hops = nv.hops if nv.hops != NO_ROUTE else ct.DIST_MAX
            age = (now - nv.last_report) / base if nv.last_report is not None else 0.0
            rows.append([1.0, 1.0 if nv.is_sink else 0.0, nv.energy_fraction,
                         min(hops, ct.DIST_MAX) / ct.DIST_MAX, degs[i] / max_deg,
                         (sum(prr) / len(prr)) if prr else 0.0,
                         (nv.report_interval or base) / base, age])
        adj = [[0.0] * net.n for _ in range(net.n)]
        for u in view.nodes:
            for v in view.successors(u):
                if v < net.n:
                    adj[u][v] = view.prr(u, v)
        if self._np is not None:
            np = self._np
            return {"nodes": np.asarray(rows, dtype=np.float32), "adjacency": np.asarray(adj, dtype=np.float32),
                    "time": np.float32(now)}
        return {"nodes": rows, "adjacency": adj, "time": now}

    def _info(self):
        m = self.network.metrics
        gen, dlv = len(m.generated), len(m.delivered)
        return {"time": self.now, "generated": gen, "delivered": dlv,
                "pdr_cumulative": dlv / gen if gen else math.nan,
                "alive": sum(1 for n in self.network.nodes if n.alive),
                "known_nodes": len(self.controller.view.nodes)}
