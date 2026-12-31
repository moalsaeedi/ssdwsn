"""Multi-agent environment: one learning agent per control domain.

The interface follows PettingZoo's parallel API without depending on it::

    env = MultiAgentSDWSNEnv(cfg)               # cfg.control_plane.domains = "per_sink", for example
    obs, infos = env.reset(seed=1)              # dicts keyed by agent: "controller_0", ...
    while env.agents:
        actions = {a: policy(obs[a]) for a in env.agents}
        obs, rewards, terminations, truncations, infos = env.step(actions)

Each agent is the decision logic of one domain's controller. It observes that
controller's view, which holds its own region from reports and the rest from
east-west updates, and acts in-band through it. An observation is the
:class:`~ssdwsn.sim.env.SDWSNEnv` observation of that view plus ``own``: 1 for
the nodes whose reports reach this controller. Actions use the SDWSNEnv
format. With ``own_nodes_only`` (the default), the settings sent to nodes of
other regions are ignored and counted in ``infos[agent]["ignored"]``;
``node_cost`` only changes the agent's own routing and may name any node.

Rewards: ``"local"`` (the default) rewards each agent for its own region: the
delivery ratio of the data generated there in the step, minus
``w_energy`` × radio mJ per node. ``"shared"`` gives every agent the
network-wide :func:`~ssdwsn.sim.env.default_reward`. A function
``reward(env, agent, local, global_delta)`` can replace both.
"""

from itertools import islice

from ssdwsn.sim.env import SDWSNEnv, default_reward
from ssdwsn.sim.network import Network


def local_reward(env, agent, d, w_energy=0.05):
    """Delivery ratio of the region's data in the step minus w_energy x radio mJ per node of the region."""
    pdr = d["delivered"] / d["generated"] if d["generated"] else 1.0
    return pdr - w_energy * 1000.0 * d["comm_energy_j"] / max(1, d["nodes"])


class MultiAgentSDWSNEnv(SDWSNEnv):
    """One agent per control domain (PettingZoo parallel API, no dependency)."""

    metadata = {"name": "ssdwsn_marl_v0"}

    def __init__(self, cfg=None, base_controller="link-quality", step_interval=10.0, reward="local",
                 own_nodes_only=True, episode_time=None, seed=None, use_numpy=True):
        super().__init__(cfg, base_controller, step_interval, None, episode_time, seed, use_numpy)
        if not (callable(reward) or reward in ("local", "shared")):
            raise ValueError('reward must be "local", "shared" or a function')
        self.reward = reward
        self.own_nodes_only = own_nodes_only
        self.agents, self.possible_agents = [], []

    # -- helpers -------------------------------------------------------------------
    def _ctrl(self, agent):
        return self.network.controllers[self.possible_agents.index(agent)]

    def own_nodes(self, agent):
        """The sensor nodes whose reports reach this agent's controller."""
        return set(self._ctrl(agent).view.own_nodes())

    def _domain_of(self, node):
        nd = self.network.nodes[node]
        return self.network.sink_domain.get(nd.sink) if nd.sink is not None else None

    def _local_counters(self):
        """Per domain: data generated and delivered since the last step (by the
        source's region), radio energy and nodes."""
        net, now = self.network, self.now
        n = len(net.controllers)
        out = [{"generated": 0, "delivered": 0, "comm_energy_j": 0.0, "nodes": 0} for _ in range(n)]
        m = net.metrics
        # the packets generated since the previous step (generated is in time order)
        for uid, (_, src, _) in islice(m.generated.items(), self._gen_seen, None):
            d = self._domain_of(src)
            if d is not None:
                out[d]["generated"] += 1
                if uid in m.delivered:
                    out[d]["delivered"] += 1
        self._gen_seen = len(m.generated)
        for nd in net.nodes:
            if nd.is_sink:
                continue
            d = self._domain_of(nd.idx)
            nd.energy.update(now)
            comm = nd.energy.communication
            if d is not None:
                out[d]["comm_energy_j"] += comm - self._comm.get(nd.idx, 0.0)
                out[d]["nodes"] += 1
            self._comm[nd.idx] = comm
        return out

    def _agent_obs(self, agent):
        obs = self._observe(self._ctrl(agent))
        own = self.own_nodes(agent)
        mask = [1.0 if i in own else 0.0 for i in range(self.network.n)]
        obs["own"] = self._np.asarray(mask, dtype=self._np.float32) if self._np is not None else mask
        return obs

    def _agent_info(self, agent):
        c = self._ctrl(agent)
        return {"time": self.now, "domain": c.domain, "up": self.network.domain_up[c.domain],
                "sinks": c.connected_sinks(), "own_nodes": len(self.own_nodes(agent)),
                "known_nodes": len(c.view.nodes)}

    # -- PettingZoo parallel API ---------------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.seed = seed
        self.network = Network(self.cfg, self._make_controller(), seed=self.seed)
        self.n = self.network.n
        self.network.start()
        self.network.sim.run(self.cfg.warmup if self.cfg.warmup > 0 else self.step_interval)
        self.possible_agents = ["controller_%d" % d for d in range(len(self.network.controllers))]
        self.agents = list(self.possible_agents)
        self._last = self._counters()
        self._comm, self._gen_seen = {}, 0
        self._local_counters()          # baselines: energy, packets so far
        return ({a: self._agent_obs(a) for a in self.agents},
                {a: self._agent_info(a) for a in self.agents})

    def step(self, actions):
        if self.network is None:
            raise RuntimeError("call reset() first")
        ignored = {}
        for agent, action in (actions or {}).items():
            if agent not in self.agents:
                raise KeyError("unknown or finished agent %r" % agent)
            allowed = self.own_nodes(agent) if self.own_nodes_only else None
            ignored[agent] = self._apply(action, self._ctrl(agent), allowed)
        self.network.sim.run(min(self.now + self.step_interval, self.episode_time))
        cur = self._counters()
        delta = {k: cur[k] - self._last[k] for k in cur}
        self._last = cur
        local = self._local_counters()
        rewards = {}
        for k, agent in enumerate(self.possible_agents):
            if callable(self.reward):
                rewards[agent] = float(self.reward(self, agent, local[k], delta))
            elif self.reward == "shared":
                rewards[agent] = float(default_reward(self, delta))
            else:
                rewards[agent] = float(local_reward(self, agent, local[k]))
        terminated = self.network.sim.halted
        truncated = (not terminated) and self.now >= self.episode_time - 1e-9
        agents = list(self.agents)
        obs = {a: self._agent_obs(a) for a in agents}
        infos = {}
        for k, a in enumerate(self.possible_agents):
            if a in agents:
                infos[a] = dict(self._agent_info(a), local=local[k], ignored=ignored.get(a, 0))
        if terminated or truncated:
            self.agents = []
        return (obs, {a: rewards[a] for a in agents}, {a: terminated for a in agents},
                {a: truncated for a in agents}, infos)
