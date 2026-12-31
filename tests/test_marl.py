"""The multi-agent environment: one agent per control domain."""

import json

import pytest

from ssdwsn.sim import SimConfig
from ssdwsn.sim.env import SDWSNEnv
from ssdwsn.sim.marl import MultiAgentSDWSNEnv

BASE = {"topology": {"type": "grid", "nodes": 64, "spacing": 30, "sinks": 4}, "sim_time": 200, "warmup": 60,
        "radio": {"shadowing_std_db": 0.0}, "traffic": {"interval": 10.0},
        "protocol": {"report_interval": 30, "beacon_interval": 30},
        "control_plane": {"domains": "per_sink"}}


def cfg(**kw):
    d = json.loads(json.dumps(BASE))
    d.update(kw)
    return SimConfig.from_dict(d)


def test_parallel_api_and_regions():
    env = MultiAgentSDWSNEnv(cfg(), step_interval=20, use_numpy=False)
    obs, infos = env.reset(seed=1)
    assert env.agents == env.possible_agents == ["controller_%d" % d for d in range(4)]
    own = [env.own_nodes(a) for a in env.agents]
    # the regions are disjoint, and each agent's mask marks its own region
    assert sum(len(o) for o in own) == len(set().union(*own)) >= 55
    for a, o in zip(env.agents, own):
        assert {i for i, m in enumerate(obs[a]["own"]) if m} == o
        assert len(obs[a]["nodes"]) == env.n and infos[a]["own_nodes"] == len(o)
    steps = 0
    while env.agents:
        obs, rew, term, trunc, infos = env.step({a: None for a in env.agents})
        steps += 1
        assert set(rew) == set(term) == set(trunc) == set(infos) == set(obs)
    assert steps == 7 and all(trunc.values()) and env.agents == []
    with pytest.raises(KeyError):
        env.step({"controller_0": None})


def test_local_rewards_follow_each_region():
    env = MultiAgentSDWSNEnv(cfg(), step_interval=20)
    env.reset(seed=1)
    _, rew, _, _, infos = env.step({})
    _, rew, _, _, infos = env.step({})
    loc = [infos[a]["local"] for a in env.possible_agents]
    # the regions together account for the data of the whole network
    gen = sum(1 for t, _, _ in env.network.metrics.generated.values() if env.now - 20 <= t < env.now)
    assert sum(d["generated"] for d in loc) == gen
    for a, d in zip(env.possible_agents, loc):
        pdr = d["delivered"] / d["generated"]
        assert rew[a] == pytest.approx(pdr - 0.05 * 1000 * d["comm_energy_j"] / d["nodes"])
    shared = MultiAgentSDWSNEnv(cfg(), step_interval=20, reward="shared")
    shared.reset(seed=1)
    _, rew, _, _, _ = shared.step({})
    assert len(set(rew.values())) == 1


def test_an_agent_acts_on_its_own_region_only():
    env = MultiAgentSDWSNEnv(cfg(), step_interval=20)
    env.reset(seed=1)
    own0 = env.own_nodes("controller_0")
    _, _, _, _, infos = env.step({"controller_0": {"report_interval": {i: 20.0 for i in range(env.n)}}})
    assert infos["controller_0"]["ignored"] == env.n - len(own0)
    env.step({})
    nodes = env.network.nodes
    # CONFIG packets travel in-band and a few can be lost
    assert sum(nodes[i].report_interval == 20 for i in own0) >= 0.8 * len(own0)
    assert all(nodes[i].report_interval == 30 for i in range(env.n) if i not in own0 and not nodes[i].is_sink)
    # node costs are per agent: each agent has its own controller
    env.step({"controller_1": {"node_cost": {3: 5.0}}})
    assert env.network.controllers[1].node_cost == {3: 5.0} and env.network.controllers[0].node_cost == {}


def test_same_seed_same_episode_and_one_domain():
    def episode(env):
        env.reset(seed=3)
        out = []
        while env.agents:
            out.append(env.step({a: {"aggregator": {i: True for i in env.own_nodes(a)}} for a in env.agents})[1])
        return out
    assert episode(MultiAgentSDWSNEnv(cfg(), step_interval=50)) == episode(MultiAgentSDWSNEnv(cfg(), step_interval=50))
    # one domain: one agent, and the single-agent environment's observation
    c = cfg(control_plane={})
    m = MultiAgentSDWSNEnv(c, step_interval=20, use_numpy=False)
    obs, _ = m.reset(seed=1)
    s = SDWSNEnv(c, step_interval=20, use_numpy=False)
    o, _ = s.reset(seed=1)
    assert m.agents == ["controller_0"] and obs["controller_0"]["nodes"] == o["nodes"]


def test_the_single_agent_env_refuses_several_domains():
    with pytest.raises(ValueError):
        SDWSNEnv(cfg(), step_interval=20).reset(seed=1)
