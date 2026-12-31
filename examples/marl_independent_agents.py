"""Independent learners on the multi-agent environment: one per controller.

Each agent is an epsilon-greedy bandit that picks the report interval of its
own region every step and learns from its region's reward: delivery minus
0.01 x radio mJ per node. (The default weight, 0.05, suits 10 s steps; over
60 s steps the energy term would swamp delivery.)

Replace ``Bandit`` with your multi-agent RL algorithm (independent PPO,
MAPPO, QMIX, ...); the loop is PettingZoo's parallel API.

    python examples/marl_independent_agents.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ssdwsn.sim import SimConfig
from ssdwsn.sim.marl import MultiAgentSDWSNEnv, local_reward

ARMS = [15.0, 30.0, 60.0]          # report interval (s) for the agent's region


class Bandit:
    def __init__(self, rng, epsilon=0.2):
        self.rng, self.epsilon = rng, epsilon
        self.n = [0] * len(ARMS)
        self.value = [0.0] * len(ARMS)
        self.arm = 0

    def act(self, obs, own_nodes):
        if self.rng.random() < self.epsilon or not any(self.n):
            self.arm = self.rng.randrange(len(ARMS))
        else:
            self.arm = max(range(len(ARMS)), key=lambda a: self.value[a])
        return {"report_interval": {i: ARMS[self.arm] for i in own_nodes}}

    def learn(self, reward):
        self.n[self.arm] += 1
        self.value[self.arm] += (reward - self.value[self.arm]) / self.n[self.arm]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = SimConfig.from_json(os.path.join(here, "scenarios", "multi_controller.json")).copy(sim_time=600, events=[])
    env = MultiAgentSDWSNEnv(cfg, step_interval=60,
                             reward=lambda env, agent, region, network: local_reward(env, agent, region, w_energy=0.01))
    rng = random.Random(0)
    agents = None
    for episode in range(3):
        obs, infos = env.reset(seed=episode + 1)
        agents = agents or {a: Bandit(random.Random(rng.random())) for a in env.agents}
        returns = dict.fromkeys(env.agents, 0.0)
        while env.agents:
            actions = {a: agents[a].act(obs[a], env.own_nodes(a)) for a in env.agents}
            obs, rewards, terminations, truncations, infos = env.step(actions)
            for a, r in rewards.items():
                agents[a].learn(r)
                returns[a] += r
        s = env.summary()
        print("episode %d  pdr %.3f  radio energy %.3f J  returns %s"
              % (episode, s["pdr"], s["energy_comm_mean_j"],
                 " ".join("%s=%.2f" % (a.split("_")[1], r) for a, r in returns.items())))
    for a, b in agents.items():
        print("%s prefers a report every %g s (values %s)"
              % (a, ARMS[max(range(len(ARMS)), key=lambda k: b.value[k])],
                 ", ".join("%g s: %.3f" % (arm, v) for arm, v in zip(ARMS, b.value))))


if __name__ == "__main__":
    main()
