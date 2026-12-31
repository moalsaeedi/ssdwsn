"""Minimal agent loop on the gym-style environment.

Replace ``policy`` with your DRL agent (stable-baselines3, RLlib, a custom
PyTorch model, ...).  Observations come from the controller's report-based
view; actions are executed in-band (CONFIG packets).

    python examples/rl_random_agent.py
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ssdwsn.sim import SimConfig
from ssdwsn.sim.env import SDWSNEnv


def policy(obs, n, rng):
    # random report interval per node in [5, 40] s
    return {"report_interval": [rng.choice([5.0, 10.0, 20.0, 40.0]) for _ in range(n)]}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = SimConfig.from_json(os.path.join(here, "scenarios", "grid49.json")).copy(sim_time=300)
    env = SDWSNEnv(cfg, base_controller="link-quality", step_interval=20)
    rng = random.Random(0)
    for episode in range(2):
        obs, info = env.reset(seed=episode + 1)
        total = 0.0
        while True:
            obs, reward, terminated, truncated, info = env.step(policy(obs, env.n, rng))
            total += reward
            if terminated or truncated:
                break
        s = env.summary()
        print("episode %d  return %.3f  pdr %.3f  control frames %d"
              % (episode, total, s["pdr"], s["control_frames"]))


if __name__ == "__main__":
    main()
