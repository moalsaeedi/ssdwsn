import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ssdwsn.sim.config import SimConfig  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def small_cfg(**over):
    cfg = SimConfig()
    cfg.topology.type = "grid"
    cfg.topology.nodes = 16
    cfg.topology.spacing = 30
    cfg.sim_time = 120
    cfg.warmup = 30
    cfg.sample_interval = 0
    return cfg.copy(**over)
