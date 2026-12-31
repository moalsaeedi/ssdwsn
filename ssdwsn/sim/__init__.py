"""Deterministic discrete-event simulator for Software-Defined WSNs (SSDWSN-sim).

Quick start::

    from ssdwsn.sim import SimConfig, Network
    cfg = SimConfig.from_dict({"topology": {"type": "grid", "nodes": 49}, "sim_time": 300})
    print(Network(cfg, "link-quality", seed=1).run())

See ``docs/SIMULATOR.md`` for the model description and how to plug in a new
controller (routing / traffic-control proposal) or node class (data-plane
proposal), and ``docs/llm.md`` for the language-model controller.
"""

from ssdwsn.sim.config import SimConfig
from ssdwsn.sim.controller import (CONTROLLERS, Controller, ControllerAPI, NetworkView,
                                   get_controller, register_controller)
from ssdwsn.sim.engine import Simulator
from ssdwsn.sim.llm import LLM_BACKENDS, LLMBackend, LLMController, register_llm_backend
from ssdwsn.sim.network import Network
from ssdwsn.sim.supervisor import SUPERVISORS, Supervisor, get_supervisor, register_supervisor
from ssdwsn.sim.node import NODES, SimNode, get_node_class, register_node

__all__ = ["SimConfig", "Network", "Simulator", "Controller", "ControllerAPI", "NetworkView",
           "register_controller", "get_controller", "CONTROLLERS", "SimNode", "register_node",
           "get_node_class", "NODES", "LLMController", "LLMBackend", "register_llm_backend",
           "LLM_BACKENDS", "Supervisor", "register_supervisor", "get_supervisor", "SUPERVISORS",
           "run_experiment"]


def run_experiment(*args, **kwargs):
    from ssdwsn.sim.experiment import run_experiment as _run
    return _run(*args, **kwargs)
