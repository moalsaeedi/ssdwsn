"""Fast seeded discrete-event surrogate for SSDWSN. Pure standard library."""
from .config import (CORRECTED_REPORTING, LEGACY_REPORTING,
                     REPORTING_SEMANTICS, SimConfig)
from .simulator import Simulator, RunResult
from .topology import Topology, load_ssdwsn_topology, random_topology

__all__ = ["SimConfig", "Simulator", "RunResult", "Topology",
           "load_ssdwsn_topology", "random_topology",
           "LEGACY_REPORTING", "CORRECTED_REPORTING", "REPORTING_SEMANTICS"]
