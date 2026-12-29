"""SDWSN-RepairBench minimum contract prototype (Track F, wave 1).

Builds on the platform fast simulator in
../../../platform-fast-simulator. No paid API calls are made anywhere in
this package; the LLM agent is an interface stub.
"""
import sys
from pathlib import Path

_PLATFORM = next((p for p in (Path(__file__).resolve().parents[1] / "platform",
                              Path(__file__).resolve().parents[3] / "platform-fast-simulator")
                  if (p / "fastsim").is_dir()),
                 Path(__file__).resolve().parents[1] / "platform")
if str(_PLATFORM) not in sys.path:
    sys.path.insert(0, str(_PLATFORM))

from .actions import (Abstain, QuarantineNode, ReleaseQuarantine,
                      RequestTelemetryRefresh, RerouteFlow, Rollback,
                      SetReportingInterval, ToggleAggregation, TypedAction)
from .agents import (DoNothingAgent, LLMAgentStub, OracleIshAgent,
                     OracleReferenceAgent, PrivilegedRuleAgent,
                     RuleBasedRepairAgent, global_reroute_actions, make_agent)
from .rl_agent import MACRO_ACTIONS, TabularQRepairAgent, encode_state
from .environment import (ActionResult, GuardrailConfig, RepairEnvironment,
                          RollbackResult)
from .faults import (ALL_FAMILIES, COMPOUND_FAMILIES, FAMILIES, STALE_FAMILIES, FaultSpec,
                     assess_inert, make_fault)
from .runner import ExperimentConfig, ExperimentRunner, run_episode
from .topologies import (SEEN_FAMILIES, UNSEEN_FAMILIES, make_topology,
                         validate_split)

__all__ = [
    "TypedAction", "RerouteFlow", "SetReportingInterval", "ToggleAggregation",
    "QuarantineNode", "ReleaseQuarantine", "RequestTelemetryRefresh",
    "Abstain", "Rollback",
    "DoNothingAgent", "RuleBasedRepairAgent", "OracleIshAgent",
    "OracleReferenceAgent", "PrivilegedRuleAgent", "global_reroute_actions",
    "TabularQRepairAgent", "MACRO_ACTIONS", "encode_state",
    "LLMAgentStub", "make_agent",
    "GuardrailConfig", "RepairEnvironment", "ActionResult", "RollbackResult",
    "FAMILIES", "ALL_FAMILIES", "COMPOUND_FAMILIES", "STALE_FAMILIES", "FaultSpec",
    "make_fault", "assess_inert",
    "ExperimentConfig", "ExperimentRunner", "run_episode",
    "SEEN_FAMILIES", "UNSEEN_FAMILIES", "make_topology", "validate_split",
]
