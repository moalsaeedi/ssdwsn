"""Typed Track F/I -> original SSDWSN (staging copy) adapter.

Importing this package inserts ``../staging`` at the front of sys.path so
``ssdwsn`` resolves to the staging copy, never the original clone.
"""
from .core import (  # noqa: F401
    AdapterError, ControllerActionAdapter, EnergyAdapter, Mismatch,
    MISMATCHES, NodeRegistry, OriginalClasses, ReportingAdapter,
    RoutingAdapter, TopologyAdapter, TypedNode, decode_drl_action,
    encode_drl_action, load_original, parse_typed_id, reporting_period_ms,
    track_i_node_id, wire_id,
)
__all__ = [n for n in dir() if not n.startswith("_")]
