"""SwarmSD-WSN Track I prototype (local only).

Epoch simulator aligned with platform v2 mechanisms (aggregation
suppression with freshness cost, distance link loss, congestion,
controller-state age) and Track F typed actions, extended with
kinematic ground robots. Simplified and labelled as such: no physics,
no hardware claim.
"""
from .sim import (FAULTS, SEMANTICS, EpisodeConfig, run_episode,
                  train_rl, AGENTS)

__all__ = ["FAULTS", "SEMANTICS", "EpisodeConfig", "run_episode",
           "train_rl", "AGENTS"]
