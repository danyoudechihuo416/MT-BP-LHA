"""
planner/learned_astar.py
------------------------
BP-LHA*: battery-aware payload-sensitive learning-heuristic A*.

Stage      : 10
Status     : NOT IMPLEMENTED -- Stage 0 skeleton only.

Planned responsibilities
------------------------
- Replace the hand-crafted heuristic:  f(n) = g(n) + h_theta(n).
- h_theta comes from transformer.heuristic_network and is conditioned
- on the local 3D map patch, wind, battery, payload and goal direction.
- Batched / cached network evaluation to keep expansion cheap.
- Safety net: blend with the admissible geometric bound and fall back
- to plain 3D A* if the learned guidance stalls or violates limits.

Planned public API
------------------
class BPLHAStar(AStar3D)
    __init__(..., heuristic_net, device, blend_lambda)
    heuristic(node, goal, uav_state) -> float
"""

from __future__ import annotations

__all__: list[str] = []

# ---------------------------------------------------------------------------
# Implementation is deliberately deferred to Stage 10.
# Stage 0 only fixes the project skeleton, configuration and documentation.
# ---------------------------------------------------------------------------
