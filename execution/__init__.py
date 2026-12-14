"""
execution -- Layer 3: delivery execution (Stage 5).

    Mission           the record of one sortie and its status machine
    DeliveryManager   the seven steps of one delivery, out and back
    Scheduler         execution order per UAV, from the Stage-3 allocation
    Simulator         the whole episode + system-level metrics

Typical use::

    from execution import Simulator

    sim = Simulator.from_config(cfg, scenario)
    episode = sim.run(fleet, tasks, allocation)
    print(episode.format_table())
    episode.metrics["total_energy_wh"], episode.metrics["battery_violations"]

No learning anywhere in this layer: it executes what Stage 3 allocated along the
paths Stage 4 planned, and measures the outcome.
"""

from __future__ import annotations

from .delivery_manager import DeliveryConfig, DeliveryManager
from .mission import Mission, MissionStatus
from .scheduler import POLICIES, Scheduler
from .simulator import EpisodeResult, Simulator

__all__ = [
    "POLICIES",
    "DeliveryConfig",
    "DeliveryManager",
    "EpisodeResult",
    "Mission",
    "MissionStatus",
    "Scheduler",
    "Simulator",
]
