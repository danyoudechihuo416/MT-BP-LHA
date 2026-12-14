"""
task_planning/coordinate_repair.py
----------------------------------
Stage 15: the frozen city-invariant coordinate representation for M2b and M3.

**Exactly two scalars are repaired**, and the audit that established this is
recorded rather than assumed:

* `UAV_TOKEN_FEATURES[2]`  = `z`  -- absolute world altitude
* `TASK_TOKEN_FEATURES[2]` = `z`  -- absolute world altitude

Everything else in both tokens is already datum-invariant:

* **`x` and `y` need no repair.** Real-city maps are built with
  `spec.origin = (0.0, 0.0, origin_z)` -- a measured Chongqing 600 m map reads
  `(0.0, 0.0, 195.0)`. The horizontal origin is already the city-local corner,
  so `x` and `y` carry no absolute datum and the freeze forbids touching them
  for symmetry's sake.
* **`distance_to_home_m` needs no repair.** It is
  `||position - home_base||`, the norm of a DIFFERENCE, so a uniform datum
  shift cancels exactly. No home-related quantity enters either token in any
  other form -- `home_base` itself is never a feature.
* soc, payload, counts, mission state, priority, release time, deadline and
  status codes are not spatial.

The defect this repairs, measured under the frozen Stage 7 checkpoint's own
buffers (`uav_mean[2] = 5.0`, `uav_std[2] = 1.0`):

| city | UAV z raw | UAV z normalised |
|---|---|---|
| Shanghai | 5.0 | +0.0 |
| Shenzhen | 20.6 | +15.6 |
| Chongqing | 244.7 | **+239.7** |

Stage 7's synthetic maps used origin `(0, 0, 0)`, so its `z` was *effectively*
AGL by coincidence of the datum rather than by construction. `terrain_height_at`
already exists and the real-city task placement policy already calls it, so AGL
was available all along and simply was not used as a feature. That is why the
repair is a REPRESENTATION CHANGE and not retraining, and why M2b exists.

**No test-city statistic is required.** The transform is pointwise and reads
only the map the scenario is built on.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from task_planning.task import TASK_TOKEN_FEATURES
from uav.uav_state import UAV_TOKEN_FEATURES

#: Bumped, never edited in place, exactly like `protocol_version` elsewhere.
REPAIR_VERSION = "stage15.agl.1"

#: Resolved BY NAME so a token reorder raises instead of silently repairing the
#: wrong column. The Stage 9-A' rule -- one definition, and it is checked.
UAV_Z_INDEX = UAV_TOKEN_FEATURES.index("z")
TASK_Z_INDEX = TASK_TOKEN_FEATURES.index("z")

#: Audited and deliberately NOT repaired, with the reason each is already
#: invariant. Kept as data so the rationale cannot rot out of the code.
NOT_REPAIRED: dict[str, str] = {
    "x": ("real-city maps use spec.origin = (0.0, 0.0, origin_z); the "
          "horizontal origin is already city-local"),
    "y": "same as x",
    "distance_to_home_m": ("norm of a DIFFERENCE, position - home_base, so a "
                           "uniform datum shift cancels exactly"),
    "soc": "not spatial",
    "payload_utilisation": "not spatial",
    "remaining_capacity_kg": "not spatial",
    "assigned_task_count": "not spatial",
    "mission_state_code": "not spatial",
    "payload_weight": "not spatial",
    "priority": "not spatial",
    "release_time": "not spatial",
    "deadline": "not spatial",
    "status_code": "not spatial",
}

__all__ = ["REPAIR_VERSION", "UAV_Z_INDEX", "TASK_Z_INDEX", "NOT_REPAIRED",
           "height_agl", "repair_uav_tokens", "repair_task_tokens"]


def height_agl(voxel_map: Any, x: float, y: float, z: float) -> float:
    """`z_world - terrain_height_at(x, y)`, in metres.

    Uses the map's own terrain channel through its own accessor, so this
    introduces no second definition of ground height.
    """
    index = voxel_map.world_to_index((float(x), float(y), float(z)))
    ground = voxel_map.terrain_height_at((int(index[0]), int(index[1])))
    return float(z) - float(ground)


def _repaired(tokens: NDArray[np.floating], voxel_map: Any, z_index: int,
              names: Sequence[str]) -> NDArray[np.float64]:
    if tokens.ndim != 2 or tokens.shape[1] != len(names):
        raise ValueError(
            f"expected a (n, {len(names)}) token array for {names!r}, "
            f"got {tokens.shape}")
    if names[z_index] != "z":
        raise ValueError(
            f"column {z_index} of {names!r} is not 'z'; the token order "
            "changed and the repair would rewrite the wrong feature")
    out = np.array(tokens, dtype=np.float64, copy=True)
    for row in out:
        row[z_index] = height_agl(voxel_map, row[0], row[1], row[z_index])
    return out


def repair_uav_tokens(tokens: NDArray[np.floating],
                      voxel_map: Any) -> NDArray[np.float64]:
    """`(n, 9)` UAV tokens with column `z` replaced by height above ground."""
    return _repaired(tokens, voxel_map, UAV_Z_INDEX, UAV_TOKEN_FEATURES)


def repair_task_tokens(tokens: NDArray[np.floating],
                       voxel_map: Any) -> NDArray[np.float64]:
    """`(n, 8)` task tokens with column `z` replaced by height above ground."""
    return _repaired(tokens, voxel_map, TASK_Z_INDEX, TASK_TOKEN_FEATURES)
