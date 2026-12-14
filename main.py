"""
main.py -- MT-BP-LHA* unified command line entry point.

Transformer-based Multi-UAV Task Planning with
Battery-aware Payload-sensitive Learning Heuristic A*

Scope
-----
This file is only plumbing plus dispatch:

  * YAML configuration loading, with optional override files and
    dotted-key command line overrides  (--set uav.fleet_size=8);
  * seed / device resolution and output-directory creation;
  * a stage registry and dispatch table, so each future stage is wired in by
    filling one function instead of restructuring the CLI;
  * an environment self-check (`python main.py check`).

All modelling lives in the packages; handlers here only orchestrate. Stages that
are not implemented yet raise NotImplementedError naming the module that will
own the logic.

Usage
-----
    python main.py info                     # print project / stage status
    python main.py check                    # verify interpreter + dependencies
    python main.py show-config               # print the resolved configuration

    python main.py --mode generate           # [Stage 1] build + save the city
    python main.py build-map                 # [Stage 1] identical, verbose form
    python main.py demo-uav                  # [Stage 2]
    python main.py allocate --method rule    # [Stage 3]
    python main.py plan-path                 # [Stage 4]
    python main.py simulate                  # [Stage 5]
    python main.py gen-allocation-data       # [Stage 6]
    python main.py train-allocator           # [Stage 7]
    python main.py gen-heuristic-data        # [Stage 8]
    python main.py train-heuristic           # [Stage 9]
    python main.py run-pipeline              # [Stage 10]
    python main.py real-city --city shenzhen # [Stage 11]
    python main.py benchmark                 # [Stage 12]

Common options (accepted before OR after the sub-command):
    -c/--config PATH      base config       (default: configs/default.yaml)
    -o/--override PATH    override YAML, deep-merged on top of the base
    --set KEY=VALUE       inline override, repeatable
    --seed INT            override runtime.seed
    --device STR          override runtime.device
    --mode NAME           shorthand for a sub-command (currently: generate)
    --out DIR             override the output directory of the active stage
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import re
import sys
from pathlib import Path
from typing import Any, Callable

try:
    import yaml
except ImportError:  # pragma: no cover - handled by `check`
    yaml = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"

# --------------------------------------------------------------------------- #
# Development roadmap. `done` is the single source of truth for `main.py info`
# and is bumped as each stage is completed and confirmed.
# --------------------------------------------------------------------------- #
STAGES: list[dict[str, Any]] = [
    {"id": 0, "name": "Project initialisation", "owner": "configs/, README.md, main.py", "done": True},
    {"id": 1, "name": "3D urban environment generation", "owner": "environment/", "done": True},
    {"id": 2, "name": "UAV model (battery / payload / energy)", "owner": "uav/", "done": True},
    {"id": 3, "name": "Task planning baseline (rule-based)", "owner": "task_planning/assignment.py", "done": True},
    {"id": 4, "name": "Constraint-aware 3D A*", "owner": "planner/astar3d.py", "done": True},
    {"id": 5, "name": "Delivery execution simulation", "owner": "execution/", "done": True},
    {"id": 6, "name": "Allocation dataset generation", "owner": "task_planning/dataset_generator.py", "done": True},
    {"id": 7, "name": "Train Transformer 1 (allocator)", "owner": "task_planning/train_allocator.py", "done": False},
    {"id": 8, "name": "Learning-A* dataset generation", "owner": "transformer/heuristic_dataset.py", "done": False},
    {"id": 9, "name": "Train Transformer 2 (heuristic)", "owner": "transformer/train_heuristic.py", "done": False},
    {"id": 10, "name": "Integration: Transformer + BP-LHA*", "owner": "planner/learned_astar.py", "done": False},
    {"id": 11, "name": "Real-city experiments (SZ / CQ / SH)", "owner": "environment/ + data/", "done": False},
    {"id": 12, "name": "Paper-level benchmark", "owner": "evaluation/", "done": False},
]

REQUIRED_PACKAGES = ["numpy", "yaml", "torch", "matplotlib"]
OPTIONAL_PACKAGES = ["scipy", "pandas", "tqdm", "tensorboard", "pytest"]


# --------------------------------------------------------------------------- #
# Configuration handling
# --------------------------------------------------------------------------- #
def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


_NUMERIC_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _coerce(text: str) -> Any:
    """Parse a command-line scalar into bool / int / float / list / None / str.

    Numbers are parsed by Python, not by YAML, because PyYAML implements
    YAML 1.1 and that dialect disagrees with intuition in both directions:

      * `1e-4` is NOT a YAML 1.1 float (the spec demands a decimal point), so
        `--set training.allocator.lr=1e-4` would silently store the *string*
        "1e-4" and break training;
      * `1:2` IS a YAML 1.1 sexagesimal and would silently become 62.

    So: plain numeric literals go through int()/float(); anything that YAML
    turns into a number or a mapping without being a plain numeric literal is
    kept verbatim as a string; everything else (bool, null, lists, words)
    keeps normal YAML semantics.
    """
    raw = text.strip()
    if _NUMERIC_RE.fullmatch(raw):
        try:
            return int(raw)
        except ValueError:
            return float(raw)
    if yaml is None:
        return text
    try:
        value = yaml.safe_load(text)
    except Exception:  # noqa: BLE001 - any malformed scalar stays a string
        return text
    if isinstance(value, dict):
        return text
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return text
    return value


def _apply_dotted(cfg: dict, assignment: str) -> None:
    """Apply one `a.b.c=value` override in place."""
    if "=" not in assignment:
        raise ValueError(f"--set expects KEY=VALUE, got: {assignment!r}")
    dotted, raw = assignment.split("=", 1)
    node: Any = cfg
    keys = dotted.split(".")
    for key in keys[:-1]:
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"unknown config path: {dotted}")
        node = node[key]
    if not isinstance(node, dict) or keys[-1] not in node:
        raise KeyError(f"unknown config path: {dotted}")
    node[keys[-1]] = _coerce(raw)


def load_config(args: argparse.Namespace) -> dict:
    """Load base config, merge overrides, apply CLI flags, resolve paths."""
    if yaml is None:
        raise SystemExit("PyYAML is not installed. Run: pip install -r requirements.txt")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise SystemExit(f"config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    for extra in args.override or []:
        extra_path = Path(extra)
        if not extra_path.is_absolute():
            extra_path = PROJECT_ROOT / extra_path
        with extra_path.open("r", encoding="utf-8") as handle:
            cfg = _deep_merge(cfg, yaml.safe_load(handle) or {})

    for assignment in args.set or []:
        _apply_dotted(cfg, assignment)

    if args.seed is not None:
        cfg["runtime"]["seed"] = args.seed
    if args.device is not None:
        cfg["runtime"]["device"] = args.device

    cfg["_meta"] = {
        "config_path": str(config_path),
        "project_root": str(PROJECT_ROOT),
        "resolved_device": resolve_device(cfg["runtime"]["device"]),
    }
    return cfg


def resolve_device(spec: str) -> str:
    """Turn `auto` into a concrete torch device string without hard-requiring torch."""
    if spec != "auto":
        return spec
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def ensure_directories(cfg: dict) -> list[Path]:
    """Create every directory declared under `paths:`."""
    created: list[Path] = []
    for value in cfg.get("paths", {}).values():
        path = PROJECT_ROOT / value
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            created.append(path)
    return created


def set_global_seed(cfg: dict) -> int:
    """Seed python / numpy / torch from runtime.seed. Safe if torch is absent."""
    import random

    seed = int(cfg["runtime"]["seed"])
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


# --------------------------------------------------------------------------- #
# Stage-independent commands
# --------------------------------------------------------------------------- #
def cmd_info(args: argparse.Namespace) -> int:
    print("=" * 72)
    print("MT-BP-LHA*")
    print("Transformer-based Multi-UAV Task Planning with")
    print("Battery-aware Payload-sensitive Learning Heuristic A*")
    print("=" * 72)
    print("\nArchitecture")
    print("  Layer 1  Task Planning   : Transformer-based multi-UAV allocation")
    print("  Layer 2  Path Planning   : BP-LHA*  f(n) = g(n) + h_theta(n)")
    print("  Layer 3  Execution       : delivery + battery update + return")
    print("\nDevelopment roadmap")
    for stage in STAGES:
        mark = "[x]" if stage["done"] else "[ ]"
        print(f"  {mark} Stage {stage['id']:>2}  {stage['name']:<42} {stage['owner']}")
    pending = [s["id"] for s in STAGES if not s["done"]]
    print(f"\nNext stage: {pending[0] if pending else 'all stages complete'}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    ok = True
    print(f"python           : {platform.python_version()}  ({sys.executable})")
    if sys.version_info < (3, 11):
        print("  !! Python 3.11+ is required.")
        ok = False
    print(f"platform         : {platform.platform()}")

    print("\nrequired packages")
    for name in REQUIRED_PACKAGES:
        try:
            module = __import__(name)
            version = getattr(module, "__version__", "?")
            print(f"  ok      {name:<14} {version}")
        except ImportError:
            print(f"  MISSING {name}")
            ok = False

    print("\noptional packages")
    for name in OPTIONAL_PACKAGES:
        try:
            module = __import__(name)
            print(f"  ok      {name:<14} {getattr(module, '__version__', '?')}")
        except ImportError:
            print(f"  absent  {name}")

    try:
        import torch

        print(f"\ntorch cuda       : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"gpu              : {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("\ntorch cuda       : n/a (torch not installed)")

    print("\nproject packages")
    for package in ("environment", "uav", "task_planning", "planner",
                    "execution", "transformer", "evaluation", "utils"):
        try:
            __import__(package)
            print(f"  ok      {package}")
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL    {package}: {exc}")
            ok = False

    if DEFAULT_CONFIG.exists() and yaml is not None:
        with DEFAULT_CONFIG.open("r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle)
        print(f"\nconfig           : ok, {len(cfg)} top-level sections")
    else:
        print("\nconfig           : MISSING configs/default.yaml")
        ok = False

    print("\nresult           :", "READY" if ok else "INCOMPLETE")
    return 0 if ok else 1


def cmd_show_config(args: argparse.Namespace) -> int:
    cfg = load_config(args)
    created = ensure_directories(cfg)
    seed = set_global_seed(cfg)
    print(json.dumps(cfg, indent=2, ensure_ascii=False, default=str))
    print(f"\n# seed = {seed}, device = {cfg['_meta']['resolved_device']}", file=sys.stderr)
    for path in created:
        print(f"# created {path}", file=sys.stderr)
    return 0


# --------------------------------------------------------------------------- #
# Stage 1 -- 3D urban environment generation
# --------------------------------------------------------------------------- #
def cmd_build_map(args: argparse.Namespace) -> int:
    """Generate the voxel city and write voxel.npy / metadata.yaml / visualization.png."""
    import time

    from environment import CityGenerator
    from evaluation.visualization import save_city_figure

    cfg = load_config(args)
    ensure_directories(cfg)
    seed = set_global_seed(cfg)

    output_dir = Path(
        getattr(args, "out", None)
        or cfg["environment"]["map"].get("output_dir")
        or cfg["paths"]["environment_outputs"]
    )
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    generator = CityGenerator.from_config(cfg)
    spec = generator.spec
    print(
        f"generating city: {spec.nx} x {spec.ny} x {spec.nz} voxels "
        f"@ {spec.voxel_size:g} m  ({spec.voxel_count:,} voxels), seed={seed}"
    )

    started = time.perf_counter()
    scenario = generator.generate(seed=seed)
    build_seconds = time.perf_counter() - started

    written = scenario.save(output_dir, save_npz=bool(getattr(args, "save_npz", False)))

    figure_path = output_dir / "visualization.png"
    if getattr(args, "no_figure", False):
        figure_path = None  # type: ignore[assignment]
    else:
        render_started = time.perf_counter()
        save_city_figure(
            scenario,
            figure_path,
            dpi=int(cfg["visualization"]["dpi"]),
            render_cfg=cfg["visualization"].get("city_render", {}),
        )
        print(f"figure rendered in {time.perf_counter() - render_started:.1f} s")

    airspace = cfg["environment"]["airspace"]
    flyable = scenario.flyable_ratio(
        float(airspace["min_agl"]), float(airspace["max_altitude"])
    )

    print(f"\nbuilt in {build_seconds:.1f} s")
    print(f"  buildings          : {len(scenario.buildings)}")
    print(f"  terrain relief      : {scenario.terrain.relief:.1f} m")
    print(f"  occupied voxels     : {scenario.voxel_map.occupancy_ratio:.2%}")
    print(f"  flyable voxels      : {flyable:.2%} "
          f"(>= {airspace['min_agl']} m AGL, <= {airspace['max_altitude']} m)")
    print(f"  mean wind speed     : {float(scenario.voxel_map.wind_speed().mean()):.2f} m/s")
    print(f"  dynamic obstacles   : {len(scenario.obstacles)}")
    print("\noutputs")
    for label, path in written.items():
        size_mb = path.stat().st_size / 1024**2
        print(f"  {label:<10} {path}  ({size_mb:.1f} MB)")
    if figure_path is not None:
        size_mb = figure_path.stat().st_size / 1024**2
        print(f"  {'figure':<10} {figure_path}  ({size_mb:.1f} MB)")
    return 0


# --------------------------------------------------------------------------- #
# Stage 2 -- UAV / battery / payload / energy model
# --------------------------------------------------------------------------- #
def cmd_demo_uav(args: argparse.Namespace) -> int:
    """Print the power breakdown, payload sensitivity and a delivery feasibility check."""
    import numpy as np

    from uav import EnergyModel, UAVState

    cfg = load_config(args)
    set_global_seed(cfg)

    model = EnergyModel.from_config(cfg)
    fleet = UAVState.fleet_from_config(cfg)
    uav = fleet[0]
    empty = uav.empty_mass
    capacity = uav.maximum_payload
    cruise = model.config.cruise_speed

    print("=" * 78)
    print("UAV platform")
    print("=" * 78)
    print(f"  fleet size          : {len(fleet)}")
    print(f"  empty mass m_u      : {empty:.2f} kg")
    print(f"  payload capacity    : {capacity:.2f} kg")
    print(f"  rotor disc area A   : {model.disc_area:.3f} m^2")
    print(f"  battery             : {uav.battery_capacity:.0f} Wh "
          f"(reserve {uav.battery.reserve_soc:.0%} = {uav.battery.reserve_energy:.0f} Wh)")
    print(f"  cruise / climb      : {cruise:g} / {model.config.max_climb_rate:g} m/s")

    print("\n" + "=" * 78)
    print(f"Power breakdown [W]   (level flight at {cruise:g} m/s, no wind)")
    print("=" * 78)
    header = f"  {'payload':>8} {'mass':>7} | {'induced':>8} {'profile':>8} " \
             f"{'parasite':>9} {'overhead':>9} | {'total':>8} {'hover':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for payload in (0.0, 1.0, 2.5, 5.0):
        if payload > capacity:
            continue
        mass = empty + payload
        terms = model.power_breakdown(mass, cruise, 0.0, carrying_payload=payload > 0.0)
        print(f"  {payload:>8.1f} {mass:>7.2f} | {terms['induced']:>8.0f} "
              f"{terms['profile']:>8.0f} {terms['parasite']:>9.0f} "
              f"{terms['overhead']:>9.0f} | {terms['total']:>8.0f} "
              f"{model.hover_power(mass, payload > 0.0):>8.0f}")

    print("\n" + "=" * 78)
    print("Payload sensitivity   (level cruise, no wind)")
    print("=" * 78)
    baseline = model.energy_per_km(empty)
    print(f"  {'payload [kg]':>13} {'Wh/km':>9} {'vs empty':>10} {'hover endurance':>17}")
    for payload in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        if payload > capacity:
            continue
        mass = empty + payload
        per_km = model.energy_per_km(mass)
        endurance = model.endurance_hover(mass, uav.battery.usable_energy()) / 60.0
        print(f"  {payload:>13.1f} {per_km:>9.2f} {per_km / baseline:>9.2f}x "
              f"{endurance:>14.1f} min")

    print("\n" + "=" * 78)
    print("Wind sensitivity      (2.5 kg payload, cruise, 6 m/s wind)")
    print("=" * 78)
    mass = empty + 2.5
    for label, wind in (("no wind", (0.0, 0.0, 0.0)),
                        ("head wind", (-6.0, 0.0, 0.0)),
                        ("tail wind", (6.0, 0.0, 0.0)),
                        ("cross wind", (0.0, 6.0, 0.0))):
        leg = model.edge_energy((0.0, 0.0, 100.0), (1000.0, 0.0, 100.0), mass, wind)
        print(f"  {label:>11} : {leg.energy_wh:>6.2f} Wh/km  "
              f"(airspeed {leg.mean_airspeed:5.1f} m/s, {leg.mean_power_w:6.0f} W)")

    print("\n" + "=" * 78)
    print("Round trip feasibility   E_out + E_return + E_reserve <= E_available")
    print("=" * 78)
    depot = uav.home_base
    print(f"  {'range [m]':>10} {'cargo':>7} {'E_out':>8} {'E_ret':>8} "
          f"{'E_resv':>8} {'margin':>9}  verdict")
    for distance in (1000.0, 3000.0, 5000.0, 7000.0, 9000.0):
        cargo = 2.5
        drop = depot + np.array([distance, 0.0, 60.0])
        out = model.edge_energy(depot, drop, uav.delivery_mass(cargo))
        back = model.edge_energy(drop, depot, uav.return_mass)
        hover = model.hover_energy(uav.delivery_mass(cargo),
                                  float(cfg["uav"]["payload"]["unload_time"]),
                                  carrying_payload=True)
        report = uav.check_energy_feasible(out.energy_wh + hover, back.energy_wh)
        verdict = "OK" if report else f"INFEASIBLE ({report.reason})"
        print(f"  {distance:>10.0f} {cargo:>7.1f} {out.energy_wh:>8.1f} "
              f"{back.energy_wh:>8.1f} {report.reserve_wh:>8.1f} "
              f"{report.margin_wh:>9.1f}  {verdict}")

    print("\n" + "=" * 78)
    print("Asymmetry check       (same geometry, loaded out vs empty back)")
    print("=" * 78)
    drop = depot + np.array([3000.0, 0.0, 60.0])
    out = model.edge_energy(depot, drop, uav.delivery_mass(5.0))
    back = model.edge_energy(drop, depot, uav.return_mass)
    print(f"  outbound (m = {uav.delivery_mass(5.0):.2f} kg): "
          f"{out.energy_wh:6.2f} Wh over {out.duration_s / 60:.1f} min")
    print(f"  return   (m = {uav.return_mass:.2f} kg): "
          f"{back.energy_wh:6.2f} Wh over {back.duration_s / 60:.1f} min")
    print(f"  the payload costs {out.energy_wh - back.energy_wh:.2f} Wh "
          f"({out.energy_wh / back.energy_wh:.2f}x) on an otherwise identical leg")
    return 0


# --------------------------------------------------------------------------- #
# Stage 3 -- task model and rule-based assignment
# --------------------------------------------------------------------------- #
def cmd_allocate(args: argparse.Namespace) -> int:
    """Generate a city + task set, run a rule-based assignment, print the plan."""
    import numpy as np

    from environment import CityGenerator
    from task_planning import (
        MultiUAVManager,
        TaskManager,
        build_assigner,
        score_allocation,
    )
    from uav import EnergyModel

    method = getattr(args, "method", "rule")
    if method == "transformer":
        raise NotImplementedError(
            "Stage 7 is not implemented yet.\n"
            "  will live in : task_planning/transformer_allocator.py\n"
            "  will do      : pointer-decoder allocation trained on Stage-6 data\n"
            "Use --method rule for the Stage-3 baseline."
        )

    cfg = load_config(args)
    ensure_directories(cfg)
    seed = set_global_seed(cfg)

    strategy = getattr(args, "strategy", None)
    task_count = getattr(args, "tasks", None)
    fleet_size = getattr(args, "fleet", None)
    if fleet_size is not None:
        cfg["uav"]["fleet_size"] = int(fleet_size)

    scenario = CityGenerator.from_config(cfg).generate(seed=seed)
    voxel_map = scenario.voxel_map
    model = EnergyModel.from_config(cfg)
    fleet = MultiUAVManager.from_config(cfg)
    tasks = TaskManager.generate(
        cfg, voxel_map, fleet.depots,
        rng=np.random.default_rng(seed + 1),
        count=task_count,
    )

    def wind_at(position: np.ndarray) -> np.ndarray:
        return voxel_map.wind_at(voxel_map.world_to_index(position))

    print("=" * 78)
    print("Scenario")
    print("=" * 78)
    print(f"  seed                : {seed}")
    print(f"  city                : {scenario.spec.nx}x{scenario.spec.ny}x"
          f"{scenario.spec.nz} voxels, {len(scenario.buildings)} buildings")
    print(f"  fleet               : {fleet.fleet_size} UAVs at "
          f"{len(fleet.depots)} depot(s)")
    print(f"  tasks               : {len(tasks)}  "
          f"({tasks.total_weight:.1f} kg total)")
    print(f"  payload capacity    : {fleet[0].maximum_payload:.1f} kg per UAV")

    print("\n" + "=" * 78)
    print("Tasks")
    print("=" * 78)
    print(f"  {'id':>3} {'x':>8} {'y':>8} {'z':>7} {'kg':>6} {'prio':>5} "
          f"{'deadline':>9} {'depot dist':>11}")
    for task in sorted(tasks, key=lambda t: t.task_id):
        distance = task.metadata.get("nearest_depot_distance_m", float("nan"))
        print(f"  {task.task_id:>3} {task.location[0]:>8.0f} {task.location[1]:>8.0f} "
              f"{task.location[2]:>7.1f} {task.payload_weight:>6.2f} "
              f"{task.priority:>5} {task.deadline:>9.0f} {distance:>11.0f}")

    assigner = build_assigner(cfg, model, wind=wind_at, strategy=strategy)
    allocation = assigner.assign(fleet, tasks.pending)

    print("\n" + "=" * 78)
    print("Assignment result")
    print("=" * 78)
    print(allocation.format_table())

    print("\n" + "=" * 78)
    print("Per-trip detail")
    print("=" * 78)
    print(f"  {'task':>5} {'uav':>4} {'kg':>6} {'dist_out':>9} {'E_out':>7} "
          f"{'E_hov':>6} {'E_ret':>7} {'E_tot':>7} {'arrive':>8} {'due':>8}  ok")
    for trip in sorted(allocation.trips, key=lambda t: t.task_id):
        task = tasks[trip.task_id]
        print(f"  {trip.task_id:>5} {trip.uav_id:>4} {trip.payload_weight:>6.2f} "
              f"{trip.distance_out_m:>9.0f} {trip.energy_out_wh:>7.1f} "
              f"{trip.energy_hover_wh:>6.1f} {trip.energy_return_wh:>7.1f} "
              f"{trip.energy_total_wh:>7.1f} {trip.arrive_at:>8.0f} "
              f"{task.deadline:>8.0f}  {'y' if trip.meets_deadline else 'LATE'}")

    print("\n" + "=" * 78)
    print("Objective breakdown")
    print("=" * 78)
    for key, value in score_allocation(allocation, cfg, len(tasks)).items():
        print(f"  {key:<24} {value:>12.3f}")

    print("\n" + "=" * 78)
    print("Strategy comparison (same scenario)")
    print("=" * 78)
    print(f"  {'strategy':<18} {'assigned':>9} {'energy Wh':>11} "
          f"{'makespan min':>13} {'late':>5} {'imbalance':>10}")
    for name in ("greedy_nearest", "greedy_priority", "round_robin"):
        tasks.reset()
        fleet.reset()
        plan = build_assigner(cfg, model, wind=wind_at, strategy=name).assign(
            fleet, tasks.pending
        )
        print(f"  {name:<18} {plan.assigned_count:>4}/{plan.task_count:<4} "
              f"{plan.total_energy_wh:>11.1f} {plan.makespan / 60:>13.1f} "
              f"{plan.deadline_violations:>5} {plan.workload_imbalance():>10.2f}")
    return 0


# --------------------------------------------------------------------------- #
# Stage 4 -- constraint-aware 3D path planning
# --------------------------------------------------------------------------- #
def cmd_plan_path(args: argparse.Namespace) -> int:
    """Plan a delivery path, report the metrics and render the 3D figure."""
    import numpy as np

    from environment import CityGenerator
    from evaluation.visualization import save_path_figure
    from planner import ConstraintChecker, PathPlanner
    from task_planning import MultiUAVManager, TaskManager
    from uav import EnergyModel

    cfg = load_config(args)
    ensure_directories(cfg)
    seed = set_global_seed(cfg)
    variant = getattr(args, "planner", "astar")

    output_dir = Path(
        getattr(args, "out", None) or cfg["paths"]["planner_outputs"]
    )
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    scenario = CityGenerator.from_config(cfg).generate(seed=seed)
    voxel_map = scenario.voxel_map
    model = EnergyModel.from_config(cfg)
    checker = ConstraintChecker.from_config(cfg, voxel_map, model, scenario.obstacles)
    fleet = MultiUAVManager.from_config(cfg)
    tasks = TaskManager.generate(
        cfg, voxel_map, fleet.depots, rng=np.random.default_rng(seed + 1)
    )

    print("=" * 78)
    print("Scenario")
    print("=" * 78)
    print(f"  seed                : {seed}")
    print(f"  city                : {scenario.spec.nx}x{scenario.spec.ny}x"
          f"{scenario.spec.nz} voxels @ {scenario.spec.voxel_size:g} m, "
          f"{len(scenario.buildings)} buildings")
    for key, value in checker.summary().items():
        print(f"  {key:<20}: {value}")

    # Pick a task at a sensible distance so the demo exercises real detours.
    uav = fleet[0]
    ranked = sorted(
        tasks,
        key=lambda t: abs(float(np.linalg.norm(t.location - uav.home_base))
                          - float(getattr(args, "range", 800.0))),
    )
    task = ranked[0]
    if getattr(args, "task", None) is not None:
        task = tasks[int(args.task)]
    if getattr(args, "payload", None) is not None:
        task.payload_weight = float(args.payload)

    straight = float(np.linalg.norm(task.location - uav.home_base))
    print("\n" + "=" * 78)
    print("Query")
    print("=" * 78)
    print(f"  planner             : {variant}")
    print(f"  UAV {uav.uav_id} depot        : "
          f"{[round(float(v), 1) for v in uav.home_base]}")
    print(f"  task {task.task_id} location   : "
          f"{[round(float(v), 1) for v in task.location]}")
    print(f"  straight-line dist  : {straight:.0f} m")
    print(f"  payload             : {task.payload_weight:.2f} kg")
    print(f"  battery             : {uav.remaining_energy:.0f} Wh "
          f"(reserve {uav.battery.reserve_energy:.0f} Wh)")

    engine = PathPlanner.from_config(
        cfg, voxel_map, model, checker, scenario.obstacles, variant=variant
    )
    plan = engine.plan(uav, task)

    print("\n" + "=" * 78)
    print("Result")
    print("=" * 78)
    print(f"  success             : {'YES' if plan.feasible else 'NO'}")
    if not plan.feasible:
        print(f"  failure reason      : {plan.failure_reason}")
    print(f"  path length         : {plan.distance_total_m:.1f} m "
          f"(outbound {plan.distance_out_m:.1f}, return {plan.distance_return_m:.1f})")
    if plan.distance_out_m > 0.0:
        print(f"  detour vs straight  : "
              f"{plan.distance_out_m / max(straight, 1e-9):.2f}x")
    print(f"  energy consumption  : {plan.energy_total_wh:.2f} Wh "
          f"(out {plan.energy_out_wh:.2f}, hover {plan.energy_hover_wh:.2f}, "
          f"back {plan.energy_return_wh:.2f})")
    print(f"  flight time         : {plan.duration_total_s:.1f} s "
          f"({plan.duration_total_s / 60:.2f} min)")
    print(f"  expanded nodes      : {plan.expanded_nodes:,}")
    print(f"  search runtime      : {plan.runtime_ms:.0f} ms")
    print(f"  reserve / margin    : {plan.reserve_wh:.1f} / {plan.margin_wh:.1f} Wh")
    print(f"  waypoints           : {len(plan.outbound)} out, {len(plan.inbound)} back")

    if plan.outbound_result is not None and plan.outbound_result.success:
        legs = [("outbound", plan.outbound_result)]
        if plan.inbound_result is not None:
            legs.append(("return", plan.inbound_result))
        print("\n  per-leg search detail")
        print(f"    {'leg':<10} {'expanded':>9} {'generated':>10} {'open max':>9} "
              f"{'ms':>8} {'cost':>10}")
        for label, leg in legs:
            print(f"    {label:<10} {leg.expanded_nodes:>9,} {leg.generated_nodes:>10,} "
                  f"{leg.max_open_size:>9,} {leg.runtime_ms:>8.0f} {leg.cost:>10.2f}")

    figure_path: Path | None = None
    if not getattr(args, "no_figure", False):
        figure_path = save_path_figure(
            scenario, plan, output_dir / "path_3d.png",
            dpi=int(cfg["visualization"]["dpi"]),
            render_cfg=cfg["visualization"].get("city_render", {}),
        )

    metadata_path = output_dir / "plan.yaml"
    output_dir.mkdir(parents=True, exist_ok=True)
    if yaml is not None:
        payload = {
            "seed": seed,
            "planner": variant,
            "constraints": checker.summary(),
            "uav": uav.as_dict(),
            "task": task.as_dict(),
            "straight_line_distance_m": round(straight, 2),
            "plan": plan.as_dict(),
        }
        with metadata_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)

    print("\n  outputs")
    print(f"    {metadata_path}")
    if figure_path is not None:
        print(f"    {figure_path}")

    if getattr(args, "compare", False):
        print("\n" + "=" * 78)
        print("Baseline comparison (same query)")
        print("=" * 78)
        print(f"  {'planner':<18} {'ok':>3} {'length m':>9} {'energy Wh':>10} "
              f"{'time s':>8} {'expanded':>10} {'ms':>8}")
        for name in ("dijkstra", "astar", "weighted_astar"):
            other = PathPlanner.from_config(
                cfg, voxel_map, model, checker, scenario.obstacles, variant=name
            ).plan(uav, task, plan_return=False)
            print(f"  {name:<18} {'y' if other.feasible else 'n':>3} "
                  f"{other.distance_out_m:>9.0f} {other.energy_out_wh:>10.2f} "
                  f"{other.duration_out_s:>8.0f} {other.expanded_nodes:>10,} "
                  f"{other.runtime_ms:>8.0f}")
    return 0 if plan.feasible else 1


# --------------------------------------------------------------------------- #
# Stage 5 -- delivery execution simulation
# --------------------------------------------------------------------------- #
def cmd_simulate(args: argparse.Namespace) -> int:
    """Run a full delivery episode and report the system-level metrics."""
    import time

    import numpy as np

    from environment import CityGenerator
    from evaluation.metrics import format_metrics
    from evaluation.visualization import save_episode_figure
    from execution import Simulator
    from planner import ConstraintChecker, PathPlanner
    from task_planning import MultiUAVManager, TaskManager, build_assigner
    from uav import EnergyModel

    cfg = load_config(args)
    ensure_directories(cfg)
    seed = set_global_seed(cfg)
    variant = getattr(args, "planner", "astar")

    if getattr(args, "fleet", None) is not None:
        cfg["uav"]["fleet_size"] = int(args.fleet)
    output_dir = Path(getattr(args, "out", None) or cfg["paths"]["execution_outputs"])
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    scenario = CityGenerator.from_config(cfg).generate(seed=seed)
    voxel_map = scenario.voxel_map
    model = EnergyModel.from_config(cfg)
    checker = ConstraintChecker.from_config(cfg, voxel_map, model, scenario.obstacles)
    fleet = MultiUAVManager.from_config(cfg)
    tasks = TaskManager.generate(
        cfg, voxel_map, fleet.depots,
        rng=np.random.default_rng(seed + 1),
        count=getattr(args, "tasks", None),
    )

    def wind_at(position: np.ndarray) -> np.ndarray:
        return voxel_map.wind_at(voxel_map.world_to_index(position))

    print("=" * 78)
    print("Scenario")
    print("=" * 78)
    print(f"  seed                : {seed}")
    print(f"  city                : {scenario.spec.nx}x{scenario.spec.ny}x"
          f"{scenario.spec.nz} voxels, {len(scenario.buildings)} buildings, "
          f"flyable {checker.flyable_ratio:.1%}")
    print(f"  fleet               : {fleet.fleet_size} UAVs at "
          f"{len(fleet.depots)} depot(s)")
    print(f"  tasks               : {len(tasks)} ({tasks.total_weight:.1f} kg total)")
    print(f"  planner             : {variant}")
    print(f"  scheduler policy    : "
          f"{cfg['execution']['scheduler']['policy']}")

    allocation = build_assigner(cfg, model, wind=wind_at).assign(fleet, tasks.pending)
    print("\n" + "=" * 78)
    print("Stage-3 allocation")
    print("=" * 78)
    print(allocation.format_table())

    planner = PathPlanner.from_config(
        cfg, voxel_map, model, checker, scenario.obstacles, variant=variant
    )
    simulator = Simulator.from_config(cfg, scenario, model, variant=variant)
    simulator.manager.planner = planner

    print("\n" + "=" * 78)
    print("Executing")
    print("=" * 78)
    started = time.perf_counter()
    episode = simulator.run(fleet, tasks, allocation)
    elapsed = time.perf_counter() - started
    print(f"  simulated {len(episode.missions)} missions in {elapsed:.1f} s wall clock")

    print("\n" + "=" * 78)
    print("Episode")
    print("=" * 78)
    print(episode.format_table())

    print("\n" + "=" * 78)
    print("System-level metrics")
    print("=" * 78)
    print(format_metrics(episode.metrics))

    print("\n" + "=" * 78)
    print("Per-UAV")
    print("=" * 78)
    print(f"  {'uav':>4} {'sorties':>8} {'energy Wh':>10} {'distance m':>11} "
          f"{'flight min':>11} {'soc':>6}")
    for uav in fleet:
        flown = episode.for_uav(uav.uav_id)
        print(f"  {uav.uav_id:>4} {len(flown):>8} {uav.energy_used_wh:>10.1f} "
              f"{uav.distance_flown:>11.0f} {uav.mission_time / 60:>11.1f} "
              f"{uav.soc:>6.1%}")

    figure_path: Path | None = None
    if not getattr(args, "no_figure", False):
        figure_path = save_episode_figure(
            scenario, episode, output_dir / "episode.png",
            dpi=int(cfg["visualization"]["dpi"]),
            render_cfg=cfg["visualization"].get("city_render", {}),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    episode_path = output_dir / "episode.yaml"
    if yaml is not None:
        with episode_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                {
                    "seed": seed,
                    "planner": variant,
                    "allocation": allocation.as_dict(),
                    "episode": episode.as_dict(),
                },
                handle, allow_unicode=True, sort_keys=False,
            )

    print("\n  outputs")
    print(f"    {episode_path}")
    if figure_path is not None:
        print(f"    {figure_path}")

    return 0 if episode.metrics.get("tasks_failed", 0) == 0 else 1


# --------------------------------------------------------------------------- #
# Stage 6 -- allocation dataset generation
# --------------------------------------------------------------------------- #
def cmd_gen_allocation_data(args: argparse.Namespace) -> int:
    """Generate the hybrid-expert allocation dataset and its quality report."""
    import time

    from task_planning.dataset_generator import DatasetGenerator, GenerationConfig
    from task_planning.dataset_statistics import analyse_dataset, write_report
    from utils.device import describe_hardware, resolve_worker_count

    cfg = load_config(args)
    ensure_directories(cfg)
    seed = set_global_seed(cfg)

    generation = GenerationConfig.from_config(cfg, samples=getattr(args, "samples", None))
    output_dir = Path(getattr(args, "out", None) or generation.output)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    workers = resolve_worker_count(cfg, requested=getattr(args, "workers", None))
    with_planned = bool(getattr(args, "planned", False))

    hardware = describe_hardware(cfg, prefer_cpu=True)
    print("=" * 78)
    print("Stage 6 -- task-planning dataset generation")
    print("=" * 78)
    print(f"  samples             : {generation.samples}")
    print(f"  output              : {output_dir}")
    print(f"  base seed           : {seed}")
    print(f"  workers             : {workers} (cpu_count={hardware['cpu_count']})")
    print(f"  device              : {hardware['resolved_device']} "
          f"(CPU-bound stage; torch_available={hardware['torch_available']})")
    print(f"  expert              : hybrid = "
          f"{cfg['task_planning']['expert']['init_strategy']} init + local search "
          f"{list(cfg['task_planning']['expert']['local_search']['neighbourhoods'])}")
    print(f"  expert evaluation   : {cfg['task_planning']['expert']['evaluation']}"
          + ("  + planned re-scoring of the winner" if with_planned else ""))
    print(f"  vary fleet / tasks  : {list(generation.fleet_size_range)} / "
          f"{list(generation.task_count_range)}")
    print(f"  vary map / fill     : {list(generation.map_size_range)} m / "
          f"{list(generation.fill_ratio_range)}")
    print(f"  padding             : max_uavs={generation.max_uavs}, "
          f"max_tasks={generation.max_tasks}")

    generator = DatasetGenerator(cfg, generation, output_dir)
    started = time.perf_counter()
    milestone = max(1, generation.samples // 20)

    def progress(done: int, total: int, sample: dict) -> None:
        if done % milestone and done != total:
            return
        elapsed = time.perf_counter() - started
        rate = done / max(elapsed, 1e-9)
        remaining = (total - done) / max(rate, 1e-9)
        print(f"    {done:>5}/{total}  {elapsed:7.1f}s elapsed  "
              f"{rate:5.2f} samples/s  ~{remaining:6.1f}s left  "
              f"last: {sample['n_uav']}u/{sample['n_task']}t "
              f"J={sample['objective']:.0f}")

    print("\ngenerating")
    manifest = generator.generate(workers=workers, with_planned=with_planned,
                                  progress=progress)

    print("\n" + "=" * 78)
    print("Manifest")
    print("=" * 78)
    for split, info in manifest["splits"].items():
        print(f"  {split:<6} {info['samples']:>6} samples in "
              f"{len(info['shards'])} shard(s)")
    quality = manifest["expert_quality"]
    print(f"  expert J            : rule init {quality['mean_initial_objective']:.1f} "
          f"-> hybrid {quality['mean_objective']:.1f}  "
          f"({quality['mean_improvement_ratio']:.2%} mean gain, improved on "
          f"{quality['improved_fraction']:.1%} of samples)")
    print(f"  timing              : {manifest['timing']['total_seconds']:.1f} s total, "
          f"{manifest['timing']['seconds_per_sample']:.3f} s/sample "
          f"on {workers} worker(s)")

    print("\n" + "=" * 78)
    print("Quality report")
    print("=" * 78)
    report = analyse_dataset(output_dir)
    print(report.format_text())
    report_path = write_report(report)

    print("\n  outputs")
    print(f"    {output_dir / 'manifest.json'}")
    print(f"    {report_path}")
    for split in ("train", "val", "test"):
        directory = output_dir / split
        if directory.is_dir():
            shards = sorted(directory.glob("shard_*.npz"))
            size_mb = sum(p.stat().st_size for p in shards) / 1024**2
            print(f"    {directory}/  ({len(shards)} shards, {size_mb:.1f} MB)")

    if not report.passed:
        print(f"\n  !! {len(report.violations)} validation violation(s) -- "
              "Stage 7 must not train on this dataset")
        return 1
    return 0


def cmd_train_allocator(args: argparse.Namespace) -> int:
    """[Stage 7] Train Transformer 1 on the Stage-6 allocation dataset."""
    cfg = load_config(args)
    ensure_directories(cfg)

    try:
        import torch  # noqa: F401
    except ImportError:
        print("PyTorch is not installed in this interpreter.\n"
              "  install it with:  pip install -r requirements-train.txt\n"
              "  (CUDA build first -- see docs/ENVIRONMENT.md)", file=sys.stderr)
        return 4

    from task_planning.dataset_statistics import analyse_dataset
    from task_planning.train_allocator import train

    root = Path(cfg["data_generation"]["allocation"]["output"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    if not (root / "manifest.json").exists():
        print(f"no allocation dataset at {root}\n"
              "  generate it with:  python main.py gen-allocation-data",
              file=sys.stderr)
        return 4

    # Refuse to train on a dataset that fails its own quality gate. A silently
    # corrupted label set is the most expensive bug available here: training
    # succeeds, and the damage only shows up as "the Transformer is inexplicably
    # worse than the rule baseline".
    report = analyse_dataset(root)
    if not report.passed:
        print(f"dataset quality report FAILED ({len(report.violations)} "
              f"violation(s)); refusing to train", file=sys.stderr)
        return 1

    print(f"[Stage 7] training the task-planning Transformer")
    print(f"  dataset report: passed={report.passed} "
          f"samples={report.number_of_samples}")
    summary = train(cfg, run_name=str(getattr(args, "run_name", "stage7")))
    return 0 if summary.get("checkpoint") else 1


def cmd_train_heuristic(args: argparse.Namespace) -> int:
    """[Stage 9-A] Train h_theta on the exact cost-to-go dataset.

    Needs CUDA torch (`bp-lha-star`). Data generation is CPU and deliberately a
    separate command: the dataset must be generated, hashed and checked before
    anything trains on it.
    """
    cfg = load_config(args)
    ensure_directories(cfg)

    try:
        import torch  # noqa: F401
    except ImportError:
        print("PyTorch is not installed in this interpreter.\n"
              "  install it with:  pip install -r requirements-train.txt",
              file=sys.stderr)
        return 4

    from planner.experiment_gate import assert_experiment_state_key
    from transformer.train_heuristic import HeuristicTrainConfig, train

    try:
        state_key = assert_experiment_state_key(cfg, "Stage 9-A training")
    except PermissionError as error:
        print(str(error), file=sys.stderr)
        return 2

    root = Path(cfg["data_generation"]["heuristic"].get(
        "stage9_dir", "data/heuristic/stage9"))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    if not (root / "manifest.json").exists():
        print(f"no Stage 9-A dataset at {root}\n"
              "  generate it with:  python main.py gen-heuristic-data --stage9",
              file=sys.stderr)
        return 1

    train_cfg = HeuristicTrainConfig.from_config(cfg)
    lambda_over = getattr(args, "lambda_over", None)
    run_name = str(getattr(args, "run_name", "stage9a"))
    print("[Stage 9-A] training the learned heuristic")
    print(f"  state key   : {state_key}")
    print(f"  dataset     : {root}")
    print(f"  lambda_over : {train_cfg.lambda_over if lambda_over is None else lambda_over}")
    summary = train(cfg, root=root, run_name=run_name, lambda_over=lambda_over,
                    out_dir=PROJECT_ROOT / "experiments")
    print(f"  parameters  : {summary['parameters']}")
    print(f"  best epoch  : {summary['selected_epoch']}  "
          f"val MAE {summary['selected']['val_mae']:.4f}")
    print(f"  checkpoint  : {summary['checkpoint']}")
    return 0


def _gen_stage9_data(cfg: dict, args: argparse.Namespace) -> int:
    """[Stage 9-A] The formal 4 000-scenario exact cost-to-go dataset.

    Separate from the Stage 8 pilot rather than replacing it: the pilot's fixed
    300 m / 2.0 kg is what proves the label semantics, and it stays regenerable.
    """
    from transformer.stage9_dataset import (
        STAGE9_SPLITS, dataset_statistics, generate_stage9, integrity_report)

    root = Path(cfg["data_generation"]["heuristic"].get(
        "stage9_dir", "data/heuristic/stage9"))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    registration = PROJECT_ROOT / "data" / "heuristic" / "stage9_manifest.json"
    if not registration.is_file():
        print(f"no Stage 9 pre-registration at {registration}", file=sys.stderr)
        return 1
    if (root / "manifest.json").exists() and not getattr(args, "force", False):
        print(f"a Stage 9 dataset already exists at {root}\n"
              "  re-generating overwrites its labels; pass --force if that is "
              "what you want", file=sys.stderr)
        return 1

    workers = int(getattr(args, "workers", 4) or 4)
    limit = getattr(args, "limit", None)
    print("[Stage 9-A] generating the exact cost-to-go dataset")
    print(f"  splits    : {', '.join(STAGE9_SPLITS)} (the sealed split is refused)")
    print(f"  workers   : {workers} (CPU; the reverse Dijkstra has no batched math)")
    print(f"  output    : {root}")
    manifest = generate_stage9(cfg, root, registration, workers=workers,
                               limit=limit)
    print(f"  generated {manifest['samples']} samples in "
          f"{manifest['generation']['seconds']} s "
          f"({manifest['generation']['samples_per_second']} samples/s)")

    report = integrity_report(root)
    print("  integrity:")
    for name, count in report["checks"].items():
        print(f"    {'OK  ' if count == 0 else 'FAIL'} {name}: {count}")
    if not report["passed"]:
        print("  dataset integrity FAILED", file=sys.stderr)
        return 1

    stats = dataset_statistics(root)
    for split, block in stats["splits"].items():
        print(f"    {split:<12} {block['scenarios']:>5} scenarios "
              f"{block['samples']:>7} samples  "
              f"{block['unreachable']:>6} unreachable  "
              f"target mean {block['target']['mean']:.3f}")
    (root / "statistics.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    (root / "integrity.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


def cmd_gen_heuristic_data(args: argparse.Namespace) -> int:
    """[Stage 8] Generate the cost-to-go pilot dataset for h_theta.

    CPU only, by design. The reverse Dijkstra that produces the labels is a
    numpy/heapq workload with no batched arithmetic in it, so a GPU would sit
    idle -- same reason Stage 6 generation stays on the CPU.
    """
    cfg = load_config(args)
    ensure_directories(cfg)

    from transformer.heuristic_data_generator import Stage8Config, generate_pilot
    from transformer.heuristic_dataset import dataset_statistics

    if getattr(args, "stage9", False):
        return _gen_stage9_data(cfg, args)

    stage8 = Stage8Config.from_config(cfg)
    root = stage8.out_dir
    if not root.is_absolute():
        root = PROJECT_ROOT / root

    if (root / "manifest.json").exists() and not getattr(args, "force", False):
        print(f"a heuristic dataset already exists at {root}\n"
              "  re-generating overwrites its labels; pass --force if that is "
              "what you want", file=sys.stderr)
        return 1

    print("[Stage 8] generating the cost-to-go pilot dataset")
    print(f"  scenarios : {stage8.scenarios} "
          f"({stage8.total_scenarios} total x {stage8.samples_per_scenario} samples)")
    print(f"  labels    : exact h* over (voxel, heading), reverse Dijkstra")
    print(f"  output    : {root}")
    manifest = generate_pilot(cfg, stage8, out_dir=root)

    stats = dataset_statistics(root)
    print(f"  done: {manifest['samples']} samples in "
          f"{manifest['generation']['seconds']} s "
          f"({manifest['generation']['samples_per_second']} samples/s)")
    for split, block in stats["splits"].items():
        print(f"    {split:<12} {block['samples']:>5} samples, "
              f"{block['unreachable']:>3} unreachable, "
              f"target mean {block['target']['mean']:.3f}")
    return 0


# --------------------------------------------------------------------------- #
# Stage handlers -- not implemented yet
# --------------------------------------------------------------------------- #
def _pending(stage: int, module: str, description: str) -> Callable[[argparse.Namespace], int]:
    def handler(args: argparse.Namespace) -> int:
        raise NotImplementedError(
            f"Stage {stage} is not implemented yet.\n"
            f"  will live in : {module}\n"
            f"  will do      : {description}\n"
            f"Current progress: `python main.py info`."
        )

    return handler


STAGE_COMMANDS: dict[str, tuple[str, Callable[[argparse.Namespace], int]]] = {
    "build-map": (
        "[Stage 1] generate the 3D voxel city and save voxel.npy + metadata + figure",
        cmd_build_map,
    ),
    "demo-uav": (
        "[Stage 2] print the power breakdown, payload/wind sensitivity and feasibility",
        cmd_demo_uav,
    ),
    "allocate": (
        "[Stage 3] rule-based multi-UAV task assignment (Transformer arrives in Stage 7)",
        cmd_allocate,
    ),
    "plan-path": (
        "[Stage 4] plan one delivery path with a constraint-aware 3D planner",
        cmd_plan_path,
    ),
    "simulate": (
        "[Stage 5] run a full delivery episode: base -> delivery -> unload -> return",
        cmd_simulate,
    ),
    "gen-allocation-data": (
        "[Stage 6] generate the hybrid-expert allocation dataset + quality report",
        cmd_gen_allocation_data,
    ),
    "train-allocator": (
        "[Stage 7] train the task-planning Transformer",
        cmd_train_allocator,
    ),
    "gen-heuristic-data": (
        "[Stage 8] generate the learning-heuristic cost-to-go dataset (pilot)",
        cmd_gen_heuristic_data,
    ),
    "train-heuristic": (
        "[Stage 9-A] train the learned heuristic h_theta on exact cost-to-go",
        cmd_train_heuristic,
    ),
    "run-pipeline": (
        "[Stage 10] full pipeline: Transformer allocation + BP-LHA* + execution",
        _pending(10, "planner/learned_astar.py", "end-to-end integrated system run"),
    ),
    "real-city": (
        "[Stage 11] run on Shenzhen / Chongqing / Shanghai (OSM + DEM)",
        _pending(11, "environment/", "import real building footprints and terrain"),
    ),
    "benchmark": (
        "[Stage 12] paper-level comparison over all baselines and metrics",
        _pending(12, "evaluation/", "aggregate metrics, tables and figures"),
    ),
}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
COMMON_DEFAULTS: dict[str, Any] = {
    "config": str(DEFAULT_CONFIG),
    "override": None,
    "set": None,
    "seed": None,
    "device": None,
    "mode": None,
    "out": None,
}

# `--mode NAME` is a shorthand for a sub-command, kept because it reads well in
# scripts: `python main.py --mode generate`. One name per stage entry point.
MODE_ALIASES: dict[str, str] = {
    "generate": "build-map",
    "plan_test": "plan-path",
    "sim_test": "simulate",
}


def _common_options() -> argparse.ArgumentParser:
    """Shared options, accepted BOTH before and after the sub-command.

    Defaults are SUPPRESS-ed so that a sub-parser does not overwrite a value
    that was already parsed by the top-level parser; real defaults are filled
    in afterwards by `_fill_common_defaults`.
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--config", default=argparse.SUPPRESS,
                        help="base YAML config (default: configs/default.yaml)")
    common.add_argument("-o", "--override", action="append", default=argparse.SUPPRESS,
                        help="override YAML deep-merged on top of the base config")
    common.add_argument("--set", action="append", metavar="KEY=VALUE", default=argparse.SUPPRESS,
                        help="inline config override, e.g. --set uav.fleet_size=8")
    common.add_argument("--seed", type=int, default=argparse.SUPPRESS,
                        help="override runtime.seed")
    common.add_argument("--device", default=argparse.SUPPRESS,
                        help="override runtime.device (cpu | cuda | auto)")
    common.add_argument("--mode", choices=sorted(MODE_ALIASES), default=argparse.SUPPRESS,
                        help="shorthand for a sub-command, e.g. --mode generate")
    common.add_argument("--out", default=argparse.SUPPRESS, metavar="DIR",
                        help="override the output directory of the active stage")
    return common


def _fill_common_defaults(args: argparse.Namespace) -> argparse.Namespace:
    for key, value in COMMON_DEFAULTS.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    return args


def build_parser() -> argparse.ArgumentParser:
    common = _common_options()
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="MT-BP-LHA*: Transformer multi-UAV task planning + learning-heuristic 3D A*",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        parents=[common],
    )

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    sub.add_parser("info", parents=[common],
                   help="print architecture and stage status").set_defaults(func=cmd_info)
    sub.add_parser("check", parents=[common],
                   help="verify interpreter, dependencies and packages").set_defaults(func=cmd_check)
    sub.add_parser("show-config", parents=[common],
                   help="print the fully resolved configuration").set_defaults(func=cmd_show_config)

    for name, (help_text, handler) in STAGE_COMMANDS.items():
        stage_parser = sub.add_parser(name, parents=[common], help=help_text)
        if name == "build-map":
            stage_parser.add_argument("--save-npz", action="store_true",
                                      help="additionally write a compressed voxel.npz")
            stage_parser.add_argument("--no-figure", action="store_true",
                                      help="skip visualization.png (faster)")
        if name == "gen-allocation-data":
            stage_parser.add_argument("--samples", type=int, default=None,
                                      help="how many samples (default: pilot_samples)")
            stage_parser.add_argument("--workers", type=int, default=None,
                                      help="worker processes (default: hardware.num_workers)")
            stage_parser.add_argument("--planned", action="store_true",
                                      help="also re-score each winner with the real "
                                           "Stage-4 PathPlanner (slow)")
        if name == "simulate":
            stage_parser.add_argument(
                "--planner",
                choices=["dijkstra", "astar", "weighted_astar", "bp_lha"],
                default="astar",
            )
            stage_parser.add_argument("--tasks", type=int, default=None,
                                      help="override tasks.count")
            stage_parser.add_argument("--fleet", type=int, default=None,
                                      help="override uav.fleet_size")
            stage_parser.add_argument("--no-figure", action="store_true",
                                      help="skip episode.png")
        if name == "allocate":
            stage_parser.add_argument("--method", choices=["rule", "transformer"],
                                      default="rule")
            stage_parser.add_argument(
                "--strategy",
                choices=["greedy_nearest", "greedy_priority", "round_robin"],
                default=None,
                help="override task_planning.rule_based.strategy",
            )
            stage_parser.add_argument("--tasks", type=int, default=None,
                                      help="override tasks.count")
            stage_parser.add_argument("--fleet", type=int, default=None,
                                      help="override uav.fleet_size")
        if name == "plan-path":
            stage_parser.add_argument(
                "--planner",
                choices=["dijkstra", "astar", "weighted_astar", "bp_lha"],
                default="astar",
            )
            stage_parser.add_argument("--task", type=int, default=None,
                                      help="plan this task id instead of picking one")
            stage_parser.add_argument("--payload", type=float, default=None,
                                      help="override the task's cargo weight, kg")
            stage_parser.add_argument("--range", type=float, default=800.0,
                                      help="pick the task nearest to this range, m")
            stage_parser.add_argument("--compare", action="store_true",
                                      help="also run the Dijkstra / weighted baselines")
            stage_parser.add_argument("--no-figure", action="store_true",
                                      help="skip path_3d.png")
        if name == "train-allocator":
            stage_parser.add_argument("--run-name", default="stage7",
                                      help="names the checkpoint and the log file, "
                                           "so a debug run cannot overwrite a real one")
        if name == "gen-heuristic-data":
            stage_parser.add_argument("--stage9", action="store_true",
                                      help="generate the formal Stage 9-A dataset "
                                           "(4 000 pre-registered scenarios) instead "
                                           "of the Stage 8 pilot")
            stage_parser.add_argument("--workers", type=int, default=4,
                                      help="CPU worker processes; output is "
                                           "worker-count independent by construction")
            stage_parser.add_argument("--limit", type=int, default=None,
                                      help="cap scenarios per split (smoke runs only)")
            stage_parser.add_argument("--force", action="store_true",
                                      help="overwrite an existing heuristic dataset; "
                                           "without it an existing manifest is "
                                           "refused, because regenerating changes "
                                           "the labels")
        if name == "train-heuristic":
            stage_parser.add_argument("--run-name", default="stage9a",
                                      help="names the checkpoint and the log file")
            stage_parser.add_argument("--lambda-over", dest="lambda_over",
                                      type=float, default=None,
                                      help="override training.heuristic.lambda_over "
                                           "for one run (used by the sweep)")
        if name == "real-city":
            stage_parser.add_argument("--city", choices=["shenzhen", "chongqing", "shanghai"],
                                      default="shenzhen")
        stage_parser.set_defaults(func=handler)

    return parser


def _resolve_mode(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    """Parse argv, letting `--mode NAME` stand in for the sub-command.

    The first pass tolerates unknown arguments, because with `--mode` the user may
    legitimately pass flags that only the target sub-parser defines (e.g.
    `--mode plan_test --compare`). Without `--mode` the strict parse runs and
    produces the normal error message.
    """
    args, _unknown = parser.parse_known_args(argv)
    args = _fill_common_defaults(args)
    mode = getattr(args, "mode", None)
    if mode is None:
        return _fill_common_defaults(parser.parse_args(argv))
    command = MODE_ALIASES[mode]
    if args.command is not None and args.command != command:
        parser.error(
            f"--mode {mode} means '{command}', which conflicts with the "
            f"sub-command '{args.command}' you also gave"
        )
    if args.command is None:
        # Re-parse through the sub-command so its own flags and defaults apply.
        raw = list(argv if argv is not None else sys.argv[1:])
        forwarded: list[str] = []
        skip_next = False
        for token in raw:
            if skip_next:
                skip_next = False
                continue
            if token == "--mode":
                skip_next = True
                continue
            if token.startswith("--mode="):
                continue
            forwarded.append(token)
        args = _fill_common_defaults(parser.parse_args([command, *forwarded]))
    return args


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = _resolve_mode(parser, argv)
    if getattr(args, "func", None) is None:
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except NotImplementedError as exc:
        print(f"\n[not implemented]\n{exc}\n", file=sys.stderr)
        return 2
    except (KeyError, ValueError) as exc:
        print(f"\n[configuration error] {exc}\n", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("\n[interrupted]", file=sys.stderr)
        return 130
    except BrokenPipeError:
        # `python main.py info | head` closes stdout early; exit quietly.
        import os

        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
