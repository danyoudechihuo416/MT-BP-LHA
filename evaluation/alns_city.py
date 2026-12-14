"""Paired ALNS extension for the frozen Beijing/Chengdu scenarios.

Run from the project root with python -m evaluation.alns_city --workers 6.
Completed scenarios are reused only for the identical experiment signature.
"""
from evaluation import stage15_final_test as original
from evaluation.stage14_real_city_allocator import _scenario, _provenance, _leg_outcomes
from evaluation.metrics import episode_metrics
from execution import Simulator
from task_planning.alns import Settings, solve
from uav import EnergyModel

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import time

ROOT = original.PROJECT_ROOT
OUT = ROOT / 'experiments/results/alns_city'
REFERENCE = original.RESULT_DIR / 'final_records.jsonl'
SETTINGS = Settings()


def reference():
    rows = [json.loads(line) for line in REFERENCE.read_text().splitlines()]
    expected = set(original.scenario_ordinals())
    if len(rows) != len(expected) or {(r['ordinal'], r['city'], r['subarea']) for r in rows} != expected:
        raise ValueError("Mismatch between reference and registered scenario keys")
    return {r['ordinal']: r for r in rows}


def signature():
    sources = [Path(__file__), ROOT/'task_planning/alns.py', ROOT/'configs/default.yaml',
               ROOT/'evaluation/stage14_real_city_allocator.py', REFERENCE]
    files = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    return dict(files=files, seed='ordinal', settings=asdict(SETTINGS),
                python=platform.python_version(), planner=original.FINAL_MANIFEST['planner'])


def run_one(row):
    ordinal, city, sub = row['ordinal'], row['city'], row['subarea']
    run, result, fleet, tasks, spec, small = _scenario(ordinal, city, sub, 0)
    provenance = _provenance(result, spec, small, city, sub)
    if (provenance != row['provenance'] or len(tasks) != row['n_task']
            or fleet.fleet_size != row['n_uav']):
        raise ValueError(f'Unexpected scenario metadata for {ordinal}')
    start = time.perf_counter()
    plan, diagnostics = solve(run, result.scenario, fleet, tasks.pending, ordinal, SETTINGS)
    alloc_ms = (time.perf_counter()-start)*1000
    simulator = Simulator.from_config(run, result.scenario, EnergyModel.from_config(run))
    planner = simulator.manager.planner
    common = run['planner']['common']
    if not (planner.resource_dominance and planner.use_a1_anchor and planner.full_leg_battery
            and common['max_expansions'] == 400000 and common['dynamic_collision_mode'] == 'swept_mask'):
        raise RuntimeError("Unexpected planner settings")
    legs = []
    planner.leg_diagnostics = legs
    start = time.perf_counter()
    episode = simulator.run(fleet, tasks, plan)
    elapsed = time.perf_counter()-start
    metrics = episode_metrics(episode.missions, fleet, {int(t.task_id): t for t in tasks})
    delivered, assigned = int(metrics['tasks_delivered']), plan.assigned_count
    attempts = len(episode.missions)
    metrics.update(assigned=assigned, attempted=attempts, delivered=delivered,
                   failed=attempts-delivered, unassigned=len(plan.unassigned),
                   task_completion_rate_assigned=delivered/assigned if assigned else 0.,
                   attempt_success_rate=delivered/attempts if attempts else 0.,
                   energy_per_assigned_task_wh=metrics['total_energy_wh']/assigned if assigned else 0.,
                   allocator_runtime_ms=alloc_ms, total_runtime_ms=1000*elapsed,
                   planner_runtime_ms_total=metrics['planning_ms_total'],
                   planner_outcomes=_leg_outcomes(legs))
    record = dict(ordinal=ordinal, city=city, subarea=sub, provenance=provenance,
                  queues=plan.assignments, search=diagnostics, metrics=metrics)
    target = OUT/f'{ordinal}.json'
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2), encoding='utf-8')
    tmp.replace(target)
    return ordinal, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    rows = reference()
    OUT.mkdir(exist_ok=True, parents=True)
    meta = OUT/'manifest.json'
    protocol = signature()
    if meta.exists():
        if json.loads(meta.read_text()) != protocol:
            raise ValueError("Different run signature. Archive the existing results first.")
    else:
        meta.write_text(json.dumps(protocol, indent=2))
    pending = [rows[i] for i in sorted(rows) if not (OUT/f'{i}.json').exists()]
    print(f'{len(pending)} pending, {args.workers} workers', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, row) for row in pending]
        for f in as_completed(futures):
            ordinal, seconds = f.result()
            print(ordinal, round(seconds, 1), flush=True)


if __name__ == '__main__':
    main()
