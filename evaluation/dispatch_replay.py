"""Simulate distinct complete dispatches and verify the original M2 decisions.

python -m evaluation.dispatch_replay --workers 16
"""
from evaluation.dispatch_budget import OUT, LIMITS, check_plan, store
from evaluation.alns_city import OUT as FIXED_RUN
from evaluation.alns_city import reference, Simulator, EnergyModel, _leg_outcomes, _scenario, _provenance
from task_planning.assignment import Allocation
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import argparse

RESULTS = OUT/'replays'


def load_traces():
    traces = {}
    for key, ref in reference().items():
        trace = json.loads((OUT/f'{key}.json').read_text())
        if (any(trace[k] != ref[k] for k in ('ordinal', 'city', 'subarea'))
                or trace['scenario_seed'] != 900_000_000 + 7919*key
                or trace['model_seed'] != 43 or trace['alns_seed'] != key
                or [b['limit'] for b in trace['budgets']] != list(LIMITS)):
            raise ValueError(f'Mismatched trial {key}')
        traces[key] = trace
    return traces


def plans(trace):
    yield 'M2', trace['tf_queues']
    for idx in sorted({b['alns_index'] for b in trace['budgets'] if b['alns_index'] is not None}):
        yield str(idx), trace['alns_history'][idx]['queues']


def path_for(key, label):
    return RESULTS/f'{key}_{label}.json'


def simulate(row, label, queues):
    key, city, sub = row['ordinal'], row['city'], row['subarea']
    run, result, fleet, tasks, spec, small = _scenario(key, city, sub, 0)
    if _provenance(result, spec, small, city, sub) != row['provenance']:
        raise ValueError(f'Map mismatch {key}')
    check_plan(queues)
    plan = Allocation(assignments={int(u): q for u, q in queues.items()},
                      strategy='M2' if label == 'M2' else 'alns')
    sim = Simulator.from_config(run, result.scenario, EnergyModel.from_config(run))
    planner = sim.manager.planner
    common = run['planner']['common']
    if not (sim.scheduler_policy == 'allocation_order' and planner.resource_dominance
            and planner.use_a1_anchor and planner.full_leg_battery
            and common['max_expansions'] == 400000 and common['dynamic_collision_mode'] == 'swept_mask'
            and run['execution']['return_replan']['dynamic_mode'] == 'swept_mask'):
        raise RuntimeError('Unexpected planner profile')
    legs = []
    planner.leg_diagnostics = legs
    ep = sim.run(fleet, tasks, plan)
    metrics = ep.metrics
    n = plan.assigned_count
    metrics.update(assigned=n, attempted=len(ep.missions), delivered=int(metrics['tasks_delivered']),
                   task_completion_rate_assigned=metrics['tasks_delivered']/n,
                   energy_per_assigned_task_wh=metrics['total_energy_wh']/n,
                   planner_outcomes=_leg_outcomes(legs))
    store(path_for(key, label), dict(ordinal=key, queues=queues, metrics=metrics))
    return key, label


def validate(row, label, queues):
    record = json.loads(path_for(row['ordinal'], label).read_text())
    if record['queues'] != queues or record['ordinal'] != row['ordinal']:
        raise ValueError('Prior replay has different inputs')
    metrics = record['metrics']
    if label == 'M2':
        previous = row['arms']['M2']
        for k in ('assigned','attempted','delivered','workload_imbalance','average_delivery_time_s',
                  'deadline_violations','makespan_s','total_energy_wh','battery_violations','stranded_uavs'):
            if not math.isclose(metrics[k], previous[k], rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError((row['ordinal'], k, metrics[k], previous[k]))
        if metrics['planner_outcomes'] != previous['planner_outcomes']:
            raise ValueError('Planner outcomes changed')
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    rows = reference()
    RESULTS.mkdir(parents=True, exist_ok=True)
    jobs = [(rows[k], label, queues) for k, trace in sorted(load_traces().items())
            for label, queues in plans(trace)]
    # An identical ALNS queue in the same scenario already has a complete simulation.
    pending = []
    for row, label, queues in jobs:
        key = row['ordinal']
        path = path_for(key, label)
        if path.exists():
            continue
        fixed = json.loads((FIXED_RUN/f'{key}.json').read_text())
        if (label != 'M2' and fixed['ordinal'] == key and fixed['queues'] == queues
                and fixed['provenance'] == row['provenance']):
            store(path, dict(ordinal=key, queues=queues, source='alns_city',
                             metrics=fixed['metrics']))
        else:
            pending.append((row, label, queues))
    print(len(jobs), 'distinct replays, pending', len(pending), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(simulate, *job) for job in pending]
        for i, future in enumerate(as_completed(futures), 1):
            print(i, future.result(), flush=True)
    for job in jobs:
        validate(*job)
    print('All scenarios and TF-City replays verified.')


if __name__ == '__main__':
    main()
