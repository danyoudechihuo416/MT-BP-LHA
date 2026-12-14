"""Measure warm, serial, end-to-end dispatch on the original 60 held-out scenes.

python -m evaluation.dispatch_budget
Python 3.12 monitoring observes the original solver without changing its source
or RNG stream. Keep full trajectories to verify the archived 500-step solution.
"""
from evaluation import stage15_final_test as original
from evaluation import alns_city as baseline
from evaluation.stage11c1r_system import _allocation_from_matrix
from evaluation.stage14_real_city_allocator import _build_city, _scenario, _provenance
from task_planning.assignment import Allocation
from task_planning.alns import solve
from pathlib import Path
from statistics import median
import hashlib
import inspect
import json
import platform
import sys
import time

OUT = baseline.ROOT / 'experiments/results/dispatch_budget'
LIMITS = (10, 25, 50, 100, 500, 1000)
REPEATS = 3


def store(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def check_plan(queues):
    if sorted(t for q in queues.values() for t in q) != list(range(20)):
        raise RuntimeError('Expected one assignment per task')


def network(run, result, fleet, tasks):
    start = time.perf_counter_ns()
    assignment, order, _ = original._network_allocation('M2', run, result, fleet, tasks)
    plan = _allocation_from_matrix(assignment, order, fleet, tasks, 'M2')
    elapsed = (time.perf_counter_ns()-start)/1e6
    check_plan(plan.assignments)
    return elapsed, plan.assignments


def trajectory(run, result, fleet, tasks, ordinal):
    # Only observe the outer solver at initialisation and once per iteration.
    # The callback measures availability after materialising the full Allocation.
    lines, first = inspect.getsourcelines(solve)
    sites = {first+i for i, line in enumerate(lines)
             if line.strip().startswith(('destroy = Operators(', 'destroy.reward[op] +='))}
    if len(sites) != 2:
        raise RuntimeError('Unrecognised solver version')
    initial = min(sites)
    history, times = [], []
    monitor = sys.monitoring
    tool = monitor.PROFILER_ID

    def observe(code, line):
        if line not in sites:
            return monitor.DISABLE
        state = sys._getframe(1).f_locals
        iteration = 0 if line == initial else state['it'] + 1
        if iteration != len(times):
            raise RuntimeError('Nonsequential ALNS trace')
        if not history or state['best_cost'] < history[-1]['score']:
            plan = Allocation(assignments={u: list(q) for u, q in state['best'].items()},
                              unassigned=list(state['omitted']), strategy='alns')
            history.append(dict(iteration=iteration, score=state['best_cost'], queues=plan.assignments))
        times.append((time.perf_counter_ns()-start)/1e6)

    monitor.use_tool_id(tool, 'dispatch-budget')
    try:
        monitor.register_callback(tool, monitor.events.LINE, observe)
        monitor.set_local_events(tool, solve.__code__, monitor.events.LINE)
        start = time.perf_counter_ns()
        final, _ = solve(run, result.scenario, fleet, tasks.pending, ordinal)
    finally:
        monitor.set_local_events(tool, solve.__code__, 0)
        monitor.register_callback(tool, monitor.events.LINE, None)
        monitor.free_tool_id(tool)
    if len(times) != baseline.SETTINGS.iterations + 1 or history[-1]['queues'] != final.assignments:
        raise RuntimeError('Incomplete trace')
    for item in history:
        check_plan(item['queues'])
    return times, history


def measure(row, cached, index):
    key, city, sub = row['ordinal'], row['city'], row['subarea']
    run, result, fleet, tasks, spec, small = _scenario(key, city, sub, 0, cached=cached)
    if _provenance(result, spec, small, city, sub) != row['provenance']:
        raise ValueError('Different map')
    prior = json.loads((baseline.OUT/f'{key}.json').read_text())
    if index == 0:
        for _ in range(5):
            network(run, result, fleet, tasks)
        trajectory(run, result, fleet, tasks, key)
    tf, alns = [], []
    args = run, result, fleet, tasks
    for repeat in range(REPEATS):
        if (index+repeat) % 2 == 0:
            tf.append(network(*args))
            alns.append(trajectory(*args, key))
        else:
            alns.append(trajectory(*args, key))
            tf.append(network(*args))
    if any(q != tf[0][1] for _, q in tf) or any(h != alns[0][1] for _, h in alns):
        raise ValueError('Changing decision trace between timing repeats')
    history = alns[0][1]
    if json.loads(json.dumps(history[-1]['queues'])) != prior['queues']:
        raise ValueError(f'Failed 500-iteration queue replay {key}')
    durations = [list(times) for times, _ in alns]
    for h in history:
        h['ms'] = [t[h['iteration']] for t in durations]
    ticks = [median(x) for x in zip(*durations)]
    budgets = []
    for limit in LIMITS:
        usable = [j for j, h in enumerate(history) if median(h['ms']) <= limit]
        budgets.append(dict(limit=limit, alns_index=usable[-1] if usable else None,
                            iterations=sum(t <= limit for t in ticks)-1 if usable else None,
                            tf_ready=median(t for t, _ in tf) <= limit))
    return dict(ordinal=key, city=city, subarea=sub, scenario_seed=900_000_000+7919*key,
                alns_seed=key, model_seed=43, tf_ms=[t for t, _ in tf], tf_queues=tf[0][1],
                alns_history=history, iteration_ms=durations, budgets=budgets)


def main():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = baseline.reference()
    if baseline.signature() != json.loads((baseline.OUT/'manifest.json').read_text()):
        raise RuntimeError('ALNS protocol change')
    sha = original.checkpoint_hashes()['M2']
    expected = json.loads((original.RESULT_DIR/'stage15_final_test_results.json').read_text())
    if sha != expected['checkpoint_sha256']['M2'] or original.ARMS['M2']['seed'] != 43:
        raise RuntimeError('M2 checkpoint mismatch')
    OUT.mkdir(exist_ok=True, parents=True)
    protocol = dict(budgets_ms=list(LIMITS), repeats=REPEATS, model_sha256=sha,
                    python=platform.python_version(), torch=str(torch.__version__),
                    mode='CPU, serial, 1 thread, alternating, warm, median time to incumbent',
                    timing_code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    baseline=baseline.signature())
    path = OUT/'manifest.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise RuntimeError('Archive earlier timing data before changing protocol')
    store(path, protocol)
    index = 0
    for city, sub in sorted({(r['city'], r['subarea']) for r in rows.values()}):
        cached = _build_city(city, sub)
        for key, row in sorted(rows.items()):
            if (row['city'], row['subarea']) != (city, sub):
                continue
            target = OUT/f'{key}.json'
            if target.exists():
                continue
            item = measure(row, cached, index)
            store(target, item)
            index += 1
            print(key, round(median(item['tf_ms']), 2),
                  round(median(item['alns_history'][0]['ms']), 2),
                  [b['alns_index'] for b in item['budgets']], flush=True)


if __name__ == '__main__':
    main()
