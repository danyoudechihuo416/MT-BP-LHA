"""Report dispatch availability separately from outcomes on common feasible deadlines."""
from evaluation.dispatch_budget import OUT, LIMITS, REPEATS
from evaluation.dispatch_replay import reference, load_traces, plans, validate
from evaluation.alns_city_summary import paired, COMPARE
from statistics import mean, median
import csv
import numpy as np


def write(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8') as handle:
        w = csv.DictWriter(handle, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def timing_rows(traces):
    for key, t in sorted(traces.items()):
        initial = t['alns_history'][0]['ms']
        end = [trial[-1] for trial in t['iteration_ms']]
        for i in range(REPEATS):
            yield dict(ordinal=key, city=t['city'], subarea=t['subarea'],
                       scenario_seed=t['scenario_seed'], alns_seed=t['alns_seed'],
                       model_seed=t['model_seed'], repeat=i+1, tf_ms=t['tf_ms'][i],
                       alns_first_ms=initial[i], alns_500_iterations_ms=end[i])


def build_rows(traces):
    refs = reference()
    rows = []
    for key, t in sorted(traces.items()):
        outcomes = {label: validate(refs[key], label, q) for label, q in plans(t)}
        for b in t['budgets']:
            idx = b['alns_index']
            for model, label in [('TF-City', 'M2'), ('ALNS', str(idx))]:
                is_tf = model == 'TF-City'
                ready = b['tf_ready'] if is_tf else idx is not None
                times = t['tf_ms'] if is_tf else t['alns_history'][0]['ms']
                limit = b['limit']
                if ready != (median(times) <= limit):
                    raise ValueError('Inconsistent deadline')
                data = outcomes[label] if ready else {}
                arrival = None
                if ready:
                    arrival = median(times if is_tf else t['alns_history'][idx]['ms'])
                    if arrival > limit:
                        raise ValueError('Late plan used')
                row = dict(ordinal=key, city=t['city'], limit_ms=limit, method=model,
                           on_time=ready, n_on_time_repeats=sum(x <= limit for x in times),
                           first_plan_ms=median(times), selected_plan_ms=arrival,
                           iterations=None if is_tf else b['iterations'],
                           incumbent_iteration=(None if is_tf or not ready
                                                else t['alns_history'][idx]['iteration']))
                for k in (*COMPARE, 'assigned','delivered','stranded_uavs','battery_violations'):
                    row[k] = data.get(k)
                rows.append(row)
    return rows


def main():
    traces = load_traces()
    rows = build_rows(traces)
    summaries, tests = [], []
    for scope in ('pooled', 'beijing', 'chengdu'):
        for limit in LIMITS:
            available = {}
            for method in ('TF-City', 'ALNS'):
                group = [r for r in rows if (scope == 'pooled' or r['city'] == scope)
                         and r['method'] == method and r['limit_ms'] == limit]
                valid = [r for r in group if r['on_time']]
                available[method] = {r['ordinal']: r for r in valid}
                stats = dict(scope=scope, limit_ms=limit, method=method, n=len(group),
                             n_on_time=len(valid), n_late=len(group)-len(valid),
                             n_trials=len(group)*REPEATS,
                             trials_on_time=sum(r['n_on_time_repeats'] for r in group),
                             first_ms_median=median(r['first_plan_ms'] for r in group),
                             first_ms_p95=np.percentile([r['first_plan_ms'] for r in group],95),
                             iterations_median=median(r['iterations'] for r in valid)
                             if valid and method == 'ALNS' else None)
                for k in COMPARE:
                    stats[k] = mean(r[k] for r in valid) if valid else None
                for k in ('assigned', 'delivered', 'stranded_uavs', 'battery_violations'):
                    stats[k] = sum(r[k] for r in valid) if valid else None
                summaries.append(stats)
            a, b = available['TF-City'], available['ALNS']
            ids = sorted(a.keys() & b.keys())
            if ids:
                for metric in COMPARE:
                    tests.append(dict(limit_ms=limit, **paired(scope, 'M2', metric,
                                     [a[i][metric] for i in ids], [b[i][metric] for i in ids])))
    write('timing.csv', list(timing_rows(traces)))
    write('per_scene.csv', rows)
    write('summary.csv', summaries)
    if tests:
        write('paired.csv', tests)
    for row in summaries[:12]:
        print(row['limit_ms'], row['method'], row['n_on_time'], row['average_delivery_time_s'])


if __name__ == '__main__':
    main()
