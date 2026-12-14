"""Export the ALNS comparison with the existing five city arms. No test-set tuning."""
import csv
import json
import math
from statistics import mean, median
from evaluation.alns_city import OUT, reference, signature
from evaluation.stage14_statistics import METRICS, cliffs_delta, wilcoxon_signed_rank

NAMES = {'M0': 'Greedy', 'M1': 'TF-Synth', 'M2': 'TF-City',
         'M2b': 'TF-AGL', 'M3': 'TF-Geom', 'ALNS': 'ALNS'}
COMPARE = ('workload_imbalance', 'average_delivery_time_s', 'task_completion_rate_assigned',
           'energy_per_assigned_task_wh', 'deadline_violations', 'makespan_s')
FIELDS = (*COMPARE, 'energy_per_task_wh', 'total_energy_wh', 'allocator_runtime_ms',
          'assigned', 'delivered', 'battery_violations', 'stranded_uavs')


def records():
    if json.loads((OUT/'manifest.json').read_text()) != signature():
        raise ValueError('Reference or solver changed since the run')
    baseline = reference()
    for key in sorted(baseline):
        row = baseline[key]
        data = json.loads((OUT/f'{key}.json').read_text())
        if any(row[k] != data[k] for k in ('ordinal', 'city', 'subarea', 'provenance')):
            raise ValueError(f'Mismatched scenario {key}')
        assigned = [task for queue in data['queues'].values() for task in queue]
        if sorted(assigned) != list(range(row['n_task'])):
            raise ValueError(f'Check assignment coverage in {key} before comparing')
        row['arms']['ALNS'] = data['metrics']
        for arm in NAMES:
            metrics = row['arms'][arm]
            if not all(math.isfinite(metrics[k]) for k in FIELDS):
                raise ValueError(f'Nonfinite data in {key} {arm}')
            if metrics['assigned'] != row['n_task']:
                raise ValueError(f'Different assigned count in {key} {arm}')
        yield row


def export(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired(scope, arm, metric, a, b):
    # A = existing arm, B = ALNS. Positive delta means larger raw values for A.
    test = wilcoxon_signed_rank(a, b)
    if test['n_nonzero'] and test['p_value'] is None:
        raise RuntimeError(test)
    wins = sum(x > y if METRICS[metric] else x < y for x, y in zip(a, b))
    ties = sum(x == y for x, y in zip(a, b))
    return dict(scope=scope, arm_a=NAMES[arm], arm_b='ALNS', metric=metric,
                n=len(a), mean_a=mean(a), mean_b=mean(b), mean_diff=mean(a)-mean(b),
                median_paired_diff=median(x-y for x, y in zip(a, b)),
                a_wins=wins, ties=ties, a_losses=len(a)-wins-ties,
                delta_pair=cliffs_delta(a, b), wilcoxon_statistic=test['statistic'],
                p_two_sided_unadjusted=test['p_value'], n_nonzero=test['n_nonzero'])


def main():
    rows = list(records())
    individual, summary, tests = [], [], []
    for r in rows:
        for arm, label in NAMES.items():
            m = r['arms'][arm]
            individual.append(dict(ordinal=r['ordinal'], city=r['city'], subarea=r['subarea'],
                                   method=label, **{k: m[k] for k in FIELDS}, **m['planner_outcomes']))
    for scope in ('pooled', 'beijing', 'chengdu'):
        group = [r for r in rows if scope == 'pooled' or r['city'] == scope]
        for arm, label in NAMES.items():
            data = [r['arms'][arm] for r in group]
            stats = dict(scope=scope, method=label, n=len(group))
            for k in FIELDS:
                values = [m[k] for m in data]
                stats[k+'_mean'] = mean(values)
                stats[k+'_median'] = median(values)
                if k in COMPARE and arm != 'ALNS':
                    tests.append(paired(scope, arm, k, values, [r['arms']['ALNS'][k] for r in group]))
            for k in ('assigned', 'delivered', 'battery_violations', 'stranded_uavs'):
                stats[k+'_total'] = sum(m[k] for m in data)
            for k in data[0]['planner_outcomes']:
                stats[k+'_total'] = sum(m['planner_outcomes'][k] for m in data)
            summary.append(stats)
    export('per_scene.csv', individual)
    export('summary.csv', summary)
    export('paired.csv', tests)
    for row in summary:
        print(row['scope'], row['method'], *(round(row[k+'_mean'], 5) for k in COMPARE))


if __name__ == '__main__':
    main()
