"""Read-only integrity checks, Python 3.11+. No training or simulation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT / 'experiments/results'
A = R / 'alns_city'
B = R / 'dispatch_budget'
M = ROOT / 'experiments/checkpoints'

def require(ok, message):
    if not ok:
        raise ValueError(str(message))

def read(p):
    return json.loads(p.read_bytes())

def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def check(path, expected):
    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == expected, path)

def verify(models):
    index = (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
    for line in index:
        sha, rel = line.split('  ', 1)
        check(ROOT / rel, sha)
    print('Verified', len(index), 'file digests')
    tables = list((ROOT / 'paper_evidence').glob('*.csv'))
    require(len(tables) == 17, 'Expected 17 evidence tables')
    for p in tables:
        for r in rows(p):
            if r.get('source_file'):
                require((ROOT / r['source_file'].replace('\\', '/')).is_file(), r['source_file'])
    for folder, counts in [(A, {'per_scene':360,'paired':90,'summary':18}),
                           (B, {'per_scene':720,'paired':36,'summary':36,'timing':180})]:
        for name, n in counts.items():
            require(len(rows(folder / (name+'.csv'))) == n, (folder, name))
    a, b = read(A / 'manifest.json'), read(B / 'manifest.json')
    require(b['baseline'] == a, 'Different baseline signatures')
    for name, sha in a['files'].items():
        check(ROOT / name.replace('\\','/'), sha)
    check(ROOT / 'evaluation/dispatch_budget.py', b['timing_code'])
    refs = [json.loads(x) for x in (R/'stage15_final_test/final_records.jsonl').read_bytes().splitlines()]
    ids = set(range(57000, 57030)) | set(range(57100, 57130))
    require(len(refs)==60 and {r['ordinal'] for r in refs}==ids, 'Reference scenes')
    fixed = rows(A/'per_scene.csv')
    timed = rows(B/'per_scene.csv')
    latency = rows(B/'timing.csv')
    require({(int(x['ordinal']),x['method']) for x in fixed} ==
            {(i,m) for i in ids for m in ['TF-Synth','TF-City','Greedy','TF-AGL','TF-Geom','ALNS']}, 'Fixed pairs')
    require({(int(x['ordinal']),x['method'],int(x['limit_ms'])) for x in timed} ==
            {(i,m,t) for i in ids for m in ['TF-City','ALNS'] for t in b['budgets_ms']}, 'Timed pairs')
    require({(int(x['ordinal']),int(x['repeat'])) for x in latency} ==
            {(i,j) for i in ids for j in (1,2,3)}, 'Repeat keys')
    for ref in refs:
        i = ref['ordinal']
        f,t = read(A/f'{i}.json'),read(B/f'{i}.json')
        for k in ['ordinal','city','subarea']:
            require(f[k] == t[k] == ref[k], (k,i))
        require(f['provenance']==ref['provenance'], ('map',i))
        require(t['scenario_seed']==900_000_000+7919*i and t['alns_seed']==i and t['model_seed']==43, ('seeds',i))
        for q in [f['queues'],t['tf_queues']]:
            require(sorted(x for v in q.values() for x in v)==list(range(ref['n_task'])), ('queues',i))
        for r in latency:
            if int(r['ordinal']) == i:
                require(all(int(r[k])==t[k] for k in ('scenario_seed','alns_seed','model_seed')), ('timing',i))
        for k in {'M2'} | {str(v['alns_index']) for v in t['budgets'] if v['alns_index'] is not None}:
            replay = read(B/f'replays/{i}_{k}.json')
            q = t['tf_queues'] if k=='M2' else t['alns_history'][int(k)]['queues']
            require(replay['ordinal']==i and replay['queues']==q, ('replay',i,k))
    print('Verified 17 tables, 60 matched scenes, 180 timing records and dispatch replay keys')
    hashes = {file: sha for sha,file in (l.split('  ',1) for l in (M/'MODELS.sha256').read_text().splitlines())}
    arms = read(ROOT / 'experiments/manifests/stage15_final_test_manifest.json')['arms']
    refs = read(R/'stage15_final_test/stage15_final_test_results.json')['checkpoint_sha256']
    for name, arm in arms.items():
        if arm['checkpoint']:
            require(hashes[arm['checkpoint']]==refs[name], name)
    require(b['model_sha256']==refs['M2'], 'TF-City model')
    if models:
        for name, expected in hashes.items():
            check(models/name, expected)
        print('Verified', len(hashes), 'checkpoint files')
    else:
        print('Checked model identifiers only. Pass --models to verify checkpoint files.')

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='?', default=None, const=M, type=Path, help='Directory with extracted .pt files')
    verify(parser.parse_args().models)
