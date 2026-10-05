import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from htnl.data.synthetic_paper import generate_synthetic
from htnl.data.synthetic_v2 import generate_synthetic_v2
from htnl.experiments._output import environment, write_csv, write_json
from htnl.experiments._statistics import adjust_tests, paired_test, summarize
from htnl.experiments._synthetic_cases import SOLVERS, cases_for
from htnl.models.ncf import ConjunctionLattice


GENERATORS = {'dataset1': generate_synthetic, 'dataset2': generate_synthetic_v2}


def selected_set(weights, groups, rel_threshold):
    ncfs = {u for task in weights.values() for u in task}
    magnitudes = {u: sum(float(np.sqrt(sum(weights[s].get(u, 0.0) ** 2 for s in group)))
                         for group in groups) for u in ncfs}
    cutoff = max(1e-3, rel_threshold * max(magnitudes.values(), default=0.0))
    return {u for u, value in magnitudes.items() if value > cutoff}


def evaluate_ncf(selected, truth):
    tp = len(selected & truth)
    precision, recall = tp / max(len(selected), 1), tp / max(len(truth), 1)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def collect_summary(records, thresholds):
    groups = defaultdict(list)
    rows = []
    for rec in records:
        if rec['status'] != 'ok':
            continue
        for evaluation in rec['evaluations']:
            row = {key: rec[key] for key in ('dataset', 'case', 'method', 'seed', 'wall_clock_s')}
            row.update({k: v for k, v in evaluation.items() if k != 'selected_ncfs'})
            rows.append(row)
            groups[(rec['dataset'], rec['case'], evaluation['threshold'])].append(row)
    aggregate = []
    for (dataset, case, threshold), group in sorted(groups.items()):
        item = {'dataset': dataset, 'case': case, 'threshold': threshold}
        for metric in ('precision', 'recall', 'f1', 'sel_size', 'wall_clock_s'):
            item[metric] = summarize([r[metric] for r in group])
        aggregate.append(item)
    cases = {r['case']: r for r in records}
    pairs = set()
    for case, rec in cases.items():
        if case != 'MM' and 'MM' in cases:
            pairs.add((case, 'MM'))
        if rec['method'] == 'ADMM-Bisect':
            for other, base in cases.items():
                if base['method'] == 'ADMM-FISTA' and base['parameters'] == rec['parameters']:
                    pairs.add((case, other))
        if rec['method'] == 'ADMM-KKT' and 'ADMM-Bisect:kkt-baseline' in cases:
            pairs.add((case, 'ADMM-Bisect:kkt-baseline'))
        if rec['method'] == 'WGL-Adaptive' and 'WGL-Cont' in cases:
            pairs.add((case, 'WGL-Cont'))
    tests = []
    for dataset in sorted({r['dataset'] for r in records}):
        for left, right in sorted(pairs):
            for threshold in thresholds:
                for metric in ('precision', 'recall', 'f1', 'sel_size'):
                    a = {str(r['seed']): r[metric] for r in groups.get((dataset, left, threshold), [])}
                    b = {str(r['seed']): r[metric] for r in groups.get((dataset, right, threshold), [])}
                    tests.append({'dataset': dataset, 'left': left, 'right': right,
                                  'threshold': threshold, 'metric': metric, **paired_test(a, b)})
    return rows, aggregate, adjust_tests(tests, 'holm')


def run(datasets, seeds, suite, out_dir, thresholds, V=10, S=12, T=100, C=1.0, p=1.5):
    cases = cases_for(suite)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'synthetic_runs.json').exists():
        raise FileExistsError(out_dir / 'synthetic_runs.json')
    payload = {'config': {'datasets': datasets, 'seeds': seeds, 'suite': suite,
                          'thresholds': thresholds, 'V': V, 'S': S, 'T': T, 'C': C, 'p': p,
                          'cases': cases}, 'environment': environment(), 'records': []}
    for dataset in datasets:
        for seed in seeds:
            X, Y, _, truth, groups = GENERATORS[dataset](V=V, S=S, T=T, seed=seed)
            for case in cases:
                parameters = {'C': C, 'p': p, **case['parameters']}
                record = {'dataset': dataset, 'seed': seed, 'case': case['id'],
                          'method': case['method'], 'parameters': parameters,
                          'true_ncfs': sorted([sorted(u) for u in truth])}
                start = time.perf_counter()
                try:
                    lattice = ConjunctionLattice(range(V), max_order=max(3, parameters.get('max_len', 2)))
                    weights, history = SOLVERS[case['method']](X, Y, groups, lattice, **parameters)
                    elapsed = time.perf_counter() - start
                    evaluations = []
                    for threshold in thresholds:
                        support = selected_set(weights, groups=groups, rel_threshold=threshold)
                        precision, recall, f1 = evaluate_ncf(support, truth)
                        evaluations.append({'threshold': threshold, 'precision': precision,
                                            'recall': recall, 'f1': f1, 'sel_size': len(support),
                                            'selected_ncfs': sorted([sorted(u) for u in support])})
                    record.update(status='ok', wall_clock_s=elapsed, evaluations=evaluations,
                                  history=history, n_iters=len(history.get('obj', [])),
                                  n_outer=len(set(history.get('rounds', []))),
                                  weights={str(s): [{'ncf': sorted(u), 'weight': float(w)}
                                           for u, w in wd.items()] for s, wd in weights.items()})
                except Exception as exc:
                    record.update(status='failed', error=f'{type(exc).__name__}: {exc}',
                                  wall_clock_s=time.perf_counter() - start)
                payload['records'].append(record)
                write_json(out_dir / 'synthetic_runs.json', payload)
                print(f"{dataset} seed={seed} {case['id']}: {record['status']}", flush=True)
    rows, aggregate, tests = collect_summary(payload['records'], thresholds)
    write_csv(out_dir / 'synthetic_metrics.csv', rows)
    write_json(out_dir / 'synthetic_summary.json', {'aggregate': aggregate,
               'holm_family_scope': 'All declared comparisons, metrics and thresholds in this invocation',
               'paired_tests': tests,
               'failed_runs': [r for r in payload['records'] if r['status'] != 'ok']})
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', choices=GENERATORS, default=list(GENERATORS))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(20)))
    parser.add_argument('--suite', choices=['main', 'admm', 'kkt', 'active-set', 'all'], default='all')
    parser.add_argument('--thresholds', nargs='+', type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5])
    parser.add_argument('--V', type=int, default=10)
    parser.add_argument('--S', type=int, default=12)
    parser.add_argument('--T', type=int, default=100)
    parser.add_argument('--C', type=float, default=1.0)
    parser.add_argument('--p', type=float, default=1.5)
    parser.add_argument('--out', default='results/paper/synthetic')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    if args.V < 4 or args.S < 3 or args.T < 2 or args.C <= 0 or not 1 < args.p <= 2:
        parser.error('Require V >= 4, S >= 3, T >= 2, C > 0 and 1 < p <= 2')
    if any(not 0 <= t <= 1 for t in args.thresholds):
        parser.error('Thresholds must be between zero and one')
    args.seeds = list(dict.fromkeys(args.seeds))
    args.datasets = list(dict.fromkeys(args.datasets))
    args.thresholds = list(dict.fromkeys(args.thresholds))
    if args.plan:
        print(json.dumps({'arguments': vars(args), 'cases': cases_for(args.suite)}, indent=2))
        return
    result = run(args.datasets, args.seeds, args.suite, args.out, args.thresholds,
                 V=args.V, S=args.S, T=args.T, C=args.C, p=args.p)
    if any(r['status'] != 'ok' for r in result['records']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
