import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

from htnl.data.real_data_loader import COUNTRIES, DATA_ROOT, load_country, load_flu
from htnl.experiments._output import environment, file_hash, write_csv, write_json
from htnl.experiments._statistics import adjust_tests, jaccard, paired_test, summarize
from htnl.models.htnl_real_fast import (
    predict_scores_fast,
    selected_set_fast,
    solve_admm_bisect_fast,
    solve_original_fast,
    solve_vqf_fast,
    solve_wgl_cont_fast,
)


ALL_DATASETS = list(COUNTRIES) + ['flu']
REPLICATION_DATASETS = ['flu', 'uruguay', 'venezuela', 'paraguay', 'colombia', 'argentina']
SOLVERS = {'MM': solve_original_fast, 'VQF': solve_vqf_fast,
           'ADMM-Bisect': solve_admm_bisect_fast, 'WGL': solve_wgl_cont_fast}
MAIN_METHODS = ['LogReg', 'MM', 'VQF', 'ADMM-Bisect', 'WGL-default', 'WGL-lambda1']


def load_dataset(name, data_root=None):
    root = DATA_ROOT if data_root is None else data_root
    return load_flu(root=root) if name == 'flu' else load_country(name, root=root)


def real_cases(suite):
    main = [
        {'id': 'LogReg', 'method': 'LogReg', 'parameters': {}},
        {'id': 'MM', 'method': 'MM', 'parameters': {'max_inner': 12}},
        {'id': 'VQF', 'method': 'VQF', 'parameters': {'max_inner': 12}},
        {'id': 'ADMM-Bisect', 'method': 'ADMM-Bisect', 'parameters': {'rho': 1.0, 'max_iter': 25}},
        {'id': 'WGL-default', 'method': 'WGL', 'parameters': {
            'lambda_start': 500.0, 'lambda_target': 50.0, 'n_lambda_steps': 4, 'max_iter_per_lam': 6}},
        {'id': 'WGL-lambda1', 'method': 'WGL', 'parameters': {
            'lambda_start': 1.0, 'lambda_target': 1.0, 'n_lambda_steps': 1, 'max_iter_per_lam': 6}},
    ]
    rho = [{'id': f'ADMM-Bisect:rho={value:g}', 'method': 'ADMM-Bisect',
            'parameters': {'rho': value, 'max_iter': 25}}
           for value in (0.1, 0.5, 1.0, 2.0)]
    wgl = [{'id': f'WGL:lambda={start:g}-{end:g}', 'method': 'WGL',
            'parameters': {'lambda_start': start, 'lambda_target': end,
                           'n_lambda_steps': 1 if start == end else 4, 'max_iter_per_lam': 6}}
           for start, end in ((500, 50), (50, 5), (5, 0.5), (1, 1), (0.5, 0.5), (0.1, 0.1), (0.05, 0.05))]
    groups = {'main': main, 'rho': rho, 'wgl': wgl}
    return [c for values in groups.values() for c in values] if suite == 'all' else groups[suite]


def predictive_metrics(y_train, scores_train, y_test, scores_test):
    precision, recall, thresholds = precision_recall_curve(y_train == 1, scores_train)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[int(np.argmax(f1))]) if len(thresholds) else 0.0
    return {'auc': float(roc_auc_score(y_test, scores_test)),
            'pr_auc': float(average_precision_score(y_test == 1, scores_test)),
            'f1_default': float(f1_score(y_test == 1, scores_test >= 0, zero_division=0)),
            'f1_train_threshold': float(f1_score(y_test == 1, scores_test >= threshold, zero_division=0)),
            'threshold_from_training': threshold}


def run_case(case, data, seed, C=1.0, p=1.5):
    X_tr, y_tr, X_te, y_te = (data[k] for k in ('X_tr', 'Y_tr', 'X_te', 'Y_te'))
    record = {'dataset': data['name'], 'seed': seed, 'case': case['id'], 'method': case['method'],
              'n_train': len(y_tr), 'n_test': len(y_te), 'n_features': X_tr.shape[1],
              'positive_rate': float(np.mean(y_tr == 1)), 'sampling': 'none'}
    start = time.perf_counter()
    if case['method'] == 'LogReg':
        parameters = {'C': C, 'class_weight': 'balanced', 'max_iter': 1000,
                      'solver': 'lbfgs', 'random_state': seed}
        model = LogisticRegression(**parameters)
        model.fit(X_tr, y_tr)
        elapsed = time.perf_counter() - start
        train_scores, test_scores = model.decision_function(X_tr), model.decision_function(X_te)
        record.update(parameters=parameters, n_iters=int(model.n_iter_.sum()), n_outer=None,
                      coefficients=model.coef_.tolist(), intercept=model.intercept_.tolist())
    else:
        parameters = {'C': C, 'p': p, 'class_weight': 'balanced',
                      'max_outer': 2, 'max_add': 5, **case['parameters']}
        weights, support, history = SOLVERS[case['method']](X_tr, y_tr, X_tr.shape[1], **parameters)
        elapsed = time.perf_counter() - start
        train_scores = predict_scores_fast(X_tr, weights, support)
        test_scores = predict_scores_fast(X_te, weights, support)
        selected20 = selected_set_fast(weights, support, rel_threshold=0.2)
        selected40 = selected_set_fast(weights, support, rel_threshold=0.4)
        record.update(parameters=parameters, history=history, n_iters=len(history.get('obj', [])),
                      n_outer=len(set(history.get('rounds', []))),
                      weights=[{'ncf': sorted(u), 'weight': float(w)} for u, w in zip(support, weights)],
                      sel_size_rel020=len(selected20), sel_size_rel040=len(selected40),
                      selected_ncfs_rel020=sorted([sorted(u) for u in selected20]),
                      selected_ncfs_rel040=sorted([sorted(u) for u in selected40]))
    record.update(predictive_metrics(y_tr, train_scores, y_te, test_scores))
    record.update(status='ok', wall_clock_s=elapsed)
    return record


def collect_summary(records):
    groups = defaultdict(list)
    by_run = {}
    for rec in records:
        if rec['status'] == 'ok':
            groups[(rec['dataset'], rec['case'])].append(rec)
            by_run[(rec['dataset'], rec['seed'], rec['case'])] = rec
    aggregate = []
    for (dataset, case), values in sorted(groups.items()):
        item = {'dataset': dataset, 'case': case}
        for metric in ('auc', 'pr_auc', 'wall_clock_s', 'sel_size_rel040', 'n_iters', 'n_outer'):
            item[metric] = summarize([r[metric] for r in values if r.get(metric) is not None])
        aggregate.append(item)
    comparisons = {}
    for subset, datasets in [('eleven', ALL_DATASETS), ('six', REPLICATION_DATASETS)]:
        tests = []
        for method in ('MM', 'ADMM-Bisect', 'WGL-default', 'WGL-lambda1'):
            paired_values = {}
            for dataset in datasets:
                left = {r['seed']: r['auc'] for r in groups.get((dataset, method), [])}
                right = {r['seed']: r['auc'] for r in groups.get((dataset, 'LogReg'), [])}
                paired_seeds = sorted(set(left) & set(right))
                if paired_seeds:
                    paired_values[dataset] = (float(np.mean([left[s] for s in paired_seeds])),
                                              float(np.mean([right[s] for s in paired_seeds])))
            tests.append({'left': method, 'right': 'LogReg', 'unit': 'dataset',
                          'expected_datasets': datasets,
                          'missing_datasets': [d for d in datasets if d not in paired_values],
                          **paired_test({d: v[0] for d, v in paired_values.items()},
                                        {d: v[1] for d, v in paired_values.items()})})
        comparisons[subset] = adjust_tests(tests, 'bonferroni', family_size=4)
    agreement = []
    for dataset, seed in sorted({(r['dataset'], r['seed']) for r in records}):
        for left in MAIN_METHODS[1:]:
            for right in MAIN_METHODS[1:]:
                a, b = by_run.get((dataset, seed, left)), by_run.get((dataset, seed, right))
                if a and b:
                    agreement.append({'dataset': dataset, 'seed': seed, 'left': left, 'right': right,
                                      'jaccard': jaccard(a['selected_ncfs_rel040'], b['selected_ncfs_rel040'])})
    return {'aggregate': aggregate, 'paired_tests': comparisons, 'selection_agreement': agreement,
            'failed_runs': [r for r in records if r['status'] != 'ok']}


def run(datasets, seeds, out_dir, data_root=None, suite='main', C=1.0, p=1.5):
    out_dir = Path(out_dir)
    if (out_dir / 'real_runs.json').exists():
        raise FileExistsError(out_dir / 'real_runs.json')
    root = Path(DATA_ROOT if data_root is None else data_root).expanduser().resolve()
    paths = {name: root / f'{name}_data.mat' for name in datasets}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Data files missing under {root}: {missing}')
    cases = real_cases(suite)
    payload = {'config': {'datasets': datasets, 'seeds': seeds, 'suite': suite,
                          'C': C, 'p': p, 'cases': cases, 'sampling': 'none'},
               'environment': environment(), 'data_sha256': {k: file_hash(v) for k, v in paths.items()},
               'records': []}
    for dataset in datasets:
        data = load_dataset(dataset, data_root=str(root))
        for split in ('tr', 'te'):
            X, y = data[f'X_{split}'], data[f'Y_{split}']
            if X.ndim != 2 or len(X) != len(y) or set(np.unique(y)) != {-1, 1}:
                raise ValueError(f'Invalid binary train/test arrays: {dataset} {split}')
            if not np.isfinite(X).all():
                raise ValueError(f'Nonfinite features: {dataset} {split}')
        if data['X_tr'].shape[1] != data['X_te'].shape[1]:
            raise ValueError(f'Train/test feature dimensions differ: {dataset}')
        for seed in seeds:
            for case in cases:
                try:
                    rec = run_case(case, data, seed, C=C, p=p)
                except Exception as exc:
                    rec = {'dataset': dataset, 'seed': seed, 'case': case['id'], 'method': case['method'],
                           'parameters': case['parameters'], 'status': 'failed',
                           'error': f'{type(exc).__name__}: {exc}'}
                payload['records'].append(rec)
                write_json(out_dir / 'real_runs.json', payload)
                print(f"{dataset} seed={seed} {case['id']}: {rec['status']}", flush=True)
    summary = collect_summary(payload['records'])
    write_json(out_dir / 'real_summary.json', summary)
    keys = ('dataset', 'seed', 'case', 'status', 'auc', 'pr_auc', 'positive_rate', 'n_train',
            'n_test', 'sel_size_rel020', 'sel_size_rel040', 'wall_clock_s', 'n_iters', 'n_outer', 'error')
    write_csv(out_dir / 'real_metrics.csv', [{k: r.get(k) for k in keys} for r in payload['records']])
    write_csv(out_dir / 'selection_agreement.csv', summary['selection_agreement'])
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=None)
    parser.add_argument('--datasets', nargs='+', choices=ALL_DATASETS, default=None)
    parser.add_argument('--subset', choices=['eleven', 'six'], default='eleven')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--suite', choices=['main', 'rho', 'wgl', 'all'], default='main')
    parser.add_argument('--C', type=float, default=1.0)
    parser.add_argument('--p', type=float, default=1.5)
    parser.add_argument('--out', default='results/paper/real')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    if args.C <= 0 or not 1 < args.p <= 2:
        parser.error('Require C > 0 and 1 < p <= 2')
    datasets = args.datasets or (ALL_DATASETS if args.subset == 'eleven' else REPLICATION_DATASETS)
    datasets = list(dict.fromkeys(datasets))
    seeds = list(dict.fromkeys(args.seeds))
    if args.plan:
        print(json.dumps({'arguments': vars(args), 'datasets': datasets, 'cases': real_cases(args.suite)}, indent=2))
        return
    result = run(datasets, seeds, args.out, data_root=args.data, suite=args.suite, C=args.C, p=args.p)
    if any(r['status'] != 'ok' for r in result['records']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
