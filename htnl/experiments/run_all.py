"""Run all 4 methods on synthetic seeds, print P/R/F1 table, save plots."""
import argparse
import csv
import hashlib
import math
import platform
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from scipy import stats

import os
import sys
import time
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from htnl.data.synthetic import generate_synthetic, generate_synthetic_paper, generate_synthetic_v2
from htnl.models.ncf import ConjunctionLattice
from htnl.models.htnl_original import solve_htnl_original
from htnl.models.htnl_vqf import solve_vqf
from htnl.models.htnl_admm import solve_admm, solve_admm_bisection, solve_admm_kkt
from htnl.models.htnl_wgl import solve_wgl, solve_wgl_continuation, solve_wgl_adaptive

METHODS = {
    'HTNL-Original': solve_htnl_original,
    'HTNL-VQF':      solve_vqf,
    'HTNL-ADMM':     solve_admm,
    'HTNL-WGL':      solve_wgl,
}


def evaluate_ncf(selected_U, true_U):
    inter = selected_U & true_U
    tp = len(inter)
    p = tp / max(len(selected_U), 1)
    r = tp / max(len(true_U), 1)
    f1 = (2 * p * r / max(p + r, 1e-9)) if (p + r) > 0 else 0.0
    return p, r, f1


def selected_set(W_dict, groups=None, threshold=None, rel_threshold=0.05):
    """Select NCFs based on the per-NCF group-norm sum r_u, the quantity the
    bi-space regularizer acts on. An NCF u is 'selected' iff r_u exceeds
    rel_threshold * max_u r_u (or an absolute floor `threshold`).
    """
    # collect NCFs and per-task weights
    all_us = sorted({u for wd in W_dict.values() for u in wd},
                    key=lambda u: (len(u), sorted(u)))
    if groups is None:
        # fall back to absolute threshold across all weights
        sel = set()
        thr = threshold if threshold is not None else 1e-3
        for s, wd in W_dict.items():
            for u, w in wd.items():
                if abs(w) > thr:
                    sel.add(u)
        return sel
    r_u = {}
    for u in all_us:
        r = 0.0
        for g in groups:
            r += float(np.sqrt(sum(W_dict[s].get(u, 0.0) ** 2 for s in g)))
        r_u[u] = r
    if not r_u:
        return set()
    max_r = max(r_u.values())
    abs_floor = 1e-3 if threshold is None else threshold
    cutoff = max(rel_threshold * max_r, abs_floor)
    return {u for u, r in r_u.items() if r > cutoff}


def run(n_seeds=5, V=10, S=12, T=100, C=1.0, p=1.5, save_dir=None, verbose=False):
    save_dir = save_dir or os.path.join(ROOT, 'results')
    os.makedirs(save_dir, exist_ok=True)
    results = {m: {'P': [], 'R': [], 'F1': [], 'time': [], 'obj_hist': [], 'sel_size': []}
               for m in METHODS}

    for seed in range(n_seeds):
        X, Y, W_true, U_true, groups = generate_synthetic(V=V, S=S, T=T, seed=seed)
        lattice = ConjunctionLattice(range(V), max_order=3)
        if verbose:
            print(f"\n=== seed {seed} | |U*|={len(U_true)} ===")
            print(f"   U_true = {sorted(map(sorted, U_true))}")
            pos_frac = np.mean([np.mean(Y[s] == 1) for s in range(S)])
            print(f"   label balance (avg fraction +1): {pos_frac:.2f}")

        for name, solver in METHODS.items():
            t0 = time.time()
            try:
                W_dict, history = solver(X, Y, groups, lattice, C=C, p=p)
            except Exception as exc:
                print(f"!! {name} on seed {seed} failed: {exc}")
                raise
            elapsed = time.time() - t0
            sel = selected_set(W_dict, groups=groups, rel_threshold=0.20)
            P, R, F = evaluate_ncf(sel, U_true)
            results[name]['P'].append(P)
            results[name]['R'].append(R)
            results[name]['F1'].append(F)
            results[name]['time'].append(elapsed)
            results[name]['obj_hist'].append(history.get('obj', []))
            results[name]['sel_size'].append(len(sel))
            if verbose:
                print(f"   {name:<14} P={P:.3f} R={R:.3f} F1={F:.3f} "
                      f"|sel|={len(sel)} t={elapsed:.1f}s")

    # ---- Print summary table ----
    print(f"\n{'Method':<16} {'Precision':>14} {'Recall':>14} {'F1':>14} "
          f"{'|U_sel|':>10} {'Time(s)':>10}")
    print('-' * 86)
    for m, res in results.items():
        print(f"{m:<16} "
              f"{np.mean(res['P']):.3f}±{np.std(res['P']):.3f}  "
              f"{np.mean(res['R']):.3f}±{np.std(res['R']):.3f}  "
              f"{np.mean(res['F1']):.3f}±{np.std(res['F1']):.3f}  "
              f"{np.mean(res['sel_size']):>9.1f} "
              f"{np.mean(res['time']):>9.1f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']
    styles = ['-', '--', '-', ':']
    for (m, res), color, style in zip(results.items(), colors, styles):
        if not (res['obj_hist'] and len(res['obj_hist'][0])):
            continue
        hist = np.asarray(res['obj_hist'][0], dtype=float)
        hist = np.maximum(hist, 1e-6)
        running_min = np.minimum.accumulate(hist)
        ax.semilogy(running_min, label=m, color=color, linewidth=2.0,
                    linestyle=style)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Objective value (log scale)')
    ax.set_title('Convergence (best-so-far): HTNL Original vs. Three New Optimizers\n'
                 '(seed 0; each method tracks its own objective form)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_png = os.path.join(save_dir, 'convergence.png')
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"\nSaved {out_png}")

    out_json = os.path.join(save_dir, 'ncf_selection.json')
    summary = {}
    for m, res in results.items():
        summary[m] = {
            'P_mean': float(np.mean(res['P'])), 'P_std': float(np.std(res['P'])),
            'R_mean': float(np.mean(res['R'])), 'R_std': float(np.std(res['R'])),
            'F1_mean': float(np.mean(res['F1'])), 'F1_std': float(np.std(res['F1'])),
            'sel_size_mean': float(np.mean(res['sel_size'])),
            'time_mean': float(np.mean(res['time'])),
        }
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_json}")
    return results


def json_value(value):
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and (not math.isfinite(value)):
        return None
    if isinstance(value, dict):
        return {str(k): json_value(v) for (k, v) in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(json_value(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys((k for row in rows for k in row)))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(json_value(rows))


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda : stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def environment():
    return {'python': sys.version, 'platform': platform.platform(), 'packages': {name: version(name) for name in ['numpy', 'scipy', 'scikit-learn', 'matplotlib']}}


def summarize(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    n = len(finite)
    result = {'n': n, 'n_missing': len(values) - n}
    if not n:
        return {**result, 'mean': None, 'std': None, 'ci95': None}
    mean = float(finite.mean())
    if n == 1:
        return {**result, 'mean': mean, 'std': None, 'ci95': None}
    std = float(finite.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * std / np.sqrt(n))
    return {**result, 'mean': mean, 'std': std, 'ci95': [mean - half, mean + half]}


def paired_test(left, right):
    keys = sorted(set(left) & set(right))
    keys = [k for k in keys if np.isfinite(left[k]) and np.isfinite(right[k])]
    diffs = np.array([left[k] - right[k] for k in keys], dtype=float)
    result = {'paired_ids': keys, 'left_only': sorted(set(left) - set(right)), 'right_only': sorted(set(right) - set(left)), **summarize(diffs)}
    if len(diffs) < 2:
        return {**result, 't': None, 'p_raw': None}
    if np.all(diffs == 0):
        return {**result, 't': 0.0, 'p_raw': 1.0}
    if np.all(diffs == diffs[0]):
        return {**result, 't': None, 'p_raw': 0.0}
    test = stats.ttest_1samp(diffs, 0.0)
    return {**result, 't': float(test.statistic), 'p_raw': float(test.pvalue)}


def adjust_tests(tests, correction, family_size=None, alpha=0.05):
    if correction not in {'holm', 'bonferroni'}:
        raise ValueError(correction)
    count = len(tests) if family_size is None else family_size
    if count < len(tests):
        raise ValueError('family_size is smaller than the declared test family')
    result = [dict(t, correction=correction, family_size=count, p_adjusted=None, rejected=False) for t in tests]
    valid = [i for (i, t) in enumerate(tests) if t.get('p_raw') is not None and math.isfinite(t['p_raw'])]
    previous = 0.0
    for (rank, i) in enumerate(sorted(valid, key=lambda i: tests[i]['p_raw'])):
        multiplier = count - rank if correction == 'holm' else count
        value = min(1.0, tests[i]['p_raw'] * multiplier)
        if correction == 'holm':
            value = max(previous, value)
        previous = value
        result[i]['p_adjusted'] = value
        result[i]['rejected'] = value <= alpha
    return result


def jaccard(left, right):
    left = {tuple(u) for u in left}
    right = {tuple(u) for u in right}
    union = left | right
    return len(left & right) / len(union) if union else 1.0


SOLVERS = {'MM': solve_htnl_original, 'VQF': solve_vqf, 'ADMM-FISTA': solve_admm, 'ADMM-Bisect': solve_admm_bisection, 'ADMM-KKT': solve_admm_kkt, 'WGL': solve_wgl, 'WGL-Cont': solve_wgl_continuation, 'WGL-Adaptive': solve_wgl_adaptive}


def make_case(method, parameters=None, tag=None):
    return {'id': method if tag is None else f'{method}:{tag}', 'method': method, 'parameters': parameters or {}}


def cases_for(suite):
    continuation = {'lambda_start': 500.0, 'lambda_target': 50.0, 'n_lambda_steps': 6, 'max_iter_per_lam': 8}
    main = [make_case('MM'), make_case('VQF'), make_case('ADMM-FISTA', {'rho': 10.0}), make_case('ADMM-Bisect', {'rho': 1.0}), make_case('WGL', {'lambda_reg': 100.0}), make_case('WGL-Cont', continuation), make_case('WGL-Adaptive', {**continuation, 'adaptive_min': 0.2, 'adaptive_max': 5.0})]
    admm = [make_case(method, {'rho': rho}, f'rho={rho:g}') for rho in (1.0, 10.0, 50.0) for method in ('ADMM-FISTA', 'ADMM-Bisect')]
    kkt = [make_case('ADMM-Bisect', {'rho': 1.0}, 'kkt-baseline')]
    kkt += [make_case('ADMM-KKT', {'rho': 1.0, 'prune_every': 3, 'prune_rel_thr': threshold}, f'prune={threshold:g}') for threshold in (0.1, 0.15, 0.2)]
    kkt += [make_case('ADMM-KKT', {'rho': 1.0, 'prune_every': 3, 'prune_rel_thr': 0.1, 'kkt_subgrad_thr': 0.5}, 'subgradient=0.5')]
    active_configs = [(2, 5, 2), (3, 5, 2), (3, 10, 2), (4, 5, 2), (4, 10, 2), (5, 5, 2), (5, 10, 2), (3, 10, 3), (4, 15, 3)]
    active = [make_case(method, {'max_outer': outer, 'max_add': add, 'max_len': depth, **({'rho': 1.0} if method == 'ADMM-Bisect' else {})}, f'outer={outer},add={add},depth={depth}') for (outer, add, depth) in active_configs for method in ('MM', 'VQF', 'ADMM-Bisect')]
    groups = {'main': main, 'admm': admm, 'kkt': kkt, 'active-set': active}
    if suite == 'all':
        return [case for cases in groups.values() for case in cases]
    return groups[suite]


GENERATORS = {'dataset1': generate_synthetic_paper, 'dataset2': generate_synthetic_v2}


def select_synthetic_support(weights, groups, rel_threshold):
    ncfs = {u for task in weights.values() for u in task}
    magnitudes = {u: sum((float(np.sqrt(sum((weights[s].get(u, 0.0) ** 2 for s in group)))) for group in groups)) for u in ncfs}
    cutoff = max(0.001, rel_threshold * max(magnitudes.values(), default=0.0))
    return {u for (u, value) in magnitudes.items() if value > cutoff}


def evaluate_synthetic_support(selected, truth):
    tp = len(selected & truth)
    (precision, recall) = (tp / max(len(selected), 1), tp / max(len(truth), 1))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return (precision, recall, f1)


def collect_synthetic_summary(records, thresholds):
    groups = defaultdict(list)
    rows = []
    for rec in records:
        if rec['status'] != 'ok':
            continue
        for evaluation in rec['evaluations']:
            row = {key: rec[key] for key in ('dataset', 'case', 'method', 'seed', 'wall_clock_s')}
            row.update({k: v for (k, v) in evaluation.items() if k != 'selected_ncfs'})
            rows.append(row)
            groups[rec['dataset'], rec['case'], evaluation['threshold']].append(row)
    aggregate = []
    for ((dataset, case, threshold), group) in sorted(groups.items()):
        item = {'dataset': dataset, 'case': case, 'threshold': threshold}
        for metric in ('precision', 'recall', 'f1', 'sel_size', 'wall_clock_s'):
            item[metric] = summarize([r[metric] for r in group])
        aggregate.append(item)
    cases = {r['case']: r for r in records}
    pairs = set()
    for (case, rec) in cases.items():
        if case != 'MM' and 'MM' in cases:
            pairs.add((case, 'MM'))
        if rec['method'] == 'ADMM-Bisect':
            for (other, base) in cases.items():
                if base['method'] == 'ADMM-FISTA' and base['parameters'] == rec['parameters']:
                    pairs.add((case, other))
        if rec['method'] == 'ADMM-KKT' and 'ADMM-Bisect:kkt-baseline' in cases:
            pairs.add((case, 'ADMM-Bisect:kkt-baseline'))
        if rec['method'] == 'WGL-Adaptive' and 'WGL-Cont' in cases:
            pairs.add((case, 'WGL-Cont'))
    tests = []
    for dataset in sorted({r['dataset'] for r in records}):
        for (left, right) in sorted(pairs):
            for threshold in thresholds:
                for metric in ('precision', 'recall', 'f1', 'sel_size'):
                    a = {str(r['seed']): r[metric] for r in groups.get((dataset, left, threshold), [])}
                    b = {str(r['seed']): r[metric] for r in groups.get((dataset, right, threshold), [])}
                    tests.append({'dataset': dataset, 'left': left, 'right': right, 'threshold': threshold, 'metric': metric, **paired_test(a, b)})
    return (rows, aggregate, adjust_tests(tests, 'holm'))


def run_synthetic(datasets, seeds, suite, out_dir, thresholds, V=10, S=12, T=100, C=1.0, p=1.5):
    cases = cases_for(suite)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'synthetic_runs.json').exists():
        raise FileExistsError(out_dir / 'synthetic_runs.json')
    payload = {'config': {'datasets': datasets, 'seeds': seeds, 'suite': suite, 'thresholds': thresholds, 'V': V, 'S': S, 'T': T, 'C': C, 'p': p, 'cases': cases}, 'environment': environment(), 'records': []}
    for dataset in datasets:
        for seed in seeds:
            (X, Y, _, truth, groups) = GENERATORS[dataset](V=V, S=S, T=T, seed=seed)
            for case in cases:
                parameters = {'C': C, 'p': p, **case['parameters']}
                record = {'dataset': dataset, 'seed': seed, 'case': case['id'], 'method': case['method'], 'parameters': parameters, 'true_ncfs': sorted([sorted(u) for u in truth])}
                start = time.perf_counter()
                try:
                    lattice = ConjunctionLattice(range(V), max_order=max(3, parameters.get('max_len', 2)))
                    (weights, history) = SOLVERS[case['method']](X, Y, groups, lattice, **parameters)
                    elapsed = time.perf_counter() - start
                    evaluations = []
                    for threshold in thresholds:
                        support = select_synthetic_support(weights, groups=groups, rel_threshold=threshold)
                        (precision, recall, f1) = evaluate_synthetic_support(support, truth)
                        evaluations.append({'threshold': threshold, 'precision': precision, 'recall': recall, 'f1': f1, 'sel_size': len(support), 'selected_ncfs': sorted([sorted(u) for u in support])})
                    record.update(status='ok', wall_clock_s=elapsed, evaluations=evaluations, history=history, n_iters=len(history.get('obj', [])), n_outer=len(set(history.get('rounds', []))), weights={str(s): [{'ncf': sorted(u), 'weight': float(w)} for (u, w) in wd.items()] for (s, wd) in weights.items()})
                except Exception as exc:
                    record.update(status='failed', error=f'{type(exc).__name__}: {exc}', wall_clock_s=time.perf_counter() - start)
                payload['records'].append(record)
                write_json(out_dir / 'synthetic_runs.json', payload)
                print(f"{dataset} seed={seed} {case['id']}: {record['status']}", flush=True)
    (rows, aggregate, tests) = collect_synthetic_summary(payload['records'], thresholds)
    write_csv(out_dir / 'synthetic_metrics.csv', rows)
    write_json(out_dir / 'synthetic_summary.json', {'aggregate': aggregate, 'holm_family_scope': 'All declared comparisons, metrics and thresholds in this invocation', 'paired_tests': tests, 'failed_runs': [r for r in payload['records'] if r['status'] != 'ok']})
    return payload


def main_synthetic(argv=None):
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
    args = parser.parse_args(argv)
    if args.V < 4 or args.S < 3 or args.T < 2 or (args.C <= 0) or (not 1 < args.p <= 2):
        parser.error('Require V >= 4, S >= 3, T >= 2, C > 0 and 1 < p <= 2')
    if any((not 0 <= t <= 1 for t in args.thresholds)):
        parser.error('Thresholds must be between zero and one')
    args.seeds = list(dict.fromkeys(args.seeds))
    args.datasets = list(dict.fromkeys(args.datasets))
    args.thresholds = list(dict.fromkeys(args.thresholds))
    if args.plan:
        print(json.dumps({'arguments': vars(args), 'cases': cases_for(args.suite)}, indent=2))
        return
    result = run_synthetic(args.datasets, args.seeds, args.suite, args.out, args.thresholds, V=args.V, S=args.S, T=args.T, C=args.C, p=args.p)
    if any((r['status'] != 'ok' for r in result['records'])):
        raise SystemExit(1)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--paper' in argv:
        argv.remove('--paper')
        return main_synthetic(argv)
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--V', type=int, default=10)
    parser.add_argument('--S', type=int, default=12)
    parser.add_argument('--T', type=int, default=100)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--paper', action='store_true')
    args = parser.parse_args(argv)
    return run(n_seeds=args.seeds, V=args.V, S=args.S, T=args.T, verbose=args.verbose)


if __name__ == '__main__':
    main()
