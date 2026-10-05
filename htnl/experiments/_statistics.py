import math

import numpy as np
from scipy import stats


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
    result = {'paired_ids': keys, 'left_only': sorted(set(left) - set(right)),
              'right_only': sorted(set(right) - set(left)), **summarize(diffs)}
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
    result = [dict(t, correction=correction, family_size=count,
                   p_adjusted=None, rejected=False) for t in tests]
    valid = [i for i, t in enumerate(tests)
             if t.get('p_raw') is not None and math.isfinite(t['p_raw'])]
    previous = 0.0
    for rank, i in enumerate(sorted(valid, key=lambda i: tests[i]['p_raw'])):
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
