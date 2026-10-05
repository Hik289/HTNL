"""Synthetic multi-task data for the HTNL experiment driver."""
from __future__ import annotations

import numpy as np

from htnl.models.ncf import ConjunctionLattice

SyntheticData = tuple[
    dict[int, list[np.ndarray]],
    dict[int, np.ndarray],
    dict[int, dict[frozenset[int], float]],
    set[frozenset[int]],
    list[list[int]],
]


def _balanced_groups(S: int, n_groups: int = 3) -> list[list[int]]:
    n_groups = max(1, min(n_groups, S))
    splits = np.array_split(np.arange(S), n_groups)
    return [split.astype(int).tolist() for split in splits if len(split)]


def _true_ncfs(V: int) -> list[frozenset[int]]:
    singletons = [frozenset([i]) for i in range(min(V, 3))]
    pairs = []
    if V >= 2:
        pairs.append(frozenset([0, 1]))
    if V >= 4:
        pairs.append(frozenset([2, 3]))
    return singletons + pairs


def generate_synthetic(
    V: int = 10,
    S: int = 12,
    T: int = 100,
    seed: int = 0,
    n_messages: int = 8,
) -> SyntheticData:
    """Generate binary bag-of-message tasks with sparse conjunctive signals.

    The return shape matches the four HTNL solvers:
      X: dict {task: list of T binary matrices, each (n_messages, V)}
      Y: dict {task: ndarray(T,) with labels in {-1, +1}}
      W_true: per-task weights for the planted NCFs
      U_true: set of planted NCFs
      groups: list of task-index lists
    """
    if V < 1:
        raise ValueError("V must be positive")
    if S < 1:
        raise ValueError("S must be positive")
    if T < 1:
        raise ValueError("T must be positive")

    rng = np.random.default_rng(seed)
    groups = _balanced_groups(S)
    U_true_list = _true_ncfs(V)
    U_true = set(U_true_list)

    W_true: dict[int, dict[frozenset[int], float]] = {}
    for s in range(S):
        sign = 1.0 if s % 2 == 0 else -1.0
        scale = 1.0 + 0.15 * rng.normal()
        W_true[s] = {}
        for j, u in enumerate(U_true_list):
            base = 0.9 if len(u) == 1 else 1.3
            W_true[s][u] = sign * scale * base / (j + 1)

    X: dict[int, list[np.ndarray]] = {}
    Y: dict[int, np.ndarray] = {}
    for s in range(S):
        task_X = []
        labels = np.empty(T, dtype=np.int32)
        bias = -0.15 if s % 2 == 0 else 0.15
        for t in range(T):
            density = rng.uniform(0.18, 0.42)
            bag = rng.binomial(1, density, size=(n_messages, V)).astype(np.int32)
            score = bias
            for u, w in W_true[s].items():
                score += w * ConjunctionLattice.phi(bag, u) / max(n_messages, 1)
            score += rng.normal(0.0, 0.35)
            labels[t] = 1 if score >= 0.0 else -1
            task_X.append(bag)
        X[s] = task_X
        Y[s] = labels

    return X, Y, W_true, U_true, groups


def generate_synthetic_paper(V=10, S=12, T=100, n_groups=3, p=1.5, seed=42, n_msg=5):
    rng = np.random.default_rng(seed)
    prims = list(range(V))
    sz = S // n_groups
    groups = [list(range(g * sz, (g + 1) * sz)) for g in range(n_groups)]
    if groups[-1][-1] != S - 1:
        groups[-1].extend(range(groups[-1][-1] + 1, S))
    n_l1 = max(2, V // 4)
    level1_idx = rng.choice(V, n_l1, replace=False)
    U_true = set((frozenset([i]) for i in level1_idx))
    level2 = []
    for v in list(U_true):
        if rng.random() < 0.45:
            cands = [x for x in prims if x not in v]
            j = rng.choice(cands)
            level2.append(frozenset(list(v) + [int(j)]))
    U_true.update(level2)
    for v in level2:
        if rng.random() < 0.3:
            cands = [x for x in prims if x not in v]
            j = rng.choice(cands)
            U_true.add(frozenset(list(v) + [int(j)]))
    W_true = {}
    group_mean = {}
    for g_idx in range(n_groups):
        group_mean[g_idx] = {u: rng.normal(0, 0.4) for u in U_true}
    for s in range(S):
        g_idx = next((i for (i, g) in enumerate(groups) if s in g))
        W_true[s] = {u: group_mean[g_idx][u] + rng.normal(0, 0.05) for u in U_true}
    X = {}
    raw_scores = {}
    noise_p = 0.18
    for s in range(S):
        msgs_s = []
        scores_s = []
        for t in range(T):
            msg = (rng.random((n_msg, V)) < noise_p).astype(int)
            for u in U_true:
                k = min(n_msg, max(1, rng.poisson(1.5)))
                idxs = rng.choice(n_msg, k, replace=False)
                for idx in idxs:
                    for feat in u:
                        msg[idx, feat] = 1
            msgs_s.append(msg)
            score = 0.0
            for u in U_true:
                cnt = float(np.prod(msg[:, list(u)], axis=1).sum())
                score += W_true[s][u] * cnt
            scores_s.append(score)
        X[s] = msgs_s
        raw_scores[s] = np.array(scores_s)
    Y = {}
    for s in range(S):
        scores = raw_scores[s]
        thresh = float(np.median(scores))
        labels = np.where(scores + rng.normal(0, 0.0001, size=scores.shape) > thresh, 1, -1)
        if abs(labels.sum()) > 0.95 * T:
            order = np.argsort(scores)
            labels = np.full(T, -1, dtype=int)
            labels[order[T // 2:]] = 1
        Y[s] = labels.astype(int)
    return (X, Y, W_true, U_true, groups)


def generate_synthetic_v2(V=10, S=12, T=100, n_groups=3, p=1.5, seed=42, n_msg=5, min_signal=0.2, group_mean_std=0.4, per_task_noise=0.05, noise_p=0.18, n_l1=None):
    rng = np.random.default_rng(seed)
    prims = list(range(V))
    sz = S // n_groups
    groups = [list(range(g * sz, (g + 1) * sz)) for g in range(n_groups)]
    if groups[-1][-1] != S - 1:
        groups[-1].extend(range(groups[-1][-1] + 1, S))
    if n_l1 is None:
        n_l1 = max(2, V // 4)
    level1_idx = rng.choice(V, n_l1, replace=False)
    U_true = set((frozenset([i]) for i in level1_idx))
    level2 = []
    for v in list(U_true):
        if rng.random() < 0.45:
            cands = [x for x in prims if x not in v]
            j = rng.choice(cands)
            level2.append(frozenset(list(v) + [int(j)]))
    U_true.update(level2)
    for v in level2:
        if rng.random() < 0.3:
            cands = [x for x in prims if x not in v]
            j = rng.choice(cands)
            U_true.add(frozenset(list(v) + [int(j)]))
    W_true = {}
    group_mean = {}
    for g_idx in range(n_groups):
        gmean_g = {}
        for u in U_true:
            raw = rng.normal(0, group_mean_std)
            if abs(raw) < min_signal:
                if raw == 0:
                    sign = 1 if rng.random() < 0.5 else -1
                else:
                    sign = 1 if raw > 0 else -1
                gmean_g[u] = sign * min_signal
            else:
                gmean_g[u] = float(raw)
        group_mean[g_idx] = gmean_g
    for s in range(S):
        g_idx = next((i for (i, g) in enumerate(groups) if s in g))
        W_true[s] = {u: group_mean[g_idx][u] + rng.normal(0, per_task_noise) for u in U_true}
    X = {}
    raw_scores = {}
    for s in range(S):
        msgs_s = []
        scores_s = []
        for t in range(T):
            msg = (rng.random((n_msg, V)) < noise_p).astype(int)
            for u in U_true:
                k = min(n_msg, max(1, rng.poisson(1.5)))
                idxs = rng.choice(n_msg, k, replace=False)
                for idx in idxs:
                    for feat in u:
                        msg[idx, feat] = 1
            msgs_s.append(msg)
            score = 0.0
            for u in U_true:
                cnt = float(np.prod(msg[:, list(u)], axis=1).sum())
                score += W_true[s][u] * cnt
            scores_s.append(score)
        X[s] = msgs_s
        raw_scores[s] = np.array(scores_s)
    Y = {}
    for s in range(S):
        scores = raw_scores[s]
        thresh = float(np.median(scores))
        labels = np.where(scores + rng.normal(0, 0.0001, size=scores.shape) > thresh, 1, -1)
        if abs(labels.sum()) > 0.95 * T:
            order = np.argsort(scores)
            labels = np.full(T, -1, dtype=int)
            labels[order[T // 2:]] = 1
        Y[s] = labels.astype(int)
    return (X, Y, W_true, U_true, groups)
