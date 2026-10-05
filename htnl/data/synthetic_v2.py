import numpy as np
from itertools import combinations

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
