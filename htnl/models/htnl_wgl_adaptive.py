import numpy as np
from .ncf import precompute_phi_matrix
from ._core import compute_r_u, active_set_expand, W_array_to_dict, hinge_total_obj, compute_omega
from .htnl_wgl import fista_group_lasso

def solve_wgl_adaptive(X, Y, groups, lattice, C=1.0, p=1.5, lambda_target=50.0, lambda_start=500.0, n_lambda_steps=6, max_outer=2, max_iter_per_lam=8, fista_iters=200, tol=0.001, kkt_threshold=0.01, max_add=5, adaptive_min=0.2, adaptive_max=5.0, direction='high_to_low', verbose=False, eps=1e-08, max_len=2):
    S = len(X)
    history = {'obj': [], 'lam_trajectory': [], 'rounds': [], 'active_size': [], 'adapt_stats': []}
    if n_lambda_steps > 1:
        ratios = np.geomspace(1.0, lambda_target / lambda_start, n_lambda_steps)
        schedule = lambda_start * ratios
    else:
        schedule = np.array([lambda_target])
    if direction == 'low_to_high':
        schedule = schedule[::-1]
    active_set = [frozenset([i]) for i in range(lattice.V)]
    W_dict_final = None
    n_g = len(groups)
    for outer in range(max_outer):
        U = list(active_set)
        Phi = precompute_phi_matrix(X, lattice, U)
        n_u = len(U)
        W = np.zeros((S, n_u))
        anc_of = {j: [i for (i, v) in enumerate(U) if v.issubset(U[j])] for j in range(n_u)}
        desc_of = {i: [j for (j, u) in enumerate(U) if U[i].issubset(u)] for i in range(n_u)}
        alpha = {(i, j): 1.0 / max(len(desc_of[i]), 1) for (i, v) in enumerate(U) for j in desc_of[i]}
        d_v_arr = np.array([2.0 ** len(v) for v in U])
        adapt = np.ones(n_u)
        if direction == 'high_to_low':
            warm_lam = max(lambda_target / 10.0, 1.0)
            c_warm = {}
            for (j, u) in enumerate(U):
                w_u = warm_lam * adapt[j] * sum((d_v_arr[i] * alpha[i, j] for i in anc_of[j]))
                for g_idx in range(n_g):
                    c_warm[u, g_idx] = w_u
            W = fista_group_lasso(Phi, Y, U, c_warm, groups, S, C, W_init=W, max_iter=fista_iters, tol=tol * 0.1)
            (r_u_warm, _) = compute_r_u(W, U, groups, eps=eps)
            for (i, v) in enumerate(U):
                desc = desc_of[i]
                base = sum(((r_u_warm[j] + eps) ** p for j in desc))
                denom = base ** ((p - 1.0) / p) + eps
                for j in desc:
                    alpha[i, j] = (r_u_warm[j] + eps) ** (p - 1.0) / denom
        prev_obj = np.inf
        for (lam_idx, lam_now) in enumerate(schedule):
            for it in range(max_iter_per_lam):
                (r_u, _) = compute_r_u(W, U, groups, eps=eps)
                max_r = float(r_u.max()) if len(r_u) else eps
                if max_r > eps:
                    inv_w = max_r / (r_u + 0.1 * max_r)
                    inv_w = np.clip(inv_w, adaptive_min, adaptive_max)
                    adapt = inv_w
                history['adapt_stats'].append({'min': float(adapt.min()), 'max': float(adapt.max()), 'mean': float(adapt.mean())})
                c_dict = {}
                for (j, u) in enumerate(U):
                    w_u = lam_now * adapt[j] * sum((d_v_arr[i] * alpha[i, j] for i in anc_of[j]))
                    for g_idx in range(n_g):
                        c_dict[u, g_idx] = w_u
                W = fista_group_lasso(Phi, Y, U, c_dict, groups, S, C, W_init=W, max_iter=fista_iters, tol=tol * 0.1)
                (r_u, _) = compute_r_u(W, U, groups, eps=eps)
                for (i, v) in enumerate(U):
                    desc = desc_of[i]
                    base = sum(((r_u[j] + eps) ** p for j in desc))
                    denom = base ** ((p - 1.0) / p) + eps
                    for j in desc:
                        alpha[i, j] = (r_u[j] + eps) ** (p - 1.0) / denom
                obj = hinge_total_obj(W, Phi, Y, C) + lam_now * compute_omega(W, U, groups, p)
                history['obj'].append(obj)
                history['lam_trajectory'].append(lam_now)
                history['rounds'].append(outer)
                history['active_size'].append(n_u)
                if abs(prev_obj - obj) < tol * (abs(prev_obj) + 1e-08):
                    break
                prev_obj = obj
        if outer < max_outer - 1:
            new_v = active_set_expand(W, X, Y, Phi, U, lattice, groups, C, threshold=kkt_threshold, max_add=max_add, max_len=max_len)
            if not new_v:
                W_dict_final = W_array_to_dict(W, U, S)
                break
            active_set = U + new_v
        W_dict_final = W_array_to_dict(W, U, S)
    return (W_dict_final, history)
