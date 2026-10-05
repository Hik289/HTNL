import numpy as np
from .htnl_admm_bisection import _exact_prox_fv
from .ncf import precompute_phi_matrix, group_of_task
from ._core import w_update_weighted_ridge, active_set_expand, W_array_to_dict, hinge_total_obj, compute_omega, huber_hinge_loss

def _kkt_subgrad_norm_for_u(W, Phi, Y, U_idx, C, delta=0.5):
    grad = np.zeros(W.shape[0])
    for s in range(W.shape[0]):
        Ps = Phi[s]
        margin = 1.0 - Y[s] * (Ps @ W[s])
        (_, deriv) = huber_hinge_loss(margin, delta)
        grad[s] = -C * float(np.dot(Ps[:, U_idx], Y[s] * deriv))
    return float(np.linalg.norm(grad))

def solve_admm_kkt(X, Y, groups, lattice, C=1.0, p=1.5, rho=1.0, max_outer=2, max_iter=50, tol=0.001, kkt_threshold=0.01, max_add=5, prune_every=5, prune_rel_thr=0.02, kkt_subgrad_thr=None, verbose=False, lam=1.0, max_len=2):
    S = len(X)
    history = {'obj': [], 'primal_res': [], 'dual_res': [], 'rounds': [], 'active_size': [], 'pruned_per_iter': []}
    active_set = [frozenset([i]) for i in range(lattice.V)]
    W_dict_final = None
    g_of_s = group_of_task(groups, S)
    n_g = len(groups)
    for outer in range(max_outer):
        U = list(active_set)
        Phi = precompute_phi_matrix(X, lattice, U)
        n_u = len(U)
        is_anc = np.zeros((n_u, n_u), dtype=bool)
        for (i, v) in enumerate(U):
            for (j, u) in enumerate(U):
                if v.issubset(u):
                    is_anc[i, j] = True
        ancestors_of = {j: [i for i in range(n_u) if is_anc[i, j]] for j in range(n_u)}
        descendants_of = {i: [j for j in range(n_u) if is_anc[i, j]] for i in range(n_u)}
        active_cols = set(range(n_u))
        W = np.zeros((S, n_u))
        Z = {}
        Dual = {}
        for (i, v) in enumerate(U):
            for j in descendants_of[i]:
                for (g_idx, g) in enumerate(groups):
                    Z[i, j, g_idx] = np.zeros(len(g))
                    Dual[i, j, g_idx] = np.zeros(len(g))
        prev_obj = np.inf
        for it in range(max_iter):
            c_dict = {}
            extra_lin = np.zeros((S, n_u))
            for (j, u) in enumerate(U):
                if j not in active_cols:
                    continue
                anc = ancestors_of[j]
                for (g_idx, g) in enumerate(groups):
                    c_dict[u, g_idx] = 0.5 * rho * len(anc)
                    M = np.zeros(len(g))
                    for i in anc:
                        M += Z[i, j, g_idx] - Dual[i, j, g_idx]
                    for (pos, s) in enumerate(g):
                        extra_lin[s, j] = rho * M[pos]
            U_active = [U[j] for j in sorted(active_cols)]
            cols_idx = sorted(active_cols)
            Phi_sub = {s: Phi[s][:, cols_idx] for s in Phi}
            W_sub_init = W[:, cols_idx].copy()
            extra_lin_sub = extra_lin[:, cols_idx]
            c_dict_sub = {(u, g): c_dict.get((u, g), 0.5 * rho) for u in U_active for g in range(n_g)}
            W_sub = w_update_weighted_ridge(Phi_sub, Y, U_active, c_dict_sub, groups, S, C, W_init=W_sub_init, max_iter=40, extra_linear=extra_lin_sub)
            W[:, cols_idx] = W_sub
            inactive = [j for j in range(n_u) if j not in active_cols]
            if inactive:
                W[:, inactive] = 0.0
            Z_old = {k: z.copy() for (k, z) in Z.items()}
            primal_sq = 0.0
            for (i, v) in enumerate(U):
                if i not in active_cols:
                    continue
                d_v = lam * 2.0 ** len(v)
                desc = [j for j in descendants_of[i] if j in active_cols]
                if not desc:
                    continue
                Q_v = {}
                for j in desc:
                    for (g_idx, g) in enumerate(groups):
                        Q_v[j, g_idx] = W[g, j] + Dual[i, j, g_idx]
                Z_v_new = _exact_prox_fv(Q_v, desc, n_g, d_v, rho, p)
                for j in desc:
                    for (g_idx, g) in enumerate(groups):
                        Z[i, j, g_idx] = Z_v_new[j, g_idx]
                        diff = W[g, j] - Z[i, j, g_idx]
                        primal_sq += float(diff @ diff)
            for ((i, j, g_idx), zold) in Z_old.items():
                if i in active_cols and j in active_cols:
                    g = groups[g_idx]
                    Dual[i, j, g_idx] += W[g, j] - Z[i, j, g_idx]
            primal_res = float(np.sqrt(primal_sq))
            dual_sq = 0.0
            for (k, zold) in Z_old.items():
                d = Z[k] - zold
                dual_sq += float(d @ d)
            dual_res = rho * float(np.sqrt(dual_sq))
            obj = hinge_total_obj(W, Phi, Y, C) + lam * compute_omega(W, U, groups, p)
            history['obj'].append(obj)
            history['primal_res'].append(primal_res)
            history['dual_res'].append(dual_res)
            history['rounds'].append(outer)
            history['active_size'].append(len(active_cols))
            n_pruned = 0
            if (it + 1) % prune_every == 0 and len(active_cols) > 1:
                block_norms = {}
                for j in active_cols:
                    for (g_idx, g) in enumerate(groups):
                        block_norms[j, g_idx] = float(np.linalg.norm(W[g, j]))
                r_u = {j: sum((block_norms[j, g_idx] for g_idx in range(n_g))) for j in active_cols}
                max_r = max(r_u.values()) if r_u else 0.0
                to_drop = []
                for j in list(active_cols):
                    max_block_for_j = max((block_norms[j, g_idx] for g_idx in range(n_g)))
                    is_tiny = max_block_for_j < prune_rel_thr * max_r and r_u[j] < prune_rel_thr * max_r
                    is_kkt_ok = False
                    if kkt_subgrad_thr is not None:
                        sg = _kkt_subgrad_norm_for_u(W, Phi, Y, j, C)
                        if sg < kkt_subgrad_thr and r_u[j] < 0.1 * max_r:
                            is_kkt_ok = True
                    if is_tiny or is_kkt_ok:
                        to_drop.append(j)
                if len(to_drop) >= len(active_cols):
                    keep = max(active_cols, key=lambda j: r_u[j])
                    to_drop = [j for j in to_drop if j != keep]
                for j in to_drop:
                    active_cols.discard(j)
                    W[:, j] = 0.0
                    for i in ancestors_of[j]:
                        for g_idx in range(n_g):
                            if (i, j, g_idx) in Z:
                                Z[i, j, g_idx] = np.zeros_like(Z[i, j, g_idx])
                                Dual[i, j, g_idx] = np.zeros_like(Dual[i, j, g_idx])
                n_pruned = len(to_drop)
            history['pruned_per_iter'].append(n_pruned)
            if verbose and n_pruned > 0:
                print(f'[ADMM-KKT] it{it}: pruned {n_pruned} cols, |active|={len(active_cols)}')
            if primal_res < tol and dual_res < tol:
                break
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
