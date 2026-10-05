from htnl.models.htnl_admm import solve_admm
from htnl.models.htnl_admm_bisection import solve_admm_bisection
from htnl.models.htnl_admm_kkt import solve_admm_kkt
from htnl.models.htnl_original import solve_htnl_original
from htnl.models.htnl_vqf import solve_vqf
from htnl.models.htnl_wgl import solve_wgl
from htnl.models.htnl_wgl_adaptive import solve_wgl_adaptive
from htnl.models.htnl_wgl_continuation import solve_wgl_continuation


SOLVERS = {
    'MM': solve_htnl_original,
    'VQF': solve_vqf,
    'ADMM-FISTA': solve_admm,
    'ADMM-Bisect': solve_admm_bisection,
    'ADMM-KKT': solve_admm_kkt,
    'WGL': solve_wgl,
    'WGL-Cont': solve_wgl_continuation,
    'WGL-Adaptive': solve_wgl_adaptive,
}


def make_case(method, parameters=None, tag=None):
    return {'id': method if tag is None else f'{method}:{tag}',
            'method': method, 'parameters': parameters or {}}


def cases_for(suite):
    continuation = {'lambda_start': 500.0, 'lambda_target': 50.0,
                    'n_lambda_steps': 6, 'max_iter_per_lam': 8}
    main = [make_case('MM'), make_case('VQF'),
            make_case('ADMM-FISTA', {'rho': 10.0}),
            make_case('ADMM-Bisect', {'rho': 1.0}),
            make_case('WGL', {'lambda_reg': 100.0}),
            make_case('WGL-Cont', continuation),
            make_case('WGL-Adaptive', {**continuation,
                                       'adaptive_min': 0.2, 'adaptive_max': 5.0})]
    admm = [make_case(method, {'rho': rho}, f'rho={rho:g}')
            for rho in (1.0, 10.0, 50.0)
            for method in ('ADMM-FISTA', 'ADMM-Bisect')]
    kkt = [make_case('ADMM-Bisect', {'rho': 1.0}, 'kkt-baseline')]
    kkt += [make_case('ADMM-KKT', {'rho': 1.0, 'prune_every': 3,
                                  'prune_rel_thr': threshold}, f'prune={threshold:g}')
            for threshold in (0.1, 0.15, 0.2)]
    kkt += [make_case('ADMM-KKT', {'rho': 1.0, 'prune_every': 3,
                                  'prune_rel_thr': 0.1, 'kkt_subgrad_thr': 0.5},
                     'subgradient=0.5')]
    active_configs = [(2, 5, 2), (3, 5, 2), (3, 10, 2), (4, 5, 2),
                      (4, 10, 2), (5, 5, 2), (5, 10, 2), (3, 10, 3), (4, 15, 3)]
    active = [make_case(method, {'max_outer': outer, 'max_add': add, 'max_len': depth,
                                **({'rho': 1.0} if method == 'ADMM-Bisect' else {})},
                        f'outer={outer},add={add},depth={depth}')
              for outer, add, depth in active_configs
              for method in ('MM', 'VQF', 'ADMM-Bisect')]
    groups = {'main': main, 'admm': admm, 'kkt': kkt, 'active-set': active}
    if suite == 'all':
        return [case for cases in groups.values() for case in cases]
    return groups[suite]
