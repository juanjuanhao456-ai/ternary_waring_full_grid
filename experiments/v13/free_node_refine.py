"""Refine nearly Cartesian candidates without imposing shared axis nodes."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

from cartesian_refine import _infer_pairing, refine as refine_shared
from ternary_waring.double_vandermonde_sparse.moments import (
    moment_indices, polynomial_to_moment_vector,
)
from ternary_waring.multi_index import multinomial_coefficient


def refine(poly, candidate, n_b: int, n_c: int):
    """Use the grid only for initialization; fit every term's b and c freely."""
    p, q, _, _, within_b, within_c = _infer_pairing(candidate, n_b, n_c)
    shared, _ = refine_shared(poly, candidate, n_b, n_c)
    rank = candidate.rank
    indices = moment_indices(poly.degree)
    js = np.asarray([j for j, _ in indices], dtype=int)
    ks = np.asarray([k for _, k in indices], dtype=int)
    target, _ = polynomial_to_moment_vector(poly)
    ordinary = np.asarray(poly.ordinary_vector(), dtype=float)
    multipliers = np.asarray([multinomial_coefficient(alpha)
                              for alpha in poly.basis], dtype=float)
    multipliers /= max(float(np.linalg.norm(ordinary)), np.finfo(float).eps)

    def evaluate(theta):
        w, b, c = np.split(theta, 3)
        bp = np.power(b[None, :], js[:, None])
        cp = np.power(c[None, :], ks[:, None])
        columns = bp * cp
        delta = columns @ w - target
        jb = js[:, None] * w[None, :] * np.power(
            b[None, :], np.maximum(js[:, None] - 1, 0)) * cp
        jc = ks[:, None] * w[None, :] * bp * np.power(
            c[None, :], np.maximum(ks[:, None] - 1, 0))
        jac = np.hstack((columns, jb, jc))
        return np.concatenate((delta, multipliers * delta)), np.vstack(
            (jac, multipliers[:, None] * jac))

    def residual(theta):
        return evaluate(theta)[0]

    def jacobian(theta):
        return evaluate(theta)[1]

    means_b = np.asarray([np.mean(candidate.b[p == i]) for i in range(n_b)])
    means_c = np.asarray([np.mean(candidate.c[q == i]) for i in range(n_c)])
    seeds = [np.concatenate((candidate.weights, candidate.b, candidate.c)),
             np.concatenate((shared.weights,
                             shared.b + candidate.b - means_b[p],
                             shared.c + candidate.c - means_c[q]))]
    best = None
    trials = []
    for initial in seeds:
        fit = least_squares(residual, initial, jac=jacobian,
                            method="trf", x_scale="jac", max_nfev=3000,
                            ftol=1e-14, xtol=1e-14, gtol=1e-14)
        score = float(np.linalg.norm(residual(fit.x)))
        trials.append({"nfev": int(fit.nfev), "score": score,
                       "message": str(fit.message)})
        if best is None or score < best[0]:
            best = score, fit.x
        if score <= 1e-9:
            break
    assert best is not None
    _, theta = best
    fixed = SimpleNamespace(rank=rank, weights=theta[:rank],
                            b=theta[rank:2 * rank], c=theta[2 * rank:])
    return fixed, {"shape_initialization": [n_b, n_c],
                   "initial_within_b": within_b,
                   "initial_within_c": within_c, "trials": trials}
