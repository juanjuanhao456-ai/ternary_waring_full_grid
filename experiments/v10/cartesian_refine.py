"""Development-only shared-node refinement for inferred Cartesian support."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
for _part in ("src", "experiments/v1", "experiments/v2", "experiments/v6"):
    sys.path.insert(0, str(ROOT / _part))

from audit_pilot import check_success  # noqa: E402
from adaptive_joint import extract_adaptive_candidates  # noqa: E402
from diagnostic_adaptive import _pack_grid  # noqa: E402
from ternary_waring.double_vandermonde_sparse.moments import (  # noqa: E402
    moment_indices, polynomial_to_moment_vector,
)
from ternary_waring.multi_index import multinomial_coefficient  # noqa: E402
from ternary_waring.polynomial import TernaryHomogeneousPolynomial  # noqa: E402

INPUTS = ROOT / "data" / "v9" / "inputs"
OUTPUT = ROOT / "results" / "v10_dev"
CASE_IDS = (
    "extreme_d08_tiny_gap_2x3_i02",
    "extreme_d08_tiny_gap_3x2_i02",
    "extreme_d12_tiny_gap_2x3_i02",
    "extreme_d12_tiny_gap_3x2_i02",
)


def _infer_pairing(candidate, n_b: int, n_c: int):
    rank = candidate.rank
    if n_b * n_c != rank:
        raise ValueError("Grid shape does not match rank")
    p = np.empty(rank, dtype=int)
    q = np.empty(rank, dtype=int)
    p[np.argsort(candidate.b)] = np.repeat(np.arange(n_b), n_c)
    q[np.argsort(candidate.c)] = np.repeat(np.arange(n_c), n_b)
    if len(set(zip(p, q))) != rank:
        raise ValueError("Inferred Cartesian grid has a missing or duplicate cell")
    b = np.asarray([np.mean(candidate.b[p == i]) for i in range(n_b)])
    c = np.asarray([np.mean(candidate.c[q == i]) for i in range(n_c)])
    within_b = float(np.max(np.abs(candidate.b - b[p])))
    within_c = float(np.max(np.abs(candidate.c - c[q])))
    separation_b = float(np.min(np.diff(np.sort(b))))
    separation_c = float(np.min(np.diff(np.sort(c))))
    if (within_b > max(1e-6, 0.1 * separation_b) or
            within_c > max(1e-6, 0.1 * separation_c)):
        raise ValueError("Recovered nodes do not show a shared Cartesian pattern")
    return p, q, b, c, within_b, within_c


def refine(poly: TernaryHomogeneousPolynomial, candidate, n_b: int, n_c: int):
    p, q, initial_b, initial_c, within_b, within_c = _infer_pairing(
        candidate, n_b, n_c)
    rank = candidate.rank
    indices = moment_indices(poly.degree)
    js = np.asarray([j for j, _ in indices], dtype=int)
    ks = np.asarray([k for _, k in indices], dtype=int)
    combinations = np.asarray([multinomial_coefficient(alpha)
                               for alpha in poly.basis], dtype=float)
    target_moments, _ = polynomial_to_moment_vector(poly)
    ordinary_target = np.asarray(poly.ordinary_vector(), dtype=float)
    ordinary_weights = combinations / float(np.linalg.norm(ordinary_target))

    def matrix_and_jac(theta):
        w = theta[:rank]
        b = theta[rank:rank + n_b][p]
        c = theta[rank + n_b:][q]
        powers = (np.power(b[None, :], js[:, None]) *
                  np.power(c[None, :], ks[:, None]))
        db = (js[:, None] * w[None, :] *
              np.power(b[None, :], np.maximum(js[:, None] - 1, 0)) *
              np.power(c[None, :], ks[:, None]))
        dc = (ks[:, None] * w[None, :] *
              np.power(b[None, :], js[:, None]) *
              np.power(c[None, :], np.maximum(ks[:, None] - 1, 0)))
        jac = np.zeros((len(indices), rank + n_b + n_c))
        jac[:, :rank] = powers
        for index in range(rank):
            jac[:, rank + p[index]] += db[:, index]
            jac[:, rank + n_b + q[index]] += dc[:, index]
        return powers, jac, w

    def residual(theta):
        powers, _, w = matrix_and_jac(theta)
        delta = powers @ w - target_moments
        return np.concatenate((delta, ordinary_weights * delta))

    def jacobian(theta):
        _, jac, _ = matrix_and_jac(theta)
        return np.vstack((jac, ordinary_weights[:, None] * jac))

    initial = np.concatenate((candidate.weights, initial_b, initial_c))
    fit = least_squares(residual, initial, jac=jacobian,
                        method="trf", x_scale="jac", max_nfev=5000,
                        ftol=1e-14, xtol=1e-14, gtol=1e-14)
    fixed = SimpleNamespace(rank=rank, weights=fit.x[:rank],
                            b=fit.x[rank:rank + n_b][p],
                            c=fit.x[rank + n_b:][q])
    return fixed, {"nfev": int(fit.nfev), "shape": [n_b, n_c],
                   "initial_within_b": within_b, "initial_within_c": within_c}


def main() -> None:
    rows = []
    for case_id in CASE_IDS:
        source = json.loads((INPUTS / f"{case_id}.json").read_text(encoding="utf-8"))
        poly = TernaryHomogeneousPolynomial.from_ordinary_vector(
            source["degree"], source["ordinary_coefficients"])
        candidates, _ = extract_adaptive_candidates(poly, 6, extra_ranks=0)
        result = {"case_id": case_id, "candidates": len(candidates), "trials": []}
        for candidate in candidates:
            for shape in ((2, 3), (3, 2)):
                try:
                    fixed, diagnostics = refine(poly, candidate, *shape)
                    audit = check_success(source, _pack_grid(fixed, poly.degree))
                    result["trials"].append({"status": "success", **diagnostics,
                                             "audit": audit})
                except Exception as error:
                    result["trials"].append({"status": "rejected", "shape": list(shape),
                                             "exception": str(error)})
        rows.append(result)
        print(f"{case_id}: "
              f"{sum(x['status'] == 'success' for x in result['trials'])} "
              "independently accepted grid refinements", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "cartesian_refine.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
