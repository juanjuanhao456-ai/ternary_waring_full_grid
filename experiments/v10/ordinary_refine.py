"""Development-only weighted moment/ordinary refinement for v9 near-collision misses."""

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


def refine(poly: TernaryHomogeneousPolynomial, candidate) -> tuple[SimpleNamespace, int]:
    rank = candidate.rank
    indices = moment_indices(poly.degree)
    js = np.asarray([j for j, _ in indices], dtype=int)
    ks = np.asarray([k for _, k in indices], dtype=int)
    combinations = np.asarray([multinomial_coefficient(alpha)
                               for alpha in poly.basis], dtype=float)
    target_moments, _ = polynomial_to_moment_vector(poly)
    ordinary_target = np.asarray(poly.ordinary_vector(), dtype=float)
    ordinary_norm = float(np.linalg.norm(ordinary_target))
    ordinary_weights = combinations / ordinary_norm

    def matrix_and_derivatives(theta):
        w, b, c = theta[:rank], theta[rank:2 * rank], theta[2 * rank:]
        powers = (np.power(b[None, :], js[:, None]) *
                  np.power(c[None, :], ks[:, None]))
        db = (js[:, None] * w[None, :] *
              np.power(b[None, :], np.maximum(js[:, None] - 1, 0)) *
              np.power(c[None, :], ks[:, None]))
        dc = (ks[:, None] * w[None, :] *
              np.power(b[None, :], js[:, None]) *
              np.power(c[None, :], np.maximum(ks[:, None] - 1, 0)))
        return powers, np.hstack((powers, db, dc)), w

    def residual(theta):
        powers, _, w = matrix_and_derivatives(theta)
        delta = powers @ w - target_moments
        return np.concatenate((delta, ordinary_weights * delta))

    def jacobian(theta):
        _, jac, _ = matrix_and_derivatives(theta)
        return np.vstack((jac, ordinary_weights[:, None] * jac))

    initial = np.concatenate((candidate.weights, candidate.b, candidate.c))
    fit = least_squares(residual, initial, jac=jacobian,
                        method="trf", x_scale="jac", max_nfev=5000,
                        ftol=1e-14, xtol=1e-14, gtol=1e-14)
    result = SimpleNamespace(rank=rank, weights=fit.x[:rank],
                             b=fit.x[rank:2 * rank], c=fit.x[2 * rank:])
    return result, int(fit.nfev)


def main() -> None:
    rows = []
    for case_id in CASE_IDS:
        source = json.loads((INPUTS / f"{case_id}.json").read_text(encoding="utf-8"))
        poly = TernaryHomogeneousPolynomial.from_ordinary_vector(
            source["degree"], source["ordinary_coefficients"])
        candidates, attempts = extract_adaptive_candidates(
            poly, source["numerical_rank_lower_bound"], extra_ranks=0)
        result = {"case_id": case_id, "extraction_attempts": attempts,
                  "extracted_count": len(candidates), "refinements": []}
        for candidate in candidates:
            try:
                fixed, nfev = refine(poly, candidate)
                grid = _pack_grid(fixed, poly.degree)
                audit = check_success(source, grid)
                result["refinements"].append({"status": "success", "nfev": nfev,
                                              "audit": audit, "grid": grid})
            except Exception as error:
                result["refinements"].append({"status": "rejected",
                                              "exception": str(error)})
        rows.append(result)
        print(f"{case_id}: {len(candidates)} extracted, "
              f"{sum(item['status'] == 'success' for item in result['refinements'])} "
              "independently accepted", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "ordinary_refine.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
