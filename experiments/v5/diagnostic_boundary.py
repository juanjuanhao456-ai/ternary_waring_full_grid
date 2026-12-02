"""Fixed boundary examples outside the frozen v1 generator's support pattern."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "v1"))
sys.path.insert(0, str(ROOT / "experiments" / "v2"))
sys.path.insert(0, str(ROOT / "experiments" / "v3"))

from audit_pilot import check_success  # noqa: E402
from multivariate_seed import extract_joint_candidates  # noqa: E402
from sparse_moment_seed import embed_full_grid, extract_sparse_candidates  # noqa: E402
from ternary_waring.double_vandermonde_sparse.moments import polynomial_to_moment_vector  # noqa: E402
from ternary_waring.polynomial import TernaryHomogeneousPolynomial  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402
from ternary_waring.synthetic import generate_waring_polynomial  # noqa: E402

OUTPUT = ROOT / "results" / "v5_boundary"


def normalize(degree: int, weights: list[float],
              nodes: list[tuple[float, float]]) -> TernaryHomogeneousPolynomial:
    factors = [(1.0, b, c) for b, c in nodes]
    raw = generate_waring_polynomial(degree, weights, factors)
    moments, _ = polynomial_to_moment_vector(raw)
    scaled = (np.asarray(weights) / np.linalg.norm(moments)).tolist()
    return generate_waring_polynomial(degree, scaled, factors)


def solve(name: str, poly: TernaryHomogeneousPolynomial,
          construction_terms: int) -> dict:
    lower_bound, _ = catalecticant_rank_lower_bound(poly, rtol=1e-10)
    began = time.perf_counter()
    axial, axial_attempts = extract_sparse_candidates(poly, lower_bound, extra_ranks=0)
    joint, joint_attempts = ([], [])
    if not axial:
        joint, joint_attempts = extract_joint_candidates(poly, lower_bound,
                                                         extra_ranks=0)
    candidates = sorted(axial + joint, key=lambda row: (row.rank, row.moment_error))
    result = {
        "case_id": name, "degree": poly.degree,
        "construction_terms": construction_terms,
        "numerical_rank_lower_bound": lower_bound,
        "status": "rank_bound_candidate" if candidates else "no_rank_bound_candidate",
        "runtime_seconds": time.perf_counter() - began,
        "axial_attempts": axial_attempts,
        "joint_attempts": joint_attempts,
    }
    if candidates:
        chosen = candidates[0]
        embedded = embed_full_grid(chosen, poly.degree)
        row = {"case_id": name, "degree": poly.degree,
               "ordinary_coefficients": list(poly.ordinary_vector())}
        result.update({"candidate_terms": chosen.rank,
                       "branch": "joint" if chosen.axis == "joint" else "axial",
                       "independent_audit": check_success(row, embedded)})
    else:
        result.update({"candidate_terms": None, "branch": None})
    return result


def main() -> None:
    cases = [
        ("l_shape_d12_r3", normalize(12, [0.9, -0.7, 1.1],
                                    [(0.25, -0.4), (0.25, 0.2), (-0.5, 0.2)]), 3),
        ("cartesian_2x3_d12_r6", normalize(
            12, [1.1, -0.9, 0.8, -0.7, 1.3, 0.6],
            [(b, c) for b in (-0.5, 0.4) for c in (-0.6, 0.05, 0.7)]), 6),
        ("generic_d08_r5", normalize(
            8, [1.0, -0.8, 0.9, -1.1, 0.7],
            [(-0.7, 0.5), (-0.3, -0.4), (0.0, 0.8), (0.35, -0.65), (0.7, 0.15)]), 5),
        ("generic_d12_r7", normalize(
            12, [1.0, -0.8, 0.9, -1.1, 0.7, 1.2, -0.6],
            [(-0.75, 0.45), (-0.52, -0.55), (-0.25, 0.1), (0.05, 0.75),
             (0.27, -0.7), (0.5, 0.32), (0.78, -0.18)]), 7),
        ("pure_y_d12_rank1", TernaryHomogeneousPolynomial(12, {(0, 12, 0): 1.0}), 1),
        ("x_plus_y_d12_rank2", TernaryHomogeneousPolynomial(
            12, {(12, 0, 0): 1.0, (0, 12, 0): 1.0}), 2),
    ]
    results = [solve(*case) for case in cases]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "diagnostic.json").write_text(
        json.dumps(results, ensure_ascii=False, sort_keys=True, indent=2,
                   allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps([{key: row[key] for key in
                       ("case_id", "degree", "construction_terms",
                        "numerical_rank_lower_bound", "status",
                        "candidate_terms", "branch", "runtime_seconds")}
                      for row in results], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
