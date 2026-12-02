"""Show where the one-axis moment recurrence does and does not apply."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sparse_moment_seed import extract_sparse_candidates  # noqa: E402
from ternary_waring.double_vandermonde_sparse.moments import polynomial_to_moment_vector  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402
from ternary_waring.synthetic import generate_waring_polynomial  # noqa: E402


def case(name: str, nodes: list[tuple[float, float]]) -> dict:
    degree = 12
    weights = [0.9, -0.7, 1.1]
    factors = [(1.0, b, c) for b, c in nodes]
    raw = generate_waring_polynomial(degree, weights, factors)
    moments, _ = polynomial_to_moment_vector(raw)
    weights = (np.asarray(weights) / np.linalg.norm(moments)).tolist()
    poly = generate_waring_polynomial(degree, weights, factors)
    lower_bound, _ = catalecticant_rank_lower_bound(poly, rtol=1e-10)
    candidates, attempts = extract_sparse_candidates(poly, lower_bound)
    return {
        "name": name, "degree": degree, "construction_terms": 3,
        "distinct_b": len({b for b, _ in nodes}),
        "distinct_c": len({c for _, c in nodes}),
        "numerical_rank_lower_bound": lower_bound,
        "candidate_terms": candidates[0].rank if candidates else None,
        "candidate_axis": candidates[0].axis if candidates else None,
        "best_moment_error": candidates[0].moment_error if candidates else None,
        "attempt_statuses": [a["status"] for a in attempts],
    }


def main() -> None:
    rows = [
        case("one_repeated_b", [(0.25, -0.4), (0.25, 0.2), (-0.5, 0.7)]),
        case("l_shape_both_axes_repeat", [(0.25, -0.4), (0.25, 0.2), (-0.5, 0.2)]),
    ]
    print(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
