"""Check joint extraction on shared-coordinate and low-degree examples."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from multivariate_seed import extract_joint_candidates  # noqa: E402
from ternary_waring.double_vandermonde_sparse.moments import polynomial_to_moment_vector  # noqa: E402
from ternary_waring.polynomial import TernaryHomogeneousPolynomial  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402
from ternary_waring.synthetic import generate_waring_polynomial  # noqa: E402


def main() -> None:
    nodes = [(0.25, -0.4), (0.25, 0.2), (-0.5, 0.2)]
    weights = [0.9, -0.7, 1.1]
    factors = [(1.0, b, c) for b, c in nodes]
    raw = generate_waring_polynomial(12, weights, factors)
    moments, _ = polynomial_to_moment_vector(raw)
    poly = generate_waring_polynomial(
        12, (np.asarray(weights) / np.linalg.norm(moments)).tolist(), factors)
    cases = [("l_shape_d12_r3", poly)]
    for degree, rank in ((4, 3), (6, 4)):
        case_id = f"fresh_d{degree:02d}_r{rank}_generic_i00"
        row = json.loads((ROOT / "data" / "v1" / "inputs" / f"{case_id}.json")
                         .read_text(encoding="utf-8"))
        cases.append((case_id, TernaryHomogeneousPolynomial.from_ordinary_vector(
            degree, row["ordinary_coefficients"])))
    result = []
    for name, poly in cases:
        bound, _ = catalecticant_rank_lower_bound(poly, rtol=1e-10)
        candidates, attempts = extract_joint_candidates(poly, bound)
        result.append({
            "name": name, "lower_bound": bound,
            "candidate_terms": candidates[0].rank if candidates else None,
            "moment_error": candidates[0].moment_error if candidates else None,
            "ordinary_error": candidates[0].ordinary_relative_error if candidates else None,
            "attempt_statuses": [a["status"] for a in attempts],
        })
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
