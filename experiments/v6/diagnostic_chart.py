"""Test a fixed invertible chart switch on projective-boundary examples."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _part in ("src", "experiments/v1", "experiments/v2", "experiments/v6"):
    sys.path.insert(0, str(ROOT / _part))

from audit_pilot import check_success  # noqa: E402
from diagnostic_adaptive import _pack_grid  # noqa: E402
from sparse_moment_seed import extract_sparse_candidates  # noqa: E402
from adaptive_joint import extract_adaptive_candidates  # noqa: E402
from ternary_waring.multi_index import multinomial_coefficient  # noqa: E402
from ternary_waring.polynomial import TernaryHomogeneousPolynomial  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402


def to_uv_chart(poly: TernaryHomogeneousPolynomial) -> TernaryHomogeneousPolynomial:
    """Substitute x=U+V, y=U-V, z=W using exact binomial coefficients."""
    contributions: dict[tuple[int, int, int], list[float]] = {}
    for (a, b, c), coefficient in zip(poly.basis, poly.ordinary_vector()):
        if coefficient == 0:
            continue
        for i in range(a + 1):
            for j in range(b + 1):
                alpha = (a + b - i - j, i + j, c)
                value = float(coefficient) * math.comb(a, i) * math.comb(b, j) * (-1) ** j
                contributions.setdefault(alpha, []).append(value)
    return TernaryHomogeneousPolynomial(
        poly.degree, {alpha: math.fsum(values)
                      for alpha, values in contributions.items()})


def original_chart_audit(poly: TernaryHomogeneousPolynomial, candidate) -> dict:
    """Map U+bV+cW back using U=(x+y)/2, V=(x-y)/2, W=z."""
    factors = [((1 + float(b)) / 2, (1 - float(b)) / 2, float(c))
               for b, c in zip(candidate.b, candidate.c)]
    rebuilt = np.asarray([
        multinomial_coefficient(alpha) * math.fsum(
            float(w) * fx ** alpha[0] * fy ** alpha[1] * fz ** alpha[2]
            for w, (fx, fy, fz) in zip(candidate.weights, factors))
        for alpha in poly.basis], dtype=float)
    expected = np.asarray(poly.ordinary_vector(), dtype=float)
    residual = float(np.linalg.norm(rebuilt - expected) /
                     max(np.linalg.norm(expected), np.finfo(float).eps))
    if not math.isfinite(residual) or residual > 1e-8:
        raise ValueError(f"Original-coordinate reconstruction failed: {residual}")
    return {"ordinary_relative_residual": residual,
            "factors": [list(row) for row in factors],
            "weights": [float(value) for value in candidate.weights]}


def main() -> None:
    examples = [
        ("pure_y_d12_rank1", TernaryHomogeneousPolynomial(
            12, {(0, 12, 0): 1.0})),
        ("x_plus_y_d12_rank2", TernaryHomogeneousPolynomial(
            12, {(12, 0, 0): 1.0, (0, 12, 0): 1.0})),
    ]
    rows = []
    for case_id, original in examples:
        transformed = to_uv_chart(original)
        lower_bound, _ = catalecticant_rank_lower_bound(transformed, rtol=1e-10)
        axial, axial_attempts = extract_sparse_candidates(transformed, lower_bound,
                                                          extra_ranks=0)
        joint, joint_attempts = ([], [])
        if not axial:
            joint, joint_attempts = extract_adaptive_candidates(transformed,
                                                                lower_bound)
        candidates = axial + joint
        row = {"case_id": case_id, "chart": "x=U+V, y=U-V, z=W",
               "lower_bound": lower_bound, "axial_attempts": axial_attempts,
               "joint_attempts": joint_attempts, "candidate_count": len(candidates)}
        if candidates:
            chosen = min(candidates, key=lambda item: item.moment_error)
            packed = _pack_grid(chosen, original.degree)
            transformed_case = {"case_id": case_id, "degree": original.degree,
                                "ordinary_coefficients": list(transformed.ordinary_vector())}
            row["transformed_chart_audit"] = check_success(transformed_case, packed)
            row["original_chart_audit"] = original_chart_audit(original, chosen)
        rows.append(row)
    output = ROOT / "results" / "v6_chart"
    output.mkdir(parents=True, exist_ok=True)
    (output / "diagnostic.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps([{key: row.get(key) for key in
                       ("case_id", "lower_bound", "candidate_count",
                        "transformed_chart_audit", "original_chart_audit")}
                      for row in rows], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
