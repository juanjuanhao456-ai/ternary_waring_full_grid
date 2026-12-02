"""Run the pre-frozen boundary cohort without access to planted parameters."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _part in ("src", "experiments/v1", "experiments/v2", "experiments/v6"):
    sys.path.insert(0, str(ROOT / _part))

from audit_pilot import check_success  # noqa: E402
from diagnostic_adaptive import _pack_grid  # noqa: E402
from sparse_moment_seed import extract_sparse_candidates  # noqa: E402
from adaptive_joint import extract_adaptive_candidates  # noqa: E402
from ternary_waring.double_vandermonde_sparse.moments import polynomial_to_moment_vector  # noqa: E402
from ternary_waring.multi_index import multinomial_coefficient  # noqa: E402
from ternary_waring.polynomial import TernaryHomogeneousPolynomial  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402

INPUTS = ROOT / "data" / "v7" / "inputs"
MANIFEST = ROOT / "data" / "v7" / "manifest.json"
OUTPUT = ROOT / "results" / "v7_boundary"
TOL = 1e-8


def to_dense_chart(poly: TernaryHomogeneousPolynomial) -> TernaryHomogeneousPolynomial:
    """Use x=U+V, y=U-V, z=U+W; the transformation is invertible."""
    contributions: dict[tuple[int, int, int], list[float]] = {}
    for (a, b, c), coefficient in zip(poly.basis, poly.ordinary_vector()):
        if coefficient == 0:
            continue
        for i in range(a + 1):
            for j in range(b + 1):
                for k in range(c + 1):
                    alpha = (poly.degree - i - j - k, i + j, k)
                    value = (float(coefficient) * math.comb(a, i) *
                             math.comb(b, j) * math.comb(c, k) * (-1) ** j)
                    contributions.setdefault(alpha, []).append(value)
    return TernaryHomogeneousPolynomial(
        poly.degree, {alpha: math.fsum(values)
                      for alpha, values in contributions.items()})


def _original_factors(candidate, chart: str) -> list[tuple[float, float, float]]:
    if chart == "identity":
        return [(1.0, float(b), float(c)) for b, c in zip(candidate.b, candidate.c)]
    return [((1 + float(b) - float(c)) / 2,
             (1 - float(b) - float(c)) / 2, float(c))
            for b, c in zip(candidate.b, candidate.c)]


def _original_audit(poly: TernaryHomogeneousPolynomial, candidate, chart: str) -> dict:
    factors = _original_factors(candidate, chart)
    weights = [float(value) for value in candidate.weights]
    rebuilt = np.asarray([
        math.fsum(w * x ** a * y ** b * z ** c
                  for w, (x, y, z) in zip(weights, factors))
        for a, b, c in poly.basis], dtype=float)
    target, _ = polynomial_to_moment_vector(poly)
    moment_error = float(np.linalg.norm(rebuilt - target))
    ordinary_rebuilt = np.asarray([
        multinomial_coefficient(alpha) * value
        for alpha, value in zip(poly.basis, rebuilt)], dtype=float)
    ordinary_target = np.asarray(poly.ordinary_vector(), dtype=float)
    ordinary_error = float(np.linalg.norm(ordinary_rebuilt - ordinary_target) /
                           max(np.linalg.norm(ordinary_target), np.finfo(float).eps))
    if not (math.isfinite(moment_error) and moment_error <= TOL and
            math.isfinite(ordinary_error) and ordinary_error <= TOL):
        raise ValueError(f"Original-coordinate audit failed: {moment_error}, {ordinary_error}")
    return {"moment_residual": moment_error,
            "ordinary_relative_residual": ordinary_error,
            "factors": [list(factor) for factor in factors], "weights": weights}


def _try_branch(poly: TernaryHomogeneousPolynomial, transformed,
                rank: int, chart: str, branch: str, case_id: str) -> tuple[dict | None, dict]:
    if branch == "axial":
        candidates, attempts = extract_sparse_candidates(transformed, rank,
                                                         extra_ranks=0)
    else:
        candidates, attempts = extract_adaptive_candidates(transformed, rank,
                                                            extra_ranks=0)
    summary = {"chart": chart, "branch": branch, "attempts": attempts,
               "accepted_by_extractor": len(candidates)}
    for candidate in sorted(candidates, key=lambda row: row.moment_error):
        try:
            grid = _pack_grid(candidate, poly.degree)
            transformed_row = {"case_id": case_id, "degree": poly.degree,
                               "ordinary_coefficients": list(transformed.ordinary_vector())}
            transformed_audit = check_success(transformed_row, grid)
            original_audit = _original_audit(poly, candidate, chart)
            return {"status": "success", "chart": chart, "branch": branch,
                    "terms": candidate.rank,
                    "basis_degree": getattr(candidate, "basis_degree", None),
                    "transformed_audit": transformed_audit,
                    "original_audit": original_audit,
                    "grid": grid}, summary
        except Exception as error:
            summary.setdefault("audit_rejections", []).append(str(error))
    return None, summary


def solve_case(row: dict) -> dict:
    began = time.perf_counter()
    case_id = row["case_id"]
    poly = TernaryHomogeneousPolynomial.from_ordinary_vector(
        row["degree"], row["ordinary_coefficients"])
    rank, _ = catalecticant_rank_lower_bound(poly, rtol=1e-10)
    if rank != row["numerical_rank_lower_bound"]:
        raise ValueError(f"Numerical rank changed for {case_id}: {rank}")
    tried = []
    for chart in ("identity", "dense_xy_z"):
        transformed = poly if chart == "identity" else to_dense_chart(poly)
        for branch in ("axial", "adaptive_joint"):
            result, attempt = _try_branch(poly, transformed, rank, chart,
                                          branch, case_id)
            tried.append(attempt)
            if result is not None:
                result.update({"case_id": case_id, "degree": poly.degree,
                               "group": row["group"],
                               "construction_terms": row["construction_terms"],
                               "numerical_rank_lower_bound": rank,
                               "runtime_seconds": time.perf_counter() - began,
                               "tried": tried})
                return result
    return {"case_id": case_id, "degree": poly.degree, "group": row["group"],
            "construction_terms": row["construction_terms"],
            "numerical_rank_lower_bound": rank,
            "status": "no_rank_bound_candidate", "terms": None,
            "runtime_seconds": time.perf_counter() - began, "tried": tried}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true",
                        help="Keep completed case files and solve only missing cases")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cases_dir = OUTPUT / "cases"
    cases_dir.mkdir(exist_ok=True)
    summaries = []
    for case_id, digest in sorted(manifest["input_sha256"].items()):
        raw = (INPUTS / f"{case_id}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise RuntimeError(f"Frozen input changed: {case_id}")
        row = json.loads(raw)
        path = cases_dir / f"{case_id}.json"
        if args.resume and path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
        else:
            try:
                result = solve_case(row)
            except Exception as error:
                result = {"case_id": case_id, "degree": row["degree"],
                          "group": row["group"], "status": "exception",
                          "exception_type": type(error).__name__,
                          "exception": str(error)}
            path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                       allow_nan=False) + "\n", encoding="utf-8")
        summaries.append(result)
        print(f"{case_id}: {result['status']} terms={result.get('terms')} "
              f"chart={result.get('chart')} time={result.get('runtime_seconds')}",
              flush=True)
    groups: dict[str, Counter] = defaultdict(Counter)
    degrees: dict[int, Counter] = defaultdict(Counter)
    for result in summaries:
        groups[result["group"]][result["status"]] += 1
        degrees[result["degree"]][result["status"]] += 1
    summary = {
        "cohort": manifest["cohort"], "planned": manifest["planned"],
        "completed": len(summaries),
        "statuses": dict(Counter(result["status"] for result in summaries)),
        "by_group": {group: dict(count) for group, count in groups.items()},
        "by_degree": {str(degree): dict(count) for degree, count in degrees.items()},
        "success_by_chart": dict(Counter(result["chart"] for result in summaries
                                         if result["status"] == "success")),
        "success_by_branch": dict(Counter(result["branch"] for result in summaries
                                          if result["status"] == "success")),
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
