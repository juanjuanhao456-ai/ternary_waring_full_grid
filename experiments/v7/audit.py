"""Independently recompose all saved v7 decompositions in original variables."""

import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ternary_waring.double_vandermonde_sparse.moments import polynomial_to_moment_vector  # noqa: E402
from ternary_waring.polynomial import TernaryHomogeneousPolynomial  # noqa: E402
from ternary_waring.synthetic import generate_waring_polynomial  # noqa: E402

MANIFEST = ROOT / "data" / "v7" / "manifest.json"
INPUTS = ROOT / "data" / "v7" / "inputs"
RESULTS = ROOT / "results" / "v7_boundary"


def audit_one(source: dict, result: dict) -> dict:
    case_id = source["case_id"]
    if (result["case_id"] != case_id or result["degree"] != source["degree"] or
            result["group"] != source["group"] or result["status"] != "success"):
        raise ValueError("Case identity or status mismatch")
    rank = source["numerical_rank_lower_bound"]
    if result["terms"] != rank or rank != source["construction_terms"]:
        raise ValueError("Term count does not attain the recorded lower bound")
    grid = result["grid"]
    degree = source["degree"]
    if (grid["grid_m"] != degree + 1 or grid["grid_n"] != degree + 1 or
            len(grid["b"]) != degree + 1 or len(grid["c"]) != degree + 1 or
            len(grid["terms_data"]) != rank):
        raise ValueError("Full-grid dimensions are wrong")
    if (len({round(float(value), 10) for value in grid["b"]}) != degree + 1 or
            len({round(float(value), 10) for value in grid["c"]}) != degree + 1):
        raise ValueError("An axis contains repeated full-grid nodes")
    factors = []
    weights = []
    support = set()
    for term in grid["terms_data"]:
        p, q = term["p"], term["q"]
        if (not 0 <= p <= degree or not 0 <= q <= degree or (p, q) in support or
                term["b"] != grid["b"][p] or term["c"] != grid["c"][q]):
            raise ValueError("Grid support or node reference is wrong")
        support.add((p, q))
        b, c = float(term["b"]), float(term["c"])
        if result["chart"] == "identity":
            factors.append((1.0, b, c))
        elif result["chart"] == "dense_xy_z":
            factors.append(((1 + b - c) / 2, (1 - b - c) / 2, c))
        else:
            raise ValueError("Unknown chart")
        if term["weight"]["imag"] != 0:
            raise ValueError("Unexpected complex weight")
        weights.append(float(term["weight"]["real"]))
    if not (np.all(np.isfinite(weights)) and np.all(np.isfinite(factors))):
        raise ValueError("Nonfinite saved decomposition")
    expected = TernaryHomogeneousPolynomial.from_ordinary_vector(
        degree, source["ordinary_coefficients"])
    rebuilt = generate_waring_polynomial(degree, weights, factors)
    expected_moments, _ = polynomial_to_moment_vector(expected)
    rebuilt_moments, _ = polynomial_to_moment_vector(rebuilt)
    moment_error = float(np.linalg.norm(rebuilt_moments - expected_moments))
    expected_ordinary = np.asarray(expected.ordinary_vector(), dtype=float)
    rebuilt_ordinary = np.asarray(rebuilt.ordinary_vector(), dtype=float)
    ordinary_error = float(np.linalg.norm(rebuilt_ordinary - expected_ordinary) /
                           max(np.linalg.norm(expected_ordinary), np.finfo(float).eps))
    if (not math.isfinite(moment_error) or moment_error > 1e-8 or
            not math.isfinite(ordinary_error) or ordinary_error > 1e-8):
        raise ValueError(f"Reconstruction error exceeds tolerance: {moment_error}, {ordinary_error}")
    return {"case_id": case_id, "degree": degree, "group": source["group"],
            "chart": result["chart"], "branch": result["branch"],
            "terms": len(weights), "runtime_seconds": result["runtime_seconds"],
            "moment_residual": moment_error,
            "ordinary_relative_residual": ordinary_error}


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    verified, failures = [], []
    for case_id, digest in sorted(manifest["input_sha256"].items()):
        try:
            raw = (INPUTS / f"{case_id}.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Frozen input digest mismatch")
            source = json.loads(raw)
            result = json.loads((RESULTS / "cases" / f"{case_id}.json").read_text(
                encoding="utf-8"))
            verified.append(audit_one(source, result))
        except Exception as error:
            failures.append({"case_id": case_id, "error": str(error)})
    by_group: dict[str, Counter] = defaultdict(Counter)
    for row in verified:
        by_group[row["group"]][row["chart"]] += 1
    report = {"planned": manifest["planned"], "verified": len(verified),
              "failures": failures, "passed": not failures and
              len(verified) == manifest["planned"],
              "by_group_and_chart": {key: dict(value) for key, value in by_group.items()},
              "max_moment_residual": max((r["moment_residual"] for r in verified), default=None),
              "max_ordinary_relative_residual": max(
                  (r["ordinary_relative_residual"] for r in verified), default=None),
              "median_runtime_seconds": statistics.median(
                  [r["runtime_seconds"] for r in verified]) if verified else None,
              "max_runtime_seconds": max(
                  (r["runtime_seconds"] for r in verified), default=None)}
    (RESULTS / "audit.json").write_text(
        json.dumps({"report": report, "verified_cases": verified},
                   ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
