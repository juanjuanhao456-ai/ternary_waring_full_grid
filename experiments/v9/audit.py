"""Independently classify v9 failures and recompose every successful result."""

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ternary_waring.double_vandermonde_sparse.moments import polynomial_to_moment_vector  # noqa: E402
from ternary_waring.polynomial import TernaryHomogeneousPolynomial  # noqa: E402
from ternary_waring.synthetic import generate_waring_polynomial  # noqa: E402

INPUTS = ROOT / "data" / "v9" / "inputs"
MANIFEST = ROOT / "data" / "v9" / "manifest.json"
RESULTS = ROOT / "results" / "v9_extreme"


def audit_success(source: dict, result: dict) -> dict:
    degree = source["degree"]
    rank = source["numerical_rank_lower_bound"]
    if (result["case_id"] != source["case_id"] or
            result["degree"] != degree or result["group"] != source["group"] or
            result["terms"] != rank or result["status"] != "success"):
        raise ValueError("Case identity, status or numerical target mismatch")
    grid = result["grid"]
    if (grid["grid_m"] != degree + 1 or grid["grid_n"] != degree + 1 or
            len(grid["b"]) != degree + 1 or len(grid["c"]) != degree + 1 or
            len(grid["terms_data"]) != rank):
        raise ValueError("Full-grid dimensions or support size are wrong")
    if (len({round(float(value), 10) for value in grid["b"]}) != degree + 1 or
            len({round(float(value), 10) for value in grid["c"]}) != degree + 1):
        raise ValueError("Full-grid axes contain duplicate nodes")
    factors, weights, support = [], [], set()
    for term in grid["terms_data"]:
        p, q = term["p"], term["q"]
        if (not 0 <= p <= degree or not 0 <= q <= degree or (p, q) in support or
                term["b"] != grid["b"][p] or term["c"] != grid["c"][q]):
            raise ValueError("Saved grid pairing is inconsistent")
        support.add((p, q))
        b, c = float(term["b"]), float(term["c"])
        if result["chart"] == "identity":
            factors.append((1.0, b, c))
        elif result["chart"] == "dense_xy_z":
            factors.append(((1 + b - c) / 2, (1 - b - c) / 2, c))
        else:
            raise ValueError("Unknown coordinate chart")
        if term["weight"]["imag"] != 0:
            raise ValueError("Unexpected complex weight")
        weights.append(float(term["weight"]["real"]))
    if not (np.all(np.isfinite(factors)) and np.all(np.isfinite(weights))):
        raise ValueError("Nonfinite saved parameters")
    expected = TernaryHomogeneousPolynomial.from_ordinary_vector(
        degree, source["ordinary_coefficients"])
    rebuilt = generate_waring_polynomial(degree, weights, factors)
    moments_expected, _ = polynomial_to_moment_vector(expected)
    moments_rebuilt, _ = polynomial_to_moment_vector(rebuilt)
    moment_error = float(np.linalg.norm(moments_rebuilt - moments_expected))
    ordinary_expected = np.asarray(expected.ordinary_vector(), dtype=float)
    ordinary_rebuilt = np.asarray(rebuilt.ordinary_vector(), dtype=float)
    ordinary_error = float(np.linalg.norm(ordinary_rebuilt - ordinary_expected) /
                           max(np.linalg.norm(ordinary_expected), np.finfo(float).eps))
    if (not math.isfinite(moment_error) or moment_error > 1e-8 or
            not math.isfinite(ordinary_error) or ordinary_error > 1e-8):
        raise ValueError(f"Residual failed independent audit: {moment_error}, {ordinary_error}")
    return {"case_id": source["case_id"], "degree": degree,
            "group": source["group"], "scale_parameter": source["scale_parameter"],
            "construction_terms": source["construction_terms"],
            "numerical_rank_lower_bound": rank, "terms": rank,
            "chart": result["chart"], "branch": result["branch"],
            "moment_residual": moment_error,
            "ordinary_relative_residual": ordinary_error}


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    verified, non_success, audit_failures = [], [], []
    for case_id, digest in sorted(manifest["input_sha256"].items()):
        try:
            raw = (INPUTS / f"{case_id}.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Frozen input digest changed")
            source = json.loads(raw)
            result = json.loads((RESULTS / "cases" / f"{case_id}.json").read_text(
                encoding="utf-8"))
            if result["status"] == "success":
                verified.append(audit_success(source, result))
            else:
                if result["case_id"] != case_id:
                    raise ValueError("Failed-case identity mismatch")
                attempt_statuses = Counter(
                    attempt["status"] for item in result.get("tried", [])
                    for attempt in item.get("attempts", []))
                non_success.append({"case_id": case_id, "group": source["group"],
                                    "degree": source["degree"],
                                    "scale_parameter": source["scale_parameter"],
                                    "construction_terms": source["construction_terms"],
                                    "numerical_rank_lower_bound":
                                    source["numerical_rank_lower_bound"],
                                    "status": result["status"],
                                    "attempt_statuses": dict(attempt_statuses)})
        except Exception as error:
            audit_failures.append({"case_id": case_id, "error": str(error)})
    by_group: dict[str, Counter] = defaultdict(Counter)
    for row in verified:
        by_group[row["group"]]["exact_count_target" if
                               row["terms"] == row["construction_terms"]
                               else "numerical_count_below_construction"] += 1
    for row in non_success:
        by_group[row["group"]][row["status"]] += 1
    report = {
        "planned": manifest["planned"],
        "verified_successes": len(verified),
        "success_at_construction_count": sum(
            row["terms"] == row["construction_terms"] for row in verified),
        "tolerance_success_below_construction_count": sum(
            row["terms"] < row["construction_terms"] for row in verified),
        "non_success_count": len(non_success),
        "non_successes": non_success,
        "audit_failures": audit_failures,
        "audit_passed": not audit_failures and
        len(verified) + len(non_success) == manifest["planned"],
        "by_group": {key: dict(value) for key, value in by_group.items()},
        "max_moment_residual": max(
            (row["moment_residual"] for row in verified), default=None),
        "max_ordinary_relative_residual": max(
            (row["ordinary_relative_residual"] for row in verified), default=None),
    }
    (RESULTS / "audit.json").write_text(
        json.dumps({"report": report, "verified_cases": verified},
                   ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["audit_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
