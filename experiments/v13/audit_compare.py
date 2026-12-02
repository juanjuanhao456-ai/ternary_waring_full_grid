"""Independently recompose and compare both frozen-holdout solver outputs."""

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

INPUTS = ROOT / "data" / "v13" / "inputs"
MANIFEST = ROOT / "data" / "v13" / "manifest.json"
RESULTS = ROOT / "results" / "v13_compare"


def audit_success(source: dict, result: dict) -> dict:
    degree = source["degree"]
    rank_lower = source["numerical_rank_lower_bound"]
    terms_count = result["terms"]
    if (result["case_id"] != source["case_id"] or
            result["degree"] != degree or result["group"] != source["group"] or
            result["status"] != "success" or
            not rank_lower <= terms_count <= degree + 1):
        raise ValueError("Case identity, status or term count mismatch")
    grid = result["grid"]
    if (grid["grid_m"] != degree + 1 or grid["grid_n"] != degree + 1 or
            len(grid["b"]) != degree + 1 or len(grid["c"]) != degree + 1 or
            len(grid["terms_data"]) != terms_count):
        raise ValueError("Full-grid dimensions or support size are wrong")
    if (len({round(float(value), 10) for value in grid["b"]}) != degree + 1 or
            len({round(float(value), 10) for value in grid["c"]}) != degree + 1):
        raise ValueError("Full-grid axis has duplicate nodes")
    factors, weights, support = [], [], set()
    for term in grid["terms_data"]:
        p, q = term["p"], term["q"]
        if (not 0 <= p <= degree or not 0 <= q <= degree or (p, q) in support or
                term["b"] != grid["b"][p] or term["c"] != grid["c"][q]):
            raise ValueError("Saved grid node pairing is inconsistent")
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
        raise ValueError(f"Independent residual exceeds threshold: {moment_error}, {ordinary_error}")
    return {"case_id": source["case_id"], "degree": degree,
            "group": source["group"],
            "construction_terms": source["construction_terms"],
            "numerical_rank_lower_bound": rank_lower, "terms": terms_count,
            "chart": result["chart"], "branch": result["branch"],
            "refinement": result.get("refinement", "not_applicable"),
            "runtime_seconds": result["runtime_seconds"],
            "moment_residual": moment_error,
            "ordinary_relative_residual": ordinary_error}


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows: dict[str, dict[str, dict]] = {}
    audit_failures = []
    for case_id, digest in sorted(manifest["input_sha256"].items()):
        try:
            raw = (INPUTS / f"{case_id}.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Frozen input digest changed")
            source = json.loads(raw)
            rows[case_id] = {}
            for mode in ("baseline", "improved", "free_nodes"):
                result = json.loads((RESULTS / mode / "cases" / f"{case_id}.json").read_text(
                    encoding="utf-8"))
                if result["case_id"] != case_id:
                    raise ValueError(f"Result identity mismatch in {mode}")
                if result["status"] == "success":
                    rows[case_id][mode] = {"status": "success",
                                           "audit": audit_success(source, result)}
                else:
                    rows[case_id][mode] = {"status": result["status"]}
        except Exception as error:
            audit_failures.append({"case_id": case_id, "error": str(error)})
    mode_stats = {}
    for mode in ("baseline", "improved", "free_nodes"):
        verified = [entry[mode]["audit"] for entry in rows.values()
                    if mode in entry and entry[mode]["status"] == "success"]
        by_group: dict[str, Counter] = defaultdict(Counter)
        for row in verified:
            by_group[row["group"]]["construction_count" if
                                   row["terms"] == row["construction_terms"]
                                   else "below_construction" if
                                   row["terms"] < row["construction_terms"]
                                   else "above_construction"] += 1
        mode_stats[mode] = {
            "verified_successes": len(verified),
            "construction_count": sum(row["terms"] == row["construction_terms"]
                                      for row in verified),
            "below_construction_tolerance_approximation": sum(
                row["terms"] < row["construction_terms"] for row in verified),
            "above_construction_count": sum(row["terms"] > row["construction_terms"]
                                            for row in verified),
            "by_group": {key: dict(value) for key, value in by_group.items()},
            "max_moment_residual": max(
                (row["moment_residual"] for row in verified), default=None),
            "max_ordinary_relative_residual": max(
                (row["ordinary_relative_residual"] for row in verified), default=None),
        }
    rescued_over_v10 = [entry["free_nodes"]["audit"] for entry in rows.values()
                        if (entry.get("improved", {}).get("status") != "success" and
                            entry.get("free_nodes", {}).get("status") == "success")]
    regressions_from_v10 = [case_id for case_id, entry in rows.items()
                            if (entry.get("improved", {}).get("status") == "success" and
                                entry.get("free_nodes", {}).get("status") != "success")]
    report = {"planned": manifest["planned"], "baseline": mode_stats["baseline"],
              "improved": mode_stats["improved"],
              "free_nodes": mode_stats["free_nodes"],
              "rescued_over_v10": rescued_over_v10,
              "regressions_from_v10": regressions_from_v10,
              "audit_failures": audit_failures,
              "audit_passed": not audit_failures and
              len(rows) == manifest["planned"]}
    (RESULTS / "audit.json").write_text(
        json.dumps({"report": report, "paired_cases": rows},
                   ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["audit_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


