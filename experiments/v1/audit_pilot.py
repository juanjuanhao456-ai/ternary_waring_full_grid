"""Independently audit every saved full-grid pilot decomposition."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ternary_waring.double_vandermonde_sparse.moments import (  # noqa: E402
    moment_indices, polynomial_to_moment_vector,
)
from ternary_waring.multi_index import multinomial_coefficient  # noqa: E402
from ternary_waring.polynomial import TernaryHomogeneousPolynomial  # noqa: E402

RESULTS = ROOT / "results" / "v1_pilot9"
TOLERANCE = 1e-8
N_STARTS = 8


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_success(case: dict, result: dict) -> dict:
    degree = int(case["degree"])
    poly = TernaryHomogeneousPolynomial.from_ordinary_vector(
        degree, case["ordinary_coefficients"])
    terms = result["terms_data"]
    if (not terms or len(terms) != result["terms"] or
            len({(t["p"], t["q"]) for t in terms}) != len(terms)):
        raise ValueError("Wrong or duplicate support")
    if (len(result["b"]) != degree + 1 or len(result["c"]) != degree + 1 or
            any(not (0 <= t["p"] <= degree and 0 <= t["q"] <= degree) or
                t["b"] != result["b"][t["p"]] or
                t["c"] != result["c"][t["q"]] for t in terms)):
        raise ValueError("Saved terms disagree with full-grid node arrays")

    def sum_parts(parts):
        return complex(math.fsum(z.real for z in parts),
                       math.fsum(z.imag for z in parts))

    moments, _ = polynomial_to_moment_vector(poly)
    rebuilt_moments = [sum_parts([
        complex(t["weight"]["real"], t["weight"]["imag"])
        * t["b"] ** j * t["c"] ** k for t in terms])
        for j, k in moment_indices(degree)]
    moment_error = float(np.linalg.norm(np.asarray(rebuilt_moments) - moments))
    rebuilt_ordinary = [sum_parts([
        complex(t["weight"]["real"], t["weight"]["imag"])
        * multinomial_coefficient(alpha)
        * t["b"] ** alpha[1] * t["c"] ** alpha[2] for t in terms])
        for alpha in poly.basis]
    expected = np.asarray(poly.ordinary_vector(), dtype=complex)
    ordinary_error = float(np.linalg.norm(np.asarray(rebuilt_ordinary) - expected)
                           / max(float(np.linalg.norm(expected)), np.finfo(float).eps))
    if not (math.isfinite(moment_error) and moment_error <= TOLERANCE and
            math.isfinite(ordinary_error) and ordinary_error <= TOLERANCE):
        raise ValueError(f"Residual exceeds tolerance: moment={moment_error}, "
                         f"ordinary={ordinary_error}")
    return {"case_id": case["case_id"], "terms": len(terms),
            "moment_residual": moment_error,
            "ordinary_relative_residual": ordinary_error}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    manifest = read_json(ROOT / "data" / "v1" / "manifest.json")
    ids = [case_id for case_id in manifest["pilot_ids"]
           if "_generic_" in case_id]
    if len(ids) != 9:
        raise RuntimeError("Expected nine frozen generic pilot cases")
    verified, verified_starts, failures, missing = [], [], [], []
    for case_id in ids:
        case_path = RESULTS / "cases" / f"{case_id}.json"
        if not case_path.exists():
            missing.append(case_id)
            continue
        case = read_json(ROOT / "data" / "v1" / "inputs" / f"{case_id}.json")
        result = read_json(case_path)
        try:
            if (result["case_id"] != case_id or result["degree"] != case["degree"]
                    or result["group"] != case["group"]
                    or result["planted_terms"] != case["planted_terms"]
                    or result["grid_m"] != case["degree"] + 1
                    or result["grid_n"] != case["degree"] + 1):
                raise ValueError("Case identity or grid mismatch")
            starts = []
            for index in range(N_STARTS):
                path = RESULTS / "starts" / case_id / f"{index:02d}.json"
                if not path.exists():
                    continue
                start = read_json(path)
                if (start["case_id"] != case_id or
                        start["initialization_index"] != index):
                    raise ValueError(f"Start identity mismatch: {index}")
                if start["status"] == "success":
                    if start["success"] is not True:
                        raise ValueError(f"Start success flag mismatch: {index}")
                    verified_starts.append(check_success(case, start))
                elif start["success"] is not False:
                    raise ValueError(f"Start failure flag mismatch: {index}")
                starts.append(start)
            if result["completed_n_starts"] != len(starts):
                raise ValueError("Completed start count mismatch")
            successes = [start for start in starts if start["status"] == "success"]
            if result["status"] in ("success", "partial_success"):
                if result["success"] is not True or not successes:
                    raise ValueError("Case success flag mismatch")
                chosen = [start for start in successes if
                          start["initialization_index"] == result["best_initialization_index"]]
                if len(chosen) != 1 or chosen[0]["terms_data"] != result["terms_data"]:
                    raise ValueError("Chosen decomposition differs from saved start")
                if result["terms"] != min(start["terms"] for start in successes):
                    raise ValueError("Selected start does not have least terms")
                if result["gap_to_planted"] != result["terms"] - case["planted_terms"]:
                    raise ValueError("Wrong gap to planted count")
                verified.append(check_success(case, result))
            elif result["success"] is not False or successes:
                raise ValueError("Failure status inconsistent with saved starts")
            if result["search_complete"] != (
                    len(starts) == N_STARTS or any(start["terms"] == case["numerical_rank_lower_bound"]
                                                  for start in successes)):
                raise ValueError("Search completion flag mismatch")
        except Exception as error:
            failures.append({"case_id": case_id, "error": str(error)})
    report = {
        "cohort": "fresh_generic_pilot9", "planned": len(ids),
        "checked": len(ids) - len(missing), "missing": missing,
        "verified_success_count": len(verified), "verified_successes": verified,
        "verified_start_success_count": len(verified_starts),
        "audit_failures": failures,
        "audit_passed": not failures and (not args.require_complete or not missing),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "audit.json").write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({key: report[key] for key in
                      ("planned", "checked", "missing", "verified_success_count",
                       "verified_start_success_count", "audit_failures", "audit_passed")},
                     ensure_ascii=False))
    if not report["audit_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
