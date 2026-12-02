"""Evaluate one-axis then joint-moment sparse candidates on frozen inputs."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "v1"))
sys.path.insert(0, str(ROOT / "experiments" / "v2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_pilot import check_success  # noqa: E402
from multivariate_seed import extract_joint_candidates  # noqa: E402
from run_pilot import pilot_ids, source_digest  # noqa: E402
from sparse_moment_seed import embed_full_grid, extract_sparse_candidates  # noqa: E402
from ternary_waring.polynomial import TernaryHomogeneousPolynomial  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402

DATA = ROOT / "data" / "v1"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def selected_ids(cohort: str) -> list[str]:
    manifest = read_json(DATA / "manifest.json")
    if manifest["source_sha256"] != source_digest():
        raise RuntimeError("Frozen baseline source changed")
    ids = (pilot_ids(manifest) if cohort == "generic9" else
           manifest["pilot_ids"] if cohort == "pilot27" else
           manifest["case_ids"])
    if len(ids) != {"generic9": 9, "pilot27": 27, "full360": 360}[cohort]:
        raise RuntimeError("Unexpected frozen cohort size")
    for case_id in ids:
        path = DATA / "inputs" / f"{case_id}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["input_sha256"][case_id]:
            raise RuntimeError(f"Frozen input changed: {case_id}")
    return ids


def solve_one(case_id: str, results_dir: Path) -> dict:
    row = read_json(DATA / "inputs" / f"{case_id}.json")
    poly = TernaryHomogeneousPolynomial.from_ordinary_vector(
        row["degree"], row["ordinary_coefficients"])
    bound, _ = catalecticant_rank_lower_bound(poly, rtol=1e-10, atol=0.0)
    if bound != row["numerical_rank_lower_bound"]:
        raise RuntimeError(f"Rank lower bound changed: {case_id}")
    began = time.perf_counter()
    axial, axial_attempts = extract_sparse_candidates(poly, bound)
    joint, joint_attempts = ([], [])
    if not axial or axial[0].rank > bound:
        joint, joint_attempts = extract_joint_candidates(poly, bound)
    candidates = sorted(axial + joint,
                        key=lambda candidate: (candidate.rank,
                                               candidate.moment_error))
    result = {
        "case_id": case_id, "degree": row["degree"], "group": row["group"],
        "planted_terms_for_evaluation_only": row["planted_terms"],
        "rank_lower_bound_from_input": bound,
        "status": "success" if candidates else "no_sparse_candidate",
        "success": bool(candidates),
        "runtime_seconds": time.perf_counter() - began,
        "axial_attempts": axial_attempts, "joint_attempts": joint_attempts,
        "method": "axial_then_joint_known_moment_sparse_support",
    }
    if candidates:
        chosen = candidates[0]
        result.update(embed_full_grid(chosen, row["degree"]))
        result.update({
            "selected_branch": "joint" if chosen.axis == "joint" else "axial",
            "axis": chosen.axis, "recurrence": chosen.recurrence,
            "moment_residual": chosen.moment_error,
            "ordinary_relative_residual": chosen.ordinary_relative_error,
            "refined": chosen.refined, "nfev": chosen.nfev,
            "gap_to_planted": chosen.rank - row["planted_terms"],
        })
        result["independent_audit"] = check_success(row, result)
    else:
        result["terms"] = None
        result["gap_to_planted"] = None
    write_json(results_dir / "cases" / f"{case_id}.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("generic9", "pilot27", "full360"),
                        default="pilot27")
    parser.add_argument("--case-id")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    ids = selected_ids(args.cohort)
    if args.case_id:
        if args.case_id not in ids:
            parser.error("case-id is not in the selected frozen cohort")
        ids = [args.case_id]
    results_dir = ROOT / "results" / f"v3_joint_{args.cohort}"
    print(f"joint sparse pilot: {len(ids)} cases", flush=True)
    if args.prepare_only:
        return
    config = {
        "cohort": args.cohort,
        "method": "axial_then_joint_known_moment_sparse_support",
        "residual_tolerance": 1e-8,
        "extra_ranks": 2,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "joint_solver_sha256": hashlib.sha256(
            (Path(__file__).parent / "multivariate_seed.py").read_bytes()).hexdigest(),
        "axial_solver_sha256": hashlib.sha256(
            (ROOT / "experiments" / "v2" / "sparse_moment_seed.py").read_bytes()).hexdigest(),
        "baseline_source_sha256": source_digest(),
        "manifest_sha256": hashlib.sha256((DATA / "manifest.json").read_bytes()).hexdigest(),
    }
    config_path = results_dir / "run_config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise RuntimeError("Existing results use different code or configuration")
    if not config_path.exists():
        write_json(config_path, config)
    rows = []
    for case_id in ids:
        result = solve_one(case_id, results_dir)
        rows.append(result)
        print(f"{case_id}: {result['status']} terms={result['terms']} "
              f"time={result['runtime_seconds']:.3f}s", flush=True)
    summary = {
        "cohort": args.cohort, "planned": len(ids),
        "successes": sum(row["success"] for row in rows),
        "at_numerical_lower_bound": sum(row["success"] and
                                         row["terms"] == row["rank_lower_bound_from_input"]
                                         for row in rows),
        "selected_branches": dict(Counter(row.get("selected_branch", "none")
                                          for row in rows)),
    }
    if not args.case_id:
        write_json(results_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
