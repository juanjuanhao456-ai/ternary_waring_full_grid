"""Evaluate moment-derived sparse candidates on frozen full-grid inputs."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "v1"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_pilot import check_success  # noqa: E402
from run_pilot import pilot_ids, source_digest  # noqa: E402
from sparse_moment_seed import embed_full_grid, extract_sparse_candidates  # noqa: E402
from ternary_waring.polynomial import TernaryHomogeneousPolynomial  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402

DATA = ROOT / "data" / "v1"
RESULTS = ROOT / "results" / "v2_seed_pilot9"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def verify_inputs(cohort: str) -> list[str]:
    manifest = read_json(DATA / "manifest.json")
    if manifest["source_sha256"] != source_digest():
        raise RuntimeError("Frozen baseline solver source changed")
    ids = (pilot_ids(manifest) if cohort == "generic9" else
           manifest["pilot_ids"] if cohort == "pilot27" else
           manifest["case_ids"])
    if len(ids) != {"generic9": 9, "pilot27": 27, "full360": 360}[cohort]:
        raise RuntimeError("Unexpected frozen pilot selection")
    for case_id in ids:
        path = DATA / "inputs" / f"{case_id}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["input_sha256"][case_id]:
            raise RuntimeError(f"Frozen input changed: {case_id}")
    return ids


def solve_one(case_id: str, results_dir: Path) -> dict:
    row = read_json(DATA / "inputs" / f"{case_id}.json")
    poly = TernaryHomogeneousPolynomial.from_ordinary_vector(
        row["degree"], row["ordinary_coefficients"])
    lower_bound, _ = catalecticant_rank_lower_bound(poly, rtol=1e-10, atol=0.0)
    if lower_bound != row["numerical_rank_lower_bound"]:
        raise RuntimeError(f"Rank lower bound changed: {case_id}")
    began = time.perf_counter()
    candidates, attempts = extract_sparse_candidates(poly, lower_bound)
    runtime = time.perf_counter() - began
    result = {
        "case_id": case_id, "degree": row["degree"], "group": row["group"],
        "planted_terms_for_evaluation_only": row["planted_terms"],
        "rank_lower_bound_from_input": lower_bound,
        "status": "success" if candidates else "no_sparse_candidate",
        "success": bool(candidates), "runtime_seconds": runtime,
        "attempts": attempts,
        "method": "known_moment_annihilating_polynomial_then_sparse_full_grid_embedding",
    }
    if candidates:
        chosen = candidates[0]
        result.update(embed_full_grid(chosen, row["degree"]))
        result.update({"axis": chosen.axis, "recurrence": chosen.recurrence,
                       "moment_residual": chosen.moment_error,
                       "ordinary_relative_residual": chosen.ordinary_relative_error,
                       "refined": chosen.refined, "nfev": chosen.nfev,
                       "gap_to_planted": chosen.rank - row["planted_terms"]})
        result["independent_audit"] = check_success(row, result)
    else:
        result["terms"] = None
        result["gap_to_planted"] = None
    write_json(results_dir / "cases" / f"{case_id}.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--case-id")
    parser.add_argument("--cohort", choices=("generic9", "pilot27", "full360"),
                        default="generic9")
    args = parser.parse_args()
    ids = verify_inputs(args.cohort)
    results_dir = ROOT / "results" / f"v2_seed_{args.cohort}"
    if args.case_id:
        if args.case_id not in ids:
            parser.error("case-id is not one of the nine frozen pilot cases")
        ids = [args.case_id]
    print(f"sparse seed pilot: {len(ids)} cases", flush=True)
    if args.prepare_only:
        return
    config = {
        "cohort": args.cohort,
        "method": "known_moment_annihilating_polynomial",
        "residual_tolerance": 1e-8,
        "extra_ranks": 2,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed_solver_sha256": hashlib.sha256(
            (Path(__file__).parent / "sparse_moment_seed.py").read_bytes()).hexdigest(),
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
              f"time={result['runtime_seconds']:.2f}s", flush=True)
    summary = {"planned": len(ids), "successes": sum(r["success"] for r in rows),
               "at_numerical_lower_bound": sum(r["success"] and
                                               r["terms"] == r["rank_lower_bound_from_input"]
                                               for r in rows)}
    if not args.case_id:
        write_json(results_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
