"""Checkpointed, time-limited full-grid pilot on nine frozen generic cases."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
DATA = ROOT / "data" / "v1"
RESULTS = ROOT / "results" / "v1_pilot9"
DEGREES = (4, 8, 12)
RANKS = (2, 3, 4)
LIMITS = {4: 900.0, 8: 3600.0, 12: 10800.0}
N_STARTS = 8
TOLERANCE = 1e-8
OPTIMIZER_GTOL = 1e-8
INIT_SCALE = 1.0


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def source_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(SRC.rglob("*.py")):
        digest.update(path.relative_to(SRC).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def pilot_ids(manifest: dict) -> list[str]:
    ids = [case_id for case_id in manifest["pilot_ids"]
           if "_generic_" in case_id]
    expected = [f"fresh_d{degree:02d}_r{rank}_generic_i00"
                for degree in DEGREES for rank in RANKS]
    if ids != expected:
        raise RuntimeError(f"Unexpected frozen pilot selection: {ids}")
    return ids


def validate_inputs() -> list[str]:
    manifest = read_json(DATA / "manifest.json")
    if manifest["schema_version"] != 1 or manifest["case_count"] != 360:
        raise RuntimeError("Unexpected frozen manifest")
    if manifest["source_sha256"] != source_digest():
        raise RuntimeError("Bundled solver source differs from frozen data manifest")
    ids = pilot_ids(manifest)
    for case_id in ids:
        path = DATA / "inputs" / f"{case_id}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["input_sha256"][case_id]:
            raise RuntimeError(f"Frozen input changed: {case_id}")
        row = read_json(path)
        if (row["case_id"] != case_id or row["group"] != "generic"
                or row["numerical_rank_lower_bound"] != row["planted_terms"]):
            raise RuntimeError(f"Unexpected case metadata: {case_id}")
    return ids


def run_config() -> dict:
    return {
        "cohort": "fresh_generic_pilot9", "grid_rule": "m=n=d+1",
        "case_limit_seconds_by_degree": {str(k): v for k, v in LIMITS.items()},
        "n_starts": N_STARTS,
        "residual_tol": TOLERANCE, "optimizer_gtol": OPTIMIZER_GTOL,
        "init_scale": INIT_SCALE, "stop_at_numerical_rank_lower_bound": True,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_sha256": source_digest(),
        "manifest_sha256": hashlib.sha256((DATA / "manifest.json").read_bytes()).hexdigest(),
    }


def finite_float(value: object) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def real_float(value: object) -> float:
    number = complex(value)
    if (not math.isfinite(number.real) or not math.isfinite(number.imag)
            or abs(number.imag) > 1e-12):
        raise ValueError("Node is not a finite real number")
    return float(number.real)


def complex_json(value: object) -> dict:
    number = complex(value)
    if not (math.isfinite(number.real) and math.isfinite(number.imag)):
        raise ValueError("Nonfinite weight")
    return {"real": float(number.real), "imag": float(number.imag)}


def reconstruction_errors(poly, terms: list[dict], np) -> tuple[float, float]:
    from ternary_waring.double_vandermonde_sparse.moments import (
        moment_indices, polynomial_to_moment_vector,
    )
    from ternary_waring.multi_index import multinomial_coefficient

    def sum_parts(parts):
        return complex(math.fsum(z.real for z in parts),
                       math.fsum(z.imag for z in parts))

    moments, _ = polynomial_to_moment_vector(poly)
    rebuilt_moments = [sum_parts([
        complex(t["weight"]["real"], t["weight"]["imag"])
        * t["b"] ** j * t["c"] ** k for t in terms])
        for j, k in moment_indices(poly.degree)]
    moment_error = float(np.linalg.norm(np.asarray(rebuilt_moments) - moments))
    rebuilt_ordinary = [sum_parts([
        complex(t["weight"]["real"], t["weight"]["imag"])
        * multinomial_coefficient(alpha)
        * t["b"] ** alpha[1] * t["c"] ** alpha[2] for t in terms])
        for alpha in poly.basis]
    expected = np.asarray(poly.ordinary_vector(), dtype=complex)
    ordinary_error = float(np.linalg.norm(np.asarray(rebuilt_ordinary) - expected)
                           / max(float(np.linalg.norm(expected)), np.finfo(float).eps))
    return moment_error, ordinary_error


def start_path(case_id: str, index: int) -> Path:
    return RESULTS / "starts" / case_id / f"{index:02d}.json"


def load_starts(case_id: str) -> list[dict]:
    return [read_json(start_path(case_id, index)) for index in range(N_STARTS)
            if start_path(case_id, index).exists()]


def best_success(starts: list[dict]) -> dict | None:
    accepted = [row for row in starts if row["status"] == "success"]
    return min(accepted, key=lambda row: (row["terms"], row["moment_residual"])) if accepted else None


def reached_bound(starts: list[dict], lower_bound: int) -> bool:
    return any(row["status"] == "success" and row["terms"] == lower_bound
               for row in starts)


def solve_start(case_id: str, index: int, row: dict, poly,
                initial_b, initial_c, np) -> dict:
    from ternary_waring.double_vandermonde_sparse.solver import (
        solve_double_vandermonde_polynomial,
    )

    began = time.perf_counter()
    try:
        result = solve_double_vandermonde_polynomial(
            poly, initial_b, initial_c, n_starts=1,
            seed=int(row["case_seed"]), residual_tol=TOLERANCE,
            optimizer_gtol=OPTIMIZER_GTOL)
        terms = [{"p": int(p), "q": int(q),
                  "b": real_float(result.b[p]), "c": real_float(result.c[q]),
                  "weight": complex_json(result.Gamma[p, q])}
                 for p, q in result.support]
        moment_error, ordinary_error = reconstruction_errors(poly, terms, np)
        accepted = bool(result.success and terms and len(terms) == result.nnz
                        and math.isfinite(moment_error) and moment_error <= TOLERANCE
                        and math.isfinite(ordinary_error) and ordinary_error <= TOLERANCE)
        payload = {
            "case_id": case_id, "initialization_index": index,
            "degree": row["degree"], "group": row["group"],
            "planted_terms": row["planted_terms"],
            "numerical_rank_lower_bound": row["numerical_rank_lower_bound"],
            "status": "success" if accepted else "numerical_failure",
            "success": accepted, "terms": len(terms),
            "moment_residual": finite_float(moment_error),
            "ordinary_relative_residual": finite_float(ordinary_error),
            "solver_success": bool(result.success),
            "b": [real_float(x) for x in result.b],
            "c": [real_float(x) for x in result.c],
            "terms_data": terms,
            "runtime_seconds": time.perf_counter() - began,
        }
    except Exception as error:
        payload = {
            "case_id": case_id, "initialization_index": index,
            "degree": row["degree"], "group": row["group"],
            "planted_terms": row["planted_terms"],
            "status": "exception", "success": False,
            "exception_type": type(error).__name__, "exception": str(error),
            "traceback_tail": traceback.format_exc()[-2500:],
            "runtime_seconds": time.perf_counter() - began,
        }
    atomic_json(start_path(case_id, index), payload)
    return payload


def solve_case(case_id: str) -> None:
    sys.path.insert(0, str(SRC))
    import numpy as np
    from ternary_waring.double_vandermonde_sparse.initialization import generate_initial_bc
    from ternary_waring.polynomial import TernaryHomogeneousPolynomial

    row = read_json(DATA / "inputs" / f"{case_id}.json")
    degree = int(row["degree"])
    poly = TernaryHomogeneousPolynomial.from_ordinary_vector(
        degree, row["ordinary_coefficients"])
    starts = generate_initial_bc(degree + 1, degree + 1, n_starts=N_STARTS,
                                 seed=int(row["case_seed"]), scale=INIT_SCALE)
    for index, (initial_b, initial_c) in enumerate(starts):
        completed = load_starts(case_id)
        if reached_bound(completed, row["numerical_rank_lower_bound"]):
            print(f"{case_id}: reached lower bound; remaining starts skipped", flush=True)
            break
        if start_path(case_id, index).exists():
            print(f"{case_id}: start={index} resumed", flush=True)
            continue
        print(f"{case_id}: start={index} began", flush=True)
        result = solve_start(case_id, index, row, poly, initial_b, initial_c, np)
        print(f"{case_id}: start={index} {result['status']} "
              f"terms={result.get('terms')} time={result['runtime_seconds']:.1f}s",
              flush=True)


def final_payload(case_id: str, row: dict, *, exit_kind: str,
                  runtime_seconds: float) -> dict:
    starts = load_starts(case_id)
    best = best_success(starts)
    lower_bound = int(row["numerical_rank_lower_bound"])
    at_bound = reached_bound(starts, lower_bound)
    exhausted = len(starts) == N_STARTS or at_bound
    if best is not None:
        status = "success" if exhausted and exit_kind == "completed" else "partial_success"
    elif exit_kind == "timeout":
        status = "timeout"
    elif exit_kind == "process_error":
        status = "process_error"
    else:
        status = "numerical_failure"
    payload = {
        "case_id": case_id, "degree": row["degree"], "group": row["group"],
        "planted_terms": row["planted_terms"],
        "numerical_rank_lower_bound": lower_bound,
        "grid_m": row["degree"] + 1, "grid_n": row["degree"] + 1,
        "status": status, "success": best is not None,
        "terms": best["terms"] if best else None,
        "gap_to_planted": best["terms"] - row["planted_terms"] if best else None,
        "best_initialization_index": best["initialization_index"] if best else None,
        "completed_n_starts": len(starts), "requested_n_starts": N_STARTS,
        "at_lower_bound": at_bound, "search_complete": exhausted,
        "exit_kind": exit_kind, "runtime_seconds": runtime_seconds,
        "completed_start_runtime_seconds": sum(x["runtime_seconds"] for x in starts),
        "start_statuses": dict(sorted(Counter(x["status"] for x in starts).items())),
    }
    if best is not None:
        payload.update({key: best[key] for key in
                        ("moment_residual", "ordinary_relative_residual",
                         "b", "c", "terms_data")})
    return payload


def launch_case(case_id: str) -> dict:
    row = read_json(DATA / "inputs" / f"{case_id}.json")
    began = time.perf_counter()
    try:
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "_case", case_id],
            timeout=LIMITS[int(row["degree"])], check=False)
        exit_kind = "completed" if completed.returncode == 0 else "process_error"
    except subprocess.TimeoutExpired:
        exit_kind = "timeout"
    payload = final_payload(case_id, row, exit_kind=exit_kind,
                            runtime_seconds=time.perf_counter() - began)
    atomic_json(RESULTS / "cases" / f"{case_id}.json", payload)
    return payload


def summary(ids: list[str]) -> dict:
    rows = [read_json(RESULTS / "cases" / f"{case_id}.json") for case_id in ids
            if (RESULTS / "cases" / f"{case_id}.json").exists()]
    successes = [row for row in rows if row["success"]]
    payload = {
        "cohort": "fresh_generic_pilot9", "planned": len(ids),
        "completed": len(rows),
        "statuses": dict(sorted(Counter(row["status"] for row in rows).items())),
        "verified_solution_count": len(successes),
        "at_numerical_lower_bound": sum(row["at_lower_bound"] for row in successes),
        "within_planted_plus_one": sum(row["gap_to_planted"] <= 1 for row in successes),
        "total_completed_starts": sum(row["completed_n_starts"] for row in rows),
    }
    atomic_json(RESULTS / "summary.json", payload)
    return payload


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "_case":
        solve_case(sys.argv[2])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--case-id", choices=[f"fresh_d{d:02d}_r{r}_generic_i00"
                                               for d in DEGREES for r in RANKS])
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume-timeouts", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    all_ids = validate_inputs()
    ids = [args.case_id] if args.case_id else all_ids
    config_path = RESULTS / "run_config.json"
    if config_path.exists() and read_json(config_path) != run_config():
        raise RuntimeError("Existing pilot results use different settings or source")
    pending = []
    for case_id in ids:
        path = RESULTS / "cases" / f"{case_id}.json"
        if not path.exists() or (args.resume_timeouts and
                                 not read_json(path)["search_complete"]):
            pending.append(case_id)
    print(f"pilot9: {len(ids)} selected, {len(pending)} pending; workers={args.workers}; "
          f"limits={LIMITS}; starts={N_STARTS}", flush=True)
    if args.prepare_only:
        return
    if not config_path.exists():
        atomic_json(config_path, run_config())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(launch_case, case_id): case_id for case_id in pending}
        for future in as_completed(jobs):
            result = future.result()
            print(f"{result['case_id']}: {result['status']} terms={result['terms']} "
                  f"starts={result['completed_n_starts']}/{N_STARTS} "
                  f"time={result['runtime_seconds']:.1f}s", flush=True)
            summary(all_ids)
    print(json.dumps(summary(all_ids), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
