"""Run existing full-grid greedy pruning only on 24 unresolved quartic cases."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "v1"
RESULTS = ROOT / "results" / "v4_greedy_quartic"
LIMIT_SECONDS = 900.0
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "v1"))

import run_pilot as baseline  # noqa: E402
from audit_pilot import check_success  # noqa: E402

baseline.RESULTS = RESULTS


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def selected_ids() -> list[str]:
    manifest = read_json(DATA / "manifest.json")
    if manifest["source_sha256"] != baseline.source_digest():
        raise RuntimeError("Frozen baseline source changed")
    ids = [case_id for case_id in manifest["case_ids"]
           if case_id.startswith("fresh_d04_r4_")]
    if len(ids) != 24:
        raise RuntimeError("Expected 24 quartic rank-four inputs")
    for case_id in ids:
        path = DATA / "inputs" / f"{case_id}.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["input_sha256"][case_id]:
            raise RuntimeError(f"Frozen input changed: {case_id}")
    return ids


def run_config() -> dict:
    return {
        "cohort": "quartic_rank4_24", "grid_rule": "m=n=d+1",
        "case_limit_seconds": LIMIT_SECONDS, "n_starts": baseline.N_STARTS,
        "residual_tol": baseline.TOLERANCE,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "baseline_runner_sha256": hashlib.sha256(
            Path(baseline.__file__).read_bytes()).hexdigest(),
        "source_sha256": baseline.source_digest(),
        "manifest_sha256": hashlib.sha256((DATA / "manifest.json").read_bytes()).hexdigest(),
    }


def launch_case(case_id: str) -> dict:
    row = read_json(DATA / "inputs" / f"{case_id}.json")
    began = time.perf_counter()
    try:
        process = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "_case", case_id],
            timeout=LIMIT_SECONDS, check=False)
        exit_kind = "completed" if process.returncode == 0 else "process_error"
    except subprocess.TimeoutExpired:
        exit_kind = "timeout"
    result = baseline.final_payload(case_id, row, exit_kind=exit_kind,
                                    runtime_seconds=time.perf_counter() - began)
    if result["success"]:
        result["independent_audit"] = check_success(row, result)
    baseline.atomic_json(RESULTS / "cases" / f"{case_id}.json", result)
    return result


def summary(ids: list[str]) -> dict:
    rows = [read_json(RESULTS / "cases" / f"{case_id}.json") for case_id in ids
            if (RESULTS / "cases" / f"{case_id}.json").exists()]
    payload = {
        "planned": len(ids), "completed": len(rows),
        "statuses": dict(Counter(row["status"] for row in rows)),
        "verified_successes": sum(row["success"] for row in rows),
        "at_numerical_lower_bound": sum(row["at_lower_bound"] for row in rows),
        "total_completed_starts": sum(row["completed_n_starts"] for row in rows),
    }
    baseline.atomic_json(RESULTS / "summary.json", payload)
    return payload


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "_case":
        baseline.solve_case(sys.argv[2])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--case-id")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume-timeouts", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    all_ids = selected_ids()
    if args.case_id and args.case_id not in all_ids:
        parser.error("case-id is not in the quartic rank-four cohort")
    ids = [args.case_id] if args.case_id else all_ids
    config_path = RESULTS / "run_config.json"
    if config_path.exists() and read_json(config_path) != run_config():
        raise RuntimeError("Existing results use different code or settings")
    pending = []
    for case_id in ids:
        path = RESULTS / "cases" / f"{case_id}.json"
        if not path.exists() or (args.resume_timeouts and
                                 not read_json(path)["search_complete"]):
            pending.append(case_id)
    print(f"quartic fallback: {len(ids)} selected, {len(pending)} pending; "
          f"workers={args.workers}; limit={LIMIT_SECONDS}s/case", flush=True)
    if args.prepare_only:
        return
    if not config_path.exists():
        baseline.atomic_json(config_path, run_config())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(launch_case, case_id): case_id for case_id in pending}
        for future in as_completed(futures):
            row = future.result()
            print(f"{row['case_id']}: {row['status']} terms={row['terms']} "
                  f"starts={row['completed_n_starts']}/{baseline.N_STARTS} "
                  f"time={row['runtime_seconds']:.1f}s", flush=True)
            summary(all_ids)
    print(json.dumps(summary(all_ids), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
