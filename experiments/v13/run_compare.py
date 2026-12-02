"""Compare unchanged v7/v10 and frozen v13 on near-grid holdout inputs."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "data" / "v13" / "inputs"
MANIFEST = ROOT / "data" / "v13" / "manifest.json"
OUTPUT = ROOT / "results" / "v13_compare"
TIMEOUT_SECONDS = 120
WORKERS = 12


def _save(path: Path, row: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(row, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _child(mode: str, case_id: str) -> None:
    source = json.loads((INPUTS / f"{case_id}.json").read_text(encoding="utf-8"))
    if mode == "baseline":
        sys.path.insert(0, str(ROOT / "experiments" / "v7"))
        from run import solve_case
    elif mode == "improved":
        sys.path.insert(0, str(ROOT / "experiments" / "v10"))
        from solve import solve_case
    elif mode == "free_nodes":
        sys.path.insert(0, str(ROOT / "experiments" / "v13"))
        from solve import solve_case
    else:
        raise ValueError(mode)
    try:
        result = solve_case(source)
    except Exception as error:
        result = {"case_id": case_id, "degree": source["degree"],
                  "group": source["group"], "status": "exception",
                  "exception_type": type(error).__name__, "exception": str(error)}
    _save(OUTPUT / mode / "cases" / f"{case_id}.json", result)


def _launch(mode: str, case_id: str) -> dict:
    started = time.perf_counter()
    path = OUTPUT / mode / "cases" / f"{case_id}.json"
    try:
        process = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                  "_case", mode, case_id], cwd=ROOT,
                                 capture_output=True, text=True,
                                 timeout=TIMEOUT_SECONDS, check=False)
        if process.returncode != 0 or not path.exists():
            result = {"case_id": case_id, "status": "process_error",
                      "exit_code": process.returncode,
                      "stderr_tail": process.stderr[-2000:],
                      "runtime_seconds": time.perf_counter() - started}
            _save(path, result)
            return result
        return json.loads(path.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        result = {"case_id": case_id, "status": "timeout",
                  "time_limit_seconds": TIMEOUT_SECONDS,
                  "runtime_seconds": time.perf_counter() - started}
        _save(path, result)
        return result


def _run_mode(mode: str, ids: list[str], resume: bool) -> dict:
    cases_dir = OUTPUT / mode / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    pending = [case_id for case_id in ids if not resume or not
               (cases_dir / f"{case_id}.json").exists()]
    print(f"{mode}: {len(ids)} total, {len(pending)} pending; "
          f"workers={WORKERS}, timeout={TIMEOUT_SECONDS}s/case", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(_launch, mode, case_id): case_id for case_id in pending}
        for future in as_completed(futures):
            row = future.result()
            print(f"{mode} {row['case_id']}: {row['status']} "
                  f"terms={row.get('terms')} chart={row.get('chart')} "
                  f"time={row.get('runtime_seconds')}", flush=True)
    results = [json.loads((cases_dir / f"{case_id}.json").read_text(
        encoding="utf-8")) for case_id in ids]
    by_group: dict[str, Counter] = defaultdict(Counter)
    at_construction = below_construction = above_construction = 0
    for row in results:
        source = json.loads((INPUTS / f"{row['case_id']}.json").read_text(
            encoding="utf-8"))
        by_group[source["group"]][row["status"]] += 1
        if row["status"] == "success":
            at_construction += row["terms"] == source["construction_terms"]
            below_construction += row["terms"] < source["construction_terms"]
            above_construction += row["terms"] > source["construction_terms"]
    summary = {"mode": mode, "planned": len(ids), "completed": len(results),
               "timeout_seconds_per_case": TIMEOUT_SECONDS, "workers": WORKERS,
               "statuses": dict(Counter(row["status"] for row in results)),
               "success_at_construction_terms": at_construction,
               "tolerance_success_below_construction_terms": below_construction,
               "success_above_construction_terms": above_construction,
               "by_group": {key: dict(value) for key, value in by_group.items()}}
    _save(OUTPUT / mode / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "_case":
        _child(sys.argv[2], sys.argv[3])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    ids = sorted(manifest["input_sha256"])
    for case_id, digest in manifest["input_sha256"].items():
        if hashlib.sha256((INPUTS / f"{case_id}.json").read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Frozen input changed: {case_id}")
    baseline = _run_mode("baseline", ids, args.resume)
    improved = _run_mode("improved", ids, args.resume)
    free_nodes = _run_mode("free_nodes", ids, args.resume)
    _save(OUTPUT / "summary.json", {"cohort": manifest["cohort"],
                                   "baseline": baseline, "improved": improved,
                                   "free_nodes": free_nodes})


if __name__ == "__main__":
    main()

