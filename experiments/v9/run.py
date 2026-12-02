"""Run the frozen v9 extreme-scale cohort with the unmodified v7 solver."""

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
sys.path.insert(0, str(ROOT / "experiments" / "v7"))

from run import solve_case  # noqa: E402

INPUTS = ROOT / "data" / "v9" / "inputs"
MANIFEST = ROOT / "data" / "v9" / "manifest.json"
OUTPUT = ROOT / "results" / "v9_extreme"
TIMEOUT_SECONDS = 120
WORKERS = 4


def _save(path: Path, result: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _child(case_id: str) -> None:
    row = json.loads((INPUTS / f"{case_id}.json").read_text(encoding="utf-8"))
    try:
        result = solve_case(row)
    except Exception as error:
        result = {"case_id": case_id, "degree": row["degree"],
                  "group": row["group"], "status": "exception",
                  "exception_type": type(error).__name__, "exception": str(error)}
    _save(OUTPUT / "cases" / f"{case_id}.json", result)


def _launch(case_id: str) -> dict:
    began = time.perf_counter()
    path = OUTPUT / "cases" / f"{case_id}.json"
    try:
        process = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                  "_case", case_id], cwd=ROOT,
                                 capture_output=True, text=True,
                                 timeout=TIMEOUT_SECONDS, check=False)
        if process.returncode != 0 or not path.exists():
            result = {"case_id": case_id, "status": "process_error",
                      "exit_code": process.returncode,
                      "stderr_tail": process.stderr[-2000:],
                      "runtime_seconds": time.perf_counter() - began}
            _save(path, result)
            return result
        return json.loads(path.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        result = {"case_id": case_id, "status": "timeout",
                  "time_limit_seconds": TIMEOUT_SECONDS,
                  "runtime_seconds": time.perf_counter() - began}
        _save(path, result)
        return result


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "_case":
        _child(sys.argv[2])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases_dir = OUTPUT / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    for case_id, digest in sorted(manifest["input_sha256"].items()):
        if hashlib.sha256((INPUTS / f"{case_id}.json").read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Frozen input changed: {case_id}")
        if not args.resume or not (cases_dir / f"{case_id}.json").exists():
            pending.append(case_id)
    print(f"v9: {manifest['planned']} total, {len(pending)} pending; "
          f"workers={WORKERS}, timeout={TIMEOUT_SECONDS}s/case", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(_launch, case_id): case_id for case_id in pending}
        for future in as_completed(futures):
            result = future.result()
            print(f"{result['case_id']}: {result['status']} "
                  f"terms={result.get('terms')} chart={result.get('chart')} "
                  f"time={result.get('runtime_seconds')}", flush=True)
    results = [json.loads((cases_dir / f"{case_id}.json").read_text(
        encoding="utf-8")) for case_id in sorted(manifest["input_sha256"])]
    groups: dict[str, Counter] = defaultdict(Counter)
    degrees: dict[str, Counter] = defaultdict(Counter)
    for row in results:
        source = json.loads((INPUTS / f"{row['case_id']}.json").read_text(
            encoding="utf-8"))
        groups[source["group"]][row["status"]] += 1
        degrees[str(source["degree"])][row["status"]] += 1
    success_at_construction = 0
    success_below_construction = 0
    for row in results:
        if row["status"] == "success":
            source = json.loads((INPUTS / f"{row['case_id']}.json").read_text(
                encoding="utf-8"))
            if row["terms"] == source["construction_terms"]:
                success_at_construction += 1
            else:
                success_below_construction += 1
    summary = {"cohort": manifest["cohort"], "planned": manifest["planned"],
               "completed": len(results), "timeout_seconds_per_case": TIMEOUT_SECONDS,
               "workers": WORKERS,
               "statuses": dict(Counter(row["status"] for row in results)),
               "success_at_construction_terms": success_at_construction,
               "tolerance_success_below_construction_terms": success_below_construction,
               "by_group": {key: dict(value) for key, value in groups.items()},
               "by_degree": {key: dict(value) for key, value in degrees.items()},
               "success_by_chart": dict(Counter(row["chart"] for row in results
                                                if row["status"] == "success")),
               "success_by_branch": dict(Counter(row["branch"] for row in results
                                                 if row["status"] == "success"))}
    _save(OUTPUT / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
