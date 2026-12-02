"""Formal benchmark infrastructure for frozen baseline evaluation.

Provides the frozen 42-cell grid, resumable execution, manifest
generation, and result integrity validation for the held-out
formal benchmark (seed=2027, independent of the pilot seed=2026).

This module does **not** modify solver logic.
"""

import csv
import os
import time
from dataclasses import dataclass, field

from .benchmark_generators import generate_synthetic_case, SyntheticCase
from .benchmark_runner import (
    LargeBenchmarkResult,
    _CSV_COLUMNS,
    _result_to_row,
    read_benchmark_results_csv,
    run_synthetic_case,
)

# ---------------------------------------------------------------------------
# Frozen formal cell grid (42 cells)
# ---------------------------------------------------------------------------
# Derived from the Step 5 pilot certification scan (seed=2026).
# All 47 strong_candidate cells were audited (Step 6A.1).
#
# Classification:
#   primary_formal (45 cells):  solver can execute, runtime acceptable
#   runtime_stress (2 cells):   (8,11), (8,12) -- empirically too slow
#                                 for a balanced 25/cell benchmark
#   unsupported_by_current_api: none
#
# The 5 poor_certification cells remain excluded:
#   (3,4), (3,5), (4,7), (5,7), (5,8)
#
# NOTE: The earlier heuristic  max_solvable = dim(S_{d//2}) - 1
# was incorrect because solve_waring tries ALL p = 1..d-1, not
# just p = d//2.  This was confirmed by the Step 6A.1 audit.

FORMAL_CELLS: list[tuple[int, int]] = [
    # d=3  (3 cells: all primary_formal)
    (3, 1), (3, 2), (3, 3),
    # d=4  (6 cells: all primary_formal)
    (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (4, 6),
    # d=5  (6 cells: all primary_formal)
    (5, 1), (5, 2), (5, 3), (5, 4), (5, 5), (5, 6),
    # d=6  (10 cells: all primary_formal)
    (6, 1), (6, 2), (6, 3), (6, 4), (6, 5),
    (6, 6), (6, 7), (6, 8), (6, 9), (6, 10),
    # d=7  (10 cells: all primary_formal)
    (7, 1), (7, 2), (7, 3), (7, 4), (7, 5),
    (7, 6), (7, 7), (7, 8), (7, 9), (7, 10),
    # d=8  (10 of 12 cells: primary_formal; 2 runtime_stress excluded)
    (8, 1), (8, 2), (8, 3), (8, 4), (8, 5),
    (8, 6), (8, 7), (8, 8), (8, 9), (8, 10),
]

RUNTIME_STRESS_CELLS: list[tuple[int, int]] = [
    (8, 11),
    (8, 12),
]

assert len(FORMAL_CELLS) == 45, f"Expected 45 cells, got {len(FORMAL_CELLS)}"
assert len(set(FORMAL_CELLS)) == 45, "Duplicate cells in FORMAL_CELLS"
assert len(RUNTIME_STRESS_CELLS) == 2
assert len(set(RUNTIME_STRESS_CELLS)) == 2


# ---------------------------------------------------------------------------
# FormalBenchmarkConfig
# ---------------------------------------------------------------------------

@dataclass
class FormalBenchmarkConfig:
    """Frozen configuration for the held-out formal benchmark.

    All fields are frozen by convention.  The seed is deliberately
    different from the pilot seed (2026) so that the formal data is a
    true hold-out set.

    Attributes
    ----------
    experiment_name
        Human-readable label.
    global_seed
        Held-out seed (2027).
    cells
        Exact (d, r) pairs to benchmark.
    samples_per_cell
        Number of cases per cell.
    residual_tol
        Forwarded to ``solve_waring``.
    require_certified
        Always ``False`` for the formal benchmark so that actual
        certification behaviour is recorded, not enforced.
    expected_total_cases
        ``len(cells) * samples_per_cell``.
    """

    experiment_name: str = "formal_baseline_seed2027"
    global_seed: int = 2027
    cells: list[tuple[int, int]] = field(
        default_factory=lambda: list(FORMAL_CELLS),
    )
    samples_per_cell: int = 25  # total = 45 * 25 = 1125
    residual_tol: float = 1e-10
    require_certified: bool = False

    @property
    def expected_total_cases(self) -> int:
        return len(self.cells) * self.samples_per_cell


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def generate_formal_manifest(
    config: FormalBenchmarkConfig,
) -> list[dict]:
    """Generate the expected case manifest for the formal benchmark.

    Does **not** call the solver.  Produces one metadata row per
    expected case.

    Returns
    -------
    list[dict]
        Each dict contains ``case_id``, ``degree``, ``true_rank``,
        ``case_index``, ``cell_key``.
    """
    rows: list[dict] = []
    for degree, rank in config.cells:
        for case_index in range(config.samples_per_cell):
            sc = generate_synthetic_case(
                degree, rank, config.global_seed, case_index,
            )
            rows.append({
                "case_id": sc.case_id,
                "degree": degree,
                "true_rank": rank,
                "case_index": case_index,
                "cell_key": f"({degree},{rank})",
            })
    return rows


def write_formal_manifest_csv(manifest: list[dict], path: str) -> None:
    """Write the formal manifest to CSV."""
    cols = ["case_id", "degree", "true_rank", "case_index", "cell_key"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in manifest:
            w.writerow(row)


# ---------------------------------------------------------------------------
# Resumable runner
# ---------------------------------------------------------------------------

def run_formal_benchmark(
    config: FormalBenchmarkConfig,
    results_dir: str,
) -> list[LargeBenchmarkResult]:
    """Run the formal benchmark with resume support.

    Reads any existing ``raw_results.csv`` to skip already-completed
    cases.  New results are appended incrementally so that a partial
    run can be resumed later.

    Parameters
    ----------
    config
        Formal benchmark configuration.
    results_dir
        Directory for output files (created if missing).

    Returns
    -------
    list[LargeBenchmarkResult]
        All results (both previously completed and newly executed).
    """
    os.makedirs(results_dir, exist_ok=True)
    raw_csv = os.path.join(results_dir, "raw_results.csv")

    # Load already-completed case_ids.
    completed_ids: set[str] = set()
    existing_results: dict[str, LargeBenchmarkResult] = {}
    if os.path.isfile(raw_csv) and os.path.getsize(raw_csv) > 0:
        existing = read_benchmark_results_csv(raw_csv)
        for r in existing:
            completed_ids.add(r.case_id)
            existing_results[r.case_id] = r

    # Generate manifest.
    manifest = generate_formal_manifest(config)

    # Write manifest CSV.
    # Write case manifest.
    case_manifest_path = os.path.join(results_dir, "case_manifest.csv")
    write_formal_manifest_csv(manifest, case_manifest_path)

    # Write experiment manifest.
    exp_manifest = generate_experiment_manifest(config)
    exp_manifest_path = os.path.join(results_dir, "experiment_manifest.json")
    write_experiment_manifest_json(exp_manifest, exp_manifest_path)

    total_expected = config.expected_total_cases
    already_done = len(completed_ids)
    to_run = total_expected - already_done

    print(f"Formal benchmark: {config.experiment_name}")
    print(f"  seed={config.global_seed}, cells={len(config.cells)}, "
          f"samples/cell={config.samples_per_cell}")
    print(f"  expected total: {total_expected}")
    print(f"  already done:   {already_done}")
    print(f"  remaining:      {to_run}")
    print()

    if to_run == 0:
        print("All cases already completed.")
        # Return results in manifest order.
        return [existing_results[m["case_id"]] for m in manifest]

    new_results: list[LargeBenchmarkResult] = []
    skipped = 0
    t0 = time.perf_counter()

    for entry in manifest:
        cid = entry["case_id"]
        if cid in completed_ids:
            skipped += 1
            continue

        d, r = entry["degree"], entry["true_rank"]
        ci = entry["case_index"]

        sc = generate_synthetic_case(d, r, config.global_seed, ci)
        result = run_synthetic_case(sc, residual_tol=config.residual_tol)
        new_results.append(result)

        # Append to CSV immediately for crash safety.
        file_exists = os.path.isfile(raw_csv) and os.path.getsize(raw_csv) > 0
        with open(raw_csv, "a" if file_exists else "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
            if not file_exists:
                w.writeheader()
            w.writerow(_result_to_row(result))

        completed_ids.add(cid)

        # Progress every 10 cases or on first case of each cell.
        run_so_far = skipped + len(new_results)
        if len(new_results) % 10 == 0 or ci == 0:
            elapsed = time.perf_counter() - t0
            rate = len(new_results) / elapsed if elapsed > 0 else 0
            print(
                f"  [{run_so_far}/{total_expected}]  d={d}, r={r}, ci={ci}  "
                f"({len(new_results)} new, {rate:.1f} cases/s)"
            )

    elapsed = time.perf_counter() - t0
    print()
    print(f"Done.  {len(new_results)} new + {skipped} skipped = "
          f"{len(new_results) + skipped} total in {elapsed:.1f}s")

    # Rebuild full result list in manifest order.
    all_results: list[LargeBenchmarkResult] = []
    for entry in manifest:
        cid = entry["case_id"]
        if cid in existing_results:
            all_results.append(existing_results[cid])
        else:
            # Find in new_results.
            for nr in new_results:
                if nr.case_id == cid:
                    all_results.append(nr)
                    break
    return all_results


# ---------------------------------------------------------------------------
# Integrity validation
# ---------------------------------------------------------------------------

def validate_formal_results(
    results: list[LargeBenchmarkResult],
    config: FormalBenchmarkConfig,
) -> dict:
    """Validate result integrity against the formal benchmark config.

    Checks completeness, uniqueness, cell coverage, and per-cell
    sample counts.  Does **not** re-run the solver.

    Returns
    -------
    dict
        ``complete`` (bool), ``total``, ``expected``, ``duplicates``,
        ``missing``, ``unexpected``, ``cells_covered``,
        ``cell_sample_counts``, ``issues`` (list[str]).
    """
    issues: list[str] = []
    manifest = generate_formal_manifest(config)
    manifest_ids = {m["case_id"]: m for m in manifest}

    result_ids = [r.case_id for r in results]

    # Duplicates.
    seen: set[str] = set()
    duplicates: list[str] = []
    for cid in result_ids:
        if cid in seen:
            duplicates.append(cid)
        seen.add(cid)

    if duplicates:
        issues.append(f"{len(duplicates)} duplicate case_ids: {duplicates[:5]}...")

    # Missing.
    missing = [m for m in manifest_ids if m not in seen]
    if missing:
        issues.append(f"{len(missing)} missing cases")

    # Unexpected.
    unexpected = [cid for cid in seen if cid not in manifest_ids]
    if unexpected:
        issues.append(f"{len(unexpected)} unexpected cases: {unexpected[:5]}...")

    # Cell coverage.
    cells_covered: set[tuple[int, int]] = set()
    cell_counts: dict[tuple[int, int], int] = {}
    for r in results:
        key = (r.degree, r.true_rank)
        cells_covered.add(key)
        cell_counts[key] = cell_counts.get(key, 0) + 1

    expected_cells = set(config.cells)
    missing_cells = expected_cells - cells_covered
    extra_cells = cells_covered - expected_cells

    if missing_cells:
        issues.append(f"{len(missing_cells)} cells missing: {sorted(missing_cells)}")
    if extra_cells:
        issues.append(f"{len(extra_cells)} unexpected cells: {sorted(extra_cells)}")

    # Per-cell sample count.
    for cell in config.cells:
        count = cell_counts.get(cell, 0)
        if count != config.samples_per_cell:
            issues.append(
                f"cell {cell}: {count}/{config.samples_per_cell} cases"
            )

    complete = (
        len(seen) == config.expected_total_cases
        and len(missing) == 0
        and len(unexpected) == 0
        and len(duplicates) == 0
        and len(missing_cells) == 0
        and len(extra_cells) == 0
    )

    return {
        "complete": complete,
        "total": len(results),
        "expected": config.expected_total_cases,
        "duplicates": len(duplicates),
        "missing": len(missing),
        "unexpected": len(unexpected),
        "cells_covered": len(cells_covered),
        "expected_cells": len(expected_cells),
        "cell_sample_counts": {
            str(k): v for k, v in sorted(cell_counts.items())
        },
        "issues": issues,
    }




# ---------------------------------------------------------------------------
# Experiment manifest (JSON)
# ---------------------------------------------------------------------------

def generate_experiment_manifest(
    config: FormalBenchmarkConfig,
) -> dict:
    """Generate experiment-level metadata as a JSON-serialisable dict.

    Parameters
    ----------
    config
        Formal benchmark configuration.

    Returns
    -------
    dict
        Keys include ``experiment_name``, ``formal_seed``,
        ``pilot_design_seed``, ``samples_per_cell``,
        ``formal_cells``, ``expected_total_cases``, ``git_commit``,
        etc.
    """
    import json
    import platform
    import subprocess
    import sys

    import numpy as np

    # Best-effort git commit.
    git_commit = ""
    git_branch = ""
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
        ).strip()
    except Exception:
        pass
    try:
        git_branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True,
        ).strip()
    except Exception:
        pass

    return {
        "experiment_name": config.experiment_name,
        "experiment_type": "frozen_baseline_formal_benchmark",
        "description": (
            "Held-out formal evaluation of the frozen ternary Waring baseline. "
            "Grid selected from pilot seed=2026; solver evaluated on seed=2027. "
            "45 primary_formal cells, 25 cases each, 1125 total."
        ),
        "formal_seed": config.global_seed,
        "pilot_design_seed": 2026,
        "samples_per_cell": config.samples_per_cell,
        "formal_cells": [list(c) for c in config.cells],
        "runtime_stress_cells": [list(c) for c in RUNTIME_STRESS_CELLS],
        "expected_total_cases": config.expected_total_cases,
        "residual_tol": config.residual_tol,
        "require_certified": config.require_certified,
        "solver_api": "solve_waring",
        "git_commit": git_commit,
        "git_branch": git_branch,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "timestamp": "",
    }


def write_experiment_manifest_json(manifest: dict, path: str) -> None:
    """Write experiment manifest to a JSON file."""
    import json
    from datetime import datetime, timezone

    manifest["timestamp"] = datetime.now(timezone.utc).isoformat()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)


# ---------------------------------------------------------------------------
# Git cleanliness check
# ---------------------------------------------------------------------------

def _check_git_clean() -> bool:
    """Return True if the git working tree is clean."""
    import subprocess
    try:
        result = subprocess.run(
            ["git", "diff", "--stat"], capture_output=True, text=True,
        )
        return result.stdout.strip() == ""
    except Exception:
        return True  # If git is not available, skip the check.


def assert_git_clean_for_formal_run() -> None:
    """Raise RuntimeError if the working tree is dirty.

    Called by the formal runner before executing a full benchmark.
    Dry runs and tests may bypass this check.
    """
    if not _check_git_clean():
        raise RuntimeError(
            "Git working tree is dirty.  The formal benchmark must be "
            "run from a clean commit so that the experiment manifest "
            "records an unambiguous code version.  Commit or stash "
            "your changes first."
        )


