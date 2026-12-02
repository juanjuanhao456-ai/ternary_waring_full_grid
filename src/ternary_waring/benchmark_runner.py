"""Batch benchmark runner for synthetic certified cases.

Takes ``SyntheticCase`` objects produced by
:mod:`ternary_waring.benchmark_generators`, runs the solver on each,
and aggregates success / failure / timing / algebraic diagnostics.

Preserves the frozen baseline solver logic.
"""

import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .benchmark import diagnose_case
from .benchmark_generators import SyntheticCase
from .solver import solve_waring, WaringResult

# ---------------------------------------------------------------------------
# LargeBenchmarkResult
# ---------------------------------------------------------------------------

@dataclass
class LargeBenchmarkResult:
    """Record for a single synthetic benchmark case.

    Contains the ground truth from :class:`SyntheticCase`, the solver
    outcome, algebraic dimensions, and failure diagnostics when the
    solver does not return a verified decomposition.

    Attributes
    ----------
    case_id
        Stable case identifier (e.g. ``"d04_r03_i0007"``).
    seed
        Case-specific 32-bit seed.
    degree
        Homogeneous degree.
    true_rank
        Number of Waring terms planted.
    catalecticant_lower_bound
        Catalecticant rank lower bound (from generation).
    rank_certified
        ``True`` when lower bound equals *true_rank*.
    solver_success
        ``True`` when ``solve_waring`` returns a verified decomposition.
    recovered_rank
        Rank of the recovered decomposition, or ``None`` on failure.
    rank_correct
        ``True`` when ``recovered_rank == true_rank``, ``False`` when
        they differ, ``None`` when the solver failed.
    selected_p
        Catalecticant split chosen by the solver.
    selected_chart
        Affine chart chosen by the solver.
    residual
        Decomposition residual, or ``None``.
    reconstruction_verified
        ``True`` when the solver''s own residual check passes.
    runtime_seconds
        Wall-clock time for the ``solve_waring`` call.
    quotient_basis_dimension
        Dimension of the quotient-algebra monomial basis, or ``None``.
    multiplication_matrix_dimension
        Size of ``My`` / ``Mz``, or ``None``.
    failure_stage
        Pipeline stage where the solver failed (from ``diagnose_case``).
    failure_reason
        Human-readable error message.
    exception_type
        Exception class name if the solver raised.
    repeated_eigenvalue_detected
        ``True`` when ``diagnose_case`` reports a repeated eigenvalue.
    diagnostics_runtime_seconds
        Wall-clock time for the optional ``diagnose_case`` re-run, or 0.
    """

    # Ground truth from SyntheticCase
    case_id: str
    seed: int
    degree: int
    true_rank: int
    catalecticant_lower_bound: int
    rank_certified: bool

    # Solver outcome
    solver_success: bool = False
    recovered_rank: int | None = None
    rank_correct: bool | None = None
    selected_p: int | None = None
    selected_chart: str | None = None
    residual: float | None = None
    reconstruction_verified: bool = False
    runtime_seconds: float = 0.0

    # Algebraic dimensions
    quotient_basis_dimension: int | None = None
    multiplication_matrix_dimension: int | None = None

    # Failure diagnostics
    failure_stage: str | None = None
    failure_reason: str | None = None
    exception_type: str | None = None
    repeated_eigenvalue_detected: bool = False
    diagnostics_runtime_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Single-case runner
# ---------------------------------------------------------------------------

def run_synthetic_case(
    case: SyntheticCase,
    residual_tol: float = 1e-10,
) -> LargeBenchmarkResult:
    """Run the solver on a single synthetic case and collect all outcomes.

    Parameters
    ----------
    case
        The synthetic case to benchmark.
    residual_tol
        Residual threshold forwarded to :func:`solve_waring`.

    Returns
    -------
    LargeBenchmarkResult
        Complete outcome record.  Never raises.
    """
    result = LargeBenchmarkResult(
        case_id=case.case_id,
        seed=case.seed,
        degree=case.degree,
        true_rank=case.true_rank,
        catalecticant_lower_bound=case.catalecticant_lower_bound,
        rank_certified=case.rank_certified,
    )

    # --- Solver call --------------------------------------------------
    t0 = time.perf_counter()
    solver_result: WaringResult | None = None
    solver_error: Exception | None = None

    try:
        solver_result = solve_waring(case.polynomial, residual_tol=residual_tol)
    except Exception as exc:
        solver_error = exc

    result.runtime_seconds = time.perf_counter() - t0

    if solver_result is not None:
        # Success path.
        result.solver_success = True
        result.recovered_rank = solver_result.rank
        result.rank_correct = (solver_result.rank == case.true_rank)
        result.selected_p = solver_result.p
        result.selected_chart = solver_result.chart
        result.residual = solver_result.residual
        result.reconstruction_verified = (solver_result.residual < residual_tol)
        result.quotient_basis_dimension = len(solver_result.quotient_basis)
        result.multiplication_matrix_dimension = solver_result.My.shape[0]
        return result

    # --- Failure path ------------------------------------------------
    result.solver_success = False
    result.recovered_rank = None
    result.rank_correct = None
    result.reconstruction_verified = False
    result.exception_type = type(solver_error).__name__
    result.failure_reason = str(solver_error)

    # Run diagnostics to extract failure stage and eigenvalue info.
    td0 = time.perf_counter()
    try:
        diag = diagnose_case(
            case.polynomial,
            case.true_rank,
            planted_weights=[complex(w) for w in case.weights],
            planted_factors=case.factors,
        )
        result.failure_stage = diag.first_failure_stage or None
        result.repeated_eigenvalue_detected = diag.is_repeated_eigenvalue
    except Exception:
        # Diagnostics themselves failed; leave fields as None.
        pass
    result.diagnostics_runtime_seconds = time.perf_counter() - td0

    return result


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------

def run_synthetic_benchmark(
    cases: list[SyntheticCase],
    residual_tol: float = 1e-10,
) -> list[LargeBenchmarkResult]:
    """Run the solver on every case in a batch.

    Each case is executed independently; a failure in one case does not
    prevent later cases from running.

    Parameters
    ----------
    cases
        Synthetic cases to benchmark.
    residual_tol
        Forwarded to :func:`run_synthetic_case`.

    Returns
    -------
    list[LargeBenchmarkResult]
        One result per input case, in the same order.
    """
    results: list[LargeBenchmarkResult] = []
    for case in cases:
        rec = run_synthetic_case(case, residual_tol=residual_tol)
        results.append(rec)
    return results


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def summarize_synthetic_benchmark(
    results: list[LargeBenchmarkResult],
) -> dict[str, Any]:
    """Compute summary statistics from synthetic benchmark results.

    Parameters
    ----------
    results
        Benchmark records from :func:`run_synthetic_benchmark`.

    Returns
    -------
    dict
        Summary keyed by metric name, including per-(d,r) breakdown
        and failure-stage counts.
    """
    total = len(results)
    if total == 0:
        return {"total": 0}

    certified = sum(1 for r in results if r.rank_certified)
    successes = sum(1 for r in results if r.solver_success)
    failures = total - successes
    rank_correct_count = sum(
        1 for r in results if r.solver_success and r.rank_correct is True
    )
    recon_verified = sum(1 for r in results if r.reconstruction_verified)

    residuals = [r.residual for r in results if r.residual is not None]
    runtimes = [r.runtime_seconds for r in results if r.runtime_seconds > 0]

    # Failure stage counts.
    failure_stage_counts: dict[str, int] = {}
    for r in results:
        if not r.solver_success and r.failure_stage:
            stage = r.failure_stage
            failure_stage_counts[stage] = failure_stage_counts.get(stage, 0) + 1

    # Per (degree, rank) breakdown.
    by_dr: dict[tuple[int, int], dict] = {}
    for r in results:
        key = (r.degree, r.true_rank)
        if key not in by_dr:
            by_dr[key] = {"total": 0, "success": 0, "certified": 0}
        by_dr[key]["total"] += 1
        if r.solver_success:
            by_dr[key]["success"] += 1
        if r.rank_certified:
            by_dr[key]["certified"] += 1

    return {
        "total": total,
        "certified": certified,
        "solver_successes": successes,
        "solver_failures": failures,
        "rank_correct": rank_correct_count,
        "reconstruction_verified": recon_verified,
        "success_rate": successes / total if total else 0,
        "rank_accuracy": rank_correct_count / successes if successes else 0,
        "mean_residual": float(np.mean(residuals)) if residuals else None,
        "mean_runtime": float(np.mean(runtimes)) if runtimes else None,
        "failure_stage_counts": failure_stage_counts,
        "by_dr": {k: {"total": v["total"], "success": v["success"],
                      "certified": v["certified"],
                      "rate": v["success"] / v["total"]}
                  for k, v in sorted(by_dr.items())},
    }

# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

# Column order for CSV serialization.  Must be kept in sync with
# LargeBenchmarkResult fields.  Any new fields added to the dataclass
# should be appended here to maintain backward-compatible ordering.
_CSV_COLUMNS = [
    "case_id",
    "seed",
    "degree",
    "true_rank",
    "catalecticant_lower_bound",
    "rank_certified",
    "solver_success",
    "recovered_rank",
    "rank_correct",
    "selected_p",
    "selected_chart",
    "residual",
    "reconstruction_verified",
    "runtime_seconds",
    "quotient_basis_dimension",
    "multiplication_matrix_dimension",
    "failure_stage",
    "failure_reason",
    "exception_type",
    "repeated_eigenvalue_detected",
    "diagnostics_runtime_seconds",
]


def _result_to_row(result: LargeBenchmarkResult) -> dict[str, str]:
    """Convert one ``LargeBenchmarkResult`` to a CSV-ready string dict."""
    return {
        "case_id": result.case_id,
        "seed": str(result.seed),
        "degree": str(result.degree),
        "true_rank": str(result.true_rank),
        "catalecticant_lower_bound": str(result.catalecticant_lower_bound),
        "rank_certified": "True" if result.rank_certified else "False",
        "solver_success": "True" if result.solver_success else "False",
        "recovered_rank": str(result.recovered_rank) if result.recovered_rank is not None else "",
        "rank_correct": "True" if result.rank_correct is True else ("False" if result.rank_correct is False else ""),
        "selected_p": str(result.selected_p) if result.selected_p is not None else "",
        "selected_chart": result.selected_chart if result.selected_chart else "",
        "residual": repr(result.residual) if result.residual is not None else "",
        "reconstruction_verified": "True" if result.reconstruction_verified else "False",
        "runtime_seconds": repr(result.runtime_seconds),
        "quotient_basis_dimension": str(result.quotient_basis_dimension) if result.quotient_basis_dimension is not None else "",
        "multiplication_matrix_dimension": str(result.multiplication_matrix_dimension) if result.multiplication_matrix_dimension is not None else "",
        "failure_stage": result.failure_stage if result.failure_stage else "",
        "failure_reason": result.failure_reason if result.failure_reason else "",
        "exception_type": result.exception_type if result.exception_type else "",
        "repeated_eigenvalue_detected": "True" if result.repeated_eigenvalue_detected else "False",
        "diagnostics_runtime_seconds": repr(result.diagnostics_runtime_seconds),
    }


def _row_to_result(row: dict[str, str]) -> LargeBenchmarkResult:
    """Convert a CSV row (string dict) back to ``LargeBenchmarkResult``."""
    def _opt_int(val: str) -> int | None:
        return int(val) if val else None

    def _opt_float(val: str) -> float | None:
        return float(val) if val else None

    def _opt_str(val: str) -> str | None:
        return val if val else None

    def _to_bool(val: str) -> bool:
        return val.strip().lower() == "true"

    rank_correct_str = row.get("rank_correct", "")
    if rank_correct_str == "":
        rank_correct_val: bool | None = None
    else:
        rank_correct_val = _to_bool(rank_correct_str)

    return LargeBenchmarkResult(
        case_id=row["case_id"],
        seed=int(row["seed"]),
        degree=int(row["degree"]),
        true_rank=int(row["true_rank"]),
        catalecticant_lower_bound=int(row["catalecticant_lower_bound"]),
        rank_certified=_to_bool(row["rank_certified"]),
        solver_success=_to_bool(row["solver_success"]),
        recovered_rank=_opt_int(row["recovered_rank"]),
        rank_correct=rank_correct_val,
        selected_p=_opt_int(row["selected_p"]),
        selected_chart=_opt_str(row["selected_chart"]),
        residual=_opt_float(row["residual"]),
        reconstruction_verified=_to_bool(row["reconstruction_verified"]),
        runtime_seconds=float(row["runtime_seconds"]),
        quotient_basis_dimension=_opt_int(row["quotient_basis_dimension"]),
        multiplication_matrix_dimension=_opt_int(row["multiplication_matrix_dimension"]),
        failure_stage=_opt_str(row["failure_stage"]),
        failure_reason=_opt_str(row["failure_reason"]),
        exception_type=_opt_str(row["exception_type"]),
        repeated_eigenvalue_detected=_to_bool(row.get("repeated_eigenvalue_detected", "False")),
        diagnostics_runtime_seconds=float(row.get("diagnostics_runtime_seconds", "0.0")),
    )


def write_benchmark_results_csv(
    results: list[LargeBenchmarkResult],
    path: str,
) -> None:
    """Serialize benchmark results to a CSV file.

    Uses Python''s standard ``csv`` module for correct escaping of
    commas, quotes, and newlines in failure messages.

    Parameters
    ----------
    results
        Benchmark records to write.
    path
        Output CSV file path (overwritten if it exists).
    """
    import csv

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow(_result_to_row(result))


def read_benchmark_results_csv(
    path: str,
) -> list[LargeBenchmarkResult]:
    """Deserialize benchmark results from a CSV file.

    Parameters
    ----------
    path
        CSV file path produced by :func:`write_benchmark_results_csv`.

    Returns
    -------
    list[LargeBenchmarkResult]
        Reconstructed records.
    """
    import csv

    results: list[LargeBenchmarkResult] = []
    with open(path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            results.append(_row_to_result(row))
    return results


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _percent(numerator: int | float, denominator: int) -> float | None:
    """Safe percentage; returns ``None`` when denominator is zero."""
    return numerator / denominator if denominator > 0 else None


def _safe_median(values: list[float]) -> float | None:
    """Median of non-empty list, ``None`` for empty."""
    return float(np.median(values)) if values else None


def analyze_benchmark_results(
    results: list[LargeBenchmarkResult],
) -> dict[str, Any]:
    """Compute structured analysis statistics from benchmark results.

    The returned dictionary is designed so that subsequent summary-CSV
    writers or reporting tools can consume it directly without
    recomputing solver results.

    Parameters
    ----------
    results
        Benchmark records (from runner or CSV round-trip).

    Returns
    -------
    dict
        Nested statistics with keys ``overall``, ``by_degree``,
        ``by_degree_rank``, ``failure_taxonomy``, ``certified``,
        ``uncertified``.
    """
    total = len(results)
    if total == 0:
        return {"total": 0}

    # Convenience subsets.
    certified = [r for r in results if r.rank_certified]
    uncertified = [r for r in results if not r.rank_certified]
    successes = [r for r in results if r.solver_success]
    failures = [r for r in results if not r.solver_success]

    # Runtime: across all cases (solver runtime only).
    runtimes = [r.runtime_seconds for r in results]
    residuals = [r.residual for r in successes if r.residual is not None]
    rank_correct_pool = [r for r in successes if r.rank_correct is True]

    # ---- overall ----------------------------------------------------
    overall = {
        "total_cases": total,
        "certified_cases": len(certified),
        "uncertified_cases": len(uncertified),
        "solver_successes": len(successes),
        "solver_failures": len(failures),
        "solver_success_rate": _percent(len(successes), total),
        "rank_correct_count": len(rank_correct_pool),
        "rank_accuracy_among_successes": _percent(len(rank_correct_pool), len(successes)),
        "rank_correct_over_total": _percent(len(rank_correct_pool), total),
        "reconstruction_verified_count": sum(1 for r in results if r.reconstruction_verified),
        "reconstruction_verified_rate": _percent(sum(1 for r in results if r.reconstruction_verified), total),
        "mean_runtime_seconds": float(np.mean(runtimes)) if runtimes else None,
        "median_runtime_seconds": _safe_median(runtimes),
        "max_runtime_seconds": float(np.max(runtimes)) if runtimes else None,
        "mean_residual": float(np.mean(residuals)) if residuals else None,
        "median_residual": _safe_median(residuals),
        "max_residual": float(np.max(residuals)) if residuals else None,
    }

    # ---- certified subset -------------------------------------------
    cert_successes = [r for r in certified if r.solver_success]
    cert_rc = [r for r in cert_successes if r.rank_correct is True]
    cert_residuals = [r.residual for r in cert_successes if r.residual is not None]
    cert_runtimes = [r.runtime_seconds for r in certified]

    cert_stats = {
        "N": len(certified),
        "solver_success_rate": _percent(len(cert_successes), len(certified)),
        "rank_accuracy": _percent(len(cert_rc), len(cert_successes)),
        "reconstruction_verified_rate": _percent(
            sum(1 for r in certified if r.reconstruction_verified), len(certified),
        ),
        "median_runtime_seconds": _safe_median(cert_runtimes),
        "median_residual": _safe_median(cert_residuals),
    }

    # ---- uncertified subset -----------------------------------------
    uncert_successes = [r for r in uncertified if r.solver_success]
    uncert_rc = [r for r in uncert_successes if r.rank_correct is True]
    uncert_residuals = [r.residual for r in uncert_successes if r.residual is not None]
    uncert_runtimes = [r.runtime_seconds for r in uncertified]

    uncert_stats = {
        "N": len(uncertified),
        "solver_success_rate": _percent(len(uncert_successes), len(uncertified)),
        "rank_accuracy": _percent(len(uncert_rc), len(uncert_successes)),
        "reconstruction_verified_rate": _percent(
            sum(1 for r in uncertified if r.reconstruction_verified), len(uncertified),
        ),
        "median_runtime_seconds": _safe_median(uncert_runtimes),
        "median_residual": _safe_median(uncert_residuals),
    }

    # ---- by degree --------------------------------------------------
    by_degree: dict[int, dict] = {}
    for r in results:
        d = r.degree
        if d not in by_degree:
            by_degree[d] = {
                "N": 0, "certified": 0, "success": 0, "failure": 0,
                "rank_correct": 0, "runtimes": [], "residuals": [],
            }
        slot = by_degree[d]
        slot["N"] += 1
        if r.rank_certified:
            slot["certified"] += 1
        if r.solver_success:
            slot["success"] += 1
            if r.rank_correct is True:
                slot["rank_correct"] += 1
            if r.residual is not None:
                slot["residuals"].append(r.residual)
        else:
            slot["failure"] += 1
        slot["runtimes"].append(r.runtime_seconds)

    by_degree_out: dict[int, dict] = {}
    for d, slot in sorted(by_degree.items()):
        by_degree_out[d] = {
            "N": slot["N"],
            "certified": slot["certified"],
            "success": slot["success"],
            "failure": slot["failure"],
            "success_rate": _percent(slot["success"], slot["N"]),
            "rank_accuracy": _percent(slot["rank_correct"], slot["success"]),
            "median_runtime_seconds": _safe_median(slot["runtimes"]),
            "median_residual": _safe_median(slot["residuals"]),
        }

    # ---- by (degree, rank) ------------------------------------------
    by_dr: dict[tuple[int, int], dict] = {}
    for r in results:
        key = (r.degree, r.true_rank)
        if key not in by_dr:
            by_dr[key] = {
                "N": 0, "certified": 0, "success": 0, "failure": 0,
                "rank_correct": 0, "runtimes": [], "residuals": [],
            }
        slot = by_dr[key]
        slot["N"] += 1
        if r.rank_certified:
            slot["certified"] += 1
        if r.solver_success:
            slot["success"] += 1
            if r.rank_correct is True:
                slot["rank_correct"] += 1
            if r.residual is not None:
                slot["residuals"].append(r.residual)
        else:
            slot["failure"] += 1
        slot["runtimes"].append(r.runtime_seconds)

    by_dr_out: dict[str, dict] = {}
    for (d, rk), slot in sorted(by_dr.items()):
        by_dr_out[f"({d},{rk})"] = {
            "N": slot["N"],
            "certified": slot["certified"],
            "success": slot["success"],
            "failure": slot["failure"],
            "success_rate": _percent(slot["success"], slot["N"]),
            "rank_accuracy": _percent(slot["rank_correct"], slot["success"]),
            "median_runtime_seconds": _safe_median(slot["runtimes"]),
            "median_residual": _safe_median(slot["residuals"]),
        }

    # ---- failure taxonomy -------------------------------------------
    failure_stage_counts: dict[str, int] = {}
    failure_stage_pct: dict[str, float | None] = {}
    for r in failures:
        stage = r.failure_stage or "(unknown)"
        failure_stage_counts[stage] = failure_stage_counts.get(stage, 0) + 1
    for stage, count in failure_stage_counts.items():
        failure_stage_pct[stage] = _percent(count, len(failures))

    failure_taxonomy = {
        "total_failures": len(failures),
        "counts": failure_stage_counts,
        "percentages": failure_stage_pct,
    }

    return {
        "overall": overall,
        "certified": cert_stats,
        "uncertified": uncert_stats,
        "by_degree": by_degree_out,
        "by_degree_rank": by_dr_out,
        "failure_taxonomy": failure_taxonomy,
    }


# ---------------------------------------------------------------------------
# Summary CSV export helpers
# ---------------------------------------------------------------------------

def write_analysis_summary_csv(
    analysis: dict[str, Any],
    output_dir: str,
) -> dict[str, str]:
    """Write analysis summary tables to CSV files in *output_dir*.

    Produces three files:

    * ``overall_summary.csv`` — overall + certified/uncertified strata
    * ``by_degree_summary.csv`` — per-degree statistics
    * ``by_degree_rank_summary.csv`` — per-(d,r) statistics
    * ``failure_taxonomy.csv`` — failure stage counts and percentages

    Parameters
    ----------
    analysis
        Output of :func:`analyze_benchmark_results`.
    output_dir
        Existing directory to write into.

    Returns
    -------
    dict[str, str]
        Mapping of logical name to output file path.
    """
    import csv
    import os

    os.makedirs(output_dir, exist_ok=True)
    paths: dict[str, str] = {}

    # --- overall_summary.csv ---
    overall_path = os.path.join(output_dir, "overall_summary.csv")
    with open(overall_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)

        ov = analysis.get("overall", {})
        w.writerow(["metric", "value"])
        for key, val in ov.items():
            w.writerow([key, val])

        cert = analysis.get("certified", {})
        if cert and cert.get("N", 0) > 0:
            w.writerow([])
            w.writerow(["certified subset", ""])
            for key, val in cert.items():
                w.writerow([f"certified_{key}", val])

        uncert = analysis.get("uncertified", {})
        if uncert and uncert.get("N", 0) > 0:
            w.writerow([])
            w.writerow(["uncertified subset", ""])
            for key, val in uncert.items():
                w.writerow([f"uncertified_{key}", val])
    paths["overall"] = overall_path

    # --- by_degree_summary.csv ---
    by_deg_path = os.path.join(output_dir, "by_degree_summary.csv")
    with open(by_deg_path, "w", newline="", encoding="utf-8") as fh:
        by_deg = analysis.get("by_degree", {})
        if by_deg:
            # Collect all keys from first entry.
            sample = next(iter(by_deg.values()))
            fieldnames = ["degree"] + list(sample.keys())
            w2 = csv.DictWriter(fh, fieldnames=fieldnames)
            w2.writeheader()
            for d, slot in sorted(by_deg.items()):
                row = {"degree": d, **slot}
                w2.writerow(row)
    paths["by_degree"] = by_deg_path

    # --- by_degree_rank_summary.csv ---
    by_dr_path = os.path.join(output_dir, "by_degree_rank_summary.csv")
    with open(by_dr_path, "w", newline="", encoding="utf-8") as fh:
        by_dr = analysis.get("by_degree_rank", {})
        if by_dr:
            sample = next(iter(by_dr.values()))
            fieldnames = ["(d,r)"] + list(sample.keys())
            w2 = csv.DictWriter(fh, fieldnames=fieldnames)
            w2.writeheader()
            for key, slot in sorted(by_dr.items()):
                row = {"(d,r)": key, **slot}
                w2.writerow(row)
    paths["by_degree_rank"] = by_dr_path

    # --- failure_taxonomy.csv ---
    fail_path = os.path.join(output_dir, "failure_taxonomy.csv")
    with open(fail_path, "w", newline="", encoding="utf-8") as fh:
        ft = analysis.get("failure_taxonomy", {})
        w2 = csv.DictWriter(fh, fieldnames=["failure_stage", "count", "percentage"])
        w2.writeheader()
        for stage, count in sorted(ft.get("counts", {}).items(), key=lambda x: -x[1]):
            pct = ft.get("percentages", {}).get(stage)
            w2.writerow({
                "failure_stage": stage,
                "count": count,
                "percentage": f"{pct:.4f}" if pct is not None else "",
            })
    paths["failure_taxonomy"] = fail_path

    return paths

# ---------------------------------------------------------------------------
# Pilot benchmark infrastructure
# ---------------------------------------------------------------------------

from dataclasses import dataclass


@dataclass
class PilotConfig:
    """Configuration for a pilot benchmark run.

    Attributes
    ----------
    global_seed
        Top-level seed for reproducibility.
    degrees
        Degrees to explore.
    ranks_by_degree
        Mapping ``degree -> list[rank]`` defining per-degree rank cells.
    generation_samples_per_cell
        Number of cases to generate per ``(d, r)`` cell in Stage A.
    solver_samples_per_cell
        Number of cases to solve per selected cell in Stage B
        (drawn from the Stage A pool).
    cert_strong_threshold
        Certification rate >= this → ``"strong_candidate"``.
    cert_poor_threshold
        Certification rate < this → ``"poor_certification"``.
    runtime_heavy_threshold_seconds
        Median solver runtime > this → ``"runtime_heavy"`` flag.
    stage_b_include_borderline
        If True, include borderline cells in Stage B solver run
        (in addition to strong_candidate).
    stage_b_max_borderline_cells
        Maximum number of borderline cells to include in Stage B.
    """

    global_seed: int = 2026
    degrees: list[int] = field(default_factory=lambda: [3, 4, 5, 6, 7, 8])
    ranks_by_degree: dict[int, list[int]] = field(default_factory=dict)
    generation_samples_per_cell: int = 10
    solver_samples_per_cell: int = 10
    cert_strong_threshold: float = 0.8
    cert_poor_threshold: float = 0.3
    runtime_heavy_threshold_seconds: float = 5.0
    stage_b_include_borderline: bool = True
    stage_b_max_borderline_cells: int = 3


# Default exploratory grid (heuristic, not a mathematical claim).
_DEFAULT_RANKS_BY_DEGREE: dict[int, list[int]] = {
    3: [1, 2, 3, 4, 5],
    4: [1, 2, 3, 4, 5, 6, 7],
    5: [1, 2, 3, 4, 5, 6, 7, 8],
    6: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    7: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    8: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
}


def default_pilot_config() -> PilotConfig:
    """Return the default pilot configuration."""
    return PilotConfig(
        global_seed=2026,
        degrees=[3, 4, 5, 6, 7, 8],
        ranks_by_degree=dict(_DEFAULT_RANKS_BY_DEGREE),
    )


# ---------------------------------------------------------------------------
# Stage A: generation + certification scan
# ---------------------------------------------------------------------------

def _classify_cell(cert_rate: float, config: PilotConfig) -> str:
    """Assign a candidate-status label based on certification rate."""
    if cert_rate >= config.cert_strong_threshold:
        return "strong_candidate"
    if cert_rate < config.cert_poor_threshold:
        return "poor_certification"
    return "borderline"


def run_stage_a_certification_scan(
    config: PilotConfig,
) -> list[dict]:
    """Generate cases for every (d,r) cell and compute certification stats.

    Does **not** call the solver.  Only generates polynomials and
    computes the Catalecticant rank lower bound.

    Parameters
    ----------
    config
        Pilot configuration.

    Returns
    -------
    list[dict]
        One dict per (d,r) cell with keys: ``degree``, ``true_rank``,
        ``N_generated``, ``certified_count``, ``certification_rate``,
        ``mean_lower_bound``, ``min_lower_bound``, ``max_lower_bound``,
        ``candidate_status``, ``lower_bounds`` (list).
    """
    from .benchmark_generators import generate_synthetic_case

    rows: list[dict] = []

    for degree in config.degrees:
        ranks = config.ranks_by_degree.get(degree, [])
        for rank in ranks:
            lbs: list[int] = []
            certified = 0

            for case_index in range(config.generation_samples_per_cell):
                sc = generate_synthetic_case(
                    degree, rank, config.global_seed, case_index,
                )
                lbs.append(sc.catalecticant_lower_bound)
                if sc.rank_certified:
                    certified += 1

            N = len(lbs)
            cert_rate = certified / N if N > 0 else 0.0

            rows.append({
                "degree": degree,
                "true_rank": rank,
                "N_generated": N,
                "certified_count": certified,
                "certification_rate": cert_rate,
                "mean_lower_bound": float(np.mean(lbs)) if lbs else 0.0,
                "min_lower_bound": int(np.min(lbs)) if lbs else 0,
                "max_lower_bound": int(np.max(lbs)) if lbs else 0,
                "candidate_status": _classify_cell(cert_rate, config),
                "lower_bounds": lbs,
            })

    return rows


def write_stage_a_csv(rows: list[dict], path: str) -> None:
    """Write Stage A certification scan to CSV."""
    import csv

    cols = [
        "degree", "true_rank", "N_generated", "certified_count",
        "certification_rate", "mean_lower_bound", "min_lower_bound",
        "max_lower_bound", "candidate_status",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: row[k] for k in cols})


# ---------------------------------------------------------------------------
# Stage B: solver pilot
# ---------------------------------------------------------------------------

def run_stage_b_solver_pilot(
    config: PilotConfig,
    stage_a_rows: list[dict],
    results_dir: str,
) -> list[LargeBenchmarkResult]:
    """Run solver on selected cells from the Stage A certification scan.

    Only ``strong_candidate`` cells (and optionally a few
    ``borderline`` cells) are included.  The solver re-generates the
    exact same ``SyntheticCase`` objects used in Stage A by seed, so
    no Stage A case objects need to be persisted.

    If a raw CSV from a previous run exists, already-completed
    ``case_id`` entries are skipped (resumability).

    Parameters
    ----------
    config
        Pilot configuration.
    stage_a_rows
        Output of :func:`run_stage_a_certification_scan`.
    results_dir
        Directory for output CSVs.

    Returns
    -------
    list[LargeBenchmarkResult]
        Solver results for all executed cases.
    """
    import csv
    import os

    from .benchmark_generators import generate_synthetic_case

    os.makedirs(results_dir, exist_ok=True)
    raw_csv_path = os.path.join(results_dir, "raw_solver_results.csv")

    # Resume: load already-completed case_ids.
    completed_ids: set[str] = set()
    if os.path.isfile(raw_csv_path):
        with open(raw_csv_path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                cid = row.get("case_id", "")
                if cid:
                    completed_ids.add(cid)

    # Select cells for Stage B.
    selected: list[dict] = []
    borderline_cells: list[dict] = []

    for row in stage_a_rows:
        status = row["candidate_status"]
        if status == "strong_candidate":
            selected.append(row)
        elif status == "borderline":
            borderline_cells.append(row)

    if config.stage_b_include_borderline:
        borderline_cells.sort(key=lambda r: -r["certification_rate"])
        selected.extend(borderline_cells[:config.stage_b_max_borderline_cells])

    results: list[LargeBenchmarkResult] = []

    # Determine max rank solvable: need rank < dim(S_p) for some p.
    from .multi_index import ternary_monomials
    max_solvable_rank: dict[int, int] = {}
    for d in config.degrees:
        max_p = d // 2
        if max_p < 1:
            max_solvable_rank[d] = 0
        else:
            max_solvable_rank[d] = len(ternary_monomials(max_p)) - 1

    for cell in selected:
        d = cell["degree"]
        r = cell["true_rank"]
        status = cell["candidate_status"]

        n_to_run = min(config.solver_samples_per_cell, cell["N_generated"])
        if r > max_solvable_rank.get(d, 0):
            print(f"  [d={d}, r={r}]  skip (r > max solvable {max_solvable_rank[d]})")
            continue

        cell_done = 0
        cell_success = 0

        for case_index in range(n_to_run):
            sc = generate_synthetic_case(d, r, config.global_seed, case_index)
            if sc.case_id in completed_ids:
                cell_done += 1
                continue

            result = run_synthetic_case(sc)
            results.append(result)

            # Stream to CSV incrementally for resumability.
            file_exists = os.path.isfile(raw_csv_path)
            with open(raw_csv_path, "a" if file_exists else "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=_CSV_COLUMNS)
                if not file_exists:
                    w.writeheader()
                w.writerow(_result_to_row(result))
            completed_ids.add(sc.case_id)

            if result.solver_success:
                cell_success += 1
            cell_done += 1

        n_new = n_to_run - (cell_done - n_to_run)  # approximate
        print(
            f"  [d={d}, r={r}]  {status}  "
            f"success={cell_success}/{n_to_run}  "
            f"new={n_new}"
        )

    return results


# ---------------------------------------------------------------------------
# Pilot grid recommendation
# ---------------------------------------------------------------------------

def generate_pilot_grid_recommendation(
    stage_a_rows: list[dict],
    stage_b_results: list[LargeBenchmarkResult] | None = None,
) -> list[dict]:
    """Generate a recommendation table for the formal benchmark grid.

    Each (d,r) cell receives a recommendation label based on
    certification rate, solver success, and runtime:

    * ``"include"`` — suitable for the full benchmark.
    * ``"include_low_samples"`` — marginally suitable.
    * ``"exclude_poor_cert"`` — certification too low.
    * ``"exclude_low_success"`` — solver success too low.
    * ``"exclude_runtime"`` — runtime too high.

    Parameters
    ----------
    stage_a_rows
        Output of :func:`run_stage_a_certification_scan`.
    stage_b_results
        Solver results, if Stage B was run.

    Returns
    -------
    list[dict]
        One per (d,r) cell with recommendation fields.
    """
    # Index Stage B by (d, r).
    b_index: dict[tuple[int, int], dict] = {}
    if stage_b_results:
        for r in stage_b_results:
            key = (r.degree, r.true_rank)
            if key not in b_index:
                b_index[key] = {"success": 0, "total": 0, "runtimes": []}
            slot = b_index[key]
            slot["total"] += 1
            if r.solver_success:
                slot["success"] += 1
            slot["runtimes"].append(r.runtime_seconds)

    rows: list[dict] = []
    for cell in stage_a_rows:
        d = cell["degree"]
        r = cell["true_rank"]
        cert_rate = cell["certification_rate"]

        bs = b_index.get((d, r))
        solver_success_rate = bs["success"] / bs["total"] if bs and bs["total"] > 0 else None
        median_rt = float(np.median(bs["runtimes"])) if bs and bs["runtimes"] else None

        # Heuristic recommendation rules.
        if cert_rate < 0.3:
            recommendation = "exclude_poor_cert"
            reason = f"certification_rate={cert_rate:.2f}"
        elif solver_success_rate is not None and solver_success_rate < 0.3:
            recommendation = "exclude_low_success"
            reason = f"solver_success_rate={solver_success_rate:.2f}"
        elif median_rt is not None and median_rt > 5.0:
            recommendation = "exclude_runtime"
            reason = f"median_runtime={median_rt:.1f}s"
        elif solver_success_rate is not None and solver_success_rate < 0.6:
            recommendation = "include_low_samples"
            reason = f"solver_success_rate={solver_success_rate:.2f}"
        else:
            recommendation = "include"
            reason = ""

        rows.append({
            "degree": d,
            "true_rank": r,
            "certification_rate": cert_rate,
            "candidate_status": cell["candidate_status"],
            "solver_success_rate": solver_success_rate,
            "median_runtime_seconds": median_rt,
            "recommendation": recommendation,
            "reason": reason,
        })

    return rows


def write_pilot_recommendation_csv(rows: list[dict], path: str) -> None:
    """Write pilot grid recommendation to CSV."""
    import csv

    cols = [
        "degree", "true_rank", "certification_rate", "candidate_status",
        "solver_success_rate", "median_runtime_seconds",
        "recommendation", "reason",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in cols})
