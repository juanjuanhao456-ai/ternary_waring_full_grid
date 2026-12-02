"""Shared-polynomial comparison of Double Vandermonde and baseline solvers."""

import time
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral
from unittest.mock import patch

import numpy as np

from .. import rank_diagnostics
from ..rank_diagnostics import catalecticant_rank_lower_bound
from ..solver import solve_waring
from .benchmark import DoubleVandermondeBenchmarkCase
from .mn_search import solve_double_vandermonde_auto_mn


@dataclass(frozen=True)
class SolverComparisonMetrics:
    """Comparable metrics for one solver on one shared polynomial."""

    success: bool
    recovered_rank: int | None
    polynomial_residual: float | None
    runtime_seconds: float
    failure_stage: str | None
    failure_reason: str | None
    rank_gap: int | None
    certified_optimal: bool


@dataclass(frozen=True)
class DoubleVandermondeBaselineComparisonResult:
    """Outcomes from both solvers plus one shared Catalecticant lower bound."""

    case_id: str
    structure_class: str
    degree: int
    planted_nnz: int
    rank_lower_bound: int | None
    lower_bound_evaluable: bool
    double_vandermonde: SolverComparisonMetrics
    baseline: SolverComparisonMetrics


def _rank_metrics(
    *,
    success: bool,
    recovered_rank: object,
    rank_lower_bound: int | None,
) -> tuple[int | None, int | None, bool]:
    """Normalize a recovered rank and derive its lower-bound certificate."""
    if (
        not success
        or isinstance(recovered_rank, bool)
        or not isinstance(recovered_rank, Integral)
        or recovered_rank < 0
    ):
        return None, None, False
    normalized_rank = int(recovered_rank)
    if rank_lower_bound is None:
        return normalized_rank, None, False
    rank_gap = normalized_rank - rank_lower_bound
    return normalized_rank, rank_gap, rank_gap == 0


def _solver_failure(error: Exception, runtime_seconds: float) -> SolverComparisonMetrics:
    """Convert an isolated solver exception to comparable failure metrics."""
    return SolverComparisonMetrics(
        success=False,
        recovered_rank=None,
        polynomial_residual=None,
        runtime_seconds=runtime_seconds,
        failure_stage=None,
        failure_reason=f"{type(error).__name__}: {error}",
        rank_gap=None,
        certified_optimal=False,
    )


def _run_double_vandermonde(
    case: DoubleVandermondeBenchmarkCase,
    *,
    rank_lower_bound: int | None,
    max_m: int,
    max_n: int,
    n_starts: int,
    residual_tol: float,
) -> SolverComparisonMetrics:
    """Run the frozen Double Vandermonde solver and normalize its outcome."""
    started = time.perf_counter()
    try:
        result = solve_double_vandermonde_auto_mn(
            case.polynomial,
            max_m=max_m,
            max_n=max_n,
            n_starts=n_starts,
            seed=case.case_seed,
            residual_tol=residual_tol,
        )
    except Exception as error:
        return _solver_failure(error, time.perf_counter() - started)

    runtime_seconds = time.perf_counter() - started
    success = bool(result.success)
    recovered_rank, rank_gap, certified = _rank_metrics(
        success=success,
        recovered_rank=result.nnz,
        rank_lower_bound=rank_lower_bound,
    )
    return SolverComparisonMetrics(
        success=success,
        recovered_rank=recovered_rank,
        polynomial_residual=(
            float(result.polynomial_residual)
            if result.polynomial_residual is not None
            else None
        ),
        runtime_seconds=runtime_seconds,
        failure_stage=None,
        failure_reason=None if success else result.message,
        rank_gap=rank_gap,
        certified_optimal=certified,
    )


def _run_baseline(
    case: DoubleVandermondeBenchmarkCase,
    *,
    lower_bound_payload: tuple[int, dict[int, int]] | None,
    lower_bound_error: Exception | None,
    residual_tol: float,
) -> SolverComparisonMetrics:
    """Run ``solve_waring`` while reusing the comparison's cached bound."""
    patch_kwargs: dict[str, object]
    if lower_bound_payload is not None:
        patch_kwargs = {"return_value": lower_bound_payload}
    else:
        patch_kwargs = {
            "side_effect": lower_bound_error
            or RuntimeError("Catalecticant lower bound unavailable")
        }

    started = time.perf_counter()
    try:
        with patch.object(
            rank_diagnostics,
            "catalecticant_rank_lower_bound",
            **patch_kwargs,
        ):
            result = solve_waring(
                case.polynomial,
                residual_tol=residual_tol,
            )
    except Exception as error:
        return _solver_failure(error, time.perf_counter() - started)

    runtime_seconds = time.perf_counter() - started
    recovered_rank, rank_gap, certified = _rank_metrics(
        success=True,
        recovered_rank=result.rank,
        rank_lower_bound=(
            lower_bound_payload[0] if lower_bound_payload is not None else None
        ),
    )
    return SolverComparisonMetrics(
        success=True,
        recovered_rank=recovered_rank,
        polynomial_residual=float(result.residual),
        runtime_seconds=runtime_seconds,
        failure_stage=None,
        failure_reason=None,
        rank_gap=rank_gap,
        certified_optimal=certified,
    )


def benchmark_double_vandermonde_against_baseline_case(
    case: DoubleVandermondeBenchmarkCase,
    *,
    max_m: int = 3,
    max_n: int = 3,
    n_starts: int = 8,
    residual_tol: float = 1e-8,
) -> DoubleVandermondeBaselineComparisonResult:
    """Run both solvers on exactly the same polynomial with one rank bound."""
    if not isinstance(case, DoubleVandermondeBenchmarkCase):
        raise TypeError("case must be a DoubleVandermondeBenchmarkCase")

    lower_bound_payload: tuple[int, dict[int, int]] | None = None
    lower_bound_error: Exception | None = None
    try:
        raw_lower_bound, ranks_by_p = catalecticant_rank_lower_bound(
            case.polynomial
        )
        if (
            isinstance(raw_lower_bound, bool)
            or not isinstance(raw_lower_bound, Integral)
            or raw_lower_bound < 0
        ):
            raise ValueError("invalid Catalecticant rank lower bound")
        lower_bound_payload = (int(raw_lower_bound), dict(ranks_by_p))
    except Exception as error:
        lower_bound_error = error

    rank_lower_bound = (
        lower_bound_payload[0] if lower_bound_payload is not None else None
    )
    double_vandermonde = _run_double_vandermonde(
        case,
        rank_lower_bound=rank_lower_bound,
        max_m=max_m,
        max_n=max_n,
        n_starts=n_starts,
        residual_tol=residual_tol,
    )
    baseline = _run_baseline(
        case,
        lower_bound_payload=lower_bound_payload,
        lower_bound_error=lower_bound_error,
        residual_tol=residual_tol,
    )
    return DoubleVandermondeBaselineComparisonResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        planted_nnz=case.true_nnz,
        rank_lower_bound=rank_lower_bound,
        lower_bound_evaluable=rank_lower_bound is not None,
        double_vandermonde=double_vandermonde,
        baseline=baseline,
    )


def _comparison_failure_result(
    case: DoubleVandermondeBenchmarkCase,
    error: Exception,
) -> DoubleVandermondeBaselineComparisonResult:
    """Isolate an unexpected comparison-runner error to one case."""
    failure = _solver_failure(error, 0.0)
    return DoubleVandermondeBaselineComparisonResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        planted_nnz=case.true_nnz,
        rank_lower_bound=None,
        lower_bound_evaluable=False,
        double_vandermonde=failure,
        baseline=failure,
    )


def run_double_vandermonde_baseline_comparison(
    cases: Iterable[DoubleVandermondeBenchmarkCase],
    *,
    max_m: int = 3,
    max_n: int = 3,
    n_starts: int = 8,
    residual_tol: float = 1e-8,
) -> list[DoubleVandermondeBaselineComparisonResult]:
    """Run comparison cases in order without cross-case failure propagation."""
    results: list[DoubleVandermondeBaselineComparisonResult] = []
    for case in cases:
        try:
            result = benchmark_double_vandermonde_against_baseline_case(
                case,
                max_m=max_m,
                max_n=max_n,
                n_starts=n_starts,
                residual_tol=residual_tol,
            )
        except Exception as error:
            result = _comparison_failure_result(case, error)
        results.append(result)
    return results


def _finite(values: Iterable[float | int | None]) -> list[float]:
    """Collect finite numeric summary values."""
    return [
        float(value)
        for value in values
        if value is not None and np.isfinite(value)
    ]


def _solver_summary(
    records: list[DoubleVandermondeBaselineComparisonResult],
    attribute: str,
) -> dict[str, int | float | None]:
    """Summarize one solver across one comparison population."""
    metrics = [getattr(record, attribute) for record in records]
    total = len(metrics)
    success_count = sum(metric.success for metric in metrics)
    gaps = _finite(metric.rank_gap for metric in metrics)
    residuals = _finite(metric.polynomial_residual for metric in metrics)
    runtimes = _finite(metric.runtime_seconds for metric in metrics)
    certified_count = sum(metric.certified_optimal for metric in metrics)
    return {
        "total": total,
        "success_count": success_count,
        "success_rate": success_count / total if total else None,
        "rank_gap_evaluable_count": len(gaps),
        "certified_optimal_count": certified_count,
        "certified_optimal_rate": (
            certified_count / len(gaps) if gaps else None
        ),
        "median_rank_gap": float(np.median(gaps)) if gaps else None,
        "max_rank_gap": max(gaps) if gaps else None,
        "median_polynomial_residual": (
            float(np.median(residuals)) if residuals else None
        ),
        "median_runtime_seconds": (
            float(np.median(runtimes)) if runtimes else None
        ),
    }


def _comparison_group_summary(
    records: list[DoubleVandermondeBaselineComparisonResult],
) -> dict[str, object]:
    """Return side-by-side summaries for one result group."""
    rank_differences = [
        record.double_vandermonde.recovered_rank
        - record.baseline.recovered_rank
        for record in records
        if record.double_vandermonde.success
        and record.baseline.success
        and record.double_vandermonde.recovered_rank is not None
        and record.baseline.recovered_rank is not None
    ]
    difference_counts = {
        str(difference): rank_differences.count(difference)
        for difference in sorted(set(rank_differences))
    }
    return {
        "double_vandermonde": _solver_summary(records, "double_vandermonde"),
        "baseline": _solver_summary(records, "baseline"),
        "rank_difference_definition": (
            "double_vandermonde_recovered_rank - baseline_recovered_rank"
        ),
        "rank_difference_evaluable_count": len(rank_differences),
        "rank_difference_counts": difference_counts,
        "median_rank_difference": (
            float(np.median(rank_differences)) if rank_differences else None
        ),
        "min_rank_difference": (
            min(rank_differences) if rank_differences else None
        ),
        "max_rank_difference": (
            max(rank_differences) if rank_differences else None
        ),
    }


def summarize_double_vandermonde_baseline_comparison(
    results: Iterable[DoubleVandermondeBaselineComparisonResult],
) -> dict[str, object]:
    """Summarize both solvers overall, by degree, and by structure."""
    records = list(results)
    return {
        "overall": _comparison_group_summary(records),
        "by_degree": {
            degree: _comparison_group_summary(
                [record for record in records if record.degree == degree]
            )
            for degree in sorted({record.degree for record in records})
        },
        "by_structure_class": {
            structure: _comparison_group_summary(
                [
                    record
                    for record in records
                    if record.structure_class == structure
                ]
            )
            for structure in sorted(
                {record.structure_class for record in records}
            )
        },
    }


__all__ = [
    "DoubleVandermondeBaselineComparisonResult",
    "SolverComparisonMetrics",
    "benchmark_double_vandermonde_against_baseline_case",
    "run_double_vandermonde_baseline_comparison",
    "summarize_double_vandermonde_baseline_comparison",
]
