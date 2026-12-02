"""Ablation benchmark for the frozen Double Vandermonde solver.

The benchmark consumes the existing seed-2033 comparison manifest.  It does
not generate solver-specific polynomials and does not alter any numerical
solver implementation.
"""

import time
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..rank_diagnostics import catalecticant_rank_lower_bound
from .benchmark import DoubleVandermondeBenchmarkCase
from .mn_search import solve_double_vandermonde_auto_mn
from .solver import solve_double_vandermonde_polynomial_auto_init


FULL = "full"
SINGLE_START = "single_start"
FIXED_GRID = "fixed_grid"
NO_PRUNING = "no_pruning"
ABLATION_VARIANTS = (FULL, SINGLE_START, FIXED_GRID, NO_PRUNING)

NO_PRUNING_UNAVAILABLE_REASON = (
    "The frozen solver has no safe API for disabling support pruning; "
    "this variant is intentionally unavailable."
)


@dataclass(frozen=True)
class DoubleVandermondeAblationVariantResult:
    """Metrics for one ablation variant on one shared polynomial."""

    variant: str
    available: bool
    success: bool
    recovered_nnz: int | None
    selected_m: int | None
    selected_n: int | None
    polynomial_residual: float | None
    runtime_seconds: float
    rank_lower_bound: int | None
    rank_gap: int | None
    certified_optimal: bool
    failure_reason: str | None


@dataclass(frozen=True)
class DoubleVandermondeAblationResult:
    """All variant outcomes for one case and one shared lower bound."""

    case_id: str
    structure_class: str
    degree: int
    planted_nnz: int
    rank_lower_bound: int | None
    lower_bound_evaluable: bool
    variants: tuple[DoubleVandermondeAblationVariantResult, ...]


def _rank_metrics(
    *, success: bool, recovered_nnz: object, rank_lower_bound: int | None
) -> tuple[int | None, int | None, bool]:
    if (
        not success
        or isinstance(recovered_nnz, bool)
        or not isinstance(recovered_nnz, Integral)
        or recovered_nnz < 0
    ):
        return None, None, False
    nnz = int(recovered_nnz)
    if rank_lower_bound is None:
        return nnz, None, False
    gap = nnz - rank_lower_bound
    return nnz, gap, gap == 0


def _unavailable_no_pruning(
    rank_lower_bound: int | None,
) -> DoubleVandermondeAblationVariantResult:
    return DoubleVandermondeAblationVariantResult(
        variant=NO_PRUNING,
        available=False,
        success=False,
        recovered_nnz=None,
        selected_m=None,
        selected_n=None,
        polynomial_residual=None,
        runtime_seconds=0.0,
        rank_lower_bound=rank_lower_bound,
        rank_gap=None,
        certified_optimal=False,
        failure_reason=NO_PRUNING_UNAVAILABLE_REASON,
    )


def _failure_result(
    variant: str,
    error: Exception,
    runtime_seconds: float,
    rank_lower_bound: int | None,
    *,
    selected_m: int | None = None,
    selected_n: int | None = None,
) -> DoubleVandermondeAblationVariantResult:
    return DoubleVandermondeAblationVariantResult(
        variant=variant,
        available=True,
        success=False,
        recovered_nnz=None,
        selected_m=selected_m,
        selected_n=selected_n,
        polynomial_residual=None,
        runtime_seconds=runtime_seconds,
        rank_lower_bound=rank_lower_bound,
        rank_gap=None,
        certified_optimal=False,
        failure_reason=f"{type(error).__name__}: {error}",
    )


def _result_from_solver(
    variant: str,
    solver_result: object,
    runtime_seconds: float,
    rank_lower_bound: int | None,
    *,
    selected_m: int,
    selected_n: int,
) -> DoubleVandermondeAblationVariantResult:
    success = bool(getattr(solver_result, "success"))
    recovered_nnz, rank_gap, certified = _rank_metrics(
        success=success,
        recovered_nnz=getattr(solver_result, "nnz"),
        rank_lower_bound=rank_lower_bound,
    )
    residual = getattr(solver_result, "polynomial_residual", None)
    message = getattr(solver_result, "message", None)
    return DoubleVandermondeAblationVariantResult(
        variant=variant,
        available=True,
        success=success,
        recovered_nnz=recovered_nnz,
        selected_m=selected_m,
        selected_n=selected_n,
        polynomial_residual=float(residual) if residual is not None else None,
        runtime_seconds=runtime_seconds,
        rank_lower_bound=rank_lower_bound,
        rank_gap=rank_gap,
        certified_optimal=certified,
        failure_reason=None if success else str(message or "Solver failed."),
    )


def _run_auto_mn_variant(
    case: DoubleVandermondeBenchmarkCase,
    *,
    variant: str,
    n_starts: int,
    rank_lower_bound: int | None,
    max_m: int,
    max_n: int,
    residual_tol: float,
) -> DoubleVandermondeAblationVariantResult:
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
        return _failure_result(
            variant,
            error,
            time.perf_counter() - started,
            rank_lower_bound,
        )
    return _result_from_solver(
        variant,
        result,
        time.perf_counter() - started,
        rank_lower_bound,
        selected_m=int(result.selected_m),
        selected_n=int(result.selected_n),
    )


def _run_fixed_grid_variant(
    case: DoubleVandermondeBenchmarkCase,
    *,
    rank_lower_bound: int | None,
    fixed_m: int,
    fixed_n: int,
    n_starts: int,
    residual_tol: float,
) -> DoubleVandermondeAblationVariantResult:
    started = time.perf_counter()
    try:
        result = solve_double_vandermonde_polynomial_auto_init(
            case.polynomial,
            m=fixed_m,
            n=fixed_n,
            n_starts=n_starts,
            seed=case.case_seed,
            residual_tol=residual_tol,
        )
    except Exception as error:
        return _failure_result(
            FIXED_GRID,
            error,
            time.perf_counter() - started,
            rank_lower_bound,
            selected_m=fixed_m,
            selected_n=fixed_n,
        )
    return _result_from_solver(
        FIXED_GRID,
        result,
        time.perf_counter() - started,
        rank_lower_bound,
        selected_m=fixed_m,
        selected_n=fixed_n,
    )


def compute_double_vandermonde_ablation_rank_lower_bound(
    case: DoubleVandermondeBenchmarkCase,
) -> int | None:
    """Compute one safe shared lower bound for an ablation case."""
    if not isinstance(case, DoubleVandermondeBenchmarkCase):
        raise TypeError("case must be a DoubleVandermondeBenchmarkCase")
    try:
        raw_bound, _ = catalecticant_rank_lower_bound(case.polynomial)
        if (
            isinstance(raw_bound, bool)
            or not isinstance(raw_bound, Integral)
            or raw_bound < 0
        ):
            raise ValueError("invalid Catalecticant rank lower bound")
        return int(raw_bound)
    except Exception:
        return None


def benchmark_double_vandermonde_ablation_variant(
    case: DoubleVandermondeBenchmarkCase,
    variant: str,
    *,
    rank_lower_bound: int | None,
    max_m: int = 3,
    max_n: int = 3,
    full_n_starts: int = 8,
    fixed_m: int = 3,
    fixed_n: int = 3,
    residual_tol: float = 1e-8,
) -> DoubleVandermondeAblationVariantResult:
    """Run one named variant using a caller-supplied shared lower bound."""
    if not isinstance(case, DoubleVandermondeBenchmarkCase):
        raise TypeError("case must be a DoubleVandermondeBenchmarkCase")
    if variant == FULL:
        return _run_auto_mn_variant(
            case,
            variant=FULL,
            n_starts=full_n_starts,
            rank_lower_bound=rank_lower_bound,
            max_m=max_m,
            max_n=max_n,
            residual_tol=residual_tol,
        )
    if variant == SINGLE_START:
        return _run_auto_mn_variant(
            case,
            variant=SINGLE_START,
            n_starts=1,
            rank_lower_bound=rank_lower_bound,
            max_m=max_m,
            max_n=max_n,
            residual_tol=residual_tol,
        )
    if variant == FIXED_GRID:
        return _run_fixed_grid_variant(
            case,
            rank_lower_bound=rank_lower_bound,
            fixed_m=fixed_m,
            fixed_n=fixed_n,
            n_starts=full_n_starts,
            residual_tol=residual_tol,
        )
    if variant == NO_PRUNING:
        return _unavailable_no_pruning(rank_lower_bound)
    raise ValueError(f"unknown ablation variant: {variant!r}")


def benchmark_double_vandermonde_ablation_case(
    case: DoubleVandermondeBenchmarkCase,
    *,
    max_m: int = 3,
    max_n: int = 3,
    full_n_starts: int = 8,
    fixed_m: int = 3,
    fixed_n: int = 3,
    residual_tol: float = 1e-8,
) -> DoubleVandermondeAblationResult:
    """Run all safe ablations on one shared comparison-manifest case."""
    if not isinstance(case, DoubleVandermondeBenchmarkCase):
        raise TypeError("case must be a DoubleVandermondeBenchmarkCase")

    rank_lower_bound = compute_double_vandermonde_ablation_rank_lower_bound(case)
    variants = tuple(
        benchmark_double_vandermonde_ablation_variant(
            case,
            variant,
            rank_lower_bound=rank_lower_bound,
            max_m=max_m,
            max_n=max_n,
            full_n_starts=full_n_starts,
            fixed_m=fixed_m,
            fixed_n=fixed_n,
            residual_tol=residual_tol,
        )
        for variant in ABLATION_VARIANTS
    )
    return DoubleVandermondeAblationResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        planted_nnz=case.true_nnz,
        rank_lower_bound=rank_lower_bound,
        lower_bound_evaluable=rank_lower_bound is not None,
        variants=variants,
    )


def _case_failure_result(
    case: DoubleVandermondeBenchmarkCase,
    error: Exception,
) -> DoubleVandermondeAblationResult:
    variants = tuple(
        _failure_result(variant, error, 0.0, None)
        if variant != NO_PRUNING
        else _unavailable_no_pruning(None)
        for variant in ABLATION_VARIANTS
    )
    return DoubleVandermondeAblationResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        planted_nnz=case.true_nnz,
        rank_lower_bound=None,
        lower_bound_evaluable=False,
        variants=variants,
    )


def run_double_vandermonde_ablation_benchmark(
    cases: Iterable[DoubleVandermondeBenchmarkCase],
    **kwargs: object,
) -> list[DoubleVandermondeAblationResult]:
    """Run ablation cases in order with case-level failure isolation."""
    results: list[DoubleVandermondeAblationResult] = []
    for case in cases:
        try:
            result = benchmark_double_vandermonde_ablation_case(case, **kwargs)
        except Exception as error:
            result = _case_failure_result(case, error)
        results.append(result)
    return results


def _finite(values: Iterable[float | int | None]) -> list[float]:
    return [
        float(value)
        for value in values
        if value is not None and np.isfinite(value)
    ]


def _variant_summary(
    metrics: list[DoubleVandermondeAblationVariantResult],
) -> dict[str, int | float | None]:
    available = [metric for metric in metrics if metric.available]
    successes = [metric for metric in available if metric.success]
    gaps = _finite(metric.rank_gap for metric in successes)
    nnz = _finite(metric.recovered_nnz for metric in successes)
    residuals = _finite(metric.polynomial_residual for metric in successes)
    runtimes = _finite(metric.runtime_seconds for metric in available)
    certified_count = sum(metric.certified_optimal for metric in successes)
    return {
        "total": len(metrics),
        "available_count": len(available),
        "success_count": len(successes),
        "success_rate": len(successes) / len(available) if available else None,
        "rank_gap_evaluable_count": len(gaps),
        "certified_optimal_count": certified_count,
        "certified_optimal_rate": (
            certified_count / len(gaps) if gaps else None
        ),
        "median_rank_gap": float(np.median(gaps)) if gaps else None,
        "max_rank_gap": max(gaps) if gaps else None,
        "median_recovered_nnz": float(np.median(nnz)) if nnz else None,
        "median_polynomial_residual": (
            float(np.median(residuals)) if residuals else None
        ),
        "median_runtime_seconds": (
            float(np.median(runtimes)) if runtimes else None
        ),
    }


def _difference(value: object, baseline: object) -> float | None:
    if value is None or baseline is None:
        return None
    return float(value) - float(baseline)


def summarize_double_vandermonde_ablation_benchmark(
    results: Iterable[DoubleVandermondeAblationResult],
) -> dict[str, object]:
    """Compare each safe variant and its aggregate change relative to full."""
    records = list(results)
    by_variant = {
        variant: _variant_summary(
            [
                metric
                for record in records
                for metric in record.variants
                if metric.variant == variant
            ]
        )
        for variant in ABLATION_VARIANTS
    }
    full = by_variant[FULL]
    relative_to_full = {
        variant: {
            "success_rate_delta": _difference(
                summary["success_rate"], full["success_rate"]
            ),
            "median_recovered_nnz_delta": _difference(
                summary["median_recovered_nnz"],
                full["median_recovered_nnz"],
            ),
            "median_runtime_seconds_delta": _difference(
                summary["median_runtime_seconds"],
                full["median_runtime_seconds"],
            ),
        }
        for variant, summary in by_variant.items()
    }
    return {
        "total_cases": len(records),
        "variants": by_variant,
        "relative_to_full": relative_to_full,
        "no_pruning_available": False,
        "no_pruning_unavailable_reason": NO_PRUNING_UNAVAILABLE_REASON,
    }


__all__ = [
    "ABLATION_VARIANTS",
    "DoubleVandermondeAblationResult",
    "DoubleVandermondeAblationVariantResult",
    "benchmark_double_vandermonde_ablation_case",
    "benchmark_double_vandermonde_ablation_variant",
    "compute_double_vandermonde_ablation_rank_lower_bound",
    "run_double_vandermonde_ablation_benchmark",
    "summarize_double_vandermonde_ablation_benchmark",
]
