"""Fair comparison on the baseline solver's native 27-case smoke manifest."""

import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from numbers import Integral
from unittest.mock import patch

import numpy as np

from .. import rank_diagnostics
from ..benchmark import generate_benchmark_cases
from ..coordinate_rescue_experiments import transform_polynomial
from ..polynomial import TernaryHomogeneousPolynomial
from ..rank_diagnostics import catalecticant_rank_lower_bound
from ..solver import solve_waring
from .mn_search import solve_double_vandermonde_auto_mn


SINGLE_CHART_OUT_OF_MODEL = "single_chart_out_of_model"

_CHART_TRANSFORMS = {
    "x": np.eye(3, dtype=float),
    "y": np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=float),
    "z": np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=float),
}
_CHART_COORDINATE = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class BaselineNativeComparisonCase:
    """One unmodified baseline-native case plus its selected uniform chart."""

    case_id: str
    global_seed: int
    source_index: int
    degree: int
    planted_rank: int
    replicate: int
    planted_weights: tuple[complex, ...]
    planted_factors: tuple[tuple[float, float, float], ...]
    chart: str | None
    double_vandermonde_case_available: bool
    availability_reason: str | None
    original_polynomial: TernaryHomogeneousPolynomial
    transformed_polynomial: TernaryHomogeneousPolynomial | None


@dataclass(frozen=True)
class BaselineNativeSolverMetrics:
    """Comparable metrics for one solver on one baseline-native case."""

    available: bool
    success: bool
    recovered_rank: int | None
    polynomial_residual: float | None
    runtime_seconds: float
    rank_gap: int | None
    certified_optimal: bool
    failure_reason: str | None


@dataclass(frozen=True)
class BaselineNativeComparisonResult:
    """Paired solver results with chart and shared lower-bound metadata."""

    case_id: str
    source_index: int
    degree: int
    planted_rank: int
    replicate: int
    chart: str | None
    double_vandermonde_case_available: bool
    availability_reason: str | None
    rank_lower_bound: int | None
    lower_bound_evaluable: bool
    double_vandermonde: BaselineNativeSolverMetrics
    baseline: BaselineNativeSolverMetrics


def _uniform_chart(
    factors: Iterable[tuple[float, float, float]],
) -> str | None:
    factor_list = list(factors)
    for chart in ("x", "y", "z"):
        coordinate = _CHART_COORDINATE[chart]
        if all(factor[coordinate] != 0.0 for factor in factor_list):
            return chart
    return None


def generate_baseline_native_comparison_cases(
    global_seed: int = 2026,
) -> list[BaselineNativeComparisonCase]:
    """Reuse the exact baseline smoke manifest and select a uniform chart."""
    source_cases = generate_benchmark_cases(
        degrees=[3, 4, 5],
        ranks=[1, 2, 3],
        samples_per_setting=3,
        seed=global_seed,
    )
    replicate_counts: Counter[tuple[int, int]] = Counter()
    cases = []
    for source_index, (poly, rank, weights, factors) in enumerate(source_cases):
        key = (poly.degree, rank)
        replicate = replicate_counts[key]
        replicate_counts[key] += 1
        chart = _uniform_chart(factors)
        transformed = (
            transform_polynomial(poly, _CHART_TRANSFORMS[chart])
            if chart is not None
            else None
        )
        cases.append(
            BaselineNativeComparisonCase(
                case_id=(
                    f"baseline_native_d{poly.degree:02d}_r{rank:02d}_"
                    f"i{replicate:04d}"
                ),
                global_seed=global_seed,
                source_index=source_index,
                degree=poly.degree,
                planted_rank=rank,
                replicate=replicate,
                planted_weights=tuple(complex(value) for value in weights),
                planted_factors=tuple(tuple(factor) for factor in factors),
                chart=chart,
                double_vandermonde_case_available=chart is not None,
                availability_reason=(
                    None if chart is not None else SINGLE_CHART_OUT_OF_MODEL
                ),
                original_polynomial=poly,
                transformed_polynomial=transformed,
            )
        )
    return cases


def _rank_metrics(
    *, success: bool, recovered_rank: object, rank_lower_bound: int | None
) -> tuple[int | None, int | None, bool]:
    if (
        not success
        or isinstance(recovered_rank, bool)
        or not isinstance(recovered_rank, Integral)
        or recovered_rank < 0
    ):
        return None, None, False
    rank = int(recovered_rank)
    if rank_lower_bound is None:
        return rank, None, False
    gap = rank - rank_lower_bound
    return rank, gap, gap == 0


def _unavailable_double() -> BaselineNativeSolverMetrics:
    return BaselineNativeSolverMetrics(
        available=False,
        success=False,
        recovered_rank=None,
        polynomial_residual=None,
        runtime_seconds=0.0,
        rank_gap=None,
        certified_optimal=False,
        failure_reason=SINGLE_CHART_OUT_OF_MODEL,
    )


def _failure(error: Exception) -> BaselineNativeSolverMetrics:
    return BaselineNativeSolverMetrics(
        available=True,
        success=False,
        recovered_rank=None,
        polynomial_residual=None,
        runtime_seconds=0.0,
        rank_gap=None,
        certified_optimal=False,
        failure_reason=f"{type(error).__name__}: {error}",
    )


def _run_double(
    poly: TernaryHomogeneousPolynomial,
    *,
    case_seed: int,
    rank_lower_bound: int | None,
    max_m: int,
    max_n: int,
    n_starts: int,
    residual_tol: float,
) -> BaselineNativeSolverMetrics:
    started = time.perf_counter()
    try:
        result = solve_double_vandermonde_auto_mn(
            poly,
            max_m=max_m,
            max_n=max_n,
            n_starts=n_starts,
            seed=case_seed,
            residual_tol=residual_tol,
        )
        runtime = time.perf_counter() - started
        success = bool(result.success)
        rank, gap, certified = _rank_metrics(
            success=success,
            recovered_rank=result.nnz,
            rank_lower_bound=rank_lower_bound,
        )
        return BaselineNativeSolverMetrics(
            available=True,
            success=success,
            recovered_rank=rank,
            polynomial_residual=(
                float(result.polynomial_residual)
                if result.polynomial_residual is not None
                else None
            ),
            runtime_seconds=runtime,
            rank_gap=gap,
            certified_optimal=certified,
            failure_reason=None if success else result.message,
        )
    except Exception as error:
        failed = _failure(error)
        return BaselineNativeSolverMetrics(
            **{
                **failed.__dict__,
                "runtime_seconds": time.perf_counter() - started,
            }
        )


def _run_baseline(
    poly: TernaryHomogeneousPolynomial,
    *,
    lower_bound_payload: tuple[int, dict[int, int]] | None,
    lower_bound_error: Exception | None,
    residual_tol: float,
) -> BaselineNativeSolverMetrics:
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
            result = solve_waring(poly, residual_tol=residual_tol)
        runtime = time.perf_counter() - started
        lower_bound = (
            lower_bound_payload[0] if lower_bound_payload is not None else None
        )
        rank, gap, certified = _rank_metrics(
            success=True,
            recovered_rank=result.rank,
            rank_lower_bound=lower_bound,
        )
        return BaselineNativeSolverMetrics(
            available=True,
            success=True,
            recovered_rank=rank,
            polynomial_residual=float(result.residual),
            runtime_seconds=runtime,
            rank_gap=gap,
            certified_optimal=certified,
            failure_reason=None,
        )
    except Exception as error:
        failed = _failure(error)
        return BaselineNativeSolverMetrics(
            **{
                **failed.__dict__,
                "runtime_seconds": time.perf_counter() - started,
            }
        )


def benchmark_baseline_native_comparison_case(
    case: BaselineNativeComparisonCase,
    *,
    max_m: int = 3,
    max_n: int = 3,
    n_starts: int = 8,
    residual_tol: float = 1e-8,
) -> BaselineNativeComparisonResult:
    """Run both methods on the same transformed polynomial when compatible."""
    if not isinstance(case, BaselineNativeComparisonCase):
        raise TypeError("case must be a BaselineNativeComparisonCase")
    poly = case.transformed_polynomial or case.original_polynomial
    lower_bound_payload = None
    lower_bound_error = None
    try:
        raw_bound, ranks = catalecticant_rank_lower_bound(poly)
        if (
            isinstance(raw_bound, bool)
            or not isinstance(raw_bound, Integral)
            or raw_bound < 0
        ):
            raise ValueError("invalid Catalecticant rank lower bound")
        lower_bound_payload = (int(raw_bound), dict(ranks))
    except Exception as error:
        lower_bound_error = error
    lower_bound = (
        lower_bound_payload[0] if lower_bound_payload is not None else None
    )

    double = (
        _run_double(
            poly,
            case_seed=case.global_seed + case.source_index,
            rank_lower_bound=lower_bound,
            max_m=max_m,
            max_n=max_n,
            n_starts=n_starts,
            residual_tol=residual_tol,
        )
        if case.double_vandermonde_case_available
        else _unavailable_double()
    )
    baseline = _run_baseline(
        poly,
        lower_bound_payload=lower_bound_payload,
        lower_bound_error=lower_bound_error,
        residual_tol=residual_tol,
    )
    return BaselineNativeComparisonResult(
        case_id=case.case_id,
        source_index=case.source_index,
        degree=case.degree,
        planted_rank=case.planted_rank,
        replicate=case.replicate,
        chart=case.chart,
        double_vandermonde_case_available=(
            case.double_vandermonde_case_available
        ),
        availability_reason=case.availability_reason,
        rank_lower_bound=lower_bound,
        lower_bound_evaluable=lower_bound is not None,
        double_vandermonde=double,
        baseline=baseline,
    )


def run_baseline_native_comparison_benchmark(
    cases: Iterable[BaselineNativeComparisonCase],
    *,
    max_m: int = 3,
    max_n: int = 3,
    n_starts: int = 8,
    residual_tol: float = 1e-8,
    progress_callback: Callable[[int, int, BaselineNativeComparisonResult], None]
    | None = None,
) -> list[BaselineNativeComparisonResult]:
    """Run all native cases serially with case-level failure isolation."""
    manifest = list(cases)
    results = []
    for index, case in enumerate(manifest, start=1):
        try:
            result = benchmark_baseline_native_comparison_case(
                case,
                max_m=max_m,
                max_n=max_n,
                n_starts=n_starts,
                residual_tol=residual_tol,
            )
        except Exception as error:
            failed = _failure(error)
            result = BaselineNativeComparisonResult(
                case_id=case.case_id,
                source_index=case.source_index,
                degree=case.degree,
                planted_rank=case.planted_rank,
                replicate=case.replicate,
                chart=case.chart,
                double_vandermonde_case_available=(
                    case.double_vandermonde_case_available
                ),
                availability_reason=case.availability_reason,
                rank_lower_bound=None,
                lower_bound_evaluable=False,
                double_vandermonde=(
                    failed
                    if case.double_vandermonde_case_available
                    else _unavailable_double()
                ),
                baseline=failed,
            )
        results.append(result)
        if progress_callback is not None:
            progress_callback(index, len(manifest), result)
    return results


def _finite(values: Iterable[float | int | None]) -> list[float]:
    return [
        float(value)
        for value in values
        if value is not None and np.isfinite(value)
    ]


def _method_summary(
    metrics: list[BaselineNativeSolverMetrics],
) -> dict[str, int | float | None]:
    successes = [metric for metric in metrics if metric.success]
    gaps = _finite(metric.rank_gap for metric in successes)
    residuals = _finite(metric.polynomial_residual for metric in successes)
    runtimes = _finite(metric.runtime_seconds for metric in metrics)
    certified = sum(metric.certified_optimal for metric in successes)
    return {
        "total": len(metrics),
        "success_count": len(successes),
        "success_rate": len(successes) / len(metrics) if metrics else None,
        "certified_optimal_count": certified,
        "certified_optimal_rate": certified / len(gaps) if gaps else None,
        "rank_gap_evaluable_count": len(gaps),
        "median_rank_gap": float(np.median(gaps)) if gaps else None,
        "max_rank_gap": max(gaps) if gaps else None,
        "median_polynomial_residual": (
            float(np.median(residuals)) if residuals else None
        ),
        "median_runtime_seconds": (
            float(np.median(runtimes)) if runtimes else None
        ),
    }


def _group_summary(
    records: list[BaselineNativeComparisonResult],
) -> dict[str, object]:
    paired = [
        record
        for record in records
        if record.double_vandermonde_case_available
    ]
    differences = [
        record.double_vandermonde.recovered_rank - record.baseline.recovered_rank
        for record in paired
        if record.double_vandermonde.success
        and record.baseline.success
        and record.double_vandermonde.recovered_rank is not None
        and record.baseline.recovered_rank is not None
    ]
    return {
        "total_cases": len(records),
        "paired_evaluable_count": len(paired),
        "out_of_model_count": len(records) - len(paired),
        "double_vandermonde": _method_summary(
            [record.double_vandermonde for record in paired]
        ),
        "baseline": _method_summary([record.baseline for record in paired]),
        "baseline_all_cases": _method_summary(
            [record.baseline for record in records]
        ),
        "recovered_rank_difference_definition": (
            "double_vandermonde_recovered_rank - baseline_recovered_rank"
        ),
        "recovered_rank_difference_evaluable_count": len(differences),
        "recovered_rank_difference_counts": {
            str(value): differences.count(value)
            for value in sorted(set(differences))
        },
        "median_recovered_rank_difference": (
            float(np.median(differences)) if differences else None
        ),
    }


def summarize_baseline_native_comparison_benchmark(
    results: Iterable[BaselineNativeComparisonResult],
) -> dict[str, object]:
    """Summarize paired metrics without treating out-of-model as failure."""
    records = list(results)
    overall = _group_summary(records)
    return {
        **overall,
        "chart_counts": dict(
            sorted(Counter(record.chart or "none" for record in records).items())
        ),
        "by_degree": {
            degree: _group_summary(
                [record for record in records if record.degree == degree]
            )
            for degree in sorted({record.degree for record in records})
        },
        "by_rank": {
            rank: _group_summary(
                [record for record in records if record.planted_rank == rank]
            )
            for rank in sorted({record.planted_rank for record in records})
        },
    }


__all__ = [
    "BaselineNativeComparisonCase",
    "BaselineNativeComparisonResult",
    "BaselineNativeSolverMetrics",
    "benchmark_baseline_native_comparison_case",
    "generate_baseline_native_comparison_cases",
    "run_baseline_native_comparison_benchmark",
    "summarize_baseline_native_comparison_benchmark",
]
