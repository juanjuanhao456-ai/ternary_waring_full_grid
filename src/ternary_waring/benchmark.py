"""Exact baseline benchmark framework for ternary Waring decomposition.

Provides batch experiment infrastructure: random case generation,
single-case benchmarking, batch execution, and summary statistics.
"""

import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .polynomial import TernaryHomogeneousPolynomial
from .solver import solve_waring


@dataclass
class BenchmarkResult:
    """Record for a single benchmark case.

    Attributes
    ----------
    degree
        Homogeneous degree of the polynomial.
    planted_terms
        Number of terms in the planted decomposition, or ``None``.
    planted_weights
        Planted weights, or ``None``.
    planted_factors
        Planted factors, or ``None``.
    lower_bound
        Catalecticant rank lower bound.
    rank_certified
        ``True`` if the lower bound equals *planted_terms*.
    success
        ``True`` if the solver returned a verified decomposition.
    recovered_rank
        Rank of the recovered decomposition, or ``None``.
    selected_p
        Catalecticant split used.
    selected_chart
        Affine chart used.
    residual
        Decomposition residual, or ``None``.
    runtime_seconds
        Wall-clock time for the solver call.
    error_type
        Exception type name if the solver raised, or ``None``.
    error_message
        Exception message if the solver raised, or ``None``.
    """

    degree: int
    planted_terms: int | None
    planted_weights: list[complex] | None = None
    planted_factors: list[tuple[float, float, float]] | None = None
    lower_bound: int = 0
    rank_certified: bool = False
    success: bool = False
    recovered_rank: int | None = None
    selected_p: int | None = None
    selected_chart: str | None = None
    residual: float | None = None
    runtime_seconds: float = 0.0
    error_type: str | None = None
    error_message: str | None = None


def benchmark_case(
    poly: TernaryHomogeneousPolynomial,
    planted_terms: int | None = None,
    residual_tol: float = 1e-10,
) -> BenchmarkResult:
    """Run the solver on a single polynomial and record the outcome.

    Parameters
    ----------
    poly
        The polynomial to decompose.
    planted_terms
        Known number of Waring terms (e.g. from synthetic generation).
    residual_tol
        Threshold for accepting a decomposition as successful.

    Returns
    -------
    BenchmarkResult
        All recorded metrics for this case.
    """
    from .rank_diagnostics import catalecticant_rank_lower_bound

    result = BenchmarkResult(degree=poly.degree, planted_terms=planted_terms)

    # Catalecticant lower bound.
    try:
        lower_bound, _ = catalecticant_rank_lower_bound(poly)
        result.lower_bound = lower_bound
    except Exception:
        result.lower_bound = 0

    # Rank certification.
    if planted_terms is not None and result.lower_bound == planted_terms:
        result.rank_certified = True

    # Solver call.
    t0 = time.perf_counter()
    try:
        solver_result = solve_waring(poly, residual_tol=residual_tol)
        result.runtime_seconds = time.perf_counter() - t0

        result.recovered_rank = solver_result.rank
        result.selected_p = solver_result.p
        result.selected_chart = solver_result.chart
        result.residual = solver_result.residual

        if solver_result.residual < residual_tol:
            result.success = True
    except Exception as exc:
        result.runtime_seconds = time.perf_counter() - t0
        result.error_type = type(exc).__name__
        result.error_message = str(exc)

    return result


def generate_benchmark_cases(
    degrees: list[int],
    ranks: list[int],
    samples_per_setting: int,
    seed: int = 0,
) -> list[tuple[TernaryHomogeneousPolynomial, int, list[complex], list[tuple[float, float, float]]]]:
    """Generate exact synthetic polynomials for benchmarking.

    Parameters
    ----------
    degrees
        Degrees to test.
    ranks
        Waring ranks to test per degree.
    samples_per_setting
        Number of random polynomials per (degree, rank) pair.
    seed
        Random seed for reproducibility.

    Returns
    -------
    list
        Tuples ``(poly, rank, weights, factors)`` for each generated case.
    """
    from .synthetic import generate_waring_polynomial

    rng = np.random.default_rng(seed)

    # Integer ranges: weights non-zero, factors non-zero-vector.
    weight_choices = [-3, -2, -1, 1, 2, 3]
    coord_choices = list(range(-3, 4))  # -3 .. 3

    cases: list = []

    for degree in degrees:
        for rank in ranks:
            for _ in range(samples_per_setting):
                # Generate weights (non-zero, small integers).
                weights: list[float] = []
                for _ in range(rank):
                    w = int(rng.choice(weight_choices))
                    weights.append(float(w))

                # Generate factors (non-zero vectors, projectively distinct).
                factors: list[tuple[float, float, float]] = []
                attempts = 0
                while len(factors) < rank and attempts < 1000:
                    a = int(rng.choice(coord_choices))
                    b = int(rng.choice(coord_choices))
                    c = int(rng.choice(coord_choices))
                    if a == 0 and b == 0 and c == 0:
                        attempts += 1
                        continue
                    # Check projective equivalence with existing factors.
                    factor = (float(a), float(b), float(c))
                    duplicate = False
                    for existing in factors:
                        # Check if one is scalar multiple of the other.
                        ratios = []
                        for e, f_val in zip(existing, factor):
                            if abs(e) < 1e-10 and abs(f_val) < 1e-10:
                                continue
                            if abs(e) < 1e-10 or abs(f_val) < 1e-10:
                                break
                            ratios.append(e / f_val)
                        else:
                            if ratios and all(abs(r - ratios[0]) < 1e-10 for r in ratios):
                                duplicate = True
                                break
                    if not duplicate:
                        factors.append(factor)
                    attempts += 1

                if len(factors) < rank:
                    continue  # Skip this case if we can't generate enough factors.

                poly = generate_waring_polynomial(degree, weights, factors)
                cases.append((poly, rank, [complex(w) for w in weights], factors))

    return cases


def run_exact_benchmark(
    degrees: list[int],
    ranks: list[int],
    samples_per_setting: int,
    seed: int = 0,
    residual_tol: float = 1e-10,
) -> list[BenchmarkResult]:
    """Run a full benchmark across degree/rank combinations.

    Parameters
    ----------
    degrees
        Degrees to test.
    ranks
        Waring ranks to test per degree.
    samples_per_setting
        Number of random polynomials per (degree, rank) pair.
    seed
        Random seed for reproducibility.
    residual_tol
        Threshold for accepting a decomposition.

    Returns
    -------
    list[BenchmarkResult]
        One result record per generated case.
    """
    cases = generate_benchmark_cases(degrees, ranks, samples_per_setting, seed=seed)
    results: list[BenchmarkResult] = []

    for poly, planted_rank, weights, factors in cases:
        rec = benchmark_case(poly, planted_terms=planted_rank, residual_tol=residual_tol)
        rec.planted_weights = weights
        rec.planted_factors = factors
        results.append(rec)

    return results


def summarize_benchmark(results: list[BenchmarkResult]) -> dict[str, Any]:
    """Compute summary statistics from benchmark results.

    Parameters
    ----------
    results
        Benchmark records.

    Returns
    -------
    dict
        Summary statistics keyed by metric name.
    """
    total = len(results)
    if total == 0:
        return {"total": 0}

    certified = sum(1 for r in results if r.rank_certified)
    successful = sum(1 for r in results if r.success)
    residuals = [r.residual for r in results if r.residual is not None]
    runtimes = [r.runtime_seconds for r in results if r.runtime_seconds > 0]

    # Per degree stats.
    by_degree: dict[int, dict] = {}
    for r in results:
        d = r.degree
        if d not in by_degree:
            by_degree[d] = {"total": 0, "success": 0}
        by_degree[d]["total"] += 1
        if r.success:
            by_degree[d]["success"] += 1

    # Per planted_terms stats.
    by_rank: dict[int, dict] = {}
    for r in results:
        rk = r.planted_terms
        if rk is None:
            continue
        if rk not in by_rank:
            by_rank[rk] = {"total": 0, "success": 0}
        by_rank[rk]["total"] += 1
        if r.success:
            by_rank[rk]["success"] += 1

    # Per (degree, rank) stats.
    by_dr: dict[tuple[int, int], dict] = {}
    for r in results:
        if r.planted_terms is None:
            continue
        key = (r.degree, r.planted_terms)
        if key not in by_dr:
            by_dr[key] = {"total": 0, "success": 0}
        by_dr[key]["total"] += 1
        if r.success:
            by_dr[key]["success"] += 1

    return {
        "total": total,
        "certified": certified,
        "successful": successful,
        "overall_success_rate": successful / total if total else 0,
        "certified_success_rate": successful / certified if certified else 0,
        "mean_residual": float(np.mean(residuals)) if residuals else None,
        "mean_runtime": float(np.mean(runtimes)) if runtimes else None,
        "by_degree": {d: {"total": v["total"], "success": v["success"],
                          "rate": v["success"] / v["total"]}
                      for d, v in sorted(by_degree.items())},
        "by_rank": {r: {"total": v["total"], "success": v["success"],
                         "rate": v["success"] / v["total"]}
                    for r, v in sorted(by_rank.items())},
        "by_dr": {k: {"total": v["total"], "success": v["success"],
                      "rate": v["success"] / v["total"]}
                  for k, v in sorted(by_dr.items())},
    }


# ---------------------------------------------------------------------------
# Phase 12B: failure diagnostics
# ---------------------------------------------------------------------------

@dataclass
class StageResult:
    """Record for one pipeline stage within a diagnostic trace.

    Attributes
    ----------
    stage
        Stage identifier (A_apolar, B_dehomogenize, ?, H_residual).
    success
        ``True`` if this stage completed without error.
    error_type
        Exception class name if this stage raised.
    error_message
        Exception message if this stage raised.
    quotient_basis
        Computed quotient basis (stage C).
    commutator_norm
        Frobenius norm of ``My @ Mz - Mz @ My`` (stage D).
    my_eigenvalues
        Eigenvalues of *My* (stage D).
    mz_eigenvalues
        Eigenvalues of *Mz* (stage D).
    min_eigenvalue_gap
        Minimum gap between sorted eigenvalues of *My* (stage D).
    affine_points
        Recovered affine points (stage E).
    weights
        Recovered weights (stage F).
    residual
        Decomposition residual (stage H).
    """

    stage: str
    success: bool
    error_type: str | None = None
    error_message: str | None = None
    quotient_basis: list | None = None
    commutator_norm: float | None = None
    my_eigenvalues: list[complex] | None = None
    mz_eigenvalues: list[complex] | None = None
    min_eigenvalue_gap: float | None = None
    affine_points: list | None = None
    weights: list[complex] | None = None
    residual: float | None = None


@dataclass
class DiagnoseResult:
    """Aggregate diagnostic trace for one polynomial.

    Attributes
    ----------
    degree
        Homogeneous degree.
    planted_terms
        Known number of Waring terms.
    planted_weights
        Known weights (for reference).
    planted_factors
        Known factors (for reference).
    lower_bound
        Catalecticant rank lower bound.
    ranks_by_p
        Catalecticant numerical rank for each *p*.
    traces
        List of per-combination diagnostic traces.
    furthest_stage
        Stage identifier for the deepest successful stage across all combos.
    first_failure_stage
        Stage where the best combo first failed (or "(none)").
    first_failure_chart
        Affine chart of the best combo.
    first_failure_p
        Catalecticant split *p* of the best combo.
    is_repeated_eigenvalue
        ``True`` if any combo hit a repeated/near-repeated eigenvalue.
    """

    degree: int
    planted_terms: int
    planted_weights: list[complex] = field(default_factory=list)
    planted_factors: list[tuple[float, float, float]] = field(default_factory=list)
    lower_bound: int = 0
    ranks_by_p: dict[int, int] = field(default_factory=dict)
    traces: list[dict[str, Any]] = field(default_factory=list)
    furthest_stage: str = ""
    first_failure_stage: str = ""
    first_failure_chart: str = ""
    first_failure_p: int | None = None
    is_repeated_eigenvalue: bool = False


def diagnose_case(
    poly: TernaryHomogeneousPolynomial,
    planted_terms: int,
    planted_weights: list[complex] | None = None,
    planted_factors: list[tuple[float, float, float]] | None = None,
) -> DiagnoseResult:
    """Trace each pipeline stage for every chart/p/rank combination.

    Parameters
    ----------
    poly
        The polynomial to diagnose.
    planted_terms
        Known number of Waring terms.
    planted_weights
        Known weights (for reference).
    planted_factors
        Known factors (for reference).

    Returns
    -------
    DiagnoseResult
        Full diagnostic trace.
    """
    from .affine import dehomogenize_relations
    from .apolar import apolar_relations
    from .joint_eigen import recover_affine_points
    from .quotient import multiplication_matrices, quotient_basis
    from .rank_diagnostics import catalecticant_rank_lower_bound
    from .solver import candidate_chart_values, candidate_p_values
    from .weights import (
        decomposition_residual,
        reconstruct_from_affine_points,
        recover_weights,
    )

    lower_bound, ranks_by_p = catalecticant_rank_lower_bound(poly)

    result = DiagnoseResult(
        degree=poly.degree,
        planted_terms=planted_terms,
        planted_weights=planted_weights or [],
        planted_factors=planted_factors or [],
        lower_bound=lower_bound,
        ranks_by_p=ranks_by_p,
        traces=[],
    )

    charts = list(candidate_chart_values())
    p_values = candidate_p_values(poly.degree)

    furthest_stage_rank = 0  # max number of successful stages in any combo

    for chart in charts:
        for p_val in p_values:
            # Upper bound for rank search.
            from .multi_index import ternary_monomials
            max_rank = len(ternary_monomials(p_val))

            # Only try ranks from lower_bound upward, but also try lower_bound
            # itself because it could be the true rank.
            start_rank = max(1, lower_bound)

            for rank_candidate in range(start_rank, max_rank + 1):
                stages: list[StageResult] = []
                combo_info = {"chart": chart, "p": p_val, "rank": rank_candidate, "stages": stages}
                combo_aborted = False

                # -------------------------------------------------------
                # A. apolar_relations
                # -------------------------------------------------------
                if not combo_aborted:
                    try:
                        relations, row_basis = apolar_relations(poly, p_val)
                        stages.append(StageResult(stage="A_apolar", success=True))
                    except Exception as exc:
                        stages.append(StageResult(
                            stage="A_apolar", success=False,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                        ))
                        combo_aborted = True

                # -------------------------------------------------------
                # B. dehomogenize_relations
                # -------------------------------------------------------
                if not combo_aborted:
                    try:
                        affine_relations = dehomogenize_relations(relations, chart=chart)
                        stages.append(StageResult(stage="B_dehomogenize", success=True))
                    except Exception as exc:
                        stages.append(StageResult(
                            stage="B_dehomogenize", success=False,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                        ))
                        combo_aborted = True

                # -------------------------------------------------------
                # C. quotient_basis
                # -------------------------------------------------------
                basis = None
                if not combo_aborted:
                    try:
                        basis = quotient_basis(affine_relations, rank_candidate)
                        stages.append(StageResult(
                            stage="C_quotient_basis", success=True,
                            quotient_basis=basis,
                        ))
                    except Exception as exc:
                        stages.append(StageResult(
                            stage="C_quotient_basis", success=False,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                        ))
                        combo_aborted = True

                # -------------------------------------------------------
                # D. multiplication_matrices
                # -------------------------------------------------------
                My = Mz = None
                if not combo_aborted:
                    try:
                        My, Mz = multiplication_matrices(affine_relations, basis)
                        comm_norm = float(np.linalg.norm(My @ Mz - Mz @ My))
                        my_eig = np.linalg.eigvals(My)
                        mz_eig = np.linalg.eigvals(Mz)
                        sorted_my = np.sort(my_eig)
                        gaps = [abs(sorted_my[i + 1] - sorted_my[i]) for i in range(len(sorted_my) - 1)]
                        min_gap = float(min(gaps)) if gaps else float("inf")
                        stages.append(StageResult(
                            stage="D_mult_matrices", success=True,
                            commutator_norm=comm_norm,
                            my_eigenvalues=[complex(v) for v in my_eig],
                            mz_eigenvalues=[complex(v) for v in mz_eig],
                            min_eigenvalue_gap=min_gap,
                        ))
                    except Exception as exc:
                        stages.append(StageResult(
                            stage="D_mult_matrices", success=False,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                        ))
                        combo_aborted = True

                # -------------------------------------------------------
                # E. recover_affine_points
                # -------------------------------------------------------
                points = None
                if not combo_aborted:
                    try:
                        points = recover_affine_points(My, Mz)
                        stages.append(StageResult(
                            stage="E_joint_eigen", success=True,
                            affine_points=points,
                        ))
                    except Exception as exc:
                        err_msg = str(exc)
                        is_repeated = "not distinct" in err_msg or "near-repeated" in err_msg
                        stages.append(StageResult(
                            stage="E_joint_eigen", success=False,
                            error_type=type(exc).__name__,
                            error_message=err_msg,
                        ))
                        if is_repeated:
                            result.is_repeated_eigenvalue = True
                        combo_aborted = True

                # -------------------------------------------------------
                # F. recover_weights
                # -------------------------------------------------------
                weights_vals = None
                if not combo_aborted:
                    try:
                        weights_vals = recover_weights(poly, points, chart=chart)
                        stages.append(StageResult(
                            stage="F_weights", success=True,
                            weights=weights_vals,
                        ))
                    except Exception as exc:
                        stages.append(StageResult(
                            stage="F_weights", success=False,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                        ))
                        combo_aborted = True

                # -------------------------------------------------------
                # G. reconstruction
                # -------------------------------------------------------
                recon = None
                if not combo_aborted:
                    try:
                        recon = reconstruct_from_affine_points(
                            poly.degree, points, weights_vals, chart=chart,
                        )
                        stages.append(StageResult(stage="G_reconstruct", success=True))
                    except Exception as exc:
                        stages.append(StageResult(
                            stage="G_reconstruct", success=False,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                        ))
                        combo_aborted = True

                # -------------------------------------------------------
                # H. residual verification
                # -------------------------------------------------------
                if not combo_aborted:
                    try:
                        resid = decomposition_residual(poly, recon)
                        stages.append(StageResult(
                            stage="H_residual", success=True,
                            residual=resid,
                        ))
                        if resid >= 1e-10:
                            stages.append(StageResult(
                                stage="H_residual_check", success=False,
                                error_type="HighResidual",
                                error_message=f"residual {resid:.2e} >= 1e-10",
                            ))
                    except Exception as exc:
                        stages.append(StageResult(
                            stage="H_residual", success=False,
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                        ))
                        combo_aborted = True

                # -------------------------------------------------------
                # Record trace and track furthest progress (always hit)
                # -------------------------------------------------------
                result.traces.append(combo_info)

                num_ok = sum(1 for s in stages if s.success)
                if num_ok > furthest_stage_rank:
                    furthest_stage_rank = num_ok
                    # The last *successful* stage is at index num_ok-1.
                    result.furthest_stage = stages[num_ok - 1].stage if num_ok > 0 else "(none)"
                    first_fail = next((s for s in stages if not s.success), None)
                    result.first_failure_stage = first_fail.stage if first_fail else "(none)"
                    result.first_failure_chart = chart
                    result.first_failure_p = p_val

    return result
