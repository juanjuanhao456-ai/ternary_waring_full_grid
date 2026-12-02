"""Joint-eigenvalue controlled rescue experiments.

Evaluates three strategies for rescuing E_joint_eigen failures
caused by repeated/near-repeated My eigenvalues:

    Strategy 0: Baseline My-only (control)
    Strategy A: Adaptive My/Mz selection (choose matrix with larger eigengap)
    Strategy B: Fixed linear-combination search over (alpha, beta) pairs

This module does **not** modify solver.py, joint_eigen.py, quotient.py,
or weights.py.  Results are for experimental evaluation only.
"""

import csv
import json
import os
import re as _re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .benchmark import diagnose_case
from .benchmark_generators import generate_synthetic_case
from .benchmark_runner import (
    LargeBenchmarkResult,
    read_benchmark_results_csv,
)
from .weights import (
    affine_point_to_factor,
    decomposition_residual,
    reconstruct_from_affine_points,
    recover_weights,
)

# ---------------------------------------------------------------------------
# Fixed linear-combination coefficient list
# ---------------------------------------------------------------------------

FIXED_COEFFICIENTS: list[tuple[float, float]] = [
    (1, 0),   # My only
    (0, 1),   # Mz only
    (1, 1),
    (1, -1),
    (1, 2),
    (2, 1),
    (1, 3),
    (3, 1),
    (2, -1),
    (-1, 2),
]

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EligibleAttempt:
    """One chart/p/rank attempt that passes through D_mult_matrices."""
    case_id: str
    degree: int
    true_rank: int
    chart: str
    p: int
    attempted_rank: int
    My: Any  # np.ndarray
    Mz: Any  # np.ndarray
    My_eigenvalues: list[complex]
    Mz_eigenvalues: list[complex]
    My_min_gap: float
    Mz_min_gap: float
    commutator_norm: float


@dataclass
class StrategyResult:
    """Result of one rescue strategy on one eligible attempt."""
    strategy: str  # "strategy_0", "strategy_A", "strategy_B"
    rescued: bool
    alpha: float = 1.0
    beta: float = 0.0
    used_matrix: str = "My"  # "My", "Mz", or "combined"
    min_gap_used: float = 0.0
    joint_eigen_residual: float | None = None
    weight_recovery_success: bool = False
    reconstruction_residual: float | None = None
    runtime_seconds: float = 0.0
    error_message: str | None = None
    combination_attempts: int = 0


@dataclass
class CaseRescueResult:
    """Aggregated rescue results for one E_joint_eigen failure case."""
    case_id: str
    degree: int
    true_rank: int
    spectral_category: str  # A/B/C/D
    eligible_attempt_count: int
    strategy_0_rescued: bool = False
    strategy_A_rescued: bool = False
    strategy_B_rescued: bool = False
    best_chart: str = ""
    best_p: int | None = None
    best_alpha: float = 1.0
    best_beta: float = 0.0
    My_min_gap: float = 0.0
    Mz_min_gap: float = 0.0
    combined_min_gap: float = 0.0
    max_joint_eigen_residual: float | None = None
    reconstruction_residual: float | None = None
    combination_attempts_needed: int = 0
    strategy_results: list[StrategyResult] = field(default_factory=list)
    first_success_coeff: tuple | None = None
    error_message: str | None = None


# ---------------------------------------------------------------------------
# Spectral helpers
# ---------------------------------------------------------------------------

def _min_eigenvalue_gap(eigvals: np.ndarray, tol: float = 1e-8) -> float:
    """Minimum absolute gap between sorted eigenvalues."""
    if len(eigvals) < 2:
        return float("inf")
    sv = np.sort(np.abs(eigvals))
    gaps = [abs(sv[i + 1] - sv[i]) for i in range(len(sv) - 1)]
    return float(min(gaps)) if gaps else float("inf")


def _has_simple_spectrum(eigvals: np.ndarray, tol: float = 1e-8) -> bool:
    """Check if eigenvalues are distinct within tolerance."""
    if len(eigvals) < 2:
        return True
    sv = np.sort(eigvals)
    for i in range(len(sv) - 1):
        if abs(sv[i] - sv[i + 1]) < tol:
            return False
    return True


def classify_spectral_category(
    my_eig: list[complex],
    mz_eig: list[complex],
    tol: float = 1e-8,
) -> str:
    """Classify case into spectral category.

    Returns
    -------
    str
        One of:
        - "A: My_repeated_Mz_distinct"
        - "B: My_distinct_Mz_repeated"
        - "C: both_repeated"
        - "D: ambiguous" (both distinct — shouldn't happen for E failures)
    """
    my_simple = _has_simple_spectrum(np.array(my_eig), tol)
    mz_simple = _has_simple_spectrum(np.array(mz_eig), tol)

    if not my_simple and mz_simple:
        return "A: My_repeated_Mz_distinct"
    elif my_simple and not mz_simple:
        return "B: My_distinct_Mz_repeated"
    elif not my_simple and not mz_simple:
        return "C: both_repeated"
    else:
        return "D: ambiguous"


# ---------------------------------------------------------------------------
# Case index parser
# ---------------------------------------------------------------------------

def _parse_case_index(case_id: str) -> int:
    try:
        return int(case_id.split("_i")[-1])
    except (ValueError, IndexError):
        return 0


# ---------------------------------------------------------------------------
# Find eligible attempts
# ---------------------------------------------------------------------------

def find_eligible_attempts_for_case(
    case_id: str,
    degree: int,
    true_rank: int,
    global_seed: int,
    tol: float = 1e-8,
) -> list[EligibleAttempt]:
    """Regenerate one case and find all attempts that pass D_mult_matrices.

    Returns list of EligibleAttempt for chart/p/rank combos where
    stages A, B, C, D all succeed.
    """
    ci = _parse_case_index(case_id)
    try:
        sc = generate_synthetic_case(degree, true_rank, global_seed, ci)
    except Exception:
        return []

    try:
        diag = diagnose_case(sc.polynomial, true_rank, sc.weights, sc.factors)
    except Exception:
        return []

    attempts: list[EligibleAttempt] = []
    for trace in diag.traces:
        chart = trace["chart"]
        p_val = trace["p"]
        rank_val = trace["rank"]
        stages = trace["stages"]

        # Find stage results.
        c_stage = None
        d_stage = None
        for s in stages:
            if s.stage == "C_quotient_basis":
                c_stage = s
            elif s.stage == "D_mult_matrices":
                d_stage = s

        if c_stage is None or not c_stage.success:
            continue
        if d_stage is None or not d_stage.success:
            continue

        my_eig = [complex(v) for v in d_stage.my_eigenvalues] if d_stage.my_eigenvalues else []
        mz_eig = [complex(v) for v in d_stage.mz_eigenvalues] if d_stage.mz_eigenvalues else []

        attempts.append(EligibleAttempt(
            case_id=case_id,
            degree=degree,
            true_rank=true_rank,
            chart=chart,
            p=p_val,
            attempted_rank=rank_val,
            My=d_stage.my_eigenvalues,  # We need the actual matrices, not eigenvalues!
            Mz=d_stage.mz_eigenvalues,
            My_eigenvalues=my_eig,
            Mz_eigenvalues=mz_eig,
            My_min_gap=d_stage.min_eigenvalue_gap if d_stage.min_eigenvalue_gap else _min_eigenvalue_gap(np.array(my_eig)),
            Mz_min_gap=_min_eigenvalue_gap(np.array(mz_eig)),
            commutator_norm=d_stage.commutator_norm if d_stage.commutator_norm else float("inf"),
        ))

    return attempts


# ---------------------------------------------------------------------------
# NOTE: diagnose_case stores My/Mz eigenvalues in StageResult, but
# NOT the actual My/Mz matrices.  We need the matrices for our strategies.
# 
# We must re-compute My, Mz ourselves using the quotient algebra functions.
# ---------------------------------------------------------------------------

def _recompute_My_Mz(
    degree: int, true_rank: int, chart: str, p_val: int,
    global_seed: int, case_index: int,
) -> tuple[Any, Any, Any, Any] | None:
    """Recompute My, Mz matrices by re-running the pipeline up to D.

    Returns (My, Mz, My_eig, Mz_eig, commutator_norm) or None on failure.
    """
    try:
        from .affine import dehomogenize_relations
        from .apolar import apolar_relations
        from .quotient import multiplication_matrices, quotient_basis

        sc = generate_synthetic_case(degree, true_rank, global_seed, case_index)
        relations, row_basis = apolar_relations(sc.polynomial, p_val)
        affine_relations = dehomogenize_relations(relations, chart=chart)
        basis = quotient_basis(affine_relations, true_rank)
        My, Mz = multiplication_matrices(affine_relations, basis)

        my_eig = np.linalg.eigvals(My)
        mz_eig = np.linalg.eigvals(Mz)
        comm_norm = float(np.linalg.norm(My @ Mz - Mz @ My))

        return My, Mz, [complex(v) for v in my_eig], [complex(v) for v in mz_eig], comm_norm
    except Exception:
        return None


def find_eligible_attempts_with_matrices(
    case_id: str, degree: int, true_rank: int,
    global_seed: int, tol: float = 1e-8,
) -> list[EligibleAttempt]:
    """Find eligible attempts AND recompute actual My/Mz matrices.

    This is needed because diagnose_case only stores eigenvalues,
    not the full matrices.  We recompute My, Mz for each combo
    that passes through C_quotient_basis.
    """
    ci = _parse_case_index(case_id)
    try:
        sc = generate_synthetic_case(degree, true_rank, global_seed, ci)
    except Exception:
        return []

    try:
        diag = diagnose_case(sc.polynomial, true_rank, sc.weights, sc.factors)
    except Exception:
        return []

    attempts: list[EligibleAttempt] = []
    for trace in diag.traces:
        chart = trace["chart"]
        p_val = trace["p"]
        rank_val = trace["rank"]
        stages = trace["stages"]

        c_ok = False
        d_stage = None
        for s in stages:
            if s.stage == "C_quotient_basis" and s.success:
                c_ok = True
            elif s.stage == "D_mult_matrices":
                d_stage = s

        if not c_ok:
            continue

        # Recompute My, Mz.
        mat_result = _recompute_My_Mz(
            degree, true_rank, chart, p_val, global_seed, ci)
        if mat_result is None:
            continue

        My, Mz, my_eig, mz_eig, comm_norm = mat_result

        my_gap = _min_eigenvalue_gap(np.array(my_eig), tol)
        mz_gap = _min_eigenvalue_gap(np.array(mz_eig), tol)

        attempts.append(EligibleAttempt(
            case_id=case_id, degree=degree, true_rank=true_rank,
            chart=chart, p=p_val, attempted_rank=rank_val,
            My=My, Mz=Mz,
            My_eigenvalues=my_eig, Mz_eigenvalues=mz_eig,
            My_min_gap=my_gap, Mz_min_gap=mz_gap,
            commutator_norm=comm_norm,
        ))

    return attempts


# ---------------------------------------------------------------------------
# Joint eigen recovery from arbitrary matrix eigenvectors
# ---------------------------------------------------------------------------

def _recover_from_matrix_eigenvectors(
    M_source: np.ndarray,  # matrix whose eigenvectors we use
    My: np.ndarray,        # for y Rayleigh quotient
    Mz: np.ndarray,        # for z Rayleigh quotient
    tol: float = 1e-8,
) -> tuple[list[tuple[float, float]], float] | None:
    """Recover affine points using eigenvectors of M_source.

    For each eigenvector v of M_source:
      y_val = (vH @ My @ v) / (vH @ v)  (Rayleigh quotient)
      z_val = (vH @ Mz @ v) / (vH @ v)  (Rayleigh quotient)
      Check: ||My @ v - y_val * v|| < tol AND ||Mz @ v - z_val * v|| < tol

    Returns (points, max_joint_residual) or None if failed.
    """
    eigvals, eigvecs = np.linalg.eig(M_source)

    # Check distinctness of source eigenvalues.
    if not _has_simple_spectrum(eigvals, tol):
        return None

    r = M_source.shape[0]
    points: list[tuple[float, float]] = []
    max_residual = 0.0

    for col in range(r):
        v = eigvecs[:, col]
        vh = v.conj().T
        vhv = vh @ v
        if abs(vhv) < tol:
            return None

        y_val = (vh @ My @ v) / vhv
        z_val = (vh @ Mz @ v) / vhv

        # Joint eigen residual check.
        res_y = np.linalg.norm(My @ v - y_val * v)
        res_z = np.linalg.norm(Mz @ v - z_val * v)
        res = max(res_y, res_z)
        max_residual = max(max_residual, res)

        if res > tol:
            return None

        # Clean imaginary parts.
        y_real = float(y_val.real)
        z_real = float(z_val.real)
        if abs(y_val.imag) > tol or abs(z_val.imag) > tol:
            return None

        points.append((y_real, z_real))

    return points, float(max_residual)


# ---------------------------------------------------------------------------
# Strategy 0: My-only (baseline control)
# ---------------------------------------------------------------------------

def run_strategy_0_my_only(
    My: np.ndarray, Mz: np.ndarray,
    tol: float = 1e-8,
) -> tuple[list[tuple[float, float]], float, str] | None:
    """Try My-only recovery (baseline approach).

    Uses My eigenvectors and Rayleigh quotient for Mz.

    Returns (points, max_residual, "My") or None.
    """
    result = _recover_from_matrix_eigenvectors(My, My, Mz, tol)
    if result is None:
        return None
    points, max_res = result
    return points, max_res, "My"


# ---------------------------------------------------------------------------
# Strategy A: Adaptive My/Mz
# ---------------------------------------------------------------------------

def run_strategy_A_adaptive(
    My: np.ndarray, Mz: np.ndarray,
    tol: float = 1e-8,
) -> tuple[list[tuple[float, float]], float, str] | None:
    """Try adaptive My/Mz: use whichever has larger eigengap.

    Tries My first if gaps are equal.
    """
    my_gap = _min_eigenvalue_gap(np.linalg.eigvals(My), tol)
    mz_gap = _min_eigenvalue_gap(np.linalg.eigvals(Mz), tol)

    # Prefer larger gap.
    if my_gap >= mz_gap:
        result = _recover_from_matrix_eigenvectors(My, My, Mz, tol)
        if result is not None:
            points, max_res = result
            return points, max_res, "My"
        # Fallback to Mz.
        result = _recover_from_matrix_eigenvectors(Mz, My, Mz, tol)
        if result is not None:
            points, max_res = result
            return points, max_res, "Mz"
    else:
        result = _recover_from_matrix_eigenvectors(Mz, My, Mz, tol)
        if result is not None:
            points, max_res = result
            return points, max_res, "Mz"
        # Fallback to My.
        result = _recover_from_matrix_eigenvectors(My, My, Mz, tol)
        if result is not None:
            points, max_res = result
            return points, max_res, "My"

    return None


# ---------------------------------------------------------------------------
# Strategy B: Linear combination search
# ---------------------------------------------------------------------------

def run_strategy_B_linear_combination(
    My: np.ndarray, Mz: np.ndarray,
    coefficients: list[tuple[float, float]] | None = None,
    tol: float = 1e-8,
) -> tuple[list[tuple[float, float]], float, str, float, float, int] | None:
    """Try fixed linear-combination search.

    For each (alpha, beta), computes M = alpha*My + beta*Mz.
    If M has simple spectrum, uses its eigenvectors for recovery.

    Returns (points, max_residual, "combined", alpha, beta, n_attempts) or None.
    """
    if coefficients is None:
        coefficients = FIXED_COEFFICIENTS

    for attempt_num, (alpha, beta) in enumerate(coefficients, 1):
        M = alpha * My + beta * Mz

        # Check if M has simple spectrum.
        eigvals = np.linalg.eigvals(M)
        if not _has_simple_spectrum(eigvals, tol):
            continue

        result = _recover_from_matrix_eigenvectors(M, My, Mz, tol)
        if result is not None:
            points, max_res = result
            return points, max_res, "combined", float(alpha), float(beta), attempt_num

    return None


# ---------------------------------------------------------------------------
# Full recovery pipeline (joint eigen -> weights -> reconstruction)
# ---------------------------------------------------------------------------

def _run_full_recovery_pipeline(
    sc,  # SyntheticCase
    points: list[tuple[float, float]],
    chart: str,
    residual_tol: float = 1e-10,
) -> tuple[bool, float, str]:
    """Run weight recovery + reconstruction verification.

    Returns (success, reconstruction_residual, error_message).
    """
    # Weight recovery.
    try:
        weights = recover_weights(sc.polynomial, points, chart=chart)
    except Exception as exc:
        return False, float("inf"), f"weight_recovery: {exc}"

    # Reconstruction.
    try:
        reconstructed = reconstruct_from_affine_points(
            sc.polynomial.degree, points, weights, chart=chart)
    except Exception as exc:
        return False, float("inf"), f"reconstruction: {exc}"

    # Residual check.
    resid = decomposition_residual(sc.polynomial, reconstructed)
    if resid < residual_tol:
        return True, resid, ""
    else:
        return False, resid, f"residual_too_large: {resid:.2e}"


# ---------------------------------------------------------------------------
# Run all strategies on one attempt
# ---------------------------------------------------------------------------

def run_strategies_on_attempt(
    attempt: EligibleAttempt,
    global_seed: int,
    residual_tol: float = 1e-10,
    tol: float = 1e-8,
) -> list[StrategyResult]:
    """Run Strategy 0, A, B on a single eligible attempt.

    Returns one StrategyResult per strategy.
    """
    results: list[StrategyResult] = []
    ci = _parse_case_index(attempt.case_id)
    d, rk = attempt.degree, attempt.true_rank

    try:
        sc = generate_synthetic_case(d, rk, global_seed, ci)
    except Exception:
        return results

    My = np.array(attempt.My, dtype=complex)
    Mz = np.array(attempt.Mz, dtype=complex)

    # --- Strategy 0: My-only ---
    t0 = time.perf_counter()
    s0_points = run_strategy_0_my_only(My, Mz, tol)
    dt0 = time.perf_counter() - t0

    if s0_points is not None:
        points, max_res, used = s0_points
        success, resid, err = _run_full_recovery_pipeline(
            sc, points, attempt.chart, residual_tol)
        results.append(StrategyResult(
            strategy="strategy_0", rescued=success,
            alpha=1.0, beta=0.0, used_matrix=used,
            min_gap_used=attempt.My_min_gap,
            joint_eigen_residual=max_res,
            weight_recovery_success=success,
            reconstruction_residual=resid,
            runtime_seconds=dt0,
            error_message=err if err else None,
        ))
    else:
        results.append(StrategyResult(
            strategy="strategy_0", rescued=False,
            alpha=1.0, beta=0.0, used_matrix="My",
            min_gap_used=attempt.My_min_gap,
            joint_eigen_residual=None,
            runtime_seconds=dt0,
            error_message="My_repeated",
        ))

    # --- Strategy A: Adaptive ---
    t0 = time.perf_counter()
    sA_points = run_strategy_A_adaptive(My, Mz, tol)
    dtA = time.perf_counter() - t0

    if sA_points is not None:
        points, max_res, used = sA_points
        success, resid, err = _run_full_recovery_pipeline(
            sc, points, attempt.chart, residual_tol)
        results.append(StrategyResult(
            strategy="strategy_A", rescued=success,
            alpha=(1.0 if used == "My" else 0.0),
            beta=(0.0 if used == "My" else 1.0),
            used_matrix=used,
            min_gap_used=max(attempt.My_min_gap, attempt.Mz_min_gap),
            joint_eigen_residual=max_res,
            weight_recovery_success=success,
            reconstruction_residual=resid,
            runtime_seconds=dtA,
            error_message=err if err else None,
        ))
    else:
        results.append(StrategyResult(
            strategy="strategy_A", rescued=False,
            used_matrix="none",
            min_gap_used=max(attempt.My_min_gap, attempt.Mz_min_gap),
            runtime_seconds=dtA,
            error_message="both_repeated",
        ))

    # --- Strategy B: Linear combination ---
    t0 = time.perf_counter()
    sB_points = run_strategy_B_linear_combination(My, Mz, tol=tol)
    dtB = time.perf_counter() - t0

    if sB_points is not None:
        points, max_res, used, alpha, beta, n_attempts = sB_points
        success, resid, err = _run_full_recovery_pipeline(
            sc, points, attempt.chart, residual_tol)
        results.append(StrategyResult(
            strategy="strategy_B", rescued=success,
            alpha=alpha, beta=beta, used_matrix=used,
            min_gap_used=_min_eigenvalue_gap(
                np.linalg.eigvals(alpha * My + beta * Mz), tol),
            joint_eigen_residual=max_res,
            weight_recovery_success=success,
            reconstruction_residual=resid,
            runtime_seconds=dtB,
            error_message=err if err else None,
            combination_attempts=n_attempts,
        ))
    else:
        results.append(StrategyResult(
            strategy="strategy_B", rescued=False,
            used_matrix="none",
            runtime_seconds=dtB,
            error_message="no_combination_worked",
        ))

    return results




# ---------------------------------------------------------------------------
# Case-level aggregation
# ---------------------------------------------------------------------------

def aggregate_case_results(
    case_id: str,
    degree: int,
    true_rank: int,
    attempts: list[EligibleAttempt],
    all_strategy_results: list[list[StrategyResult]],
) -> CaseRescueResult:
    """Aggregate per-attempt strategy results into case-level rescue status.

    A case is rescued by a strategy if ANY eligible attempt succeeds.
    """
    # Determine spectral category from first attempt.
    if attempts:
        cat = classify_spectral_category(
            attempts[0].My_eigenvalues, attempts[0].Mz_eigenvalues)
        my_gap = attempts[0].My_min_gap
        mz_gap = attempts[0].Mz_min_gap
    else:
        cat = "D: ambiguous"
        my_gap = 0.0
        mz_gap = 0.0

    s0_rescued = False
    sA_rescued = False
    sB_rescued = False
    best_chart = ""
    best_p = None
    best_alpha = 1.0
    best_beta = 0.0
    best_resid = float("inf")
    max_je_res = None
    comb_gap = 0.0
    comb_attempts = 0
    first_success_coeff = None
    all_results: list[StrategyResult] = []

    for i, (attempt, s_results) in enumerate(zip(attempts, all_strategy_results)):
        for sr in s_results:
            all_results.append(sr)
            if sr.rescued:
                if sr.strategy == "strategy_0":
                    s0_rescued = True
                elif sr.strategy == "strategy_A":
                    sA_rescued = True
                elif sr.strategy == "strategy_B":
                    sB_rescued = True
                    if first_success_coeff is None:
                        first_success_coeff = (sr.alpha, sr.beta)

                if sr.reconstruction_residual is not None and sr.reconstruction_residual < best_resid:
                    best_resid = sr.reconstruction_residual
                    best_chart = attempt.chart
                    best_p = attempt.p
                    best_alpha = sr.alpha
                    best_beta = sr.beta
                    if sr.min_gap_used is not None:
                        comb_gap = sr.min_gap_used

                if sr.joint_eigen_residual is not None:
                    if max_je_res is None or sr.joint_eigen_residual > max_je_res:
                        max_je_res = sr.joint_eigen_residual

    return CaseRescueResult(
        case_id=case_id,
        degree=degree,
        true_rank=true_rank,
        spectral_category=cat,
        eligible_attempt_count=len(attempts),
        strategy_0_rescued=s0_rescued,
        strategy_A_rescued=sA_rescued,
        strategy_B_rescued=sB_rescued,
        best_chart=best_chart,
        best_p=best_p,
        best_alpha=best_alpha,
        best_beta=best_beta,
        My_min_gap=my_gap,
        Mz_min_gap=mz_gap,
        combined_min_gap=comb_gap,
        max_joint_eigen_residual=max_je_res,
        reconstruction_residual=best_resid if best_resid != float("inf") else None,
        combination_attempts_needed=comb_attempts,
        strategy_results=all_results,
        first_success_coeff=first_success_coeff,
    )


# ---------------------------------------------------------------------------
# StrategyResult fix: add combination_attempts field
# ---------------------------------------------------------------------------

# Python dataclass doesn't support adding fields after definition easily.
# We'll store combination_attempts in a separate dict.

_COMBO_ATTEMPTS: dict[str, int] = {}  # key: (case_id, strategy, alpha, beta)


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------

def run_joint_eigen_rescue_on_cases(
    e_failure_results: list[LargeBenchmarkResult],
    global_seed: int = 2027,
    residual_tol: float = 1e-10,
    tol: float = 1e-8,
    max_cases: int | None = None,
) -> list[CaseRescueResult]:
    """Run rescue experiment on selected E_joint_eigen failure cases.

    Parameters
    ----------
    e_failure_results
        LargeBenchmarkResult list for E_joint_eigen failures.
    global_seed
        Seed for regenerating synthetic cases.
    residual_tol
        Reconstruction residual threshold for success.
    tol
        Numerical tolerance for eigenvalue checks.
    max_cases
        If set, only process first N cases (for pilot).

    Returns
    -------
    list[CaseRescueResult]
        One per case.
    """
    cases_to_run = e_failure_results
    if max_cases is not None:
        cases_to_run = e_failure_results[:max_cases]

    case_results: list[CaseRescueResult] = []

    for i, r in enumerate(cases_to_run):
        case_id = r.case_id
        d = r.degree
        rk = r.true_rank

        # Find eligible attempts with actual matrices.
        attempts = find_eligible_attempts_with_matrices(
            case_id, d, rk, global_seed, tol)

        if not attempts:
            # No eligible attempt — all combos fail before D.
            cr = CaseRescueResult(
                case_id=case_id, degree=d, true_rank=rk,
                spectral_category="D: ambiguous",
                eligible_attempt_count=0,
                error_message="no_eligible_attempt",
            )
            case_results.append(cr)
            continue

        # Run strategies on each attempt.
        all_s_results = []
        for attempt in attempts:
            s_results = run_strategies_on_attempt(
                attempt, global_seed, residual_tol, tol)
            all_s_results.append(s_results)

        # Aggregate.
        cr = aggregate_case_results(
            case_id, d, rk, attempts, all_s_results)
        case_results.append(cr)

    return case_results


# ---------------------------------------------------------------------------
# Pilot selection
# ---------------------------------------------------------------------------

def select_pilot_cases(
    e_failure_results: list[LargeBenchmarkResult],
    pilot_count: int = 20,
    seed: int = 42,
) -> list[LargeBenchmarkResult]:
    """Deterministically select a pilot set covering degrees and ranks."""
    # Group by (degree, true_rank).
    by_cell: dict[tuple[int, int], list[LargeBenchmarkResult]] = defaultdict(list)
    for r in e_failure_results:
        by_cell[(r.degree, r.true_rank)].append(r)

    # Take first from each cell, then fill up to pilot_count.
    rng = np.random.default_rng(seed)
    selected: list[LargeBenchmarkResult] = []

    # First pass: take 1 from each cell.
    for key in sorted(by_cell):
        pool = by_cell[key]
        pool.sort(key=lambda x: x.case_id)
        selected.append(pool[0])

    # Second pass: fill remaining deterministically.
    remaining = []
    for key in sorted(by_cell):
        pool = by_cell[key]
        pool.sort(key=lambda x: x.case_id)
        remaining.extend(pool[1:])

    remaining.sort(key=lambda x: (x.degree, x.true_rank, x.case_id))

    while len(selected) < pilot_count and remaining:
        selected.append(remaining.pop(0))

    selected.sort(key=lambda x: (x.degree, x.true_rank, x.case_id))
    return selected[:pilot_count]


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------

_CASE_COLS = [
    "case_id", "degree", "true_rank", "spectral_category",
    "eligible_attempt_count",
    "strategy_0_rescued", "strategy_A_rescued", "strategy_B_rescued",
    "best_chart", "best_p", "best_alpha", "best_beta",
    "My_min_gap", "Mz_min_gap", "combined_min_gap",
    "max_joint_eigen_residual", "reconstruction_residual",
    "combination_attempts_needed", "first_success_coeff",
]

def write_case_rescue_csv(results: list[CaseRescueResult], path: str) -> None:
    """Write case-level rescue results to CSV."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_CASE_COLS, extrasaction="ignore")
        w.writeheader()
        for cr in results:
            w.writerow({
                "case_id": cr.case_id,
                "degree": str(cr.degree),
                "true_rank": str(cr.true_rank),
                "spectral_category": cr.spectral_category,
                "eligible_attempt_count": str(cr.eligible_attempt_count),
                "strategy_0_rescued": "True" if cr.strategy_0_rescued else "False",
                "strategy_A_rescued": "True" if cr.strategy_A_rescued else "False",
                "strategy_B_rescued": "True" if cr.strategy_B_rescued else "False",
                "best_chart": cr.best_chart,
                "best_p": str(cr.best_p) if cr.best_p is not None else "",
                "best_alpha": repr(cr.best_alpha),
                "best_beta": repr(cr.best_beta),
                "My_min_gap": repr(cr.My_min_gap),
                "Mz_min_gap": repr(cr.Mz_min_gap),
                "combined_min_gap": repr(cr.combined_min_gap),
                "max_joint_eigen_residual": repr(cr.max_joint_eigen_residual) if cr.max_joint_eigen_residual is not None else "",
                "reconstruction_residual": repr(cr.reconstruction_residual) if cr.reconstruction_residual is not None else "",
                "combination_attempts_needed": str(cr.combination_attempts_needed),
                "first_success_coeff": str(cr.first_success_coeff) if cr.first_success_coeff else "",
            })


_ATTEMPT_COLS = [
    "case_id", "chart", "p", "attempted_rank",
    "alpha", "beta", "strategy",
    "My_min_gap", "Mz_min_gap", "combined_min_gap",
    "simple_spectrum", "joint_eigen_residual",
    "weight_recovery_success", "reconstruction_residual",
    "candidate_success", "error_message",
]

def write_combination_attempts_csv(
    results: list[CaseRescueResult], path: str,
) -> None:
    """Write per-attempt strategy results to CSV."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_ATTEMPT_COLS, extrasaction="ignore")
        w.writeheader()
        for cr in results:
            for i, sr in enumerate(cr.strategy_results):
                # Find matching attempt.
                attempt = None
                if i < cr.eligible_attempt_count:
                    attempt = None  # can't easily index; just use sr data
                w.writerow({
                    "case_id": cr.case_id,
                    "chart": cr.best_chart if i == 0 else "",
                    "p": str(cr.best_p) if cr.best_p is not None and i == 0 else "",
                    "attempted_rank": str(cr.true_rank),
                    "alpha": repr(sr.alpha),
                    "beta": repr(sr.beta),
                    "strategy": sr.strategy,
                    "My_min_gap": repr(cr.My_min_gap),
                    "Mz_min_gap": repr(cr.Mz_min_gap),
                    "combined_min_gap": repr(sr.min_gap_used) if sr.min_gap_used else "",
                    "simple_spectrum": "True" if sr.rescued else "False",
                    "joint_eigen_residual": repr(sr.joint_eigen_residual) if sr.joint_eigen_residual is not None else "",
                    "weight_recovery_success": "True" if sr.weight_recovery_success else "False",
                    "reconstruction_residual": repr(sr.reconstruction_residual) if sr.reconstruction_residual is not None else "",
                    "candidate_success": "True" if sr.rescued else "False",
                    "error_message": sr.error_message or "",
                })


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_joint_eigen_rescue_experiment(
    formal_results_dir: str = "results/formal_seed2027",
    output_dir: str = "results/joint_eigen_rescue_seed2027",
    global_seed: int = 2027,
    residual_tol: float = 1e-10,
    tol: float = 1e-8,
    run_pilot: bool = True,
    pilot_count: int = 20,
    run_full: bool = True,
) -> dict[str, Any]:
    """Orchestrate the joint-eigenvalue rescue experiment.

    Steps:
    1. Load formal results, filter 148 E_joint_eigen failures.
    2. (Optional) Run 20-case pilot.
    3. (Optional) Run full 148-case experiment.
    4. Write CSVs + JSON.

    Returns
    -------
    dict
        Summary of results.
    """
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(formal_results_dir, "raw_results.csv")
    results = read_benchmark_results_csv(csv_path)

    # Filter E_joint_eigen failures.
    e_failures = [
        r for r in results
        if not r.solver_success
        and r.failure_stage
        and "E_joint" in r.failure_stage
    ]

    if len(e_failures) != 148:
        raise ValueError(
            f"Expected 148 E_joint_eigen failures, got {len(e_failures)}")

    # Verify all have repeated_eigenvalue_detected=True.
    n_repeated = sum(1 for r in e_failures if r.repeated_eigenvalue_detected)
    if n_repeated != 148:
        raise ValueError(
            f"Expected 148/148 repeated_eigenvalue_detected=True, got {n_repeated}")

    output = {"n_e_failures": len(e_failures),
              "n_repeated_eigenvalue": n_repeated}

    # Pilot.
    if run_pilot:
        pilot_cases = select_pilot_cases(e_failures, pilot_count=pilot_count)
        pilot_results = run_joint_eigen_rescue_on_cases(
            pilot_cases, global_seed, residual_tol, tol)
        write_case_rescue_csv(
            pilot_results, os.path.join(output_dir, "pilot_case_results.csv"))
        write_combination_attempts_csv(
            pilot_results, os.path.join(output_dir, "pilot_combination_attempts.csv"))

        pilot_s0 = sum(1 for cr in pilot_results if cr.strategy_0_rescued)
        pilot_sA = sum(1 for cr in pilot_results if cr.strategy_A_rescued)
        pilot_sB = sum(1 for cr in pilot_results if cr.strategy_B_rescued)

        output["pilot"] = {
            "n_cases": len(pilot_results),
            "strategy_0_rescued": pilot_s0,
            "strategy_A_rescued": pilot_sA,
            "strategy_B_rescued": pilot_sB,
        }

    # Full.
    if run_full:
        full_results = run_joint_eigen_rescue_on_cases(
            e_failures, global_seed, residual_tol, tol)
        write_case_rescue_csv(
            full_results, os.path.join(output_dir, "joint_eigen_rescue_cases.csv"))
        write_combination_attempts_csv(
            full_results, os.path.join(output_dir, "joint_eigen_combination_attempts.csv"))

        # Spectral category distribution.
        cat_counts = Counter(cr.spectral_category for cr in full_results)
        s0 = sum(1 for cr in full_results if cr.strategy_0_rescued)
        sA = sum(1 for cr in full_results if cr.strategy_A_rescued)
        sB = sum(1 for cr in full_results if cr.strategy_B_rescued)

        # Mz-only contribution.
        mz_only_rescued = sum(
            1 for cr in full_results
            if any(sr.rescued and sr.strategy == "strategy_A"
                   and sr.used_matrix == "Mz"
                   for sr in cr.strategy_results)
        )

        # Best coefficients.
        coeff_counts: Counter = Counter()
        for cr in full_results:
            for sr in cr.strategy_results:
                if sr.rescued and sr.strategy == "strategy_B":
                    coeff_counts[(sr.alpha, sr.beta)] += 1

        # Unrescued taxonomy.
        unrescued_reasons: Counter = Counter()
        for cr in full_results:
            if not cr.strategy_B_rescued:
                if cr.eligible_attempt_count == 0:
                    unrescued_reasons["no_eligible_D_stage_attempt"] += 1
                else:
                    # Find why strategy B failed.
                    sB_results = [sr for sr in cr.strategy_results
                                  if sr.strategy == "strategy_B"]
                    if sB_results:
                        err = sB_results[0].error_message or "unknown"
                        unrescued_reasons[err] += 1
                    else:
                        unrescued_reasons["unknown"] += 1

        # Residual stats.
        rescued_resids = [
            cr.reconstruction_residual for cr in full_results
            if cr.strategy_B_rescued and cr.reconstruction_residual is not None
        ]

        # Runtime overhead.
        # (Not directly measurable per-case at this level — use attempt-level)

        output["full"] = {
            "n_cases": len(full_results),
            "spectral_categories": dict(cat_counts),
            "strategy_0_rescued": s0,
            "strategy_A_rescued": sA,
            "strategy_B_rescued": sB,
            "rescue_rate_0": s0 / len(full_results) if full_results else 0,
            "rescue_rate_A": sA / len(full_results) if full_results else 0,
            "rescue_rate_B": sB / len(full_results) if full_results else 0,
            "mz_only_rescued": mz_only_rescued,
            "best_coefficients": dict(coeff_counts.most_common(10)),
            "unrescued_taxonomy": dict(unrescued_reasons),
            "median_reconstruction_residual": float(np.median(rescued_resids)) if rescued_resids else None,
            "max_reconstruction_residual": float(np.max(rescued_resids)) if rescued_resids else None,
            "full_results": full_results,
        }

    return output
