"""Variable-projection updates for fixed Gamma supports.

For a fixed support, every nonlinear residual evaluation refits the active
Gamma coefficients by least squares.  Only the node parameters ``b,c`` are
passed to SciPy's numerical nonlinear least-squares optimizer.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .vandermonde import (
    build_double_vandermonde_matrix,
    pq_to_column_index,
    unvectorize_gamma,
)

SupportIndex = tuple[int, int]


def _validate_optimizer_gtol(value: object) -> float:
    """Return a positive finite nonlinear gradient tolerance."""
    if isinstance(value, bool) or not np.isscalar(value):
        raise TypeError("optimizer_gtol must be a positive finite scalar")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError("optimizer_gtol must be a positive finite scalar")
    return result


def _format_optimizer_residual(
    residual: np.ndarray, *, real_problem: bool
) -> np.ndarray:
    """Embed a projected residual in the real vector expected by SciPy."""
    if real_problem:
        return residual.real
    return np.concatenate((residual.real, residual.imag))


@dataclass
class VariableProjectionResult:
    """Final projected Gamma fit and node-optimization diagnostics."""

    b: np.ndarray
    c: np.ndarray
    Gamma: np.ndarray
    initial_residual_norm: float
    final_residual_norm: float
    nfev: int
    success: bool


@dataclass
class SupportPruningVariableProjectionResult:
    """Final state and greedy support-elimination diagnostics."""

    b: np.ndarray
    c: np.ndarray
    Gamma: np.ndarray
    support: tuple[SupportIndex, ...]
    initial_residual_norm: float
    final_residual_norm: float
    history: list[dict[str, object]]
    success: bool


def _as_real_nodes(value: Iterable[complex], *, name: str) -> np.ndarray:
    """Materialize a finite real one-dimensional node vector."""
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
    else:
        try:
            array = np.asarray(tuple(value))
        except TypeError as error:
            raise TypeError(f"{name} must be an iterable of node values") from error
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    if np.iscomplexobj(array) and np.any(np.abs(array.imag) > 0):
        raise ValueError(f"{name} must be real-valued for this update")
    result = np.asarray(array.real, dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _validate_support(
    support: Sequence[SupportIndex], m: int, n: int
) -> tuple[SupportIndex, ...]:
    """Validate support coordinates and return them as integer pairs."""
    try:
        entries = tuple((int(p), int(q)) for p, q in support)
    except (TypeError, ValueError) as error:
        raise TypeError("support must contain (p, q) index pairs") from error
    if not entries:
        raise ValueError("support must contain at least one index pair")
    if len(set(entries)) != len(entries):
        raise ValueError("support must not contain duplicate index pairs")
    for p, q in entries:
        if p < 0 or p >= m or q < 0 or q >= n:
            raise ValueError(
                f"support index {(p, q)} is outside Gamma shape {(m, n)}"
            )
        # Use the shared row-major conversion as the support-column contract.
        pq_to_column_index(p, q, n)
    return entries


def update_bc_variable_projection(
    degree: int,
    initial_b: Iterable[complex],
    initial_c: Iterable[complex],
    support: Sequence[SupportIndex],
    moment_vector: Iterable[complex],
    *,
    max_nfev: int | None = None,
    optimizer_gtol: float = 1e-8,
) -> VariableProjectionResult:
    """Optimize ``b,c`` while refitting Gamma on a fixed support each step.

    The projected residual is obtained from the least-squares fit on
    ``A_S(b,c)``.  No Gamma update outside the supplied support is permitted.
    ``success`` reports SciPy's optimizer status; the final residual is
    reported independently so that imperfect or locally converged fits remain
    diagnosable.
    """
    optimizer_gtol = _validate_optimizer_gtol(optimizer_gtol)
    b0 = _as_real_nodes(initial_b, name="initial_b")
    c0 = _as_real_nodes(initial_c, name="initial_c")
    m = len(b0)
    n = len(c0)
    support = _validate_support(support, m, n)
    active_columns = [pq_to_column_index(p, q, n) for p, q in support]

    moments = np.asarray(moment_vector)
    real_problem = np.isrealobj(moments)
    theta0 = np.concatenate((b0, c0))
    gamma_dtype = np.result_type(b0.dtype, c0.dtype, np.float64, moments.dtype)

    def fit_active(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Refit active Gamma entries and return only the projected residual."""
        b, c = theta[:m], theta[m : m + n]
        matrix, row_indices, _ = build_double_vandermonde_matrix(degree, b, c)
        if moments.ndim != 1 or len(moments) != len(row_indices):
            raise ValueError(
                f"moment_vector must be one-dimensional with length "
                f"{len(row_indices)}"
            )
        active_matrix = matrix[:, active_columns]
        active_gamma, _, _, _ = np.linalg.lstsq(
            active_matrix, moments, rcond=None
        )
        projected = active_matrix @ active_gamma - moments
        return active_gamma, projected

    def project(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        active_gamma, projected = fit_active(theta)
        gamma = np.zeros(m * n, dtype=gamma_dtype)
        gamma[active_columns] = active_gamma
        return gamma, projected, float(np.linalg.norm(projected))

    def optimizer_residual(theta: np.ndarray) -> np.ndarray:
        _, residual = fit_active(theta)
        return _format_optimizer_residual(
            residual, real_problem=real_problem
        )

    _, initial_residual, initial_residual_norm = project(theta0)
    del initial_residual
    optimization = least_squares(
        optimizer_residual,
        theta0,
        jac="2-point",
        gtol=optimizer_gtol,
        max_nfev=max_nfev,
    )
    final_gamma, _, final_residual_norm = project(optimization.x)
    final_b = optimization.x[:m]
    final_c = optimization.x[m : m + n]

    return VariableProjectionResult(
        b=np.asarray(final_b, dtype=float).copy(),
        c=np.asarray(final_c, dtype=float).copy(),
        Gamma=unvectorize_gamma(final_gamma, m, n),
        initial_residual_norm=initial_residual_norm,
        final_residual_norm=final_residual_norm,
        nfev=int(optimization.nfev),
        success=bool(optimization.success),
    )


def prune_support_with_variable_projection(
    degree: int,
    initial_b: Iterable[complex],
    initial_c: Iterable[complex],
    moment_vector: Iterable[complex],
    *,
    residual_tol: float = 1e-8,
    max_nfev: int | None = None,
    optimizer_gtol: float = 1e-8,
) -> SupportPruningVariableProjectionResult:
    """Greedily eliminate Gamma entries using variable projection.

    The starting support contains every ``(p, q)`` pair.  At each round,
    every one-entry deletion is optimized independently from the current
    nodes, and the candidate with the smallest final projected residual is
    selected.  A deletion is accepted only when that residual is at most
    ``residual_tol``.  No multi-start or support locking is used.
    """
    if isinstance(residual_tol, bool) or not np.isscalar(residual_tol):
        raise TypeError("residual_tol must be a nonnegative finite scalar")
    residual_tol = float(residual_tol)
    if not np.isfinite(residual_tol) or residual_tol < 0:
        raise ValueError("residual_tol must be a nonnegative finite scalar")
    optimizer_gtol = _validate_optimizer_gtol(optimizer_gtol)

    b = _as_real_nodes(initial_b, name="initial_b")
    c = _as_real_nodes(initial_c, name="initial_c")
    m = len(b)
    n = len(c)
    current_support: tuple[SupportIndex, ...] = tuple(
        (p, q) for p in range(m) for q in range(n)
    )
    moments = np.asarray(moment_vector)

    current = update_bc_variable_projection(
        degree,
        b,
        c,
        current_support,
        moments,
        max_nfev=max_nfev,
        optimizer_gtol=optimizer_gtol,
    )
    initial_residual_norm = current.initial_residual_norm
    history: list[dict[str, object]] = []

    while len(current_support) > 1:
        candidates: list[tuple[SupportIndex, tuple[SupportIndex, ...], VariableProjectionResult]] = []
        for deleted in current_support:
            candidate_support = tuple(
                pair for pair in current_support if pair != deleted
            )
            candidate = update_bc_variable_projection(
                degree,
                current.b,
                current.c,
                candidate_support,
                moments,
                max_nfev=max_nfev,
                optimizer_gtol=optimizer_gtol,
            )
            candidates.append((deleted, candidate_support, candidate))

        best_deleted, best_support, best = min(
            candidates, key=lambda item: item[2].final_residual_norm
        )
        accepted = bool(best.final_residual_norm <= residual_tol)
        history.append(
            {
                "support_size": len(current_support),
                "attempts": [
                    {
                        "delete": deleted,
                        "candidate_residual": candidate.final_residual_norm,
                    }
                    for deleted, _, candidate in candidates
                ],
                "selected_delete": best_deleted if accepted else None,
                "selected_residual": best.final_residual_norm,
                "accepted": accepted,
            }
        )

        if not accepted:
            break
        current_support = best_support
        current = best

    return SupportPruningVariableProjectionResult(
        b=current.b.copy(),
        c=current.c.copy(),
        Gamma=current.Gamma.copy(),
        support=current_support,
        initial_residual_norm=initial_residual_norm,
        final_residual_norm=current.final_residual_norm,
        history=history,
        success=bool(current.final_residual_norm <= residual_tol),
    )
