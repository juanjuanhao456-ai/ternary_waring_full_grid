"""Least-squares recovery of a general Gamma matrix for fixed nodes.

This module deliberately solves only the dense linear least-squares problem
for fixed ``b`` and ``c``.  Sparsity penalties, thresholding, and alternating
updates are separate future stages.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .vandermonde import (
    build_double_vandermonde_matrix,
    unvectorize_gamma,
)


@dataclass
class GammaSolveResult:
    """Diagnostics and solution returned by :func:`solve_gamma_least_squares`."""

    Gamma: np.ndarray
    gamma: np.ndarray
    residual_norm: float
    rank: int
    singular_values: np.ndarray
    condition_number: float
    success: bool


@dataclass
class GammaPruningResult:
    """Solution and deletion history from support-pruned Gamma recovery."""

    Gamma: np.ndarray
    gamma: np.ndarray
    support_mask: np.ndarray
    nnz: int
    residual_norm: float
    history: list[dict[str, object]]
    success: bool


def solve_gamma_least_squares(
    degree: int,
    b: Iterable[complex],
    c: Iterable[complex],
    moment_vector: Iterable[complex],
    *,
    residual_tol: float = 1e-12,
    rcond: float | None = None,
) -> GammaSolveResult:
    """Recover a general Gamma matrix by ordinary linear least squares.

    The design matrix is built by
    :func:`build_double_vandermonde_matrix`, and Gamma is restored using the
    shared row-major ``(p, q)`` convention.  No explicit matrix inverse is
    used.  ``success`` means that the computed residual is finite and does
    not exceed ``residual_tol``; rank and singular values remain available for
    diagnosing underdetermined or ill-conditioned systems.
    """
    if isinstance(residual_tol, bool) or not np.isscalar(residual_tol):
        raise TypeError("residual_tol must be a nonnegative finite scalar")
    residual_tol = float(residual_tol)
    if not np.isfinite(residual_tol) or residual_tol < 0:
        raise ValueError("residual_tol must be a nonnegative finite scalar")

    # Materialize iterables once so generator inputs are handled consistently
    # both by matrix construction and by Gamma shape restoration.
    b_array = np.asarray(b)
    c_array = np.asarray(c)
    matrix, row_indices, _ = build_double_vandermonde_matrix(
        degree, b_array, c_array
    )
    moments = np.asarray(moment_vector)
    if moments.ndim != 1:
        raise ValueError("moment_vector must be a one-dimensional array")
    if len(moments) != len(row_indices):
        raise ValueError(
            f"moment_vector has length {len(moments)}, expected {len(row_indices)}"
        )

    gamma, _, rank, singular_values = np.linalg.lstsq(
        matrix, moments, rcond=rcond
    )
    residual_norm = float(np.linalg.norm(matrix @ gamma - moments))

    if len(singular_values) == 0 or singular_values[-1] == 0:
        condition_number = float("inf")
    else:
        condition_number = float(abs(singular_values[0] / singular_values[-1]))

    Gamma = unvectorize_gamma(gamma, len(b_array), len(c_array))

    return GammaSolveResult(
        Gamma=Gamma,
        gamma=gamma,
        residual_norm=residual_norm,
        rank=int(rank),
        singular_values=singular_values,
        condition_number=condition_number,
        success=bool(np.isfinite(residual_norm) and residual_norm <= residual_tol),
    )


def solve_gamma_support_pruning(
    degree: int,
    b: Iterable[complex],
    c: Iterable[complex],
    moment_vector: Iterable[complex],
    *,
    residual_tol: float = 1e-10,
    rcond: float | None = None,
) -> GammaPruningResult:
    """Greedily prune Gamma support while preserving the residual tolerance.

    The initial least-squares solution determines the order of deletion
    attempts, from smallest to largest coefficient magnitude.  Every trial
    solves a fresh least-squares problem using only the currently retained
    columns.  No coefficient threshold is used to define support: accepted
    deletions are set exactly to zero, and the returned support is the exact
    nonzero support of the final vector.
    """
    b_array = np.asarray(b)
    c_array = np.asarray(c)
    initial = solve_gamma_least_squares(
        degree,
        b_array,
        c_array,
        moment_vector,
        residual_tol=residual_tol,
        rcond=rcond,
    )
    matrix, row_indices, column_indices = build_double_vandermonde_matrix(
        degree, b_array, c_array
    )
    moments = np.asarray(moment_vector)
    if moments.ndim != 1 or len(moments) != len(row_indices):
        # The initial solve already validates this in normal use; this guard
        # keeps the refit stage's invariant explicit.
        raise ValueError("moment_vector must match the design-matrix row count")

    def refit(active_columns: list[int]) -> tuple[np.ndarray, float]:
        """Fit moments using only the columns in ``active_columns``."""
        if not active_columns:
            trial_gamma = np.zeros(
                0,
                dtype=np.result_type(matrix.dtype, moments.dtype),
            )
            return trial_gamma, float(np.linalg.norm(moments))

        trial_values, _, _, _ = np.linalg.lstsq(
            matrix[:, active_columns], moments, rcond=rcond
        )
        trial_residual = float(
            np.linalg.norm(matrix[:, active_columns] @ trial_values - moments)
        )
        return trial_values, trial_residual

    active_columns = list(range(matrix.shape[1]))
    candidates = sorted(
        active_columns,
        key=lambda column: abs(initial.gamma[column]),
    )
    current_gamma = np.asarray(initial.gamma).copy()
    history: list[dict[str, object]] = []

    for column in candidates:
        if column not in active_columns:
            continue

        support_size_before = len(active_columns)
        trial_columns = [item for item in active_columns if item != column]
        trial_values, trial_residual = refit(trial_columns)
        accepted = bool(
            np.isfinite(trial_residual) and trial_residual <= residual_tol
        )
        p, q = column_indices[column]
        history.append(
            {
                "column_index": int(column),
                "pq": (int(p), int(q)),
                "support_size_before": support_size_before,
                "refit_residual_norm": trial_residual,
                "accepted": accepted,
            }
        )

        if accepted:
            active_columns = trial_columns
            current_gamma = np.zeros_like(current_gamma)
            current_gamma[active_columns] = trial_values

    final_gamma = current_gamma
    final_Gamma = unvectorize_gamma(final_gamma, len(b_array), len(c_array))
    final_support_mask = np.abs(final_Gamma) > 0
    final_residual = float(np.linalg.norm(matrix @ final_gamma - moments))

    return GammaPruningResult(
        Gamma=final_Gamma,
        gamma=final_gamma,
        support_mask=final_support_mask,
        nnz=int(np.count_nonzero(final_support_mask)),
        residual_norm=final_residual,
        history=history,
        success=bool(np.isfinite(final_residual) and final_residual <= residual_tol),
    )
