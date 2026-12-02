"""Public solver interface for Double Vandermonde sparse decomposition.

This module packages the established multi-start variable-projection support
pruning route without changing any of its numerical steps.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..polynomial import TernaryHomogeneousPolynomial
from ..weights import decomposition_residual, reconstruct_from_affine_points
from .initialization import generate_initial_bc
from .moments import polynomial_to_moment_vector
from .multistart import solve_varpro_pruning_multistart
from .variable_projection import SupportIndex, _validate_optimizer_gtol


@dataclass
class DoubleVandermondeSparseResult:
    """Result of the public Double Vandermonde sparse solver.

    ``history`` contains diagnostic dictionaries for the restarts selected by
    the calling interface.  ``best_initialization_index`` is set only by the
    automatic-initialization interface.
    """

    success: bool
    b: np.ndarray
    c: np.ndarray
    Gamma: np.ndarray
    support: tuple[SupportIndex, ...]
    nnz: int
    residual_norm: float
    best_restart: int
    history: list[dict[str, object]]
    message: str
    reconstructed: TernaryHomogeneousPolynomial | None = None
    polynomial_residual: float | None = None
    best_initialization_index: int | None = None
    requested_n_starts: int | None = None
    executed_n_starts: int | None = None
    adaptive_multistart: bool = False
    early_stopped: bool = False
    early_stop_stage: int | None = None
    early_stop_reason: str | None = None


def _adaptive_start_checkpoints(n_starts: int) -> tuple[int, ...]:
    """Return cumulative doubling checkpoints ending at ``n_starts``."""
    if isinstance(n_starts, bool) or not isinstance(n_starts, Integral):
        raise TypeError("n_starts must be an integer")
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1")
    n_starts = int(n_starts)
    checkpoints: list[int] = []
    checkpoint = 1
    while checkpoint < n_starts:
        checkpoints.append(checkpoint)
        checkpoint *= 2
    checkpoints.append(n_starts)
    return tuple(checkpoints)


def _validate_rank_lower_bound(value: object) -> int | None:
    """Normalize an optional nonnegative lower bound without computing it."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("rank_lower_bound must be a nonnegative integer or None")
    return int(value)


def solve_double_vandermonde_sparse(
    degree: int,
    moment_vector: Iterable[complex],
    initial_b: Iterable[complex],
    initial_c: Iterable[complex],
    *,
    residual_tol: float = 1e-8,
    n_starts: int = 8,
    seed: int = 2026,
    optimizer_gtol: float = 1e-8,
) -> DoubleVandermondeSparseResult:
    """Solve a sparse Double Vandermonde moment decomposition.

    The function delegates the complete numerical workflow to
    :func:`solve_varpro_pruning_multistart`: each restart performs
    variable-projection support pruning, and the best feasible sparse result
    is selected.  No additional optimization or support-selection strategy is
    introduced here.
    """
    optimizer_gtol = _validate_optimizer_gtol(optimizer_gtol)
    multi_start = solve_varpro_pruning_multistart(
        degree,
        initial_b,
        initial_c,
        moment_vector,
        residual_tol=residual_tol,
        n_starts=n_starts,
        seed=seed,
        optimizer_gtol=optimizer_gtol,
    )
    support = tuple(multi_start.support)
    success = bool(
        multi_start.residual_norm <= residual_tol and len(support) > 0
    )
    if success:
        message = "A nonempty sparse support was recovered within residual tolerance."
    elif not support:
        message = "No nonempty Gamma support was recovered."
    else:
        message = "The best multi-start result did not meet residual tolerance."

    return DoubleVandermondeSparseResult(
        success=success,
        b=multi_start.b.copy(),
        c=multi_start.c.copy(),
        Gamma=multi_start.Gamma.copy(),
        support=support,
        nnz=multi_start.nnz,
        residual_norm=multi_start.residual_norm,
        best_restart=multi_start.best_restart,
        history=list(multi_start.attempts),
        message=message,
        requested_n_starts=n_starts,
        executed_n_starts=len(multi_start.attempts),
    )


def solve_double_vandermonde_polynomial(
    poly: TernaryHomogeneousPolynomial,
    initial_b: Iterable[complex],
    initial_c: Iterable[complex],
    *,
    residual_tol: float = 1e-8,
    n_starts: int = 8,
    seed: int = 2026,
    optimizer_gtol: float = 1e-8,
) -> DoubleVandermondeSparseResult:
    """Solve a Double Vandermonde decomposition directly from ``poly``.

    Normalized coefficients are extracted in the shared canonical monomial
    ordering, then passed unchanged to :func:`solve_double_vandermonde_sparse`.
    The final active Gamma entries are converted to x-chart affine Waring
    terms for an independent polynomial reconstruction check.
    """
    optimizer_gtol = _validate_optimizer_gtol(optimizer_gtol)
    moment_vector, _ = polynomial_to_moment_vector(poly)
    result = solve_double_vandermonde_sparse(
        poly.degree,
        moment_vector,
        initial_b,
        initial_c,
        residual_tol=residual_tol,
        n_starts=n_starts,
        seed=seed,
        optimizer_gtol=optimizer_gtol,
    )

    affine_points = [
        (float(result.b[p]), float(result.c[q])) for p, q in result.support
    ]
    weights = [complex(result.Gamma[p, q]) for p, q in result.support]
    reconstructed = reconstruct_from_affine_points(
        poly.degree, affine_points, weights, chart="x"
    )
    polynomial_residual = decomposition_residual(poly, reconstructed)

    result.reconstructed = reconstructed
    result.polynomial_residual = polynomial_residual
    if result.success and polynomial_residual <= residual_tol:
        result.message = (
            "A nonempty sparse support was recovered and independently "
            "reconstructed within residual tolerance."
        )
    elif result.success:
        result.success = False
        result.message = (
            "The moment fit met tolerance, but polynomial reconstruction did not."
        )

    return result


def solve_double_vandermonde_polynomial_auto_init(
    poly: TernaryHomogeneousPolynomial,
    m: int,
    n: int,
    *,
    n_starts: int = 8,
    seed: int = 2026,
    init_scale: float = 1.0,
    residual_tol: float = 1e-8,
    rank_lower_bound: int | None = None,
    adaptive_multistart: bool = False,
    optimizer_gtol: float = 1e-8,
) -> DoubleVandermondeSparseResult:
    """Solve ``poly`` using generated starts for known node counts ``m,n``.

    Each generated ``(b,c)`` pair is treated as exactly one restart: the
    existing polynomial solver is called with ``n_starts=1``.  This preserves
    the established variable-projection workflow while avoiding nested
    ``n_starts * n_starts`` multi-start evaluation.
    """
    rank_lower_bound = _validate_rank_lower_bound(rank_lower_bound)
    optimizer_gtol = _validate_optimizer_gtol(optimizer_gtol)
    if not isinstance(adaptive_multistart, bool):
        raise TypeError("adaptive_multistart must be a boolean")

    initializations = generate_initial_bc(
        m, n, n_starts=n_starts, seed=seed, scale=init_scale
    )
    requested_n_starts = len(initializations)
    checkpoints = set(_adaptive_start_checkpoints(requested_n_starts))
    candidates: list[DoubleVandermondeSparseResult] = []
    history: list[dict[str, object]] = []
    early_stopped = False
    early_stop_stage: int | None = None
    early_stop_reason: str | None = None

    for index, (initial_b, initial_c) in enumerate(initializations):
        candidate = solve_double_vandermonde_polynomial(
            poly,
            initial_b,
            initial_c,
            residual_tol=residual_tol,
            n_starts=1,
            seed=seed,
            optimizer_gtol=optimizer_gtol,
        )
        candidates.append(candidate)
        history.append(
            {
                "initialization_index": index,
                "initial_b": initial_b.tolist(),
                "initial_c": initial_c.tolist(),
                "nnz": candidate.nnz,
                "residual_norm": candidate.residual_norm,
                "polynomial_residual": candidate.polynomial_residual,
                "success": candidate.success,
                "support": candidate.support,
            }
        )

        executed_n_starts = index + 1
        if (
            adaptive_multistart
            and rank_lower_bound is not None
            and executed_n_starts in checkpoints
            and executed_n_starts < requested_n_starts
            and any(
                completed.success
                and completed.nnz == rank_lower_bound
                for completed in candidates
            )
        ):
            early_stopped = True
            early_stop_stage = executed_n_starts
            early_stop_reason = "certified_rank_lower_bound_reached"
            break

    feasible_indices = [
        index for index, candidate in enumerate(candidates) if candidate.success
    ]
    if feasible_indices:
        best_index = min(
            feasible_indices,
            key=lambda index: (
                candidates[index].nnz,
                candidates[index].residual_norm,
            ),
        )
    else:
        best_index = min(
            range(len(candidates)), key=lambda index: candidates[index].residual_norm
        )

    best = candidates[best_index]
    best_initialization_index = int(
        history[best_index]["initialization_index"]
    )
    best.best_initialization_index = best_initialization_index
    best.history = history
    best.requested_n_starts = requested_n_starts
    best.executed_n_starts = len(candidates)
    best.adaptive_multistart = adaptive_multistart
    best.early_stopped = early_stopped
    best.early_stop_stage = early_stop_stage
    best.early_stop_reason = early_stop_reason
    best.message = (
        f"Automatic initialization {best_initialization_index} selected: "
        f"{best.message}"
    )
    return best
