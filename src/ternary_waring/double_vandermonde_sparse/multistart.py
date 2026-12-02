"""Multi-start wrapper for variable-projection support pruning.

This module varies only the initial node values.  The underlying
variable-projection and support-pruning algorithms are kept unchanged.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .variable_projection import (
    SupportIndex,
    _as_real_nodes,
    _validate_optimizer_gtol,
    prune_support_with_variable_projection,
)


@dataclass
class MultiStartResult:
    """Selected result and all restart diagnostics."""

    b: np.ndarray
    c: np.ndarray
    Gamma: np.ndarray
    support: tuple[SupportIndex, ...]
    nnz: int
    residual_norm: float
    success: bool
    best_restart: int
    attempts: list[dict[str, object]]


def solve_varpro_pruning_multistart(
    degree: int,
    b0: Iterable[complex],
    c0: Iterable[complex],
    moment_vector: Iterable[complex],
    *,
    n_starts: int = 8,
    seed: int = 2026,
    residual_tol: float = 1e-8,
    perturb_scale: float = 1.0,
    max_nfev: int | None = None,
    optimizer_gtol: float = 1e-8,
) -> MultiStartResult:
    """Run variable-projection pruning from multiple deterministic starts.

    Restart zero uses ``b0,c0`` exactly.  Later restarts add independent
    Gaussian perturbations with standard deviation
    ``perturb_scale * max(1, abs(node))`` to each node.  A feasible result is
    one with residual strictly below ``residual_tol``.  Feasible candidates
    are ranked by ``(nnz, residual)``; when none is feasible, residual alone
    determines the selected restart.
    """
    if isinstance(n_starts, bool) or not isinstance(n_starts, int) or n_starts < 1:
        raise ValueError("n_starts must be a positive integer")
    if isinstance(perturb_scale, bool) or not np.isscalar(perturb_scale):
        raise TypeError("perturb_scale must be a nonnegative finite scalar")
    perturb_scale = float(perturb_scale)
    if not np.isfinite(perturb_scale) or perturb_scale < 0:
        raise ValueError("perturb_scale must be a nonnegative finite scalar")
    optimizer_gtol = _validate_optimizer_gtol(optimizer_gtol)

    base_b = _as_real_nodes(b0, name="b0")
    base_c = _as_real_nodes(c0, name="c0")
    rng = np.random.default_rng(seed)
    attempts: list[dict[str, object]] = []
    results = []

    for restart in range(n_starts):
        if restart == 0:
            initial_b = base_b.copy()
            initial_c = base_c.copy()
        else:
            b_std = perturb_scale * np.maximum(1.0, np.abs(base_b))
            c_std = perturb_scale * np.maximum(1.0, np.abs(base_c))
            initial_b = base_b + rng.normal(0.0, b_std)
            initial_c = base_c + rng.normal(0.0, c_std)

        result = prune_support_with_variable_projection(
            degree,
            initial_b,
            initial_c,
            moment_vector,
            residual_tol=residual_tol,
            max_nfev=max_nfev,
            optimizer_gtol=optimizer_gtol,
        )
        results.append(result)
        feasible = bool(result.final_residual_norm < residual_tol)
        attempts.append(
            {
                "restart": restart,
                "initial_b": initial_b.tolist(),
                "initial_c": initial_c.tolist(),
                "final_nnz": len(result.support),
                "final_residual": result.final_residual_norm,
                "success": feasible,
                "optimizer_success": result.success,
                "final_support": result.support,
            }
        )

    feasible_indices = [
        index
        for index, result in enumerate(results)
        if result.final_residual_norm < residual_tol
    ]
    if feasible_indices:
        best_index = min(
            feasible_indices,
            key=lambda index: (
                len(results[index].support),
                results[index].final_residual_norm,
            ),
        )
    else:
        best_index = min(
            range(len(results)),
            key=lambda index: results[index].final_residual_norm,
        )

    best = results[best_index]
    return MultiStartResult(
        b=best.b.copy(),
        c=best.c.copy(),
        Gamma=best.Gamma.copy(),
        support=best.support,
        nnz=len(best.support),
        residual_norm=best.final_residual_norm,
        success=bool(best.final_residual_norm < residual_tol),
        best_restart=best_index,
        attempts=attempts,
    )
