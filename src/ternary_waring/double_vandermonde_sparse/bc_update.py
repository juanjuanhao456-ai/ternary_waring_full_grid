"""Numerical fixed-Gamma updates for the ``b,c`` node parameters.

This module performs one local least-squares update of the node parameters.
Gamma remains fixed throughout the optimization; sparse Gamma recovery and
alternating outer loops are intentionally left to later stages.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .bc_objective import bc_residual


@dataclass
class BCUpdateResult:
    """Result and diagnostics from one fixed-Gamma node update."""

    b: np.ndarray
    c: np.ndarray
    initial_residual_norm: float
    final_residual_norm: float
    success: bool
    nfev: int
    message: str


def _as_real_node_vector(value: Iterable[complex], *, name: str) -> np.ndarray:
    """Materialize a finite real one-dimensional node vector."""
    if isinstance(value, np.ndarray):
        array = np.asarray(value)
    else:
        try:
            array = np.asarray(tuple(value))
        except TypeError as error:
            raise TypeError(f"{name} must be an iterable of node values") from error

    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    if np.iscomplexobj(array) and np.any(np.abs(array.imag) > 0):
        raise ValueError(f"{name} must be real-valued for this update")
    result = np.asarray(array.real, dtype=float)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def update_bc_least_squares(
    degree: int,
    initial_b: Iterable[complex],
    initial_c: Iterable[complex],
    Gamma: Iterable[Iterable[complex]],
    moment_vector: Iterable[complex],
    *,
    residual_tol: float = 1e-10,
    max_nfev: int | None = None,
) -> BCUpdateResult:
    """Update real ``b,c`` by minimizing the fixed-Gamma residual.

    Parameters are packed as ``theta = [b..., c...]`` for SciPy and unpacked
    before every call to :func:`bc_residual`.  The optimizer uses SciPy's
    numerical two-point Jacobian.  Complex-valued target residuals are
    represented by concatenated real and imaginary parts for the optimizer;
    reported residual norms use the original complex residual.
    """
    if isinstance(residual_tol, bool) or not np.isscalar(residual_tol):
        raise TypeError("residual_tol must be a nonnegative finite scalar")
    residual_tol = float(residual_tol)
    if not np.isfinite(residual_tol) or residual_tol < 0:
        raise ValueError("residual_tol must be a nonnegative finite scalar")

    b0 = _as_real_node_vector(initial_b, name="initial_b")
    c0 = _as_real_node_vector(initial_c, name="initial_c")
    theta0 = np.concatenate((b0, c0))
    m = len(b0)
    n = len(c0)

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return theta[:m], theta[m : m + n]

    def optimizer_residual(theta: np.ndarray) -> np.ndarray:
        b, c = unpack(theta)
        residual = bc_residual(degree, b, c, Gamma, moment_vector)
        return np.concatenate((residual.real, residual.imag))

    initial_residual = bc_residual(degree, b0, c0, Gamma, moment_vector)
    initial_residual_norm = float(np.linalg.norm(initial_residual))

    optimization = least_squares(
        optimizer_residual,
        theta0,
        jac="2-point",
        max_nfev=max_nfev,
    )
    updated_b, updated_c = unpack(optimization.x)
    final_residual = bc_residual(
        degree, updated_b, updated_c, Gamma, moment_vector
    )
    final_residual_norm = float(np.linalg.norm(final_residual))

    return BCUpdateResult(
        b=np.asarray(updated_b, dtype=float).copy(),
        c=np.asarray(updated_c, dtype=float).copy(),
        initial_residual_norm=initial_residual_norm,
        final_residual_norm=final_residual_norm,
        success=bool(optimization.success),
        nfev=int(optimization.nfev),
        message=str(optimization.message),
    )

