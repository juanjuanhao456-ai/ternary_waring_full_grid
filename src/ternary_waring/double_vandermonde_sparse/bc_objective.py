"""Fixed-Gamma residual objectives for the ``b,c`` node parameters.

This module defines the nonlinear objective only.  It does not optimize the
nodes or update Gamma; those operations belong to later alternating stages.
"""

from collections.abc import Iterable

import numpy as np

from .vandermonde import build_double_vandermonde_matrix, vectorize_gamma


def _materialize_vector(value: Iterable[complex], *, name: str) -> np.ndarray:
    """Materialize an array-like node input once, including generators."""
    if isinstance(value, np.ndarray):
        return np.asarray(value)
    try:
        return np.asarray(tuple(value))
    except TypeError as error:
        raise TypeError(f"{name} must be an iterable of node values") from error


def bc_residual(
    degree: int,
    b: Iterable[complex],
    c: Iterable[complex],
    Gamma: Iterable[Iterable[complex]],
    moment_vector: Iterable[complex],
) -> np.ndarray:
    """Return ``A(b,c) vec(Gamma) - moment_vector`` for fixed Gamma."""
    b_array = _materialize_vector(b, name="b")
    c_array = _materialize_vector(c, name="c")
    matrix, row_indices, _ = build_double_vandermonde_matrix(
        degree, b_array, c_array
    )

    gamma_matrix = np.asarray(Gamma)
    expected_shape = (len(b_array), len(c_array))
    if gamma_matrix.ndim != 2 or gamma_matrix.shape != expected_shape:
        raise ValueError(
            f"Gamma shape {gamma_matrix.shape} does not match expected "
            f"shape {expected_shape}"
        )

    moments = np.asarray(moment_vector)
    if moments.ndim != 1:
        raise ValueError("moment_vector must be a one-dimensional array")
    if len(moments) != len(row_indices):
        raise ValueError(
            f"moment_vector has length {len(moments)}, expected {len(row_indices)}"
        )

    return matrix @ vectorize_gamma(gamma_matrix) - moments


def bc_objective(
    degree: int,
    b: Iterable[complex],
    c: Iterable[complex],
    Gamma: Iterable[Iterable[complex]],
    moment_vector: Iterable[complex],
) -> float:
    """Return the fixed-Gamma objective ``0.5 * ||bc_residual||_2**2``."""
    residual = bc_residual(degree, b, c, Gamma, moment_vector)
    return float(0.5 * np.vdot(residual, residual).real)

