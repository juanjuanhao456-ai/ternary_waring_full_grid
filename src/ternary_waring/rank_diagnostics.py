"""SVD-based numerical rank and nullspace diagnostics."""

from numbers import Real
from typing import Any, NamedTuple

import numpy as np


class SVDDiagnostics(NamedTuple):
    """Singular values, applied tolerance, and detected numerical rank."""

    singular_values: np.ndarray
    tolerance: float
    numerical_rank: int


def _validated_tolerance(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a nonnegative real number")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return float(value)


def _full_svd(
    A: Any, rtol: float, atol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    matrix = np.asarray(A)
    if matrix.ndim != 2:
        raise ValueError("A must be a two-dimensional matrix")

    validated_rtol = _validated_tolerance(rtol, "rtol")
    validated_atol = _validated_tolerance(atol, "atol")
    left_vectors, singular_values, right_vectors_h = np.linalg.svd(
        matrix, full_matrices=True
    )

    largest_singular_value = (
        float(singular_values[0]) if singular_values.size else 0.0
    )
    tolerance = max(validated_atol, validated_rtol * largest_singular_value)
    numerical_rank = int(np.count_nonzero(singular_values > tolerance))

    return (
        left_vectors,
        singular_values,
        right_vectors_h,
        tolerance,
        numerical_rank,
    )


def svd_diagnostics(
    A: Any, rtol: float = 1e-10, atol: float = 0.0
) -> SVDDiagnostics:
    """Return explicit SVD rank diagnostics for a two-dimensional matrix."""
    _, singular_values, _, tolerance, numerical_rank = _full_svd(A, rtol, atol)
    return SVDDiagnostics(singular_values, tolerance, numerical_rank)


def right_nullspace(
    A: Any, rtol: float = 1e-10, atol: float = 0.0
) -> np.ndarray:
    """Return columns spanning the numerical right nullspace of ``A``."""
    _, _, right_vectors_h, _, numerical_rank = _full_svd(A, rtol, atol)
    return right_vectors_h.conj().T[:, numerical_rank:]


def left_nullspace(
    A: Any, rtol: float = 1e-10, atol: float = 0.0
) -> np.ndarray:
    """Return columns ``L`` satisfying ``L.T @ A`` approximately zero."""
    left_vectors, _, _, _, numerical_rank = _full_svd(A, rtol, atol)
    return left_vectors[:, numerical_rank:].conj()


def catalecticant_rank_lower_bound(
    poly: "TernaryHomogeneousPolynomial",
    rtol: float = 1e-10,
    atol: float = 0.0,
) -> tuple[int, dict[int, int]]:
    """Compute a lower bound on the Waring rank from Catalecticant ranks.

    Constructs the Catalecticant for every valid degree split
    ``p = 0, ..., d``, computes each numerical rank, and returns the
    maximum as a rank lower bound.

    Parameters
    ----------
    poly
        Homogeneous ternary polynomial.
    rtol
        Relative tolerance for numerical rank.
    atol
        Absolute tolerance for numerical rank.

    Returns
    -------
    tuple[int, dict[int, int]]
        ``(lower_bound, ranks_by_p)`` where *lower_bound* is
        ``max(ranks)`` and *ranks_by_p* maps each ``p`` to its
        Catalecticant numerical rank.
    """
    from .catalecticant import build_catalecticant  # noqa: PLC0415

    degree = poly.degree
    ranks: dict[int, int] = {}

    for p in range(degree + 1):
        matrix, _, _ = build_catalecticant(poly, p)
        diagnostics = svd_diagnostics(matrix, rtol=rtol, atol=atol)
        ranks[p] = diagnostics.numerical_rank

    lower_bound = max(ranks.values()) if ranks else 0
    return lower_bound, ranks