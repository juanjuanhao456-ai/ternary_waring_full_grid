"""Moment coordinates for the Double Vandermonde route.

The future implementation will adapt the existing ternary homogeneous
polynomial representation to the x-affine model, whose moments have the
form ``m[j, k] = sum_{p,q} Gamma[p, q] b[p]**j c[q]**k`` for ``j + k <= d``.

The ``(j, k)`` ordering is derived from the project's canonical ordering of
the full monomials ``(i, j, k)``.  It is therefore not an independent
ordering convention.
"""

from collections.abc import Iterable

import numpy as np

from ..multi_index import monomial_index_map, ternary_monomials
from ..polynomial import TernaryHomogeneousPolynomial
from .model import DoubleVandermondeProblem

MomentIndex = tuple[int, int]


def moment_indices(degree: int) -> tuple[MomentIndex, ...]:
    """Return canonical two-dimensional moment indices for ``degree``.

    For each canonical full monomial ``(i, j, k)``, the returned index is
    ``(j, k)``.  In particular, ``i`` is always ``degree - j - k``.
    """
    # Sorting through the shared index map makes the dependency on the
    # project's canonical monomial ordering explicit.
    canonical_positions = monomial_index_map(degree)
    ordered_monomials = tuple(
        sorted(canonical_positions, key=canonical_positions.__getitem__)
    )

    # Keep this consistency check close to the mapping definition so that a
    # future change to the shared monomial utility cannot silently alter the
    # moment interface.
    if ordered_monomials != ternary_monomials(degree):
        raise RuntimeError("canonical monomial ordering is inconsistent")

    return tuple((i_j_k[1], i_j_k[2]) for i_j_k in ordered_monomials)


def polynomial_to_moment_vector(
    poly: TernaryHomogeneousPolynomial,
) -> tuple[np.ndarray, tuple[MomentIndex, ...]]:
    """Extract normalized coefficients in canonical ``(j, k)`` order.

    Returns ``(moments, indices)`` where ``moments[t]`` is exactly the
    normalized coefficient of the full monomial corresponding to
    ``indices[t]``.
    """
    if not isinstance(poly, TernaryHomogeneousPolynomial):
        raise TypeError("poly must be a TernaryHomogeneousPolynomial")

    indices = moment_indices(poly.degree)
    moments = np.asarray(poly.normalized_vector())
    return moments, indices


def moments_from_parameters(
    degree: int,
    b: Iterable[complex],
    c: Iterable[complex],
    Gamma: Iterable[Iterable[complex]],
) -> tuple[np.ndarray, tuple[MomentIndex, ...]]:
    """Compute reference moments by explicit summation over all node pairs.

    The returned order is the same canonical ``(j, k)`` order as
    :func:`polynomial_to_moment_vector`.  The calculation intentionally uses
    the defining sum rather than a structured matrix product, so it can serve
    as an independent reference for the future Vandermonde implementation.
    """
    problem = DoubleVandermondeProblem(degree, b, c, Gamma)
    indices = moment_indices(problem.degree)

    values = []
    for j, k in indices:
        moment = 0
        for p in range(problem.m):
            for q in range(problem.n):
                moment += (
                    problem.Gamma[p, q]
                    * problem.b[p] ** j
                    * problem.c[q] ** k
                )
        values.append(moment)

    return np.asarray(values), indices
