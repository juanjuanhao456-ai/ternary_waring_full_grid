"""Catalecticant construction for ternary homogeneous polynomials."""

from numbers import Integral

import numpy as np

from .multi_index import MultiIndex, ternary_monomials
from .polynomial import TernaryHomogeneousPolynomial


def build_catalecticant(
    poly: TernaryHomogeneousPolynomial, p: int
) -> tuple[np.ndarray, tuple[MultiIndex, ...], tuple[MultiIndex, ...]]:
    """Build the degree split ``(p, d-p)`` moment Catalecticant.

    Rows use ``ternary_monomials(p)`` and columns use
    ``ternary_monomials(d-p)``. The entry indexed by ``alpha, beta`` is the
    normalized coefficient ``m_(alpha + beta)``.
    """
    if not isinstance(poly, TernaryHomogeneousPolynomial):
        raise TypeError("poly must be a TernaryHomogeneousPolynomial")
    if isinstance(p, bool) or not isinstance(p, Integral):
        raise TypeError("p must be an integer")

    p = int(p)
    if p < 0 or p > poly.degree:
        raise ValueError(f"p must satisfy 0 <= p <= {poly.degree}")

    q = poly.degree - p
    row_basis = ternary_monomials(p)
    col_basis = ternary_monomials(q)

    entries = [
        [
            poly.normalized_coefficient(
                (
                    alpha[0] + beta[0],
                    alpha[1] + beta[1],
                    alpha[2] + beta[2],
                )
            )
            for beta in col_basis
        ]
        for alpha in row_basis
    ]

    return np.asarray(entries), row_basis, col_basis
