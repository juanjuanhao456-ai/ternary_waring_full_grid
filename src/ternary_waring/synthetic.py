"""Synthetic data generation from a known ternary Waring decomposition."""

from collections.abc import Iterable
from numbers import Number
from typing import TypeAlias

from .multi_index import ternary_monomials
from .polynomial import TernaryHomogeneousPolynomial

Scalar: TypeAlias = int | float | complex
Factor: TypeAlias = tuple[Scalar, Scalar, Scalar]


def _validate_factor(factor: Iterable[Scalar]) -> Factor:
    try:
        entries = tuple(factor)
    except TypeError as error:
        raise TypeError("each factor must be an iterable with exactly 3 entries") from error

    if len(entries) != 3:
        raise ValueError("each Waring factor must contain exactly 3 entries (a, b, c)")
    if any(not isinstance(entry, Number) for entry in entries):
        raise TypeError("Waring factor entries must be numeric")

    return entries[0], entries[1], entries[2]


def generate_waring_polynomial(
    degree: int,
    weights: Iterable[Scalar],
    factors: Iterable[Iterable[Scalar]],
) -> TernaryHomogeneousPolynomial:
    """Generate a polynomial from a known ternary Waring decomposition.

    Each factor is a complete homogeneous coordinate vector ``(a, b, c)``.
    For every ``alpha = (i, j, k)``, the normalized coefficient is computed as
    ``sum_s weights[s] * a_s**i * b_s**j * c_s**k``. Conversion to ordinary
    coefficients is delegated to :class:`TernaryHomogeneousPolynomial`.
    """
    basis = ternary_monomials(degree)

    try:
        copied_weights = tuple(weights)
    except TypeError as error:
        raise TypeError("weights must be an iterable of numeric values") from error
    if any(not isinstance(weight, Number) for weight in copied_weights):
        raise TypeError("weights must contain only numeric values")

    try:
        copied_factors = tuple(_validate_factor(factor) for factor in factors)
    except TypeError as error:
        if "factor" in str(error):
            raise
        raise TypeError("factors must be an iterable of ternary vectors") from error

    if len(copied_weights) != len(copied_factors):
        raise ValueError(
            "weights and factors must contain the same number of Waring terms"
        )

    normalized_values = []
    for i, j, k in basis:
        moment = sum(
            weight * a**i * b**j * c**k
            for weight, (a, b, c) in zip(copied_weights, copied_factors)
        )
        normalized_values.append(moment)

    return TernaryHomogeneousPolynomial.from_normalized_vector(
        degree, normalized_values
    )
