"""Canonical multi-index utilities for ternary homogeneous polynomials.

For a fixed total degree, monomials are ordered by decreasing exponent of
``x`` and then, for equal ``x`` exponent, by decreasing exponent of ``y``.
The exponent of ``z`` is determined by the total degree.
"""

from math import factorial
from numbers import Integral
from typing import Iterable

MultiIndex = tuple[int, int, int]


def validate_multi_index(alpha: Iterable[int]) -> MultiIndex:
    """Validate ``alpha`` and return it as a canonical three-integer tuple."""
    try:
        entries = tuple(alpha)
    except TypeError as error:
        raise TypeError("a multi-index must be an iterable with exactly 3 entries") from error

    if len(entries) != 3:
        raise ValueError("a ternary multi-index must contain exactly 3 entries")

    validated: list[int] = []
    for entry in entries:
        if isinstance(entry, bool) or not isinstance(entry, Integral):
            raise TypeError("multi-index entries must be integers, not booleans")
        if entry < 0:
            raise ValueError("multi-index entries must be nonnegative")
        validated.append(int(entry))

    return validated[0], validated[1], validated[2]


def total_degree(alpha: Iterable[int]) -> int:
    """Return the total degree ``i + j + k`` of a ternary multi-index."""
    i, j, k = validate_multi_index(alpha)
    return i + j + k


def _validate_degree(degree: int) -> int:
    if isinstance(degree, bool) or not isinstance(degree, Integral):
        raise TypeError("degree must be a nonnegative integer, not a boolean")
    if degree < 0:
        raise ValueError("degree must be nonnegative")
    return int(degree)


def ternary_monomials(degree: int) -> tuple[MultiIndex, ...]:
    """Return degree-``degree`` multi-indices in the canonical ordering.

    The exponent of ``x`` decreases first. For a fixed exponent of ``x``,
    the exponent of ``y`` decreases; the exponent of ``z`` is determined.
    """
    degree = _validate_degree(degree)
    monomials: list[MultiIndex] = []

    for i in range(degree, -1, -1):
        remaining_degree = degree - i
        for j in range(remaining_degree, -1, -1):
            k = remaining_degree - j
            monomials.append((i, j, k))

    return tuple(monomials)


def monomial_index_map(degree: int) -> dict[MultiIndex, int]:
    """Map each degree-``degree`` multi-index to its canonical position."""
    return {alpha: position for position, alpha in enumerate(ternary_monomials(degree))}


def multinomial_coefficient(alpha: Iterable[int]) -> int:
    """Return ``(i + j + k)! / (i! j! k!)`` exactly as an integer."""
    i, j, k = validate_multi_index(alpha)
    return factorial(i + j + k) // (factorial(i) * factorial(j) * factorial(k))
