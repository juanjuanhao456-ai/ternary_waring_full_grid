"""Validated data model for the Double Vandermonde route.

The intended model is

    f(x, y, z) = sum_{p,q} Gamma[p, q] *
        (x + b[p] * y + c[q] * z)**d,

where ``Gamma`` is a general ``m x n`` matrix.  In particular, no diagonal
structure is imposed on ``Gamma``.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np


def _as_numeric_array(value: Any, *, name: str) -> np.ndarray:
    """Convert *value* to an array and reject non-numeric data."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be convertible to a numeric numpy array") from error

    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    return array


def _validate_tolerance(tol: float) -> float:
    """Validate and normalize a support/nnz tolerance."""
    if isinstance(tol, bool) or not np.isscalar(tol):
        raise TypeError("tol must be a nonnegative finite scalar")
    tolerance = float(tol)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tol must be a nonnegative finite scalar")
    return tolerance


@dataclass
class DoubleVandermondeProblem:
    """Input data for a structured ternary Double Vandermonde model.

    Parameters
    ----------
    degree
        Nonnegative homogeneous polynomial degree.
    b, c
        One-dimensional node arrays of lengths ``m`` and ``n``.
    Gamma
        General ``m x n`` coefficient matrix.  Its entries correspond to
        all node pairs ``(b[p], c[q])``; it is not assumed to be diagonal.
    """

    degree: int
    b: np.ndarray
    c: np.ndarray
    Gamma: np.ndarray

    def __post_init__(self) -> None:
        if isinstance(self.degree, bool) or not isinstance(self.degree, Integral):
            raise TypeError("degree must be a nonnegative integer")
        if self.degree < 0:
            raise ValueError("degree must be nonnegative")
        self.degree = int(self.degree)

        self.b = _as_numeric_array(self.b, name="b")
        self.c = _as_numeric_array(self.c, name="c")
        self.Gamma = _as_numeric_array(self.Gamma, name="Gamma")

        if self.b.ndim != 1:
            raise ValueError("b must be a one-dimensional array")
        if self.c.ndim != 1:
            raise ValueError("c must be a one-dimensional array")
        if self.Gamma.ndim != 2:
            raise ValueError("Gamma must be a two-dimensional array")
        expected_shape = (len(self.b), len(self.c))
        if self.Gamma.shape != expected_shape:
            raise ValueError(
                f"Gamma shape {self.Gamma.shape} does not match expected "
                f"shape {expected_shape}"
            )

    @property
    def m(self) -> int:
        """Number of ``b`` nodes."""
        return len(self.b)

    @property
    def n(self) -> int:
        """Number of ``c`` nodes."""
        return len(self.c)

    @property
    def has_repeated_b(self) -> bool:
        """Whether ``b`` contains exactly repeated node values."""
        return np.unique(self.b).size != self.m

    @property
    def has_repeated_c(self) -> bool:
        """Whether ``c`` contains exactly repeated node values."""
        return np.unique(self.c).size != self.n

    def support_mask(self, tol: float = 1e-12) -> np.ndarray:
        """Return the boolean support mask ``abs(Gamma) > tol``."""
        tolerance = _validate_tolerance(tol)
        return np.abs(self.Gamma) > tolerance

    def nnz(self, tol: float = 1e-12) -> int:
        """Return the number of Gamma entries whose magnitude exceeds *tol*."""
        return int(np.count_nonzero(self.support_mask(tol=tol)))
