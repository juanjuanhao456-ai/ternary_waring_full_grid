"""Double Vandermonde design-matrix construction.

The future implementation will construct separate Vandermonde factors for
``b`` and ``c`` and their structured two-index design operator.  The matrix
columns must represent ordered pairs ``(p, q)`` so that a general, possibly
sparse, ``Gamma`` is preserved rather than reduced to a diagonal model.

"""

from collections.abc import Iterable
from functools import lru_cache
from numbers import Integral
from typing import Any

import numpy as np

from ..multi_index import _validate_degree
from .moments import MomentIndex, moment_indices

ColumnIndex = tuple[int, int]


@lru_cache(maxsize=None)
def _moment_power_structure(
    degree: int,
) -> tuple[tuple[MomentIndex, ...], np.ndarray, np.ndarray]:
    """Cache canonical rows and their exponents for one immutable degree."""
    row_indices = moment_indices(degree)
    j_exponents = np.fromiter(
        (j for j, _ in row_indices), dtype=np.intp, count=len(row_indices)
    )
    k_exponents = np.fromiter(
        (k for _, k in row_indices), dtype=np.intp, count=len(row_indices)
    )
    j_exponents.flags.writeable = False
    k_exponents.flags.writeable = False
    return row_indices, j_exponents, k_exponents


def _as_numeric_vector(value: Any, *, name: str) -> np.ndarray:
    """Convert a node collection to a numeric one-dimensional array."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be convertible to a numeric numpy array") from error
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    return array


def pq_to_column_index(p: int, q: int, n: int) -> int:
    """Return the row-major column index for node pair ``(p, q)``."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n <= 0:
        raise ValueError("n must be a positive integer")
    if isinstance(p, bool) or not isinstance(p, Integral):
        raise TypeError("p must be an integer")
    if isinstance(q, bool) or not isinstance(q, Integral):
        raise TypeError("q must be an integer")
    if p < 0 or q < 0 or q >= n:
        raise ValueError("p must be nonnegative and q must satisfy 0 <= q < n")
    return int(p) * int(n) + int(q)


def column_index_to_pq(index: int, n: int) -> ColumnIndex:
    """Return ``(p, q)`` for a row-major column index and ``n`` columns."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n <= 0:
        raise ValueError("n must be a positive integer")
    if isinstance(index, bool) or not isinstance(index, Integral):
        raise TypeError("index must be an integer")
    if index < 0:
        raise ValueError("index must be nonnegative")
    index = int(index)
    n = int(n)
    return index // n, index % n


def vectorize_gamma(Gamma: Iterable[Iterable[complex]]) -> np.ndarray:
    """Flatten a two-dimensional Gamma matrix in C-order (row-major)."""
    gamma_matrix = np.asarray(Gamma)
    if gamma_matrix.ndim != 2:
        raise ValueError("Gamma must be a two-dimensional array")
    return gamma_matrix.reshape(-1, order="C")


def unvectorize_gamma(
    gamma: Iterable[complex], m: int, n: int
) -> np.ndarray:
    """Restore a row-major Gamma vector to shape ``(m, n)``."""
    for value, name in ((m, "m"), (n, "n")):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    gamma_vector = np.asarray(gamma)
    if gamma_vector.ndim != 1:
        raise ValueError("gamma must be a one-dimensional array")
    expected_size = int(m) * int(n)
    if gamma_vector.size != expected_size:
        raise ValueError(
            f"gamma has length {gamma_vector.size}, expected {expected_size}"
        )
    return gamma_vector.reshape((int(m), int(n)), order="C")


def build_double_vandermonde_matrix(
    degree: int,
    b: Iterable[complex],
    c: Iterable[complex],
) -> tuple[np.ndarray, tuple[MomentIndex, ...], tuple[ColumnIndex, ...]]:
    """Build ``A`` with ``A[(j,k),(p,q)] = b[p]**j * c[q]**k``.

    Rows follow :func:`moment_indices`.  Columns follow row-major ordering of
    the pair ``(p, q)``: ``(0,0), ..., (0,n-1), (1,0), ...``.
    """
    degree = _validate_degree(degree)
    b_array = _as_numeric_vector(b, name="b")
    c_array = _as_numeric_vector(c, name="c")
    if len(c_array) == 0:
        raise ValueError("c must contain at least one node")

    row_indices, j_exponents, k_exponents = _moment_power_structure(degree)
    column_indices = tuple(
        (p, q) for p in range(len(b_array)) for q in range(len(c_array))
    )
    dtype = np.result_type(b_array.dtype, c_array.dtype, np.float64)

    powers = np.arange(degree + 1, dtype=np.intp)[:, np.newaxis]
    b_powers = np.power(b_array[np.newaxis, :], powers)
    c_powers = np.power(c_array[np.newaxis, :], powers)
    matrix = (
        b_powers[j_exponents, :, np.newaxis]
        * c_powers[k_exponents, np.newaxis, :]
    ).reshape(len(row_indices), len(column_indices))
    matrix = matrix.astype(dtype, copy=False)

    return matrix, row_indices, column_indices
