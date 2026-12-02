"""Double Vandermonde structured sparse iteration.

This package is an isolated algorithm route and does not modify or replace
the project's frozen baseline solver.
"""

from .solver import (
    DoubleVandermondeSparseResult,
    solve_double_vandermonde_polynomial_auto_init,
    solve_double_vandermonde_polynomial,
    solve_double_vandermonde_sparse,
)

__all__ = [
    "DoubleVandermondeSparseResult",
    "solve_double_vandermonde_polynomial_auto_init",
    "solve_double_vandermonde_polynomial",
    "solve_double_vandermonde_sparse",
]
