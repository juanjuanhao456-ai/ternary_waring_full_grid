"""Extraction of apolar relations from Catalecticant left nullspaces."""

from collections.abc import Iterable
from typing import Any

import numpy as np

from .catalecticant import build_catalecticant
from .multi_index import MultiIndex, validate_multi_index
from .polynomial import TernaryHomogeneousPolynomial
from .rank_diagnostics import left_nullspace

_COEFFICIENT_ZERO_TOLERANCE = 1e-12


def kernel_vector_to_polynomial(
    vector: Any, basis: Iterable[MultiIndex]
) -> dict[MultiIndex, Any]:
    """Convert one kernel vector into a sparse polynomial coefficient map."""
    coefficients = np.asarray(vector)
    if coefficients.ndim != 1:
        raise ValueError("kernel vector must be one-dimensional")

    validated_basis = tuple(validate_multi_index(alpha) for alpha in basis)
    if coefficients.size != len(validated_basis):
        raise ValueError(
            "kernel vector length must equal the number of basis monomials"
        )

    relation: dict[MultiIndex, Any] = {}
    for alpha, coefficient in zip(validated_basis, coefficients):
        if abs(coefficient) <= _COEFFICIENT_ZERO_TOLERANCE:
            continue
        relation[alpha] = (
            coefficient.item() if isinstance(coefficient, np.generic) else coefficient
        )

    return relation


def apolar_relations(
    poly: TernaryHomogeneousPolynomial,
    p: int,
    rtol: float = 1e-10,
    atol: float = 0.0,
) -> tuple[tuple[dict[MultiIndex, Any], ...], tuple[MultiIndex, ...]]:
    """Return degree-``p`` apolar relations from the Catalecticant left kernel.

    The current Catalecticant convention places degree-``p`` monomials on its
    rows. Consequently, columns of its left nullspace—not its right
    nullspace—supply the coefficient vectors returned here.
    """
    matrix, row_basis, _ = build_catalecticant(poly, p)
    kernel = left_nullspace(matrix, rtol=rtol, atol=atol)
    relations = tuple(
        kernel_vector_to_polynomial(kernel[:, column], row_basis)
        for column in range(kernel.shape[1])
    )
    return relations, row_basis
