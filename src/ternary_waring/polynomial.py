"""Ordinary-coefficient representation of ternary homogeneous polynomials."""

from collections.abc import Mapping, Sequence
from typing import Any

from .multi_index import (
    MultiIndex,
    multinomial_coefficient,
    ternary_monomials,
    total_degree,
    validate_multi_index,
)


class TernaryHomogeneousPolynomial:
    """A ternary homogeneous polynomial stored by ordinary coefficients."""

    def __init__(self, degree: int, coefficients: Mapping[object, Any]) -> None:
        basis = ternary_monomials(degree)
        if not isinstance(coefficients, Mapping):
            raise TypeError("coefficients must be a mapping from multi-indices to values")

        copied_coefficients: dict[MultiIndex, Any] = {}
        for raw_alpha, value in coefficients.items():
            alpha = validate_multi_index(raw_alpha)  # type: ignore[arg-type]
            if total_degree(alpha) != degree:
                raise ValueError(
                    f"coefficient multi-index {alpha} has degree {total_degree(alpha)}, "
                    f"expected {degree}"
                )
            copied_coefficients[alpha] = value

        self.degree = int(degree)
        self._basis = basis
        self._coefficients = copied_coefficients

    @property
    def basis(self) -> tuple[MultiIndex, ...]:
        """Return the canonical monomial basis for this polynomial's degree."""
        return self._basis

    def coefficient(self, alpha: object) -> Any:
        """Return an ordinary coefficient, or zero when it is not stored."""
        validated_alpha = validate_multi_index(alpha)  # type: ignore[arg-type]
        return self._coefficients.get(validated_alpha, 0)

    def ordinary_vector(self) -> tuple[Any, ...]:
        """Return ordinary coefficients in canonical monomial ordering."""
        return tuple(self._coefficients.get(alpha, 0) for alpha in self.basis)

    def normalized_coefficient(self, alpha: object) -> Any:
        """Return the normalized (moment-style) coefficient at ``alpha``."""
        validated_alpha = validate_multi_index(alpha)  # type: ignore[arg-type]
        return self.coefficient(validated_alpha) / multinomial_coefficient(validated_alpha)

    def normalized_vector(self) -> tuple[Any, ...]:
        """Return normalized coefficients in canonical monomial ordering."""
        return tuple(self.normalized_coefficient(alpha) for alpha in self.basis)

    @classmethod
    def from_ordinary_vector(
        cls, degree: int, values: Sequence[Any]
    ) -> "TernaryHomogeneousPolynomial":
        """Construct a polynomial from a canonical ordinary coefficient vector."""
        basis = ternary_monomials(degree)
        try:
            vector = tuple(values)
        except TypeError as error:
            raise TypeError("values must be an iterable coefficient vector") from error

        if len(vector) != len(basis):
            raise ValueError(
                f"degree {degree} requires {len(basis)} coefficients, got {len(vector)}"
            )

        return cls(degree, dict(zip(basis, vector)))

    @classmethod
    def from_normalized_vector(
        cls, degree: int, values: Sequence[Any]
    ) -> "TernaryHomogeneousPolynomial":
        """Construct from normalized values while storing ordinary coefficients."""
        basis = ternary_monomials(degree)
        try:
            vector = tuple(values)
        except TypeError as error:
            raise TypeError("values must be an iterable coefficient vector") from error

        if len(vector) != len(basis):
            raise ValueError(
                f"degree {degree} requires {len(basis)} coefficients, got {len(vector)}"
            )

        ordinary_coefficients = {
            alpha: value * multinomial_coefficient(alpha)
            for alpha, value in zip(basis, vector)
        }
        return cls(degree, ordinary_coefficients)
