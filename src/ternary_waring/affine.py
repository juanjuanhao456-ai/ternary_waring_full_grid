"""Affine-chart dehomogenization of ternary homogeneous relations."""

from collections.abc import Iterable, Mapping
from typing import Any

from .multi_index import MultiIndex, validate_multi_index

AffineExponent = tuple[int, int]

_CHART_COORDINATE_INDICES = {
    "x": (1, 2),  # x = 1; coordinates are (y, z)
    "y": (0, 2),  # y = 1; coordinates are (x, z)
    "z": (0, 1),  # z = 1; coordinates are (x, y)
}


def _coordinate_indices(chart: str) -> tuple[int, int]:
    try:
        return _CHART_COORDINATE_INDICES[chart]
    except (KeyError, TypeError) as error:
        raise ValueError("chart must be one of 'x', 'y', or 'z'") from error


def dehomogenize_relation(
    relation: Mapping[MultiIndex, Any], chart: str = "x"
) -> dict[AffineExponent, Any]:
    """Set the selected homogeneous coordinate to one in one relation."""
    if not isinstance(relation, Mapping):
        raise TypeError("relation must be a mapping from multi-indices to coefficients")

    first_coordinate, second_coordinate = _coordinate_indices(chart)
    affine_relation: dict[AffineExponent, Any] = {}

    for raw_alpha, coefficient in relation.items():
        alpha = validate_multi_index(raw_alpha)
        exponent = (alpha[first_coordinate], alpha[second_coordinate])
        combined_coefficient = affine_relation.get(exponent, 0) + coefficient
        if combined_coefficient == 0:
            affine_relation.pop(exponent, None)
        else:
            affine_relation[exponent] = combined_coefficient

    return affine_relation


def dehomogenize_relations(
    relations: Iterable[Mapping[MultiIndex, Any]], chart: str = "x"
) -> tuple[dict[AffineExponent, Any], ...]:
    """Dehomogenize a collection of relations in the same affine chart."""
    _coordinate_indices(chart)
    try:
        return tuple(
            dehomogenize_relation(relation, chart=chart) for relation in relations
        )
    except TypeError as error:
        if "relation" in str(error):
            raise
        raise TypeError("relations must be an iterable of relation mappings") from error
