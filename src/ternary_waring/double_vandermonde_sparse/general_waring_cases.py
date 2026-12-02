"""Deterministic general ternary Waring cases for the 30-case pilot.

Unlike the structured Double Vandermonde generators, this module samples
each homogeneous factor ``(a, b, c)`` independently and constructs the
polynomial directly from those factors.  The affine ``x``-chart data is
stored only after the general polynomial has been defined.
"""

from dataclasses import dataclass

import numpy as np

from ..polynomial import TernaryHomogeneousPolynomial
from ..synthetic import generate_waring_polynomial
from ..weights import decomposition_residual, reconstruct_from_affine_points
from .moments import moments_from_parameters, polynomial_to_moment_vector


_GENERAL_WARING_V1_VERSION_CODE = 1
_DEGREES = (3, 5, 8, 12, 15)
_DIFFICULTY_CODES = {
    "normal": 1,
    "closer_linear_forms": 2,
    "weight_imbalance": 3,
}
_MIN_ABS_A = 0.25
_NORMAL_PROJECTIVE_SEPARATION = 0.20
_CLOSE_PROJECTIVE_SEPARATION = (0.02, 0.08)
_MIN_AFFINE_COORDINATE_SEPARATION = 5e-3
_MAX_FACTOR_ATTEMPTS = 10_000


@dataclass(frozen=True)
class _GeneralWaringSpec:
    degree: int
    planted_term_count: int
    difficulty_class: str
    replicate: int = 0


@dataclass(frozen=True)
class GeneralWaringCase:
    """One planted general ternary Waring pilot case.

    ``planted_term_count`` describes the construction and is deliberately
    not labelled as the unknown mathematical Waring rank.
    """

    case_id: str
    degree: int
    planted_term_count: int
    case_seed: int
    difficulty_class: str
    a_values: np.ndarray
    b_values: np.ndarray
    c_values: np.ndarray
    lambda_values: np.ndarray
    beta_values: np.ndarray
    gamma_values: np.ndarray
    affine_weight_values: np.ndarray
    search_max_m: int
    search_max_n: int
    chart_compatible: bool
    polynomial: TernaryHomogeneousPolynomial


def _general_waring_specs() -> tuple[_GeneralWaringSpec, ...]:
    r4_difficulty = {
        3: "normal",
        5: "closer_linear_forms",
        8: "weight_imbalance",
        12: "closer_linear_forms",
        15: "weight_imbalance",
    }
    specs: list[_GeneralWaringSpec] = []
    for degree in _DEGREES:
        specs.extend(
            (
                _GeneralWaringSpec(degree, 1, "normal"),
                _GeneralWaringSpec(degree, 2, "normal"),
                _GeneralWaringSpec(degree, 2, "weight_imbalance"),
                _GeneralWaringSpec(degree, 3, "normal"),
                _GeneralWaringSpec(degree, 3, "closer_linear_forms"),
                _GeneralWaringSpec(degree, 4, r4_difficulty[degree]),
            )
        )
    return tuple(specs)


def _case_seed(global_seed: int, spec: _GeneralWaringSpec) -> int:
    sequence = np.random.SeedSequence(
        (
            int(global_seed),
            _GENERAL_WARING_V1_VERSION_CODE,
            int(spec.degree),
            int(spec.planted_term_count),
            _DIFFICULTY_CODES[spec.difficulty_class],
            int(spec.replicate),
        )
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _case_id(spec: _GeneralWaringSpec) -> str:
    return (
        f"general_waring_v1_d{spec.degree:02d}_"
        f"r{spec.planted_term_count:02d}_{spec.difficulty_class}_"
        f"i{spec.replicate:04d}"
    )


def _canonical_direction(vector: np.ndarray) -> np.ndarray:
    direction = np.asarray(vector, dtype=float)
    direction = direction / np.linalg.norm(direction)
    if direction[0] < 0.0:
        direction = -direction
    return direction


def _projective_distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(min(np.linalg.norm(left - right), np.linalg.norm(left + right)))


def _affine_coordinates(direction: np.ndarray) -> tuple[float, float]:
    return float(direction[1] / direction[0]), float(direction[2] / direction[0])


def _coordinates_are_distinct(
    candidate: np.ndarray, existing: list[np.ndarray]
) -> bool:
    beta, gamma = _affine_coordinates(candidate)
    return all(
        abs(beta - old_beta) >= _MIN_AFFINE_COORDINATE_SEPARATION
        and abs(gamma - old_gamma) >= _MIN_AFFINE_COORDINATE_SEPARATION
        for old_beta, old_gamma in map(_affine_coordinates, existing)
    )


def _sample_separated_direction(
    rng: np.random.Generator,
    existing: list[np.ndarray],
    *,
    minimum_projective_separation: float = _NORMAL_PROJECTIVE_SEPARATION,
) -> np.ndarray:
    for _ in range(_MAX_FACTOR_ATTEMPTS):
        candidate = _canonical_direction(rng.normal(size=3))
        if abs(candidate[0]) < _MIN_ABS_A:
            continue
        if any(
            _projective_distance(candidate, old) < minimum_projective_separation
            for old in existing
        ):
            continue
        if not _coordinates_are_distinct(candidate, existing):
            continue
        return candidate
    raise RuntimeError("could not sample sufficiently separated general factors")


def _sample_close_partner(
    rng: np.random.Generator,
    base: np.ndarray,
) -> np.ndarray:
    for _ in range(_MAX_FACTOR_ATTEMPTS):
        tangent = rng.normal(size=3)
        tangent -= np.dot(tangent, base) * base
        tangent_norm = np.linalg.norm(tangent)
        if tangent_norm == 0.0:
            continue
        tangent /= tangent_norm
        target_distance = rng.uniform(*_CLOSE_PROJECTIVE_SEPARATION)
        angle = 2.0 * np.arcsin(target_distance / 2.0)
        candidate = _canonical_direction(
            np.cos(angle) * base + np.sin(angle) * tangent
        )
        distance = _projective_distance(base, candidate)
        if abs(candidate[0]) < _MIN_ABS_A:
            continue
        if not (_CLOSE_PROJECTIVE_SEPARATION[0] <= distance <= _CLOSE_PROJECTIVE_SEPARATION[1]):
            continue
        if not _coordinates_are_distinct(candidate, [base]):
            continue
        return candidate
    raise RuntimeError("could not sample a moderately close projective pair")


def _sample_factors(
    rng: np.random.Generator,
    count: int,
    difficulty_class: str,
) -> np.ndarray:
    factors: list[np.ndarray] = []
    if difficulty_class == "closer_linear_forms":
        base = _sample_separated_direction(rng, [])
        factors.extend((base, _sample_close_partner(rng, base)))

    while len(factors) < count:
        factors.append(_sample_separated_direction(rng, factors))
    return np.asarray(factors)


def _sample_weights(
    rng: np.random.Generator,
    count: int,
    difficulty_class: str,
) -> np.ndarray:
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=count)
    if difficulty_class != "weight_imbalance":
        return signs * rng.uniform(0.5, 3.0, size=count)

    ratio = rng.uniform(10.0, 50.0)
    base = rng.uniform(0.5, 1.0)
    magnitudes = base * np.linspace(1.0, ratio, count)
    return signs * rng.permutation(magnitudes)


def _generate_general_waring_case(
    global_seed: int,
    spec: _GeneralWaringSpec,
) -> GeneralWaringCase:
    case_seed = _case_seed(global_seed, spec)
    rng = np.random.default_rng(case_seed)
    factors = _sample_factors(
        rng, spec.planted_term_count, spec.difficulty_class
    )
    weights = _sample_weights(
        rng, spec.planted_term_count, spec.difficulty_class
    )

    a_values = factors[:, 0].copy()
    b_values = factors[:, 1].copy()
    c_values = factors[:, 2].copy()
    beta_values = b_values / a_values
    gamma_values = c_values / a_values
    affine_weight_values = weights * np.power(a_values, spec.degree)

    # The polynomial is deliberately generated from the original independent
    # homogeneous factors, before any Double Vandermonde representation exists.
    polynomial = generate_waring_polynomial(spec.degree, weights, factors)
    return GeneralWaringCase(
        case_id=_case_id(spec),
        degree=spec.degree,
        planted_term_count=spec.planted_term_count,
        case_seed=case_seed,
        difficulty_class=spec.difficulty_class,
        a_values=a_values,
        b_values=b_values,
        c_values=c_values,
        lambda_values=np.asarray(weights),
        beta_values=beta_values,
        gamma_values=gamma_values,
        affine_weight_values=affine_weight_values,
        search_max_m=spec.planted_term_count,
        search_max_n=spec.planted_term_count,
        chart_compatible=bool(np.all(np.abs(a_values) >= _MIN_ABS_A)),
        polynomial=polynomial,
    )


def validate_general_waring_pilot_manifest(
    cases: tuple[GeneralWaringCase, ...] | list[GeneralWaringCase],
) -> None:
    """Validate the fixed pilot layout and its mathematical bridge."""
    if len(cases) != 30:
        raise ValueError(f"general Waring pilot must contain 30 cases, got {len(cases)}")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("general Waring pilot case IDs must be unique")
    if len({case.case_seed for case in cases}) != len(cases):
        raise ValueError("general Waring pilot case seeds must be unique")

    expected_specs = {_case_id(spec): spec for spec in _general_waring_specs()}
    if {case.case_id for case in cases} != set(expected_specs):
        raise ValueError("general Waring pilot manifest identity is incorrect")

    for case in cases:
        spec = expected_specs[case.case_id]
        count = case.planted_term_count
        if (case.degree, count, case.difficulty_class) != (
            spec.degree,
            spec.planted_term_count,
            spec.difficulty_class,
        ):
            raise ValueError(f"metadata mismatch for {case.case_id}")
        if (case.search_max_m, case.search_max_n) != (count, count):
            raise ValueError(f"search envelope mismatch for {case.case_id}")
        if not case.chart_compatible or np.any(np.abs(case.a_values) < _MIN_ABS_A):
            raise ValueError(f"x-chart is not compatible for {case.case_id}")
        for values in (
            case.a_values,
            case.b_values,
            case.c_values,
            case.lambda_values,
            case.beta_values,
            case.gamma_values,
            case.affine_weight_values,
        ):
            if np.asarray(values).shape != (count,):
                raise ValueError(f"parameter shape mismatch for {case.case_id}")

        np.testing.assert_allclose(case.beta_values, case.b_values / case.a_values)
        np.testing.assert_allclose(case.gamma_values, case.c_values / case.a_values)
        np.testing.assert_allclose(
            case.affine_weight_values,
            case.lambda_values * np.power(case.a_values, case.degree),
        )

        factors = np.column_stack((case.a_values, case.b_values, case.c_values))
        direct = generate_waring_polynomial(
            case.degree, case.lambda_values, factors
        )
        np.testing.assert_allclose(
            direct.normalized_vector(), case.polynomial.normalized_vector(), rtol=1e-11, atol=1e-11
        )

        gamma_matrix = np.diag(case.affine_weight_values)
        matching_moments, matching_indices = moments_from_parameters(
            case.degree, case.beta_values, case.gamma_values, gamma_matrix
        )
        polynomial_moments, polynomial_indices = polynomial_to_moment_vector(
            case.polynomial
        )
        if matching_indices != polynomial_indices:
            raise ValueError(f"moment ordering mismatch for {case.case_id}")
        np.testing.assert_allclose(
            matching_moments, polynomial_moments, rtol=1e-10, atol=1e-10
        )

        reconstructed = reconstruct_from_affine_points(
            case.degree,
            list(zip(case.beta_values, case.gamma_values)),
            list(case.affine_weight_values),
            chart="x",
        )
        if decomposition_residual(case.polynomial, reconstructed) > 1e-10:
            raise ValueError(f"affine reconstruction mismatch for {case.case_id}")


def generate_general_waring_pilot_cases(
    global_seed: int = 2060,
) -> list[GeneralWaringCase]:
    """Generate the deterministic 30-case real general-Waring pilot."""
    cases = [
        _generate_general_waring_case(global_seed, spec)
        for spec in _general_waring_specs()
    ]
    validate_general_waring_pilot_manifest(cases)
    return cases


__all__ = [
    "GeneralWaringCase",
    "generate_general_waring_pilot_cases",
    "validate_general_waring_pilot_manifest",
]
