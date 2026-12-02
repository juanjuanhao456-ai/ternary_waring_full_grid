"""Deterministic independent general-Waring cases for mixed5000-v1 G1."""

from collections import Counter
from dataclasses import dataclass
import hashlib

import numpy as np

from ..polynomial import TernaryHomogeneousPolynomial
from ..synthetic import generate_waring_polynomial
from .moments import moments_from_parameters, polynomial_to_moment_vector


_BENCHMARK_FAMILY = "mixed5000_v1"
_BENCHMARK_VERSION = 1
_BENCHMARK_FAMILY_CODE = 5000
_LAYER = "G1"
_LAYER_CODE = 3
_DEFAULT_GLOBAL_SEED = 2050
_MIN_ABS_A = 0.25
_NORMAL_PROJECTIVE_SEPARATION = 0.15
_CLOSE_AFFINE_SEPARATION = (0.01, 0.08)
_MIN_AFFINE_COORDINATE_SEPARATION = 1e-4
_MAX_FACTOR_ATTEMPTS = 10_000
_PILOT_NAMESPACE = "mixed5000-v1-g1-pilot60"

_NODE_SCALE_VALUES = {
    "compact": 0.75,
    "standard": 1.5,
    "broad": 3.0,
}
_NODE_SCALE_CODES = {
    name: index + 1 for index, name in enumerate(_NODE_SCALE_VALUES)
}
_FACTOR_DISTRIBUTIONS = (
    "isotropic",
    "affine_balanced",
    "anisotropic",
)
_FACTOR_DISTRIBUTION_CODES = {
    name: index + 1 for index, name in enumerate(_FACTOR_DISTRIBUTIONS)
}
_DIFFICULTY_CODES = {
    "normal": 1,
    "closer_linear_forms": 2,
    "weight_imbalance": 3,
}
_IMBALANCE_RATIOS = (10.0, 30.0, 100.0)

_DEGREE_R_COUNTS = {
    3: {1: 30, 2: 50, 3: 60, 4: 60},
    5: {1: 30, 2: 50, 3: 75, 4: 95},
    8: {1: 30, 2: 60, 3: 90, 4: 120},
    12: {1: 30, 2: 70, 3: 105, 4: 145},
    15: {1: 30, 2: 70, 3: 120, 4: 180},
}

# Exact (normal, closer_linear_forms, weight_imbalance) counts per cell.
_DIFFICULTY_COUNTS = {
    (3, 1): (30, 0, 0),
    (3, 2): (20, 18, 12),
    (3, 3): (20, 24, 16),
    (3, 4): (20, 24, 16),
    (5, 1): (30, 0, 0),
    (5, 2): (20, 18, 12),
    (5, 3): (25, 30, 20),
    (5, 4): (30, 38, 27),
    (8, 1): (30, 0, 0),
    (8, 2): (20, 24, 16),
    (8, 3): (30, 36, 24),
    (8, 4): (40, 48, 32),
    (12, 1): (30, 0, 0),
    (12, 2): (20, 30, 20),
    (12, 3): (35, 42, 28),
    (12, 4): (45, 58, 42),
    (15, 1): (30, 0, 0),
    (15, 2): (20, 30, 20),
    (15, 3): (40, 48, 32),
    (15, 4): (55, 75, 50),
}


@dataclass(frozen=True)
class _GeneralWaringLargeV1Spec:
    degree: int
    planted_term_count: int
    difficulty_class: str
    replicate: int
    node_scale_class: str
    factor_distribution_class: str


@dataclass(frozen=True)
class GeneralWaringLargeV1Case:
    """One independently planted G1 polynomial and its construction metadata."""

    case_id: str
    benchmark_family: str
    benchmark_version: int
    benchmark_layer: str
    profile_id: str
    cost_class: str
    model_class: str
    solver_evaluable: bool
    evaluation_denominator_class: str
    global_seed: int
    case_seed: int
    replicate: int
    degree: int
    planted_term_count: int
    difficulty_class: str
    factor_distribution_class: str
    node_scale_class: str
    a_values: np.ndarray
    b_values: np.ndarray
    c_values: np.ndarray
    lambda_values: np.ndarray
    beta_values: np.ndarray
    gamma_values: np.ndarray
    affine_weight_values: np.ndarray
    factor_min_projective_separation: float | None
    affine_node_scale: float
    weight_dynamic_range: float
    search_max_m: int
    search_max_n: int
    chart_compatible: bool
    exact_planted_decomposition: bool
    search_envelope_contains_planted_representation: bool
    polynomial: TernaryHomogeneousPolynomial


def _specs() -> tuple[_GeneralWaringLargeV1Spec, ...]:
    difficulties = tuple(_DIFFICULTY_CODES)
    specs = []
    for degree, rank_counts in _DEGREE_R_COUNTS.items():
        for planted_term_count, expected_count in rank_counts.items():
            cell_counts = _DIFFICULTY_COUNTS[(degree, planted_term_count)]
            if sum(cell_counts) != expected_count:
                raise RuntimeError("internal G1 allocation table is inconsistent")
            for difficulty_class, count in zip(
                difficulties, cell_counts, strict=True
            ):
                for replicate in range(count):
                    specs.append(
                        _GeneralWaringLargeV1Spec(
                            degree=degree,
                            planted_term_count=planted_term_count,
                            difficulty_class=difficulty_class,
                            replicate=replicate,
                            node_scale_class=tuple(_NODE_SCALE_VALUES)[
                                replicate % len(_NODE_SCALE_VALUES)
                            ],
                            factor_distribution_class=_FACTOR_DISTRIBUTIONS[
                                (replicate // len(_NODE_SCALE_VALUES))
                                % len(_FACTOR_DISTRIBUTIONS)
                            ],
                        )
                    )
    return tuple(specs)


def _case_seed(global_seed: int, spec: _GeneralWaringLargeV1Spec) -> int:
    sequence = np.random.SeedSequence(
        (
            int(global_seed),
            _BENCHMARK_FAMILY_CODE,
            _BENCHMARK_VERSION,
            _LAYER_CODE,
            spec.degree,
            spec.planted_term_count,
            _DIFFICULTY_CODES[spec.difficulty_class],
            _NODE_SCALE_CODES[spec.node_scale_class],
            _FACTOR_DISTRIBUTION_CODES[spec.factor_distribution_class],
            spec.replicate,
        )
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _case_id(spec: _GeneralWaringLargeV1Spec) -> str:
    return (
        f"dv5000_v1_G1_d{spec.degree:02d}_r{spec.planted_term_count:02d}_"
        f"{spec.difficulty_class}_{spec.node_scale_class}_"
        f"{spec.factor_distribution_class}_i{spec.replicate:04d}"
    )


def _canonical_direction(beta: float, gamma: float) -> np.ndarray:
    direction = np.asarray((1.0, beta, gamma), dtype=float)
    return direction / np.linalg.norm(direction)


def _projective_distance(left: np.ndarray, right: np.ndarray) -> float:
    return float(min(np.linalg.norm(left - right), np.linalg.norm(left + right)))


def _draw_affine_coordinates(
    rng: np.random.Generator,
    *,
    node_scale: float,
    factor_distribution_class: str,
) -> tuple[float, float]:
    if factor_distribution_class == "isotropic":
        beta, gamma = rng.normal(scale=node_scale / 2.0, size=2)
    elif factor_distribution_class == "affine_balanced":
        beta, gamma = rng.uniform(-node_scale, node_scale, size=2)
    elif factor_distribution_class == "anisotropic":
        broad_first = bool(rng.integers(0, 2))
        broad = rng.uniform(-node_scale, node_scale)
        narrow = rng.uniform(-0.25 * node_scale, 0.25 * node_scale)
        beta, gamma = (broad, narrow) if broad_first else (narrow, broad)
    else:  # pragma: no cover - protected by frozen spec construction
        raise ValueError(f"unknown factor distribution {factor_distribution_class!r}")
    return float(beta), float(gamma)


def _coordinates_are_distinct(
    beta: float,
    gamma: float,
    existing: list[tuple[float, float]],
) -> bool:
    return all(
        abs(beta - old_beta) >= _MIN_AFFINE_COORDINATE_SEPARATION
        and abs(gamma - old_gamma) >= _MIN_AFFINE_COORDINATE_SEPARATION
        for old_beta, old_gamma in existing
    )


def _sample_normal_factor(
    rng: np.random.Generator,
    existing: list[np.ndarray],
    affine_existing: list[tuple[float, float]],
    spec: _GeneralWaringLargeV1Spec,
) -> tuple[np.ndarray, tuple[float, float]]:
    node_scale = _NODE_SCALE_VALUES[spec.node_scale_class]
    for _ in range(_MAX_FACTOR_ATTEMPTS):
        beta, gamma = _draw_affine_coordinates(
            rng,
            node_scale=node_scale,
            factor_distribution_class=spec.factor_distribution_class,
        )
        direction = _canonical_direction(beta, gamma)
        if direction[0] < _MIN_ABS_A:
            continue
        if not _coordinates_are_distinct(beta, gamma, affine_existing):
            continue
        if any(
            _projective_distance(direction, old)
            < _NORMAL_PROJECTIVE_SEPARATION
            for old in existing
        ):
            continue
        return direction, (beta, gamma)
    raise RuntimeError("could not sample a separated G1 factor")


def _sample_close_partner(
    rng: np.random.Generator,
    base_affine: tuple[float, float],
    existing: list[np.ndarray],
    affine_existing: list[tuple[float, float]],
) -> tuple[np.ndarray, tuple[float, float]]:
    for _ in range(_MAX_FACTOR_ATTEMPTS):
        angle = rng.uniform(0.0, 2.0 * np.pi)
        separation = rng.uniform(*_CLOSE_AFFINE_SEPARATION)
        beta = base_affine[0] + separation * np.cos(angle)
        gamma = base_affine[1] + separation * np.sin(angle)
        direction = _canonical_direction(beta, gamma)
        if direction[0] < _MIN_ABS_A:
            continue
        if not _coordinates_are_distinct(beta, gamma, affine_existing):
            continue
        if any(
            _projective_distance(direction, old)
            < _NORMAL_PROJECTIVE_SEPARATION
            for old in existing[1:]
        ):
            continue
        return direction, (float(beta), float(gamma))
    raise RuntimeError("could not sample a close G1 factor pair")


def _sample_factors(
    rng: np.random.Generator,
    spec: _GeneralWaringLargeV1Spec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    factors: list[np.ndarray] = []
    affine: list[tuple[float, float]] = []
    first, first_affine = _sample_normal_factor(rng, factors, affine, spec)
    factors.append(first)
    affine.append(first_affine)

    if spec.difficulty_class == "closer_linear_forms":
        partner, partner_affine = _sample_close_partner(
            rng, first_affine, factors, affine
        )
        factors.append(partner)
        affine.append(partner_affine)

    while len(factors) < spec.planted_term_count:
        direction, coordinates = _sample_normal_factor(
            rng, factors, affine, spec
        )
        factors.append(direction)
        affine.append(coordinates)

    affine_array = np.asarray(affine, dtype=float)
    return (
        np.asarray(factors, dtype=float),
        affine_array[:, 0],
        affine_array[:, 1],
    )


def _sample_weights(
    rng: np.random.Generator,
    spec: _GeneralWaringLargeV1Spec,
) -> np.ndarray:
    count = spec.planted_term_count
    signs = rng.choice(np.asarray((-1.0, 1.0)), size=count)
    if spec.difficulty_class != "weight_imbalance":
        return signs * rng.uniform(0.5, 3.0, size=count)

    ratio = _IMBALANCE_RATIOS[spec.replicate % len(_IMBALANCE_RATIOS)]
    base = rng.uniform(0.5, 1.0)
    magnitudes = base * np.geomspace(1.0, ratio, count)
    return signs * rng.permutation(magnitudes)


def _minimum_projective_separation(factors: np.ndarray) -> float | None:
    if len(factors) < 2:
        return None
    return min(
        _projective_distance(factors[left], factors[right])
        for left in range(len(factors))
        for right in range(left + 1, len(factors))
    )


def _cost_class(spec: _GeneralWaringLargeV1Spec) -> str:
    if spec.planted_term_count <= 2 and spec.degree <= 8:
        return "cheap"
    if spec.planted_term_count <= 3 and spec.degree <= 12:
        return "medium"
    return "expensive"


def _generate_case(
    global_seed: int,
    spec: _GeneralWaringLargeV1Spec,
) -> GeneralWaringLargeV1Case:
    case_seed = _case_seed(global_seed, spec)
    rng = np.random.default_rng(case_seed)
    factors, beta_values, gamma_values = _sample_factors(rng, spec)
    lambda_values = _sample_weights(rng, spec)
    a_values = factors[:, 0].copy()
    b_values = factors[:, 1].copy()
    c_values = factors[:, 2].copy()
    affine_weight_values = lambda_values * np.power(a_values, spec.degree)
    polynomial = generate_waring_polynomial(
        spec.degree, lambda_values, factors
    )
    affine_node_scale = float(
        max(np.max(np.abs(beta_values)), np.max(np.abs(gamma_values)))
    )
    weight_dynamic_range = float(
        np.max(np.abs(lambda_values)) / np.min(np.abs(lambda_values))
    )
    profile_id = (
        f"G1_{spec.difficulty_class}_{spec.node_scale_class}_"
        f"{spec.factor_distribution_class}"
    )
    return GeneralWaringLargeV1Case(
        case_id=_case_id(spec),
        benchmark_family=_BENCHMARK_FAMILY,
        benchmark_version=_BENCHMARK_VERSION,
        benchmark_layer=_LAYER,
        profile_id=profile_id,
        cost_class=_cost_class(spec),
        model_class="general_representable",
        solver_evaluable=True,
        evaluation_denominator_class="in_model",
        global_seed=int(global_seed),
        case_seed=case_seed,
        replicate=spec.replicate,
        degree=spec.degree,
        planted_term_count=spec.planted_term_count,
        difficulty_class=spec.difficulty_class,
        factor_distribution_class=spec.factor_distribution_class,
        node_scale_class=spec.node_scale_class,
        a_values=a_values,
        b_values=b_values,
        c_values=c_values,
        lambda_values=lambda_values,
        beta_values=beta_values,
        gamma_values=gamma_values,
        affine_weight_values=affine_weight_values,
        factor_min_projective_separation=_minimum_projective_separation(
            factors
        ),
        affine_node_scale=affine_node_scale,
        weight_dynamic_range=weight_dynamic_range,
        search_max_m=spec.planted_term_count,
        search_max_n=spec.planted_term_count,
        chart_compatible=bool(np.all(np.abs(a_values) >= _MIN_ABS_A)),
        exact_planted_decomposition=True,
        search_envelope_contains_planted_representation=True,
        polynomial=polynomial,
    )


def validate_general_waring_large_v1_manifest(
    cases: list[GeneralWaringLargeV1Case]
    | tuple[GeneralWaringLargeV1Case, ...],
) -> None:
    """Validate the frozen G1 allocation and polynomial representation."""
    if len(cases) != 1500:
        raise ValueError(f"G1 manifest must contain 1500 cases, got {len(cases)}")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("G1 case IDs must be unique")
    if len({case.case_seed for case in cases}) != len(cases):
        raise ValueError("G1 case seeds must be unique")

    expected_degree_rank = {
        (degree, rank): count
        for degree, rank_counts in _DEGREE_R_COUNTS.items()
        for rank, count in rank_counts.items()
    }
    actual_degree_rank = Counter(
        (case.degree, case.planted_term_count) for case in cases
    )
    if actual_degree_rank != expected_degree_rank:
        raise ValueError("G1 degree/r allocation is incorrect")
    expected_difficulty = {
        "normal": 590,
        "closer_linear_forms": 543,
        "weight_imbalance": 367,
    }
    if Counter(case.difficulty_class for case in cases) != expected_difficulty:
        raise ValueError("G1 difficulty allocation is incorrect")

    expected_ids = {_case_id(spec) for spec in _specs()}
    if {case.case_id for case in cases} != expected_ids:
        raise ValueError("G1 manifest identity is incorrect")

    for case in cases:
        count = case.planted_term_count
        if count == 1 and case.difficulty_class != "normal":
            raise ValueError("rank-1 G1 cases must be normal")
        if (case.search_max_m, case.search_max_n) != (count, count):
            raise ValueError(f"search envelope mismatch for {case.case_id}")
        if not case.chart_compatible or np.any(np.abs(case.a_values) < _MIN_ABS_A):
            raise ValueError(f"x-chart incompatibility for {case.case_id}")
        if not case.search_envelope_contains_planted_representation:
            raise ValueError(f"search envelope excludes {case.case_id}")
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
            direct.normalized_vector(),
            case.polynomial.normalized_vector(),
            rtol=1e-11,
            atol=1e-11,
        )
        matching_moments, matching_indices = moments_from_parameters(
            case.degree,
            case.beta_values,
            case.gamma_values,
            np.diag(case.affine_weight_values),
        )
        polynomial_moments, polynomial_indices = polynomial_to_moment_vector(
            case.polynomial
        )
        if matching_indices != polynomial_indices:
            raise ValueError(f"moment ordering mismatch for {case.case_id}")
        np.testing.assert_allclose(
            matching_moments,
            polynomial_moments,
            rtol=1e-10,
            atol=1e-10,
        )


def generate_general_waring_large_v1_cases(
    global_seed: int = _DEFAULT_GLOBAL_SEED,
) -> list[GeneralWaringLargeV1Case]:
    """Generate the complete deterministic 1,500-case mixed5000-v1 G1 layer."""
    if isinstance(global_seed, bool) or not isinstance(global_seed, (int, np.integer)):
        raise ValueError("global_seed must be a nonnegative integer")
    if int(global_seed) < 0:
        raise ValueError("global_seed must be a nonnegative integer")
    cases = [_generate_case(int(global_seed), spec) for spec in _specs()]
    validate_general_waring_large_v1_manifest(cases)
    return cases


def _pilot_score(case: GeneralWaringLargeV1Case) -> str:
    payload = f"{_PILOT_NAMESPACE}\n{case.case_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def select_general_waring_large_v1_pilot_cases(
    cases: list[GeneralWaringLargeV1Case]
    | tuple[GeneralWaringLargeV1Case, ...],
) -> list[GeneralWaringLargeV1Case]:
    """Select the frozen 60-case G1 pilot independently of manifest order."""
    validate_general_waring_large_v1_manifest(cases)
    by_stratum: dict[tuple[int, int, str], list[GeneralWaringLargeV1Case]] = {}
    for case in cases:
        key = (case.degree, case.planted_term_count, case.difficulty_class)
        by_stratum.setdefault(key, []).append(case)
    for records in by_stratum.values():
        records.sort(key=lambda case: (_pilot_score(case), case.case_id))

    requested: Counter[tuple[int, int, str]] = Counter()
    for degree in _DEGREE_R_COUNTS:
        requested[(degree, 1, "normal")] += 1
        for planted_term_count in (2, 3, 4):
            for difficulty_class in _DIFFICULTY_CODES:
                requested[(degree, planted_term_count, difficulty_class)] += 1

    for degree in _DEGREE_R_COUNTS:
        requested[(degree, 4, "closer_linear_forms")] += 1
    requested[(12, 4, "closer_linear_forms")] += 1
    requested[(15, 4, "closer_linear_forms")] += 1
    requested[(12, 4, "weight_imbalance")] += 1
    requested[(15, 4, "weight_imbalance")] += 1
    requested[(15, 3, "closer_linear_forms")] += 1

    selected_ids = {
        case.case_id
        for key, count in requested.items()
        for case in by_stratum[key][:count]
    }
    selected = [case for case in cases if case.case_id in selected_ids]
    if len(selected) != 60 or len(selected_ids) != 60:
        raise RuntimeError("G1 pilot selection must contain 60 unique cases")
    return selected


__all__ = [
    "GeneralWaringLargeV1Case",
    "generate_general_waring_large_v1_cases",
    "select_general_waring_large_v1_pilot_cases",
    "validate_general_waring_large_v1_manifest",
]
