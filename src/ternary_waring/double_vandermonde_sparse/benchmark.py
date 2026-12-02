"""Held-out synthetic cases for Double Vandermonde benchmarks.

This module generates planted problems and provides a single-case benchmark
runner.  It deliberately does not write result files or implement batch
execution policy.  Every case owns an independently derived random seed, so
regenerating one case never depends on the order in which the other cases are
generated.
"""

import hashlib
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from itertools import combinations, permutations
from numbers import Integral

import numpy as np

from ..polynomial import TernaryHomogeneousPolynomial
from ..rank_diagnostics import catalecticant_rank_lower_bound
from ..synthetic import generate_waring_polynomial
from . import general_waring_large_v1_cases as _general_waring_large_v1
from .general_waring_cases import generate_general_waring_pilot_cases
from .general_waring_large_v1_cases import (
    GeneralWaringLargeV1Case,
    generate_general_waring_large_v1_cases,
    select_general_waring_large_v1_pilot_cases,
)
from .initialization import generate_initial_bc
from .mn_search import (
    DoubleVandermondeMNSearchResult,
    solve_double_vandermonde_auto_mn,
)
from .solver import solve_double_vandermonde_polynomial_auto_init

SupportIndex = tuple[int, int]

_STRUCTURE_CLASSES = (
    "shared_b",
    "shared_c",
    "l_shape",
    "fully_distinct",
    "random_sparse",
)
_STRUCTURE_CODES = {
    structure_class: index + 1
    for index, structure_class in enumerate(_STRUCTURE_CLASSES)
}
_STRESS_STRUCTURE_CLASS = "stress_random_sparse"
_STRESS_STRUCTURE_CODE = len(_STRUCTURE_CODES) + 1
_WEIGHT_CHOICES = np.asarray([-3, -2, -1, 1, 2, 3], dtype=float)
_MIN_NODE_SEPARATION = 0.35
_CLOSER_NODE_MIN_SEPARATION = 0.08
_CLOSER_NODE_MAX_SEPARATION = 0.18
_MAX_NODE_ATTEMPTS = 1000
_NODE_MATCH_TOL = 1e-5
_MATCH_AMBIGUITY_ATOL = 1e-12
_MATCH_AMBIGUITY_RTOL = 1e-10
_SUPPORT_TOL = 1e-10

# Three held-out replicates per structure class and degree.  Each entry is
# (true_m, true_n, true_nnz).
_CASE_SPECS: dict[str, tuple[tuple[int, int, int], ...]] = {
    "shared_b": ((1, 2, 2), (1, 2, 2), (1, 3, 3)),
    "shared_c": ((2, 1, 2), (2, 1, 2), (3, 1, 3)),
    "l_shape": ((2, 2, 3), (2, 2, 3), (2, 2, 3)),
    "fully_distinct": ((2, 2, 2), (3, 3, 3), (3, 3, 3)),
    "random_sparse": ((2, 3, 3), (3, 2, 3), (3, 3, 4)),
}

# One runtime-stress case for each specification at degrees 5 and 6.
_STRESS_CASE_SPECS = ((3, 3, 4), (3, 4, 5), (4, 4, 6))
_STABILITY_DIFFICULTIES = (
    ("normal", 4),
    ("closer_nodes", 3),
    ("weight_imbalance", 3),
)
_SCALE_CASE_SPECS = (
    ("small", 2, 2, 3),
    ("medium", 3, 3, 4),
    ("medium", 3, 4, 5),
    ("large", 4, 4, 6),
    ("large", 4, 5, 7),
    ("extra_large", 5, 5, 8),
)
_SCALE_ENTROPY_CODE = 100
_MAX_SUPPORT_ATTEMPTS = 10000

_STRUCTURED_LARGE_V1_VERSION_CODE = 1
_STRUCTURED_LARGE_V1_LAYERS = ("A", "B", "C", "D", "E", "F")
_STRUCTURED_LARGE_V1_LAYER_CODES = {
    layer: index + 1
    for index, layer in enumerate(_STRUCTURED_LARGE_V1_LAYERS)
}
_STRUCTURED_LARGE_V1_COST_CLASSES = ("cheap", "medium", "expensive")
_STRUCTURED_LARGE_V1_DEGREE_COUNTS = {
    3: 90,
    4: 90,
    5: 140,
    6: 90,
    7: 90,
    8: 190,
    9: 50,
    10: 50,
    12: 150,
    15: 60,
}
_STRUCTURED_LARGE_V1_DIFFICULTY_COUNTS = {
    "normal": 540,
    "closer_nodes": 260,
    "weight_imbalance": 200,
}

_STRUCTURED_EXTENSION_V1_FAMILY_CODE = 5000
_STRUCTURED_EXTENSION_V1_VERSION_CODE = 1
_STRUCTURED_EXTENSION_V1_LAYER_CODE = 2
_STRUCTURED_EXTENSION_V1_LAYERS = ("S2a", "S2b", "S2c", "S2d")
_STRUCTURED_EXTENSION_V1_DIFFICULTIES = (
    "normal",
    "closer_nodes",
    "weight_imbalance",
)
_STRUCTURED_EXTENSION_V1_DIFFICULTY_CODES = {
    difficulty: index + 1
    for index, difficulty in enumerate(_STRUCTURED_EXTENSION_V1_DIFFICULTIES)
}
_STRUCTURED_EXTENSION_V1_DIFFICULTY_NAMESPACE = (
    "mixed5000_v1_S2_difficulty_seed2050"
)
_STRUCTURED_EXTENSION_V1_PILOT_NAMESPACE = (
    "mixed5000_v1_S2_pilot60_seed2050"
)
_STRUCTURED_EXTENSION_V1_DIFFICULTY_QUOTAS = {
    "S2a": {"normal": 500, "closer_nodes": 220, "weight_imbalance": 180},
    "S2b": {"normal": 180, "closer_nodes": 130, "weight_imbalance": 90},
    "S2c": {"normal": 60, "closer_nodes": 45, "weight_imbalance": 45},
    "S2d": {"normal": 15, "closer_nodes": 15, "weight_imbalance": 20},
}
_STRUCTURED_EXTENSION_V1_PILOT_QUOTAS = {
    "S2a": {"normal": 10, "closer_nodes": 8, "weight_imbalance": 6},
    "S2b": {"normal": 7, "closer_nodes": 6, "weight_imbalance": 5},
    "S2c": {"normal": 5, "closer_nodes": 4, "weight_imbalance": 3},
    "S2d": {"normal": 2, "closer_nodes": 2, "weight_imbalance": 2},
}

_GENERAL_EXTENSION_V1_FAMILY = "mixed5000_v1"
_GENERAL_EXTENSION_V1_FAMILY_CODE = 5000
_GENERAL_EXTENSION_V1_VERSION_CODE = 1
_GENERAL_EXTENSION_V1_LAYER = "G2"
_GENERAL_EXTENSION_V1_LAYER_CODE = 4
_GENERAL_EXTENSION_V1_PROFILE_ORDER = (
    "G2a",
    "G2b",
    "G2c",
    "G2d",
    "G2e",
    "G2f",
)
_GENERAL_EXTENSION_V1_PROFILE_COUNTS = {
    "G2a": 200,
    "G2b": 50,
    "G2c": 150,
    "G2d": 150,
    "G2e": 100,
    "G2f": 50,
}
_GENERAL_EXTENSION_V1_DEGREE_COUNTS = {
    5: 20,
    6: 60,
    8: 140,
    10: 60,
    12: 140,
    15: 140,
    20: 80,
    24: 60,
}
_GENERAL_EXTENSION_V1_R_COUNTS = {
    2: 100,
    3: 175,
    4: 175,
    5: 100,
    6: 50,
    7: 50,
    8: 50,
}
_GENERAL_EXTENSION_V1_PILOT_NAMESPACE = (
    "mixed5000_v1_G2_pilot40_seed2050"
)
_GENERAL_EXTENSION_V1_PILOT_CELLS = (
    ("G2a", 6, 5),
    ("G2a", 6, 8),
    ("G2a", 8, 6),
    ("G2a", 8, 7),
    ("G2a", 10, 5),
    ("G2a", 10, 8),
    ("G2a", 12, 6),
    ("G2a", 12, 7),
    ("G2a", 15, 7),
    ("G2a", 15, 8),
    ("G2b", 6, 4),
    ("G2b", 12, 4),
    ("G2b", 15, 4),
    ("G2c", 8, 3),
    ("G2c", 12, 4),
    ("G2c", 15, 3),
    ("G2c", 15, 4),
    ("G2c", 20, 3),
    ("G2c", 20, 4),
    ("G2c", 24, 3),
    ("G2c", 24, 4),
    ("G2d", 8, 2),
    ("G2d", 12, 3),
    ("G2d", 15, 4),
    ("G2d", 20, 2),
    ("G2d", 20, 4),
    ("G2d", 24, 2),
    ("G2d", 24, 3),
    ("G2d", 24, 4),
    ("G2e", 5, 2),
    ("G2e", 8, 3),
    ("G2e", 12, 2),
    ("G2e", 15, 3),
    ("G2e", 20, 2),
    ("G2e", 20, 3),
    ("G2f", 6, 5),
    ("G2f", 8, 5),
    ("G2f", 10, 5),
    ("G2f", 12, 5),
    ("G2f", 15, 5),
)
_GENERAL_EXTENSION_V1_G2B_PILOT_REMAINDERS = {
    (6, 4): 0,
    (12, 4): 1,
    (15, 4): 2,
}
_GENERAL_EXTENSION_V1_G2E_PILOT_ZERO_INDICES = {
    (5, 2): 0,
    (8, 3): 0,
    (12, 2): 1,
    (15, 3): 1,
    (20, 2): 0,
    (20, 3): 2,
}

SCALE_STRESS_V1_SEED_NAMESPACE = 6001
_SCALE_STRESS_V1_GLOBAL_SEED = 2050
_SCALE_STRESS_V1_PROFILE_ORDER = ("A", "B", "C", "D", "E")
_SCALE_STRESS_V1_PROFILE_CODES = {
    profile: index + 1
    for index, profile in enumerate(_SCALE_STRESS_V1_PROFILE_ORDER)
}
_SCALE_STRESS_V1_DIFFICULTY_ORDER = (
    "normal",
    "closer_nodes",
    "weight_imbalance",
)
_SCALE_STRESS_V1_DIFFICULTY_CODES = {
    "normal": 0,
    "closer_nodes": 1,
    "weight_imbalance": 2,
}
_SCALE_STRESS_V1_COMPONENT_CODES = {
    "planted": 0,
    "nodes": 1,
    "support": 2,
    "weights": 3,
    "case": 4,
}
_SCALE_STRESS_V1_PROFILE_COUNTS = {
    "A": 25,
    "B": 21,
    "C": 13,
    "D": 8,
    "E": 13,
}
_SCALE_STRESS_V1_DIFFICULTY_COUNTS = {
    "normal": 65,
    "closer_nodes": 8,
    "weight_imbalance": 7,
}
_SCALE_STRESS_V1_LEVEL_CONFIGS = {
    "A": (
        ("d024", 1, 24, 4, 4, 8, 4, 4, (3, 0, 0)),
        ("d036", 2, 36, 4, 4, 8, 4, 4, (3, 0, 0)),
        ("d048", 3, 48, 4, 4, 8, 4, 4, (3, 0, 0)),
        ("d060", 4, 60, 4, 4, 8, 4, 4, (3, 1, 1)),
        ("d080", 5, 80, 4, 4, 8, 4, 4, (3, 1, 1)),
        ("d100", 6, 100, 4, 4, 8, 4, 4, (2, 1, 1)),
        ("d120", 7, 120, 4, 4, 8, 4, 4, (2, 0, 0)),
    ),
    "B": (
        ("k008", 1, 8, 8, 8, 8, 8, 8, (3, 0, 0)),
        ("k012", 2, 8, 8, 8, 12, 8, 8, (3, 0, 0)),
        ("k016", 3, 8, 8, 8, 16, 8, 8, (3, 1, 0)),
        ("k020", 4, 8, 8, 8, 20, 8, 8, (3, 0, 1)),
        ("k024", 5, 8, 8, 8, 24, 8, 8, (3, 1, 1)),
        ("k032", 6, 8, 8, 8, 32, 8, 8, (2, 0, 0)),
    ),
    "C": (
        ("g06", 1, 8, 6, 6, 12, 6, 6, (3, 0, 0)),
        ("g08", 2, 8, 8, 8, 12, 8, 8, (3, 1, 0)),
        ("g10", 3, 8, 10, 10, 12, 10, 10, (3, 0, 1)),
        ("g12", 4, 8, 12, 12, 12, 12, 12, (2, 0, 0)),
    ),
    "D": (
        ("s06", 1, 8, 6, 6, 12, 6, 6, (2, 0, 0)),
        ("s08", 2, 8, 6, 6, 12, 8, 8, (2, 0, 0)),
        ("s10", 3, 8, 6, 6, 12, 10, 10, (2, 0, 0)),
        ("s12", 4, 8, 6, 6, 12, 12, 12, (2, 0, 0)),
    ),
    "E": (
        ("J1", 1, 60, 8, 8, 16, 8, 8, (3, 1, 0)),
        ("J2", 2, 80, 10, 10, 20, 10, 10, (3, 0, 1)),
        ("J3", 3, 100, 10, 10, 24, 10, 10, (2, 1, 0)),
        ("J4", 4, 120, 12, 12, 32, 12, 12, (2, 0, 0)),
    ),
}


@dataclass(frozen=True)
class _StructuredExtensionV1BaseSpec:
    """Difficulty-free identity for one mixed5000-v1 S2 case."""

    layer: str
    profile_code: int
    subprofile_id: str
    subprofile_code: int
    degree: int
    structure_class: str
    replicate: int
    m: int
    n: int
    nnz: int
    cost_class: str


@dataclass(frozen=True)
class _StructuredExtensionV1Spec:
    """Complete immutable metadata for one mixed5000-v1 S2 case."""

    base: _StructuredExtensionV1BaseSpec
    difficulty_class: str


@dataclass(frozen=True)
class _GeneralExtensionV1Spec:
    """Complete immutable metadata for one mixed5000-v1 G2 case."""

    profile_id: str
    profile_code: int
    difficulty_class: str
    degree: int
    planted_term_count: int
    replicate: int
    cost_class: str
    model_class: str
    solver_evaluable: bool
    evaluation_denominator_class: str
    search_policy: str
    search_max_m: int | None
    search_max_n: int | None
    node_scale_class: str | None
    factor_distribution_class: str | None


@dataclass(frozen=True)
class _ScaleStressV1Spec:
    """Complete immutable identity for one scale-stress-v1 planned run."""

    profile_id: str
    profile_code: int
    scale_level: str
    level_code: int
    difficulty_class: str
    difficulty_code: int
    replicate: int
    degree: int
    planted_m: int
    planted_n: int
    planted_nnz: int
    search_max_m: int
    search_max_n: int
    paired_identity_index: int | None = None


@dataclass(frozen=True)
class GeneralExtensionV1Case:
    """One independently planted G2 polynomial and its frozen metadata."""

    case_id: str
    benchmark_family: str
    benchmark_version: int
    benchmark_layer: str
    profile_id: str
    profile_code: int
    difficulty_class: str
    cost_class: str
    model_class: str
    solver_evaluable: bool
    evaluation_denominator_class: str
    search_policy: str
    global_seed: int
    case_seed: int
    replicate: int
    degree: int
    planted_term_count: int
    node_scale_class: str | None
    factor_distribution_class: str | None
    a_values: np.ndarray
    b_values: np.ndarray
    c_values: np.ndarray
    lambda_values: np.ndarray
    beta_values: np.ndarray
    gamma_values: np.ndarray
    affine_weight_values: np.ndarray
    factor_min_projective_separation: float | None
    affine_node_scale: float | None
    weight_dynamic_range: float
    weight_imbalance_ratio: float | None
    close_pair_affine_separation: float | None
    zero_term_index: int | None
    search_max_m: int | None
    search_max_n: int | None
    chart_compatible: bool
    exact_planted_decomposition: bool
    search_envelope_contains_planted_representation: bool
    polynomial: TernaryHomogeneousPolynomial

    @property
    def model_label(self) -> str:
        """Return the design-document name for ``model_class``."""

        return self.model_class

    @property
    def solver_should_run(self) -> bool:
        """Expose the record-only decision using the G2 design terminology."""

        return self.solver_evaluable


@dataclass(frozen=True)
class _StructuredLargeV1Spec:
    """Stable manifest metadata for one structured-large-v1 case."""

    layer: str
    profile_id: str
    profile_index: int
    degree: int
    structure_class: str
    difficulty_class: str
    replicate: int
    m: int
    n: int
    nnz: int
    cost_class: str
    search_max_m: int
    search_max_n: int


@dataclass
class DoubleVandermondeBenchmarkCase:
    """One planted Double Vandermonde benchmark case."""

    case_id: str
    structure_class: str
    global_seed: int
    case_seed: int
    degree: int
    true_m: int
    true_n: int
    true_nnz: int
    true_b: np.ndarray
    true_c: np.ndarray
    true_Gamma: np.ndarray
    true_support: tuple[SupportIndex, ...]
    polynomial: TernaryHomogeneousPolynomial
    difficulty_class: str = "normal"
    replicate: int = 0
    scale_class: str | None = None
    benchmark_layer: str | None = None
    profile_id: str | None = None
    profile_code: int | None = None
    subprofile_code: int | None = None
    cost_class: str | None = None
    search_max_m: int | None = None
    search_max_n: int | None = None
    planted_term_count: int | None = None
    chart_compatible: bool | None = None
    model_class: str | None = None
    solver_evaluable: bool = True
    evaluation_denominator_class: str | None = None
    search_policy: str | None = None
    planted_a_values: tuple[float, ...] | None = None
    planted_b_values: tuple[float, ...] | None = None
    planted_c_values: tuple[float, ...] | None = None
    planted_lambda_values: tuple[float, ...] | None = None
    zero_term_index: int | None = None
    noise_multiplier: float | None = None
    target_noise_norm: float | None = None
    coefficient_noise_norm: float | None = None
    clean_reference_available: bool | None = None
    exact_planted_decomposition: bool | None = None
    scale_level: str | None = None
    level_code: int | None = None
    difficulty_code: int | None = None
    planted_seed: int | None = None
    node_seed: int | None = None
    support_seed: int | None = None
    weight_seed: int | None = None
    paired_group_id: str | None = None
    paired_identity_index: int | None = None
    search_scale_level: str | None = None


@dataclass
class DoubleVandermondeBenchmarkResult:
    """Structured outcome from benchmarking one planted case.

    ``rank_lower_bound`` is the baseline Catalecticant rank lower bound, not a
    true-rank label.  For a successful recovery, ``rank_gap`` is recovered nnz
    minus that lower bound.  A zero gap certifies optimality; a positive gap
    bounds how many terms the recovery can be above the unknown optimum.

    ``diagnostic_rank_lower_bound`` always records the Catalecticant numerical
    rank computed for the solved polynomial, including noisy
    ``noisy_non_exact_boundary`` cases where that value is deliberately not
    forwarded to the solver as a hard grid-capacity bound.
    """

    case_id: str
    structure_class: str
    degree: int
    true_m: int
    true_n: int
    true_nnz: int
    selected_m: int | None
    selected_n: int | None
    recovered_nnz: int | None
    success: bool
    moment_residual: float | None
    polynomial_residual: float | None
    runtime_seconds: float
    successful_grid_count: int
    support_recovery_evaluable: bool
    support_recovered: bool | None
    node_match_error: float | None
    weight_match_error: float | None
    message: str
    failure_reason: str | None = None
    difficulty_class: str = "normal"
    replicate: int = 0
    rank_lower_bound: int | None = None
    rank_gap: int | None = None
    certified_optimal: bool = False
    scale_class: str | None = None
    benchmark_layer: str | None = None
    profile_id: str | None = None
    cost_class: str | None = None
    search_max_m: int | None = None
    search_max_n: int | None = None
    planted_term_count: int | None = None
    chart_compatible: bool | None = None
    selected_grid_matches_matching_grid: bool | None = None
    initial_n_starts: int | None = None
    retry_n_starts: int | None = None
    first_stage_success: bool | None = None
    retry_executed: bool | None = False
    final_success: bool | None = None
    first_stage_runtime_seconds: float | None = None
    retry_runtime_seconds: float | None = None
    profile_code: int | None = None
    model_class: str | None = None
    solver_evaluable: bool = True
    evaluation_denominator_class: str | None = None
    search_policy: str | None = None
    planted_a_values: tuple[float, ...] | None = None
    planted_b_values: tuple[float, ...] | None = None
    planted_c_values: tuple[float, ...] | None = None
    planted_lambda_values: tuple[float, ...] | None = None
    zero_term_index: int | None = None
    noise_multiplier: float | None = None
    target_noise_norm: float | None = None
    coefficient_noise_norm: float | None = None
    clean_reference_available: bool | None = None
    exact_planted_decomposition: bool | None = None
    diagnostic_rank_lower_bound: int | None = None


@dataclass(frozen=True)
class _SupportRecoveryMetrics:
    """Internal permutation-invariant structural comparison result."""

    evaluable: bool
    recovered: bool | None
    node_error: float | None
    weight_error: float | None


def _safe_catalecticant_rank_lower_bound(
    poly: TernaryHomogeneousPolynomial,
) -> int | None:
    """Return the baseline Catalecticant lower bound without failing a run."""
    try:
        lower_bound, _ = catalecticant_rank_lower_bound(poly)
    except Exception:
        return None
    if (
        isinstance(lower_bound, bool)
        or not isinstance(lower_bound, Integral)
        or lower_bound < 0
    ):
        return None
    return int(lower_bound)


def _rank_gap_metrics(
    rank_lower_bound: int | None,
    *,
    solver_success: bool,
    recovered_nnz: int | None,
) -> tuple[int | None, bool]:
    """Compute an optimality gap only for a successful valid recovery."""
    if (
        not solver_success
        or rank_lower_bound is None
        or recovered_nnz is None
        or isinstance(recovered_nnz, bool)
        or not isinstance(recovered_nnz, Integral)
        or recovered_nnz < 0
    ):
        return None, False
    rank_gap = int(recovered_nnz) - rank_lower_bound
    return rank_gap, rank_gap == 0


def _optimal_node_permutation(
    true_nodes: np.ndarray,
    recovered_nodes: np.ndarray,
) -> tuple[tuple[int, ...] | None, float | None, bool]:
    """Match recovered node labels to true labels by exhaustive assignment."""
    true_array = np.asarray(true_nodes)
    recovered_array = np.asarray(recovered_nodes)
    if (
        true_array.ndim != 1
        or recovered_array.ndim != 1
        or true_array.shape != recovered_array.shape
        or not np.all(np.isfinite(true_array))
        or not np.all(np.isfinite(recovered_array))
    ):
        return None, None, False

    scored: list[tuple[float, tuple[int, ...]]] = []
    for permutation in permutations(range(len(true_array))):
        aligned = recovered_array[list(permutation)]
        error = float(np.max(np.abs(aligned - true_array)))
        scored.append((error, tuple(permutation)))
    scored.sort(key=lambda item: (item[0], item[1]))

    best_error, best_permutation = scored[0]
    ambiguous = bool(
        len(scored) > 1
        and np.isclose(
            scored[1][0],
            best_error,
            rtol=_MATCH_AMBIGUITY_RTOL,
            atol=_MATCH_AMBIGUITY_ATOL,
        )
    )
    reliable = bool(best_error <= _NODE_MATCH_TOL and not ambiguous)
    return best_permutation, best_error, reliable


def _evaluate_support_recovery(
    case: DoubleVandermondeBenchmarkCase,
    solver_result: object,
) -> _SupportRecoveryMetrics:
    """Compare recovered nodes and Gamma after independent b/c relabeling."""
    if (
        solver_result.selected_m != case.true_m
        or solver_result.selected_n != case.true_n
    ):
        return _SupportRecoveryMetrics(False, None, None, None)

    b_permutation, b_error, b_reliable = _optimal_node_permutation(
        case.true_b, solver_result.b
    )
    c_permutation, c_error, c_reliable = _optimal_node_permutation(
        case.true_c, solver_result.c
    )
    available_errors = [
        error for error in (b_error, c_error) if error is not None
    ]
    node_error = max(available_errors) if len(available_errors) == 2 else None
    if not b_reliable or not c_reliable:
        return _SupportRecoveryMetrics(False, None, node_error, None)

    recovered_gamma = np.asarray(solver_result.Gamma)
    if (
        recovered_gamma.shape != case.true_Gamma.shape
        or not np.all(np.isfinite(recovered_gamma))
        or b_permutation is None
        or c_permutation is None
    ):
        return _SupportRecoveryMetrics(False, None, node_error, None)

    aligned_gamma = recovered_gamma[np.ix_(b_permutation, c_permutation)]
    true_support = np.abs(case.true_Gamma) > _SUPPORT_TOL
    recovered_support = np.abs(aligned_gamma) > _SUPPORT_TOL
    support_recovered = bool(np.array_equal(recovered_support, true_support))
    weight_error = float(np.max(np.abs(aligned_gamma - case.true_Gamma)))
    return _SupportRecoveryMetrics(
        True,
        support_recovered,
        node_error,
        weight_error,
    )


def _case_entropy(
    global_seed: int,
    degree: int,
    structure_class: str,
    replicate: int,
) -> tuple[int, int, int, int]:
    """Return stable entropy that identifies exactly one benchmark case."""
    return (
        global_seed,
        degree,
        (
            _STRESS_STRUCTURE_CODE
            if structure_class == _STRESS_STRUCTURE_CLASS
            else _STRUCTURE_CODES[structure_class]
        ),
        replicate,
    )


def _derive_case_seed(
    global_seed: int,
    degree: int,
    structure_class: str,
    replicate: int,
) -> int:
    """Derive a stable 32-bit case seed without consuming shared RNG state."""
    sequence = np.random.SeedSequence(
        _case_entropy(global_seed, degree, structure_class, replicate)
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _make_case_rng(
    global_seed: int,
    degree: int,
    structure_class: str,
    replicate: int,
) -> np.random.Generator:
    """Create the independent random generator for one planted case."""
    sequence = np.random.SeedSequence(
        _case_entropy(global_seed, degree, structure_class, replicate)
    )
    return np.random.default_rng(sequence)


def _scale_case_entropy(
    global_seed: int,
    degree: int,
    config_index: int,
    replicate: int,
) -> tuple[int, int, int, int]:
    """Return order-independent entropy for one scale benchmark case."""
    return (
        global_seed,
        degree,
        _SCALE_ENTROPY_CODE + config_index,
        replicate,
    )


def _make_scale_case_rng(
    global_seed: int,
    degree: int,
    config_index: int,
    replicate: int,
) -> np.random.Generator:
    """Create an independent RNG for one scale benchmark case."""
    return np.random.default_rng(
        np.random.SeedSequence(
            _scale_case_entropy(global_seed, degree, config_index, replicate)
        )
    )


def _derive_scale_case_seed(
    global_seed: int,
    degree: int,
    config_index: int,
    replicate: int,
) -> int:
    """Derive one stable 32-bit seed for a scale benchmark case."""
    sequence = np.random.SeedSequence(
        _scale_case_entropy(global_seed, degree, config_index, replicate)
    )
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _structured_large_v1_entropy(
    global_seed: int,
    spec: _StructuredLargeV1Spec,
) -> tuple[int, int, int, int, int, int, int]:
    """Return order-independent entropy for one versioned large-v1 case."""
    return (
        global_seed,
        _STRUCTURED_LARGE_V1_VERSION_CODE,
        _STRUCTURED_LARGE_V1_LAYER_CODES[spec.layer],
        spec.degree,
        _STRUCTURE_CODES[spec.structure_class],
        spec.profile_index,
        spec.replicate,
    )


def _make_structured_large_v1_rng(
    global_seed: int,
    spec: _StructuredLargeV1Spec,
) -> np.random.Generator:
    """Create the independent RNG identified by one complete v1 spec."""
    return np.random.default_rng(
        np.random.SeedSequence(_structured_large_v1_entropy(global_seed, spec))
    )


def _derive_structured_large_v1_case_seed(
    global_seed: int,
    spec: _StructuredLargeV1Spec,
) -> int:
    """Derive a stable 64-bit solver seed for one structured-large-v1 case."""
    sequence = np.random.SeedSequence(
        _structured_large_v1_entropy(global_seed, spec)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _sample_separated_nodes(
    rng: np.random.Generator,
    size: int,
) -> np.ndarray:
    """Sample sorted real nodes with a fixed minimum pairwise separation."""
    nodes: list[float] = []
    attempts = 0
    while len(nodes) < size and attempts < _MAX_NODE_ATTEMPTS:
        candidate = float(rng.uniform(-2.0, 2.0))
        if all(abs(candidate - existing) >= _MIN_NODE_SEPARATION for existing in nodes):
            nodes.append(candidate)
        attempts += 1

    if len(nodes) != size:
        raise RuntimeError(
            f"Could not sample {size} separated nodes within "
            f"{_MAX_NODE_ATTEMPTS} attempts"
        )
    return np.sort(np.asarray(nodes, dtype=float))


def _sample_closer_nodes(
    rng: np.random.Generator,
    size: int,
) -> np.ndarray:
    """Sample a compact node cluster with controlled nonzero separation."""
    if size == 1:
        return np.asarray([rng.uniform(-1.0, 1.0)], dtype=float)
    gaps = rng.uniform(
        _CLOSER_NODE_MIN_SEPARATION,
        _CLOSER_NODE_MAX_SEPARATION,
        size=size - 1,
    )
    offsets = np.concatenate(([0.0], np.cumsum(gaps)))
    center = float(rng.uniform(-1.0, 1.0))
    return np.asarray(center + offsets - np.mean(offsets), dtype=float)


def _sample_imbalanced_weights(
    rng: np.random.Generator,
    nnz: int,
) -> np.ndarray:
    """Sample moderate nonzero weights with a guaranteed 10:1 magnitude ratio."""
    if nnz < 2:
        raise ValueError("weight-imbalance cases require at least two entries")
    magnitudes = np.empty(nnz, dtype=float)
    magnitudes[:2] = (0.5, 5.0)
    if nnz > 2:
        magnitudes[2:] = rng.choice((1.0, 2.0, 3.0), size=nnz - 2)
    rng.shuffle(magnitudes)
    signs = rng.choice((-1.0, 1.0), size=nnz)
    return magnitudes * signs


def _random_sparse_support(
    rng: np.random.Generator,
    m: int,
    n: int,
    nnz: int,
) -> tuple[SupportIndex, ...]:
    """Choose a support that covers every row and column of Gamma."""
    positions = tuple((p, q) for p in range(m) for q in range(n))
    admissible = [
        support
        for support in combinations(positions, nnz)
        if {p for p, _ in support} == set(range(m))
        and {q for _, q in support} == set(range(n))
    ]
    if not admissible:
        raise ValueError(
            f"No {nnz}-entry support covers every row and column of {(m, n)}"
        )
    return tuple(admissible[int(rng.integers(len(admissible)))])


def _random_covering_support(
    rng: np.random.Generator,
    m: int,
    n: int,
    nnz: int,
) -> tuple[SupportIndex, ...]:
    """Sample a sparse support covering every row and column by rejection."""
    if nnz < max(m, n) or nnz > m * n:
        raise ValueError(
            f"Cannot cover every row and column of {(m, n)} with {nnz} entries"
        )
    for _ in range(_MAX_SUPPORT_ATTEMPTS):
        flat_indices = rng.choice(m * n, size=nnz, replace=False)
        support = tuple(
            sorted((int(index) // n, int(index) % n) for index in flat_indices)
        )
        if (
            {p for p, _ in support} == set(range(m))
            and {q for _, q in support} == set(range(n))
        ):
            return support
    raise RuntimeError(
        f"Could not sample a covering {nnz}-entry support for {(m, n)} "
        f"within {_MAX_SUPPORT_ATTEMPTS} attempts"
    )


def _sample_support(
    rng: np.random.Generator,
    structure_class: str,
    m: int,
    n: int,
    nnz: int,
) -> tuple[SupportIndex, ...]:
    """Generate the planted support for one requested structure class."""
    if structure_class == "shared_b":
        return tuple((0, q) for q in range(n))
    if structure_class == "shared_c":
        return tuple((p, 0) for p in range(m))
    if structure_class == "l_shape":
        full_support = tuple((p, q) for p in range(2) for q in range(2))
        missing = int(rng.integers(len(full_support)))
        return tuple(pair for index, pair in enumerate(full_support) if index != missing)
    if structure_class == "fully_distinct":
        permutation = rng.permutation(n)
        return tuple((p, int(permutation[p])) for p in range(m))
    if structure_class == "random_sparse":
        return _random_sparse_support(rng, m, n, nnz)
    raise ValueError(f"unknown structure class: {structure_class}")


def _generate_case(
    global_seed: int,
    degree: int,
    structure_class: str,
    replicate: int,
) -> DoubleVandermondeBenchmarkCase:
    """Generate one case directly from its stable identifying tuple."""
    m, n, nnz = _CASE_SPECS[structure_class][replicate]
    rng = _make_case_rng(global_seed, degree, structure_class, replicate)
    b = _sample_separated_nodes(rng, m)
    c = _sample_separated_nodes(rng, n)
    support = _sample_support(rng, structure_class, m, n, nnz)

    Gamma = np.zeros((m, n), dtype=float)
    active_weights = rng.choice(_WEIGHT_CHOICES, size=nnz, replace=True)
    for (p, q), weight in zip(support, active_weights):
        Gamma[p, q] = float(weight)

    polynomial = generate_waring_polynomial(
        degree,
        weights=[Gamma[p, q] for p, q in support],
        factors=[(1.0, b[p], c[q]) for p, q in support],
    )
    case_id = f"dv_d{degree:02d}_{structure_class}_i{replicate:04d}"

    return DoubleVandermondeBenchmarkCase(
        case_id=case_id,
        structure_class=structure_class,
        global_seed=global_seed,
        case_seed=_derive_case_seed(
            global_seed, degree, structure_class, replicate
        ),
        degree=degree,
        true_m=m,
        true_n=n,
        true_nnz=nnz,
        true_b=b,
        true_c=c,
        true_Gamma=Gamma,
        true_support=support,
        polynomial=polynomial,
        difficulty_class="normal",
        replicate=replicate,
    )


def generate_double_vandermonde_correctness_cases(
    global_seed: int = 2027,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate the 45-case held-out Double Vandermonde correctness set.

    The suite contains degrees 3, 4, and 5; all five structure classes; and
    three independently reproducible replicates for each ``(degree, class)``.
    """
    if (
        isinstance(global_seed, bool)
        or not isinstance(global_seed, Integral)
        or global_seed < 0
    ):
        raise ValueError("global_seed must be a nonnegative integer")
    normalized_seed = int(global_seed)

    return [
        _generate_case(normalized_seed, degree, structure_class, replicate)
        for degree in (3, 4, 5)
        for structure_class in _STRUCTURE_CLASSES
        for replicate in range(3)
    ]


def generate_double_vandermonde_comparison_cases(
    global_seed: int = 2033,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate 60 shared-polynomial cases for baseline comparison."""
    if (
        isinstance(global_seed, bool)
        or not isinstance(global_seed, Integral)
        or global_seed < 0
    ):
        raise ValueError("global_seed must be a nonnegative integer")
    normalized_seed = int(global_seed)
    return [
        _generate_case(normalized_seed, degree, structure_class, replicate)
        for degree in (3, 4, 5, 6)
        for structure_class in _STRUCTURE_CLASSES
        for replicate in range(3)
    ]


def _generate_stress_case(
    global_seed: int,
    degree: int,
    replicate: int,
) -> DoubleVandermondeBenchmarkCase:
    """Generate one independently seeded runtime-stress case."""
    m, n, nnz = _STRESS_CASE_SPECS[replicate]
    rng = _make_case_rng(
        global_seed, degree, _STRESS_STRUCTURE_CLASS, replicate
    )
    b = _sample_separated_nodes(rng, m)
    c = _sample_separated_nodes(rng, n)
    support = _random_sparse_support(rng, m, n, nnz)

    Gamma = np.zeros((m, n), dtype=float)
    active_weights = rng.choice(_WEIGHT_CHOICES, size=nnz, replace=True)
    for (p, q), weight in zip(support, active_weights):
        Gamma[p, q] = float(weight)

    polynomial = generate_waring_polynomial(
        degree,
        weights=[Gamma[p, q] for p, q in support],
        factors=[(1.0, b[p], c[q]) for p, q in support],
    )
    case_id = (
        f"dv_stress_d{degree:02d}_m{m:02d}_n{n:02d}_"
        f"k{nnz:02d}_i{replicate:04d}"
    )
    return DoubleVandermondeBenchmarkCase(
        case_id=case_id,
        structure_class=_STRESS_STRUCTURE_CLASS,
        global_seed=global_seed,
        case_seed=_derive_case_seed(
            global_seed, degree, _STRESS_STRUCTURE_CLASS, replicate
        ),
        degree=degree,
        true_m=m,
        true_n=n,
        true_nnz=nnz,
        true_b=b,
        true_c=c,
        true_Gamma=Gamma,
        true_support=support,
        polynomial=polynomial,
        difficulty_class="normal",
        replicate=replicate,
    )


def _stability_difficulty(replicate: int) -> str:
    """Map a stability replicate to the frozen 4/3/3 difficulty layout."""
    offset = 0
    for difficulty_class, count in _STABILITY_DIFFICULTIES:
        if offset <= replicate < offset + count:
            return difficulty_class
        offset += count
    raise ValueError("stability replicate must be between 0 and 9")


def _generate_stability_case(
    global_seed: int,
    degree: int,
    structure_class: str,
    replicate: int,
) -> DoubleVandermondeBenchmarkCase:
    """Generate one medium-scale stability case from stable identifiers."""
    difficulty_class = _stability_difficulty(replicate)
    spec_index = replicate % len(_CASE_SPECS[structure_class])
    m, n, nnz = _CASE_SPECS[structure_class][spec_index]
    rng = _make_case_rng(global_seed, degree, structure_class, replicate)

    node_sampler = (
        _sample_closer_nodes
        if difficulty_class == "closer_nodes"
        else _sample_separated_nodes
    )
    b = node_sampler(rng, m)
    c = node_sampler(rng, n)
    support = _sample_support(rng, structure_class, m, n, nnz)
    active_weights = (
        _sample_imbalanced_weights(rng, nnz)
        if difficulty_class == "weight_imbalance"
        else rng.choice(_WEIGHT_CHOICES, size=nnz, replace=True)
    )

    Gamma = np.zeros((m, n), dtype=float)
    for (p, q), weight in zip(support, active_weights):
        Gamma[p, q] = float(weight)
    polynomial = generate_waring_polynomial(
        degree,
        weights=[Gamma[p, q] for p, q in support],
        factors=[(1.0, b[p], c[q]) for p, q in support],
    )
    case_id = (
        f"dv_stability_d{degree:02d}_{structure_class}_"
        f"{difficulty_class}_i{replicate:04d}"
    )
    return DoubleVandermondeBenchmarkCase(
        case_id=case_id,
        structure_class=structure_class,
        global_seed=global_seed,
        case_seed=_derive_case_seed(
            global_seed, degree, structure_class, replicate
        ),
        degree=degree,
        true_m=m,
        true_n=n,
        true_nnz=nnz,
        true_b=b,
        true_c=c,
        true_Gamma=Gamma,
        true_support=support,
        polynomial=polynomial,
        difficulty_class=difficulty_class,
        replicate=replicate,
    )


def generate_double_vandermonde_stability_cases(
    global_seed: int = 2030,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate the frozen 300-case medium-scale stability manifest."""
    return _generate_stability_manifest(global_seed, range(3, 9))


def generate_double_vandermonde_high_degree_cases(
    global_seed: int = 2031,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate 200 held-out high-degree cases without running the solver."""
    return _generate_stability_manifest(global_seed, (9, 10, 12, 15))


def _generate_scale_case(
    global_seed: int,
    degree: int,
    config_index: int,
    replicate: int,
) -> DoubleVandermondeBenchmarkCase:
    """Generate one scale case directly from its stable identifiers."""
    scale_class, m, n, nnz = _SCALE_CASE_SPECS[config_index]
    rng = _make_scale_case_rng(
        global_seed,
        degree,
        config_index,
        replicate,
    )
    b = _sample_separated_nodes(rng, m)
    c = _sample_separated_nodes(rng, n)
    support = _random_covering_support(rng, m, n, nnz)
    active_weights = rng.choice(_WEIGHT_CHOICES, size=nnz, replace=True)

    Gamma = np.zeros((m, n), dtype=float)
    for (p, q), weight in zip(support, active_weights):
        Gamma[p, q] = float(weight)
    polynomial = generate_waring_polynomial(
        degree,
        weights=[Gamma[p, q] for p, q in support],
        factors=[(1.0, b[p], c[q]) for p, q in support],
    )
    case_id = (
        f"dv_scale_d{degree:02d}_{scale_class}_m{m:02d}_n{n:02d}_"
        f"k{nnz:02d}_i{replicate:04d}"
    )
    return DoubleVandermondeBenchmarkCase(
        case_id=case_id,
        structure_class="random_sparse",
        global_seed=global_seed,
        case_seed=_derive_scale_case_seed(
            global_seed,
            degree,
            config_index,
            replicate,
        ),
        degree=degree,
        true_m=m,
        true_n=n,
        true_nnz=nnz,
        true_b=b,
        true_c=c,
        true_Gamma=Gamma,
        true_support=support,
        polynomial=polynomial,
        difficulty_class="normal",
        replicate=replicate,
        scale_class=scale_class,
    )


def generate_double_vandermonde_scale_cases(
    global_seed: int = 2032,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate the 90-case scale-comparison manifest without solving it."""
    if (
        isinstance(global_seed, bool)
        or not isinstance(global_seed, Integral)
        or global_seed < 0
    ):
        raise ValueError("global_seed must be a nonnegative integer")
    normalized_seed = int(global_seed)
    return [
        _generate_scale_case(
            normalized_seed,
            degree,
            config_index,
            replicate,
        )
        for degree in (5, 8, 12)
        for config_index in range(len(_SCALE_CASE_SPECS))
        for replicate in range(5)
    ]


def _scale_stress_v1_specs() -> tuple[_ScaleStressV1Spec, ...]:
    """Return the canonical 80-run scale-stress-v1 manifest description."""

    specs: list[_ScaleStressV1Spec] = []
    for profile_id in _SCALE_STRESS_V1_PROFILE_ORDER:
        profile_code = _SCALE_STRESS_V1_PROFILE_CODES[profile_id]
        for (
            scale_level,
            level_code,
            degree,
            planted_m,
            planted_n,
            planted_nnz,
            search_max_m,
            search_max_n,
            difficulty_counts,
        ) in _SCALE_STRESS_V1_LEVEL_CONFIGS[profile_id]:
            for difficulty_class, count in zip(
                _SCALE_STRESS_V1_DIFFICULTY_ORDER,
                difficulty_counts,
                strict=True,
            ):
                for replicate in range(count):
                    specs.append(
                        _ScaleStressV1Spec(
                            profile_id=profile_id,
                            profile_code=profile_code,
                            scale_level=scale_level,
                            level_code=level_code,
                            difficulty_class=difficulty_class,
                            difficulty_code=(
                                _SCALE_STRESS_V1_DIFFICULTY_CODES[
                                    difficulty_class
                                ]
                            ),
                            replicate=replicate,
                            degree=degree,
                            planted_m=planted_m,
                            planted_n=planted_n,
                            planted_nnz=planted_nnz,
                            search_max_m=search_max_m,
                            search_max_n=search_max_n,
                            paired_identity_index=(
                                replicate if profile_id == "D" else None
                            ),
                        )
                    )
    return tuple(specs)


def _scale_stress_v1_case_id(spec: _ScaleStressV1Spec) -> str:
    """Return the stable parseable run identifier for one scale-stress case."""

    difficulty = spec.difficulty_class
    replicate = spec.replicate
    if spec.profile_id == "A":
        return f"ssv1_A_d{spec.degree:03d}_{difficulty}_r{replicate:02d}"
    if spec.profile_id == "B":
        return f"ssv1_B_k{spec.planted_nnz:03d}_{difficulty}_r{replicate:02d}"
    if spec.profile_id == "C":
        return f"ssv1_C_g{spec.planted_m:02d}_{difficulty}_r{replicate:02d}"
    if spec.profile_id == "D":
        return (
            f"ssv1_D_p{spec.paired_identity_index:02d}_"
            f"s{spec.search_max_m:02d}"
        )
    return f"ssv1_E_J{spec.level_code}_{difficulty}_r{replicate:02d}"


def _scale_stress_v1_group_entropy(
    global_seed: int,
    spec: _ScaleStressV1Spec,
) -> tuple[int, ...]:
    """Return the scale-variable-free entropy for shared planted components."""

    if spec.profile_id in {"A", "B", "C"}:
        return (
            global_seed,
            SCALE_STRESS_V1_SEED_NAMESPACE,
            spec.profile_code,
            spec.difficulty_code,
            spec.replicate,
        )
    if spec.profile_id == "D":
        assert spec.paired_identity_index is not None
        return (
            global_seed,
            SCALE_STRESS_V1_SEED_NAMESPACE,
            spec.profile_code,
            _SCALE_STRESS_V1_DIFFICULTY_CODES["normal"],
            spec.paired_identity_index,
        )
    return (
        global_seed,
        SCALE_STRESS_V1_SEED_NAMESPACE,
        spec.profile_code,
        spec.level_code,
        spec.difficulty_code,
        spec.replicate,
    )


def _scale_stress_v1_run_entropy(
    global_seed: int,
    spec: _ScaleStressV1Spec,
) -> tuple[int, ...]:
    """Return the immutable entropy for one run identity."""

    return (
        global_seed,
        SCALE_STRESS_V1_SEED_NAMESPACE,
        spec.profile_code,
        spec.level_code,
        spec.difficulty_code,
        spec.replicate,
    )


def _scale_stress_v1_component_entropy(
    global_seed: int,
    spec: _ScaleStressV1Spec,
    component: str,
) -> tuple[int, ...]:
    """Return exact entropy for one planted component or run seed."""

    component_code = _SCALE_STRESS_V1_COMPONENT_CODES[component]
    if component == "case":
        return _scale_stress_v1_run_entropy(global_seed, spec) + (component_code,)
    group = _scale_stress_v1_group_entropy(global_seed, spec)
    if component == "support" and spec.profile_id == "C":
        return group + (component_code, spec.level_code)
    return group + (component_code,)


def _scale_stress_v1_seed(entropy: tuple[int, ...]) -> int:
    """Apply the frozen 64-bit SeedSequence-to-integer convention."""

    sequence = np.random.SeedSequence(entropy)
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _scale_stress_v1_rng(entropy: tuple[int, ...]) -> np.random.Generator:
    """Create one component-local deterministic RNG."""

    return np.random.default_rng(np.random.SeedSequence(entropy))


def _sample_scale_stress_separated_nodes(
    rng: np.random.Generator,
    size: int,
) -> np.ndarray:
    """Extend the S2 node bounds/separation to large pools without rejection."""

    if size <= 6:
        return _sample_separated_nodes(rng, size)
    required_span = (size - 1) * _MIN_NODE_SEPARATION
    available_slack = 4.0 - required_span
    if available_slack < 0.0:
        raise ValueError(
            f"Cannot place {size} nodes in [-2, 2] with separation "
            f"{_MIN_NODE_SEPARATION}"
        )
    slack_parts = rng.dirichlet(np.ones(size + 1)) * available_slack
    nodes = np.empty(size, dtype=float)
    nodes[0] = -2.0 + slack_parts[0]
    for index in range(1, size):
        nodes[index] = (
            nodes[index - 1]
            + _MIN_NODE_SEPARATION
            + slack_parts[index]
        )
    return nodes


def _scale_stress_covering_support_order(
    rng: np.random.Generator,
    m: int,
    n: int,
    nnz: int,
) -> tuple[SupportIndex, ...]:
    """Construct guaranteed covering support followed by sampled extra cells."""

    if nnz < max(m, n) or nnz > m * n:
        raise ValueError(
            f"Cannot cover every row and column of {(m, n)} with {nnz} entries"
        )
    if m <= n:
        column_order = tuple(int(value) for value in rng.permutation(n))
        support = [(index % m, column_order[index]) for index in range(n)]
    else:
        row_order = tuple(int(value) for value in rng.permutation(m))
        support = [(row_order[index], index % n) for index in range(m)]
    scaffold = set(support)
    remaining = [
        (row, column)
        for row in range(m)
        for column in range(n)
        if (row, column) not in scaffold
    ]
    extra_count = nnz - len(support)
    if extra_count:
        selected = rng.choice(len(remaining), size=extra_count, replace=False)
        support.extend(remaining[int(index)] for index in selected)
    return tuple(support)


def _scale_stress_nodes(
    global_seed: int,
    spec: _ScaleStressV1Spec,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the shared or independent node components for one spec."""

    rng = _scale_stress_v1_rng(
        _scale_stress_v1_component_entropy(global_seed, spec, "nodes")
    )
    node_count_m = 12 if spec.profile_id == "C" else spec.planted_m
    node_count_n = 12 if spec.profile_id == "C" else spec.planted_n
    sampler = (
        _sample_closer_nodes
        if spec.difficulty_class == "closer_nodes"
        else _sample_scale_stress_separated_nodes
    )
    parent_b = sampler(rng, node_count_m)
    parent_c = sampler(rng, node_count_n)
    return (
        parent_b[: spec.planted_m].copy(),
        parent_c[: spec.planted_n].copy(),
    )


def _scale_stress_support_and_weights(
    global_seed: int,
    spec: _ScaleStressV1Spec,
) -> tuple[tuple[SupportIndex, ...], np.ndarray]:
    """Generate paired support cells and weights under the profile policy."""

    support_rng = _scale_stress_v1_rng(
        _scale_stress_v1_component_entropy(global_seed, spec, "support")
    )
    weight_rng = _scale_stress_v1_rng(
        _scale_stress_v1_component_entropy(global_seed, spec, "weights")
    )
    maximum_nnz = 32 if spec.profile_id == "B" else spec.planted_nnz
    ordered_support = _scale_stress_covering_support_order(
        support_rng,
        spec.planted_m,
        spec.planted_n,
        maximum_nnz,
    )
    if spec.profile_id == "B" and spec.difficulty_class == "weight_imbalance":
        first_imbalanced_nnz = 20
        ordered_weights = np.concatenate(
            (
                _sample_imbalanced_weights(weight_rng, first_imbalanced_nnz),
                weight_rng.choice(
                    _WEIGHT_CHOICES,
                    size=maximum_nnz - first_imbalanced_nnz,
                    replace=True,
                ),
            )
        )
    elif spec.difficulty_class == "weight_imbalance":
        ordered_weights = _sample_imbalanced_weights(weight_rng, maximum_nnz)
    else:
        ordered_weights = weight_rng.choice(
            _WEIGHT_CHOICES,
            size=maximum_nnz,
            replace=True,
        )
    selected_support = ordered_support[: spec.planted_nnz]
    if spec.profile_id == "C":
        selected_support = tuple(sorted(selected_support))
    selected_pairs = sorted(
        zip(
            selected_support,
            ordered_weights[: spec.planted_nnz],
            strict=True,
        ),
        key=lambda item: item[0],
    )
    return (
        tuple(pair for pair, _ in selected_pairs),
        np.asarray([float(weight) for _, weight in selected_pairs], dtype=float),
    )


def _generate_scale_stress_v1_case(
    global_seed: int,
    spec: _ScaleStressV1Spec,
) -> DoubleVandermondeBenchmarkCase:
    """Generate one scale-stress-v1 case from component-local entropy."""

    b, c = _scale_stress_nodes(global_seed, spec)
    support, active_weights = _scale_stress_support_and_weights(global_seed, spec)
    Gamma = np.zeros((spec.planted_m, spec.planted_n), dtype=float)
    for (row, column), weight in zip(support, active_weights, strict=True):
        Gamma[row, column] = float(weight)
    polynomial = generate_waring_polynomial(
        spec.degree,
        weights=[Gamma[row, column] for row, column in support],
        factors=[(1.0, b[row], c[column]) for row, column in support],
    )
    component_seeds = {
        component: _scale_stress_v1_seed(
            _scale_stress_v1_component_entropy(global_seed, spec, component)
        )
        for component in _SCALE_STRESS_V1_COMPONENT_CODES
    }
    paired_group_id = (
        f"ssv1_D_p{spec.paired_identity_index:02d}"
        if spec.profile_id == "D"
        else None
    )
    return DoubleVandermondeBenchmarkCase(
        case_id=_scale_stress_v1_case_id(spec),
        structure_class="scale_stress_structured",
        global_seed=global_seed,
        case_seed=component_seeds["case"],
        degree=spec.degree,
        true_m=spec.planted_m,
        true_n=spec.planted_n,
        true_nnz=spec.planted_nnz,
        true_b=b,
        true_c=c,
        true_Gamma=Gamma,
        true_support=support,
        polynomial=polynomial,
        difficulty_class=spec.difficulty_class,
        replicate=spec.replicate,
        scale_class=spec.scale_level,
        benchmark_layer="scale-stress-v1",
        profile_id=spec.profile_id,
        profile_code=spec.profile_code,
        search_max_m=spec.search_max_m,
        search_max_n=spec.search_max_n,
        planted_term_count=spec.planted_nnz,
        chart_compatible=True,
        model_class="structured_double_vandermonde",
        solver_evaluable=True,
        evaluation_denominator_class="attempted",
        search_policy="case_specific_bounds",
        exact_planted_decomposition=True,
        scale_level=spec.scale_level,
        level_code=spec.level_code,
        difficulty_code=spec.difficulty_code,
        planted_seed=component_seeds["planted"],
        node_seed=component_seeds["nodes"],
        support_seed=component_seeds["support"],
        weight_seed=component_seeds["weights"],
        paired_group_id=paired_group_id,
        paired_identity_index=spec.paired_identity_index,
        search_scale_level=(spec.scale_level if spec.profile_id == "D" else None),
    )


def _validate_scale_stress_v1_manifest(
    cases: Iterable[DoubleVandermondeBenchmarkCase],
) -> None:
    """Validate the complete deterministic scale-stress-v1 manifest."""

    records = list(cases)
    if len(records) != 80:
        raise ValueError("scale-stress-v1 must contain exactly 80 cases")
    if len({case.case_id for case in records}) != len(records):
        raise ValueError("scale-stress-v1 case_id values must be unique")
    if len({case.case_seed for case in records}) != len(records):
        raise ValueError("scale-stress-v1 case_seed values must be unique")
    if Counter(case.profile_id for case in records) != Counter(
        _SCALE_STRESS_V1_PROFILE_COUNTS
    ):
        raise ValueError("scale-stress-v1 profile counts do not match the design")
    if Counter(case.difficulty_class for case in records) != Counter(
        _SCALE_STRESS_V1_DIFFICULTY_COUNTS
    ):
        raise ValueError("scale-stress-v1 difficulty counts do not match the design")
    for case in records:
        if case.true_Gamma.shape != (case.true_m, case.true_n):
            raise ValueError(f"invalid Gamma shape for {case.case_id!r}")
        if len(case.true_support) != case.true_nnz:
            raise ValueError(f"invalid support size for {case.case_id!r}")
        if {row for row, _ in case.true_support} != set(range(case.true_m)):
            raise ValueError(f"support does not cover all rows for {case.case_id!r}")
        if {column for _, column in case.true_support} != set(range(case.true_n)):
            raise ValueError(f"support does not cover all columns for {case.case_id!r}")
        if np.count_nonzero(case.true_Gamma) != case.true_nnz:
            raise ValueError(f"invalid planted nnz for {case.case_id!r}")


def generate_double_vandermonde_scale_stress_v1_cases(
    global_seed: int = _SCALE_STRESS_V1_GLOBAL_SEED,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate the complete 80-run scale-stress-v1 manifest without solving."""

    if (
        isinstance(global_seed, bool)
        or not isinstance(global_seed, Integral)
        or global_seed < 0
    ):
        raise ValueError("global_seed must be a nonnegative integer")
    normalized_seed = int(global_seed)
    cases = [
        _generate_scale_stress_v1_case(normalized_seed, spec)
        for spec in _scale_stress_v1_specs()
    ]
    _validate_scale_stress_v1_manifest(cases)
    return cases


def _generate_stability_manifest(
    global_seed: int,
    degrees: Iterable[int],
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate stability-style cases for an explicit degree collection."""
    if (
        isinstance(global_seed, bool)
        or not isinstance(global_seed, Integral)
        or global_seed < 0
    ):
        raise ValueError("global_seed must be a nonnegative integer")
    normalized_seed = int(global_seed)
    return [
        _generate_stability_case(
            normalized_seed,
            degree,
            structure_class,
            replicate,
        )
        for degree in degrees
        for structure_class in _STRUCTURE_CLASSES
        for replicate in range(10)
    ]


def _structured_large_v1_specs() -> tuple[_StructuredLargeV1Spec, ...]:
    """Build the canonical, solver-free 1000-case v1 manifest description."""
    specs: list[_StructuredLargeV1Spec] = []

    # A: 6 degrees x 5 structures x 10 normal replicates = 300.
    for degree in range(3, 9):
        for structure_class in _STRUCTURE_CLASSES:
            for replicate in range(10):
                profile_index = replicate % len(_CASE_SPECS[structure_class])
                m, n, nnz = _CASE_SPECS[structure_class][profile_index]
                specs.append(
                    _StructuredLargeV1Spec(
                        "A", f"p{profile_index + 1:02d}", profile_index + 1,
                        degree, structure_class, "normal", replicate,
                        m, n, nnz, "cheap", 3, 3,
                    )
                )

    # B: 6 degrees x 5 structures x (4 closer + 4 imbalance) = 240.
    for degree in range(3, 9):
        for structure_class in _STRUCTURE_CLASSES:
            for replicate in range(8):
                difficulty_class = (
                    "closer_nodes" if replicate < 4 else "weight_imbalance"
                )
                profile_index = replicate % len(_CASE_SPECS[structure_class])
                m, n, nnz = _CASE_SPECS[structure_class][profile_index]
                specs.append(
                    _StructuredLargeV1Spec(
                        "B", f"p{profile_index + 1:02d}", profile_index + 1,
                        degree, structure_class, difficulty_class, replicate,
                        m, n, nnz, "cheap", 3, 3,
                    )
                )

    # C: 4 high degrees x 5 structures x frozen 4/3/3 layout = 200.
    for degree in (9, 10, 12, 15):
        for structure_class in _STRUCTURE_CLASSES:
            for replicate in range(10):
                difficulty_class = _stability_difficulty(replicate)
                profile_index = replicate % len(_CASE_SPECS[structure_class])
                m, n, nnz = _CASE_SPECS[structure_class][profile_index]
                specs.append(
                    _StructuredLargeV1Spec(
                        "C", f"p{profile_index + 1:02d}", profile_index + 1,
                        degree, structure_class, difficulty_class, replicate,
                        m, n, nnz, "medium", 3, 3,
                    )
                )

    higher_rank_profiles = (
        (3, 3, 5),
        (3, 4, 6),
        (4, 3, 6),
        (4, 4, 7),
    )
    # D: 3 degrees x 4 higher-rank profiles x 10 replicates = 120.
    for degree in (5, 8, 12):
        for profile_index, (m, n, nnz) in enumerate(
            higher_rank_profiles, start=1
        ):
            cost_class = "expensive" if (m, n) == (4, 4) else "medium"
            for replicate in range(10):
                specs.append(
                    _StructuredLargeV1Spec(
                        "D", f"p{profile_index:02d}", profile_index,
                        degree, "random_sparse", "normal", replicate,
                        m, n, nnz, cost_class, m, n,
                    )
                )

    large_grid_profiles = ((4, 5, 7), (5, 5, 8))
    # E: 4 degrees x 2 large-grid profiles x 5 replicates = 40.
    for degree in (5, 8, 12, 15):
        for profile_index, (m, n, nnz) in enumerate(
            large_grid_profiles, start=1
        ):
            for replicate in range(5):
                specs.append(
                    _StructuredLargeV1Spec(
                        "E", f"p{profile_index:02d}", profile_index,
                        degree, "random_sparse", "normal", replicate,
                        m, n, nnz, "expensive", m, n,
                    )
                )

    mixed_profiles = (
        ("F1", 1, 4, 4, "shared_b", "closer_nodes", "medium"),
        ("F2", 4, 1, 4, "shared_c", "closer_nodes", "medium"),
        ("F3", 4, 4, 4, "fully_distinct", "closer_nodes", "expensive"),
        ("F4", 3, 4, 6, "random_sparse", "closer_nodes", "expensive"),
        ("F5", 4, 3, 6, "random_sparse", "weight_imbalance", "expensive"),
    )
    # F: 2 degrees x 5 mixed profiles x 10 replicates = 100.
    for degree in (8, 12):
        for profile_index, profile in enumerate(mixed_profiles, start=1):
            profile_id, m, n, nnz, structure_class, difficulty, cost = profile
            for replicate in range(10):
                specs.append(
                    _StructuredLargeV1Spec(
                        "F", profile_id, profile_index, degree,
                        structure_class, difficulty, replicate,
                        m, n, nnz, cost, m, n,
                    )
                )

    return tuple(specs)


def _structured_large_v1_case_id(spec: _StructuredLargeV1Spec) -> str:
    """Return a stable identifier containing layer and profile metadata."""
    base = (
        f"dv_large_v1_{spec.layer}_d{spec.degree:02d}_"
        f"{spec.structure_class}_{spec.difficulty_class}"
    )
    if spec.layer in {"D", "E", "F"}:
        base += f"_m{spec.m:02d}_n{spec.n:02d}_k{spec.nnz:02d}"
    return f"{base}_{spec.profile_id}_r{spec.replicate:04d}"


def _generate_structured_large_v1_case(
    global_seed: int,
    spec: _StructuredLargeV1Spec,
) -> DoubleVandermondeBenchmarkCase:
    """Generate one v1 case solely from its seed and immutable spec."""
    rng = _make_structured_large_v1_rng(global_seed, spec)
    node_sampler = (
        _sample_closer_nodes
        if spec.difficulty_class == "closer_nodes"
        else _sample_separated_nodes
    )
    b = node_sampler(rng, spec.m)
    c = node_sampler(rng, spec.n)
    if spec.structure_class == "random_sparse" and (
        spec.m > 3 or spec.n > 3 or spec.nnz > 4
    ):
        support = _random_covering_support(
            rng, spec.m, spec.n, spec.nnz
        )
    else:
        support = _sample_support(
            rng,
            spec.structure_class,
            spec.m,
            spec.n,
            spec.nnz,
        )
    active_weights = (
        _sample_imbalanced_weights(rng, spec.nnz)
        if spec.difficulty_class == "weight_imbalance"
        else rng.choice(_WEIGHT_CHOICES, size=spec.nnz, replace=True)
    )

    Gamma = np.zeros((spec.m, spec.n), dtype=float)
    for (p, q), weight in zip(support, active_weights):
        Gamma[p, q] = float(weight)
    polynomial = generate_waring_polynomial(
        spec.degree,
        weights=[Gamma[p, q] for p, q in support],
        factors=[(1.0, b[p], c[q]) for p, q in support],
    )
    return DoubleVandermondeBenchmarkCase(
        case_id=_structured_large_v1_case_id(spec),
        structure_class=spec.structure_class,
        global_seed=global_seed,
        case_seed=_derive_structured_large_v1_case_seed(global_seed, spec),
        degree=spec.degree,
        true_m=spec.m,
        true_n=spec.n,
        true_nnz=spec.nnz,
        true_b=b,
        true_c=c,
        true_Gamma=Gamma,
        true_support=support,
        polynomial=polynomial,
        difficulty_class=spec.difficulty_class,
        replicate=spec.replicate,
        benchmark_layer=spec.layer,
        profile_id=spec.profile_id,
        cost_class=spec.cost_class,
        search_max_m=spec.search_max_m,
        search_max_n=spec.search_max_n,
    )


def validate_double_vandermonde_structured_large_v1_manifest(
    cases: Iterable[DoubleVandermondeBenchmarkCase],
) -> None:
    """Validate the exact approved v1 layout and its identifying metadata."""
    records = list(cases)
    if len(records) != 1000:
        raise ValueError("structured_large_v1 manifest must contain 1000 cases")
    if len({case.case_id for case in records}) != len(records):
        raise ValueError("structured_large_v1 case_id values must be unique")
    if len({case.case_seed for case in records}) != len(records):
        raise ValueError("structured_large_v1 case_seed values must be unique")
    if len({case.global_seed for case in records}) != 1:
        raise ValueError("structured_large_v1 cases must share one global_seed")

    expected_specs = {
        _structured_large_v1_case_id(spec): spec
        for spec in _structured_large_v1_specs()
    }
    if set(expected_specs) != {case.case_id for case in records}:
        raise ValueError("structured_large_v1 case_id manifest is incomplete")

    expected_layer_counts = {
        "A": 300, "B": 240, "C": 200,
        "D": 120, "E": 40, "F": 100,
    }
    actual_layer_counts = {
        layer: sum(case.benchmark_layer == layer for case in records)
        for layer in _STRUCTURED_LARGE_V1_LAYERS
    }
    if actual_layer_counts != expected_layer_counts:
        raise ValueError("structured_large_v1 layer distribution is invalid")

    actual_difficulties = {
        difficulty: sum(
            case.difficulty_class == difficulty for case in records
        )
        for difficulty in _STRUCTURED_LARGE_V1_DIFFICULTY_COUNTS
    }
    if actual_difficulties != _STRUCTURED_LARGE_V1_DIFFICULTY_COUNTS:
        raise ValueError("structured_large_v1 difficulty distribution is invalid")

    actual_degrees = {
        degree: sum(case.degree == degree for case in records)
        for degree in _STRUCTURED_LARGE_V1_DEGREE_COUNTS
    }
    if actual_degrees != _STRUCTURED_LARGE_V1_DEGREE_COUNTS:
        raise ValueError("structured_large_v1 degree distribution is invalid")

    for case in records:
        spec = expected_specs[case.case_id]
        actual_metadata = (
            case.benchmark_layer,
            case.profile_id,
            case.degree,
            case.structure_class,
            case.difficulty_class,
            case.replicate,
            case.true_m,
            case.true_n,
            case.true_nnz,
            case.cost_class,
            case.search_max_m,
            case.search_max_n,
        )
        expected_metadata = (
            spec.layer,
            spec.profile_id,
            spec.degree,
            spec.structure_class,
            spec.difficulty_class,
            spec.replicate,
            spec.m,
            spec.n,
            spec.nnz,
            spec.cost_class,
            spec.search_max_m,
            spec.search_max_n,
        )
        if actual_metadata != expected_metadata:
            raise ValueError(
                f"structured_large_v1 metadata mismatch for {case.case_id!r}"
            )
        if case.case_seed != _derive_structured_large_v1_case_seed(
            case.global_seed, spec
        ):
            raise ValueError(
                f"structured_large_v1 case_seed mismatch for {case.case_id!r}"
            )
        if case.cost_class not in _STRUCTURED_LARGE_V1_COST_CLASSES:
            raise ValueError(f"invalid cost_class for {case.case_id!r}")
        if (
            case.search_max_m is None
            or case.search_max_n is None
            or case.search_max_m < case.true_m
            or case.search_max_n < case.true_n
        ):
            raise ValueError(f"invalid search bounds for {case.case_id!r}")
        if case.true_Gamma.shape != (case.true_m, case.true_n):
            raise ValueError(f"invalid Gamma shape for {case.case_id!r}")
        if np.count_nonzero(case.true_Gamma) != case.true_nnz:
            raise ValueError(f"invalid planted nnz for {case.case_id!r}")
        if set(case.true_support) != {
            (p, q)
            for p in range(case.true_m)
            for q in range(case.true_n)
            if case.true_Gamma[p, q] != 0.0
        }:
            raise ValueError(f"invalid support for {case.case_id!r}")


def generate_double_vandermonde_structured_large_v1_cases(
    global_seed: int = 2040,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate the approved 1000-case structured large benchmark v1."""
    if (
        isinstance(global_seed, bool)
        or not isinstance(global_seed, Integral)
        or global_seed < 0
    ):
        raise ValueError("global_seed must be a nonnegative integer")
    normalized_seed = int(global_seed)
    cases = [
        _generate_structured_large_v1_case(normalized_seed, spec)
        for spec in _structured_large_v1_specs()
    ]
    validate_double_vandermonde_structured_large_v1_manifest(cases)
    return cases


def _structured_extension_v1_base_specs(
) -> tuple[_StructuredExtensionV1BaseSpec, ...]:
    """Build the canonical difficulty-free mixed5000-v1 S2 manifest."""
    profiles = (
        (
            "S2a", 201, "cheap", (10, 12, 15, 18, 20),
            (
                ("2x3-k4", 2, 3, 4, "random_sparse", 45),
                ("3x2-k4", 3, 2, 4, "random_sparse", 45),
                ("3x3-k3", 3, 3, 3, "fully_distinct", 45),
                ("3x3-k5", 3, 3, 5, "random_sparse", 45),
            ),
        ),
        (
            "S2b", 202, "medium", (6, 8, 12, 15, 20),
            (
                ("3x4-k6", 3, 4, 6, "random_sparse", 30),
                ("4x3-k6", 4, 3, 6, "random_sparse", 30),
                ("4x4-k7", 4, 4, 7, "random_sparse", 20),
            ),
        ),
        (
            "S2c", 203, "expensive", (8, 12, 15, 20, 24),
            (
                ("4x5-k7", 4, 5, 7, "random_sparse", 10),
                ("5x4-k7", 5, 4, 7, "random_sparse", 10),
                ("5x5-k8", 5, 5, 8, "random_sparse", 10),
            ),
        ),
        (
            "S2d", 204, "expensive", (8, 12, 15, 20, 24),
            (
                ("1x5-k5", 1, 5, 5, "shared_b", 4),
                ("5x1-k5", 5, 1, 5, "shared_c", 4),
                ("6x6-k10", 6, 6, 10, "random_sparse", 2),
            ),
        ),
    )
    specs: list[_StructuredExtensionV1BaseSpec] = []
    for layer, profile_code, cost_class, degrees, subprofiles in profiles:
        for degree in degrees:
            for subprofile_index, subprofile in enumerate(subprofiles, start=1):
                subprofile_id, m, n, nnz, structure_class, replicate_count = (
                    subprofile
                )
                subprofile_code = profile_code * 100 + subprofile_index
                for replicate in range(replicate_count):
                    specs.append(
                        _StructuredExtensionV1BaseSpec(
                            layer=layer,
                            profile_code=profile_code,
                            subprofile_id=subprofile_id,
                            subprofile_code=subprofile_code,
                            degree=degree,
                            structure_class=structure_class,
                            replicate=replicate,
                            m=m,
                            n=n,
                            nnz=nnz,
                            cost_class=cost_class,
                        )
                    )
    return tuple(specs)


def _structured_extension_v1_case_id(
    base: _StructuredExtensionV1BaseSpec,
    difficulty_class: str,
) -> str:
    """Return the stable mixed5000-v1 S2 identifier for one case."""
    return (
        f"dv5000_v1_S2_{base.layer}_d{base.degree:02d}_"
        f"m{base.m:02d}_n{base.n:02d}_k{base.nnz:02d}_"
        f"{difficulty_class}_sp{base.subprofile_code}_r{base.replicate:04d}"
    )


def _structured_extension_v1_allocation_identity(
    base: _StructuredExtensionV1BaseSpec,
) -> str:
    """Return the difficulty-independent identity used for S2 allocation."""
    return (
        f"dv5000_v1_S2_allocation_{base.layer}_d{base.degree:02d}_"
        f"m{base.m:02d}_n{base.n:02d}_k{base.nnz:02d}_"
        f"sp{base.subprofile_code}_r{base.replicate:04d}"
    )


def _stable_sha256_score(case_id: str, namespace: str) -> bytes:
    """Hash exactly ``case_id + namespace`` for deterministic ordering."""
    return hashlib.sha256((case_id + namespace).encode("utf-8")).digest()


def _structured_extension_v1_stratum_key(
    base: _StructuredExtensionV1BaseSpec,
) -> tuple[int, int, int]:
    """Return the frozen largest-remainder tie-break for an S2 stratum."""
    return (
        base.degree,
        base.profile_code,
        base.subprofile_code,
    )


def _capacity_constrained_largest_remainder(
    stratum_sizes: dict[tuple[int, int, int], int],
    capacities: dict[tuple[int, int, int], int],
    quota: int,
    *,
    tie_break: Callable[[tuple[int, int, int]], tuple[object, ...]],
) -> dict[tuple[int, int, int], int]:
    """Apportion one quota proportionally without exceeding capacities."""
    total_size = sum(stratum_sizes.values())
    if quota < 0 or quota > sum(capacities.values()) or total_size <= 0:
        raise ValueError("invalid capacity-constrained quota")

    allocation = {
        key: min(capacities[key], (size * quota) // total_size)
        for key, size in stratum_sizes.items()
    }
    remaining = quota - sum(allocation.values())
    while remaining:
        candidates = [
            key
            for key in stratum_sizes
            if allocation[key] < capacities[key]
        ]
        if not candidates:
            raise ValueError("largest-remainder allocation exhausted capacity")
        candidates.sort(
            key=lambda key: (
                -((stratum_sizes[key] * quota) % total_size),
                tie_break(key),
            )
        )
        progress = min(remaining, len(candidates))
        for key in candidates[:progress]:
            allocation[key] += 1
        remaining -= progress
    return allocation


def _assign_structured_extension_v1_difficulties(
    base_specs: Iterable[_StructuredExtensionV1BaseSpec],
) -> tuple[_StructuredExtensionV1Spec, ...]:
    """Apply the frozen capacity-constrained S2 difficulty apportionment."""
    records = tuple(base_specs)
    assigned: dict[_StructuredExtensionV1BaseSpec, str] = {}
    for layer in _STRUCTURED_EXTENSION_V1_LAYERS:
        layer_specs = tuple(spec for spec in records if spec.layer == layer)
        quotas = _STRUCTURED_EXTENSION_V1_DIFFICULTY_QUOTAS[layer]
        if sum(quotas.values()) != len(layer_specs):
            raise ValueError(f"S2 difficulty quotas do not fill {layer}")

        strata: dict[
            tuple[int, int, int], list[_StructuredExtensionV1BaseSpec]
        ] = {}
        for spec in layer_specs:
            strata.setdefault(
                _structured_extension_v1_stratum_key(spec), []
            ).append(spec)
        stratum_sizes = {key: len(specs) for key, specs in strata.items()}
        capacities = dict(stratum_sizes)
        allocations = {}
        for difficulty_class in _STRUCTURED_EXTENSION_V1_DIFFICULTIES:
            quota = quotas[difficulty_class]
            allocations[difficulty_class] = (
                _capacity_constrained_largest_remainder(
                    stratum_sizes,
                    capacities,
                    quota,
                    tie_break=lambda key: key,
                )
            )
            for key, count in allocations[difficulty_class].items():
                capacities[key] -= count

        for key, stratum_specs in strata.items():
            ordered = sorted(
                stratum_specs,
                key=lambda spec: _stable_sha256_score(
                    _structured_extension_v1_allocation_identity(spec),
                    _STRUCTURED_EXTENSION_V1_DIFFICULTY_NAMESPACE,
                ),
            )
            offset = 0
            for difficulty_class in _STRUCTURED_EXTENSION_V1_DIFFICULTIES:
                count = allocations[difficulty_class][key]
                for spec in ordered[offset:offset + count]:
                    assigned[spec] = difficulty_class
                offset += count
            if offset != len(ordered):
                raise ValueError(
                    f"S2 difficulty allocation left gaps in {layer} {key}"
                )

    return tuple(
        _StructuredExtensionV1Spec(base=spec, difficulty_class=assigned[spec])
        for spec in records
    )


def _structured_extension_v1_specs() -> tuple[_StructuredExtensionV1Spec, ...]:
    """Return the complete canonical 1500-case mixed5000-v1 S2 manifest."""
    return _assign_structured_extension_v1_difficulties(
        _structured_extension_v1_base_specs()
    )


def _structured_extension_v1_entropy(
    global_seed: int,
    spec: _StructuredExtensionV1Spec,
) -> tuple[int, ...]:
    """Return immutable entropy for exactly one S2 case."""
    base = spec.base
    return (
        global_seed,
        _STRUCTURED_EXTENSION_V1_FAMILY_CODE,
        _STRUCTURED_EXTENSION_V1_VERSION_CODE,
        _STRUCTURED_EXTENSION_V1_LAYER_CODE,
        base.profile_code,
        base.subprofile_code,
        base.degree,
        base.nnz,
        _STRUCTURED_EXTENSION_V1_DIFFICULTY_CODES[spec.difficulty_class],
        base.replicate,
    )


def _derive_structured_extension_v1_case_seed(
    global_seed: int,
    spec: _StructuredExtensionV1Spec,
) -> int:
    """Derive an order-independent 64-bit solver seed for one S2 case."""
    sequence = np.random.SeedSequence(
        _structured_extension_v1_entropy(global_seed, spec)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _generate_structured_extension_v1_case(
    global_seed: int,
    spec: _StructuredExtensionV1Spec,
) -> DoubleVandermondeBenchmarkCase:
    """Generate one S2 case using the existing structured-v1 numerical rules."""
    base = spec.base
    rng = np.random.default_rng(
        np.random.SeedSequence(
            _structured_extension_v1_entropy(global_seed, spec)
        )
    )
    node_sampler = (
        _sample_closer_nodes
        if spec.difficulty_class == "closer_nodes"
        else _sample_separated_nodes
    )
    b = node_sampler(rng, base.m)
    c = node_sampler(rng, base.n)
    if base.structure_class == "fully_distinct":
        support = _sample_support(
            rng, base.structure_class, base.m, base.n, base.nnz
        )
    elif base.structure_class in {"shared_b", "shared_c"}:
        support = _sample_support(
            rng, base.structure_class, base.m, base.n, base.nnz
        )
    else:
        support = _random_covering_support(
            rng, base.m, base.n, base.nnz
        )
    active_weights = (
        _sample_imbalanced_weights(rng, base.nnz)
        if spec.difficulty_class == "weight_imbalance"
        else rng.choice(_WEIGHT_CHOICES, size=base.nnz, replace=True)
    )

    Gamma = np.zeros((base.m, base.n), dtype=float)
    for (p, q), weight in zip(support, active_weights):
        Gamma[p, q] = float(weight)
    polynomial = generate_waring_polynomial(
        base.degree,
        weights=[Gamma[p, q] for p, q in support],
        factors=[(1.0, b[p], c[q]) for p, q in support],
    )
    return DoubleVandermondeBenchmarkCase(
        case_id=_structured_extension_v1_case_id(
            base, spec.difficulty_class
        ),
        structure_class=base.structure_class,
        global_seed=global_seed,
        case_seed=_derive_structured_extension_v1_case_seed(global_seed, spec),
        degree=base.degree,
        true_m=base.m,
        true_n=base.n,
        true_nnz=base.nnz,
        true_b=b,
        true_c=c,
        true_Gamma=Gamma,
        true_support=support,
        polynomial=polynomial,
        difficulty_class=spec.difficulty_class,
        replicate=base.replicate,
        benchmark_layer=base.layer,
        profile_id=base.subprofile_id,
        profile_code=base.profile_code,
        subprofile_code=base.subprofile_code,
        cost_class=base.cost_class,
        search_max_m=base.m,
        search_max_n=base.n,
    )


def validate_double_vandermonde_structured_extension_v1_manifest(
    cases: Iterable[DoubleVandermondeBenchmarkCase],
) -> None:
    """Validate the complete frozen mixed5000-v1 S2 manifest."""
    records = list(cases)
    if len(records) != 1500:
        raise ValueError("structured_extension_v1 must contain 1500 cases")
    if len({case.case_id for case in records}) != len(records):
        raise ValueError("structured_extension_v1 case_id values must be unique")
    if len({case.case_seed for case in records}) != len(records):
        raise ValueError("structured_extension_v1 case_seed values must be unique")
    if len({case.global_seed for case in records}) != 1:
        raise ValueError("structured_extension_v1 cases must share global_seed")

    expected_specs = {
        _structured_extension_v1_case_id(spec.base, spec.difficulty_class): spec
        for spec in _structured_extension_v1_specs()
    }
    if set(expected_specs) != {case.case_id for case in records}:
        raise ValueError("structured_extension_v1 case manifest is incomplete")

    for layer, quotas in _STRUCTURED_EXTENSION_V1_DIFFICULTY_QUOTAS.items():
        actual = {
            difficulty: sum(
                case.benchmark_layer == layer
                and case.difficulty_class == difficulty
                for case in records
            )
            for difficulty in _STRUCTURED_EXTENSION_V1_DIFFICULTIES
        }
        if actual != quotas:
            raise ValueError(f"invalid S2 difficulty distribution for {layer}")

    for case in records:
        spec = expected_specs[case.case_id]
        base = spec.base
        if (
            case.benchmark_layer,
            case.profile_id,
            case.profile_code,
            case.subprofile_code,
            case.degree,
            case.structure_class,
            case.difficulty_class,
            case.replicate,
            case.true_m,
            case.true_n,
            case.true_nnz,
            case.cost_class,
            case.search_max_m,
            case.search_max_n,
        ) != (
            base.layer,
            base.subprofile_id,
            base.profile_code,
            base.subprofile_code,
            base.degree,
            base.structure_class,
            spec.difficulty_class,
            base.replicate,
            base.m,
            base.n,
            base.nnz,
            base.cost_class,
            base.m,
            base.n,
        ):
            raise ValueError(f"S2 metadata mismatch for {case.case_id!r}")
        if case.case_seed != _derive_structured_extension_v1_case_seed(
            case.global_seed, spec
        ):
            raise ValueError(f"S2 case_seed mismatch for {case.case_id!r}")
        if case.true_Gamma.shape != (case.true_m, case.true_n):
            raise ValueError(f"invalid S2 Gamma shape for {case.case_id!r}")
        if np.count_nonzero(case.true_Gamma) != case.true_nnz:
            raise ValueError(f"invalid S2 planted nnz for {case.case_id!r}")
        if case.search_max_m != case.true_m or case.search_max_n != case.true_n:
            raise ValueError(f"invalid S2 search bounds for {case.case_id!r}")


def generate_double_vandermonde_structured_extension_v1_cases(
    global_seed: int = 2050,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate the complete 1500-case mixed5000-v1 S2 manifest."""
    if (
        isinstance(global_seed, bool)
        or not isinstance(global_seed, Integral)
        or global_seed < 0
    ):
        raise ValueError("global_seed must be a nonnegative integer")
    normalized_seed = int(global_seed)
    cases = [
        _generate_structured_extension_v1_case(normalized_seed, spec)
        for spec in _structured_extension_v1_specs()
    ]
    validate_double_vandermonde_structured_extension_v1_manifest(cases)
    return cases


def _structured_extension_v1_pilot_priority(
    case: DoubleVandermondeBenchmarkCase,
) -> tuple[object, ...]:
    """Return the frozen pilot60 case priority."""
    return (
        -case.degree,
        -(case.true_m * case.true_n),
        -case.true_nnz,
        case.profile_code,
        case.subprofile_code,
        _stable_sha256_score(
            case.case_id, _STRUCTURED_EXTENSION_V1_PILOT_NAMESPACE
        ),
    )


def select_double_vandermonde_structured_extension_v1_pilot_cases(
    cases: Iterable[DoubleVandermondeBenchmarkCase],
) -> list[DoubleVandermondeBenchmarkCase]:
    """Select the deterministic 60-case S2 pilot from a complete manifest."""
    records = list(cases)
    validate_double_vandermonde_structured_extension_v1_manifest(records)
    selected_ids: set[str] = set()
    for layer in _STRUCTURED_EXTENSION_V1_LAYERS:
        for difficulty in _STRUCTURED_EXTENSION_V1_DIFFICULTIES:
            quota = _STRUCTURED_EXTENSION_V1_PILOT_QUOTAS[layer][difficulty]
            eligible = [
                case
                for case in records
                if case.benchmark_layer == layer
                and case.difficulty_class == difficulty
            ]
            selected_ids.update(
                case.case_id
                for case in sorted(
                    eligible, key=_structured_extension_v1_pilot_priority
                )[:quota]
            )

    canonical_ids = [
        _structured_extension_v1_case_id(spec.base, spec.difficulty_class)
        for spec in _structured_extension_v1_specs()
    ]
    by_id = {case.case_id: case for case in records}
    selected = [by_id[case_id] for case_id in canonical_ids if case_id in selected_ids]
    if len(selected) != 60:
        raise ValueError("structured_extension_v1 pilot must contain 60 cases")
    return selected


def generate_double_vandermonde_structured_extension_v1_pilot_cases(
    global_seed: int = 2050,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate and select the deterministic 60-case mixed5000-v1 S2 pilot."""
    return select_double_vandermonde_structured_extension_v1_pilot_cases(
        generate_double_vandermonde_structured_extension_v1_cases(global_seed)
    )


def _general_extension_v1_specs() -> tuple[_GeneralExtensionV1Spec, ...]:
    """Return the complete canonical 700-case mixed5000-v1 G2 manifest."""

    profiles = (
        (
            "G2a",
            401,
            "high_rank_capacity_limited",
            (6, 8, 10, 12, 15),
            (5, 6, 7, 8),
            10,
            "expensive",
            "in_model_search_limited",
            True,
            "search_limited",
            "cap_4x4",
        ),
        (
            "G2b",
            402,
            "hard_rank4",
            (6, 8, 10, 12, 15),
            (4,),
            10,
            "expensive",
            "general_representable",
            True,
            "in_model",
            "fixed_4x4",
        ),
        (
            "G2c",
            403,
            "near_degenerate_forms",
            (8, 12, 15, 20, 24),
            (3, 4),
            15,
            "extreme",
            "general_representable_numerical_stress",
            True,
            "in_model",
            "fixed_rxr",
        ),
        (
            "G2d",
            404,
            "near_zero_x_coefficient",
            (8, 12, 15, 20, 24),
            (2, 3, 4),
            10,
            "extreme",
            "x_chart_numerical_stress",
            True,
            "in_model",
            "fixed_rxr",
        ),
        (
            "G2e",
            405,
            "single_x_chart_out_of_model",
            (5, 8, 12, 15, 20),
            (2, 3),
            10,
            "cheap",
            "single_x_chart_out_of_model",
            False,
            "out_of_model_record_only",
            "record_only",
        ),
        (
            "G2f",
            406,
            "searchable_rank5",
            (6, 8, 10, 12, 15),
            (5,),
            10,
            "extreme",
            "general_representable_extreme",
            True,
            "in_model",
            "fixed_5x5",
        ),
    )
    specs: list[_GeneralExtensionV1Spec] = []
    node_scale_names = tuple(_general_waring_large_v1._NODE_SCALE_VALUES)
    factor_distributions = _general_waring_large_v1._FACTOR_DISTRIBUTIONS
    for (
        profile_id,
        profile_code,
        difficulty_class,
        degrees,
        planted_counts,
        replicate_count,
        cost_class,
        model_class,
        solver_evaluable,
        denominator_class,
        search_policy,
    ) in profiles:
        for degree in degrees:
            for planted_term_count in planted_counts:
                for replicate in range(replicate_count):
                    uses_g1_affine_rules = profile_id != "G2d"
                    node_scale_class = (
                        node_scale_names[replicate % len(node_scale_names)]
                        if uses_g1_affine_rules
                        else None
                    )
                    factor_distribution_class = (
                        factor_distributions[
                            (replicate // len(node_scale_names))
                            % len(factor_distributions)
                        ]
                        if uses_g1_affine_rules
                        else None
                    )
                    if profile_id == "G2a":
                        search_max_m = search_max_n = 4
                    elif profile_id in {"G2b", "G2c", "G2d"}:
                        search_max_m = search_max_n = planted_term_count
                    elif profile_id == "G2e":
                        search_max_m = search_max_n = None
                    else:
                        search_max_m = search_max_n = 5
                    specs.append(
                        _GeneralExtensionV1Spec(
                            profile_id=profile_id,
                            profile_code=profile_code,
                            difficulty_class=difficulty_class,
                            degree=degree,
                            planted_term_count=planted_term_count,
                            replicate=replicate,
                            cost_class=cost_class,
                            model_class=model_class,
                            solver_evaluable=solver_evaluable,
                            evaluation_denominator_class=denominator_class,
                            search_policy=search_policy,
                            search_max_m=search_max_m,
                            search_max_n=search_max_n,
                            node_scale_class=node_scale_class,
                            factor_distribution_class=factor_distribution_class,
                        )
                    )
    return tuple(specs)


def _general_extension_v1_entropy(
    global_seed: int,
    spec: _GeneralExtensionV1Spec,
) -> tuple[int, ...]:
    """Return the frozen traversal-independent entropy for one G2 case."""

    return (
        global_seed,
        _GENERAL_EXTENSION_V1_FAMILY_CODE,
        _GENERAL_EXTENSION_V1_VERSION_CODE,
        _GENERAL_EXTENSION_V1_LAYER_CODE,
        spec.profile_code,
        spec.degree,
        spec.planted_term_count,
        spec.replicate,
    )


def _derive_general_extension_v1_case_seed(
    global_seed: int,
    spec: _GeneralExtensionV1Spec,
) -> int:
    """Derive the stable 64-bit seed for one G2 case."""

    sequence = np.random.SeedSequence(
        _general_extension_v1_entropy(global_seed, spec)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _general_extension_v1_case_id(spec: _GeneralExtensionV1Spec) -> str:
    """Return the frozen parseable identifier for one G2 case."""

    prefix = (
        f"dv5000_v1_G2_{spec.difficulty_class}_d{spec.degree:02d}_"
        f"r{spec.planted_term_count:02d}_"
    )
    if spec.profile_id == "G2a":
        suffix = "cap04x04"
    elif spec.profile_id == "G2b":
        suffix = "grid04x04"
    elif spec.profile_id in {"G2c", "G2d"}:
        suffix = (
            f"grid{spec.planted_term_count:02d}x"
            f"{spec.planted_term_count:02d}"
        )
    elif spec.profile_id == "G2e":
        suffix = "record_only"
    else:
        suffix = "grid05x05"
    return f"{prefix}{suffix}_i{spec.replicate:04d}"


def _append_general_extension_v1_normal_factor(
    rng: np.random.Generator,
    spec: _GeneralExtensionV1Spec,
    factors: list[np.ndarray],
    affine: list[tuple[float, float]],
) -> None:
    """Append one factor through the frozen G1 normal-factor helper."""

    if spec.node_scale_class is None or spec.factor_distribution_class is None:
        raise ValueError("G1 normal-factor metadata is required")
    direction, coordinates = _general_waring_large_v1._sample_normal_factor(
        rng, factors, affine, spec
    )
    factors.append(direction)
    affine.append(coordinates)


def _sample_general_extension_v1_close_partner(
    rng: np.random.Generator,
    base_affine: tuple[float, float],
    existing: list[np.ndarray],
    affine_existing: list[tuple[float, float]],
) -> tuple[np.ndarray, tuple[float, float]]:
    """Sample the G2c term-1 partner with its frozen tighter separation."""

    for _ in range(_general_waring_large_v1._MAX_FACTOR_ATTEMPTS):
        angle = rng.uniform(0.0, 2.0 * np.pi)
        separation = rng.uniform(1e-3, 1e-2)
        beta = base_affine[0] + separation * np.cos(angle)
        gamma = base_affine[1] + separation * np.sin(angle)
        direction = _general_waring_large_v1._canonical_direction(beta, gamma)
        if direction[0] < _general_waring_large_v1._MIN_ABS_A:
            continue
        if not _general_waring_large_v1._coordinates_are_distinct(
            beta, gamma, affine_existing
        ):
            continue
        if any(
            _general_waring_large_v1._projective_distance(direction, old)
            < _general_waring_large_v1._NORMAL_PROJECTIVE_SEPARATION
            for old in existing[1:]
        ):
            continue
        return direction, (float(beta), float(gamma))
    raise RuntimeError("could not sample the frozen G2c close factor pair")


def _sample_general_extension_v1_near_zero_factors(
    rng: np.random.Generator,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample G2d factors with nonzero x coefficients in the frozen range."""

    factors: list[np.ndarray] = []
    affine: list[tuple[float, float]] = []
    for _ in range(count):
        for _ in range(_general_waring_large_v1._MAX_FACTOR_ATTEMPTS):
            magnitude = 10.0 ** rng.uniform(-4.0, -2.0)
            a_value = magnitude * float(rng.choice((-1.0, 1.0)))
            theta = rng.uniform(0.0, 2.0 * np.pi)
            yz_scale = np.sqrt(1.0 - a_value**2)
            direction = np.asarray(
                (
                    a_value,
                    yz_scale * np.cos(theta),
                    yz_scale * np.sin(theta),
                ),
                dtype=float,
            )
            beta = float(direction[1] / direction[0])
            gamma = float(direction[2] / direction[0])
            if not _general_waring_large_v1._coordinates_are_distinct(
                beta, gamma, affine
            ):
                continue
            if any(
                _general_waring_large_v1._projective_distance(direction, old)
                < _general_waring_large_v1._NORMAL_PROJECTIVE_SEPARATION
                for old in factors
            ):
                continue
            factors.append(direction)
            affine.append((beta, gamma))
            break
        else:
            raise RuntimeError("could not sample a separated G2d factor")
    affine_array = np.asarray(affine, dtype=float)
    return (
        np.asarray(factors, dtype=float),
        affine_array[:, 0],
        affine_array[:, 1],
    )


def _sample_general_extension_v1_record_only_factors(
    rng: np.random.Generator,
    spec: _GeneralExtensionV1Spec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Sample G2e factors with exactly one zero x coefficient."""

    count = spec.planted_term_count
    zero_term_index = spec.replicate % count
    by_term: list[np.ndarray | None] = [None] * count
    affine_by_term: list[tuple[float, float] | None] = [None] * count
    accepted: list[np.ndarray] = []
    finite_affine: list[tuple[float, float]] = []
    for term_index in range(count):
        if term_index == zero_term_index:
            for _ in range(_general_waring_large_v1._MAX_FACTOR_ATTEMPTS):
                theta = rng.uniform(0.0, 2.0 * np.pi)
                direction = np.asarray(
                    (0.0, np.cos(theta), np.sin(theta)), dtype=float
                )
                if all(
                    _general_waring_large_v1._projective_distance(
                        direction, old
                    )
                    >= _general_waring_large_v1._NORMAL_PROJECTIVE_SEPARATION
                    for old in accepted
                ):
                    break
            else:
                raise RuntimeError("could not sample the G2e zero-x factor")
            coordinates = None
        else:
            direction, coordinates = (
                _general_waring_large_v1._sample_normal_factor(
                    rng, accepted, finite_affine, spec
                )
            )
            finite_affine.append(coordinates)
        accepted.append(direction)
        by_term[term_index] = direction
        affine_by_term[term_index] = coordinates

    factors = np.asarray(by_term, dtype=float)
    beta_values = np.asarray(
        [np.nan if item is None else item[0] for item in affine_by_term],
        dtype=float,
    )
    gamma_values = np.asarray(
        [np.nan if item is None else item[1] for item in affine_by_term],
        dtype=float,
    )
    return factors, beta_values, gamma_values, zero_term_index


def _sample_general_extension_v1_parameters(
    rng: np.random.Generator,
    spec: _GeneralExtensionV1Spec,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float | None,
    int | None,
]:
    """Sample factors and weights for one frozen G2 profile."""

    close_pair_separation = None
    zero_term_index = None
    if spec.profile_id == "G2d":
        factors, beta_values, gamma_values = (
            _sample_general_extension_v1_near_zero_factors(
                rng, spec.planted_term_count
            )
        )
    elif spec.profile_id == "G2e":
        factors, beta_values, gamma_values, zero_term_index = (
            _sample_general_extension_v1_record_only_factors(rng, spec)
        )
    else:
        accepted: list[np.ndarray] = []
        affine: list[tuple[float, float]] = []
        _append_general_extension_v1_normal_factor(
            rng, spec, accepted, affine
        )
        if spec.profile_id == "G2b":
            direction, coordinates = (
                _general_waring_large_v1._sample_close_partner(
                    rng, affine[0], accepted, affine
                )
            )
            accepted.append(direction)
            affine.append(coordinates)
        elif spec.profile_id == "G2c":
            direction, coordinates = (
                _sample_general_extension_v1_close_partner(
                    rng, affine[0], accepted, affine
                )
            )
            accepted.append(direction)
            affine.append(coordinates)
        while len(accepted) < spec.planted_term_count:
            _append_general_extension_v1_normal_factor(
                rng, spec, accepted, affine
            )
        factors = np.asarray(accepted, dtype=float)
        affine_array = np.asarray(affine, dtype=float)
        beta_values = affine_array[:, 0]
        gamma_values = affine_array[:, 1]
        if spec.profile_id in {"G2b", "G2c"}:
            close_pair_separation = float(
                np.linalg.norm(affine_array[1] - affine_array[0])
            )

    weight_spec = replace(
        spec,
        difficulty_class=(
            "weight_imbalance" if spec.profile_id == "G2b" else "normal"
        ),
    )
    lambda_values = _general_waring_large_v1._sample_weights(rng, weight_spec)
    return (
        factors,
        beta_values,
        gamma_values,
        lambda_values,
        close_pair_separation,
        zero_term_index,
    )


def _generate_general_extension_v1_case(
    global_seed: int,
    spec: _GeneralExtensionV1Spec,
) -> GeneralExtensionV1Case:
    """Generate one G2 case solely from its immutable identity."""

    entropy = _general_extension_v1_entropy(global_seed, spec)
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    (
        factors,
        beta_values,
        gamma_values,
        lambda_values,
        close_pair_separation,
        zero_term_index,
    ) = _sample_general_extension_v1_parameters(rng, spec)
    a_values = factors[:, 0].copy()
    b_values = factors[:, 1].copy()
    c_values = factors[:, 2].copy()
    affine_weight_values = lambda_values * np.power(a_values, spec.degree)
    finite_affine = np.concatenate(
        (
            beta_values[np.isfinite(beta_values)],
            gamma_values[np.isfinite(gamma_values)],
        )
    )
    affine_node_scale = (
        float(np.max(np.abs(finite_affine)))
        if len(finite_affine) == 2 * spec.planted_term_count
        else None
    )
    weight_imbalance_ratio = (
        float((10.0, 30.0, 100.0)[spec.replicate % 3])
        if spec.profile_id == "G2b"
        else None
    )
    polynomial = generate_waring_polynomial(
        spec.degree, lambda_values, factors
    )
    return GeneralExtensionV1Case(
        case_id=_general_extension_v1_case_id(spec),
        benchmark_family=_GENERAL_EXTENSION_V1_FAMILY,
        benchmark_version=_GENERAL_EXTENSION_V1_VERSION_CODE,
        benchmark_layer=_GENERAL_EXTENSION_V1_LAYER,
        profile_id=spec.profile_id,
        profile_code=spec.profile_code,
        difficulty_class=spec.difficulty_class,
        cost_class=spec.cost_class,
        model_class=spec.model_class,
        solver_evaluable=spec.solver_evaluable,
        evaluation_denominator_class=spec.evaluation_denominator_class,
        search_policy=spec.search_policy,
        global_seed=global_seed,
        case_seed=_derive_general_extension_v1_case_seed(global_seed, spec),
        replicate=spec.replicate,
        degree=spec.degree,
        planted_term_count=spec.planted_term_count,
        node_scale_class=spec.node_scale_class,
        factor_distribution_class=spec.factor_distribution_class,
        a_values=a_values,
        b_values=b_values,
        c_values=c_values,
        lambda_values=lambda_values,
        beta_values=beta_values,
        gamma_values=gamma_values,
        affine_weight_values=affine_weight_values,
        factor_min_projective_separation=(
            _general_waring_large_v1._minimum_projective_separation(factors)
        ),
        affine_node_scale=affine_node_scale,
        weight_dynamic_range=float(
            np.max(np.abs(lambda_values)) / np.min(np.abs(lambda_values))
        ),
        weight_imbalance_ratio=weight_imbalance_ratio,
        close_pair_affine_separation=close_pair_separation,
        zero_term_index=zero_term_index,
        search_max_m=spec.search_max_m,
        search_max_n=spec.search_max_n,
        chart_compatible=bool(np.all(a_values != 0.0)),
        exact_planted_decomposition=True,
        search_envelope_contains_planted_representation=(
            spec.profile_id not in {"G2a", "G2e"}
        ),
        polynomial=polynomial,
    )


def validate_double_vandermonde_general_extension_v1_manifest(
    cases: Iterable[GeneralExtensionV1Case],
) -> None:
    """Validate the frozen 700-case mixed5000-v1 G2 manifest."""

    records = list(cases)
    if len(records) != 700:
        raise ValueError("general_extension_v1 must contain 700 cases")
    if len({case.case_id for case in records}) != len(records):
        raise ValueError("general_extension_v1 case_id values must be unique")
    if len({case.case_seed for case in records}) != len(records):
        raise ValueError("general_extension_v1 case_seed values must be unique")
    if len({case.global_seed for case in records}) != 1:
        raise ValueError("general_extension_v1 cases must share global_seed")
    if Counter(case.profile_id for case in records) != Counter(
        _GENERAL_EXTENSION_V1_PROFILE_COUNTS
    ):
        raise ValueError("general_extension_v1 profile allocation is incorrect")
    if Counter(case.degree for case in records) != Counter(
        _GENERAL_EXTENSION_V1_DEGREE_COUNTS
    ):
        raise ValueError("general_extension_v1 degree allocation is incorrect")
    if Counter(case.planted_term_count for case in records) != Counter(
        _GENERAL_EXTENSION_V1_R_COUNTS
    ):
        raise ValueError("general_extension_v1 planted-count allocation is incorrect")

    expected_specs = {
        _general_extension_v1_case_id(spec): spec
        for spec in _general_extension_v1_specs()
    }
    if set(expected_specs) != {case.case_id for case in records}:
        raise ValueError("general_extension_v1 case manifest is incomplete")

    for case in records:
        spec = expected_specs[case.case_id]
        if (
            case.benchmark_family,
            case.benchmark_version,
            case.benchmark_layer,
            case.profile_id,
            case.profile_code,
            case.difficulty_class,
            case.cost_class,
            case.model_class,
            case.solver_evaluable,
            case.evaluation_denominator_class,
            case.search_policy,
            case.degree,
            case.planted_term_count,
            case.replicate,
            case.search_max_m,
            case.search_max_n,
        ) != (
            _GENERAL_EXTENSION_V1_FAMILY,
            _GENERAL_EXTENSION_V1_VERSION_CODE,
            _GENERAL_EXTENSION_V1_LAYER,
            spec.profile_id,
            spec.profile_code,
            spec.difficulty_class,
            spec.cost_class,
            spec.model_class,
            spec.solver_evaluable,
            spec.evaluation_denominator_class,
            spec.search_policy,
            spec.degree,
            spec.planted_term_count,
            spec.replicate,
            spec.search_max_m,
            spec.search_max_n,
        ):
            raise ValueError(f"G2 metadata mismatch for {case.case_id!r}")
        if case.case_seed != _derive_general_extension_v1_case_seed(
            case.global_seed, spec
        ):
            raise ValueError(f"G2 case_seed mismatch for {case.case_id!r}")
        if not case.exact_planted_decomposition:
            raise ValueError(f"G2 planted decomposition drift for {case.case_id!r}")
        expected_chart_compatible = spec.profile_id != "G2e"
        if case.chart_compatible != expected_chart_compatible:
            raise ValueError(f"G2 chart metadata mismatch for {case.case_id!r}")
        expected_search_contains = spec.profile_id not in {"G2a", "G2e"}
        if (
            case.search_envelope_contains_planted_representation
            != expected_search_contains
        ):
            raise ValueError(f"G2 search metadata mismatch for {case.case_id!r}")

        count = case.planted_term_count
        arrays = (
            case.a_values,
            case.b_values,
            case.c_values,
            case.lambda_values,
            case.beta_values,
            case.gamma_values,
            case.affine_weight_values,
        )
        if any(np.asarray(values).shape != (count,) for values in arrays):
            raise ValueError(f"G2 parameter shape mismatch for {case.case_id!r}")
        factors = np.column_stack(
            (case.a_values, case.b_values, case.c_values)
        )
        np.testing.assert_allclose(
            np.linalg.norm(factors, axis=1), 1.0, rtol=1e-12, atol=1e-12
        )
        direct = generate_waring_polynomial(
            case.degree, case.lambda_values, factors
        )
        np.testing.assert_allclose(
            direct.normalized_vector(),
            case.polynomial.normalized_vector(),
            rtol=1e-11,
            atol=1e-11,
        )

        zero_indices = np.flatnonzero(case.a_values == 0.0)
        if case.profile_id == "G2e":
            expected_zero = case.replicate % count
            if zero_indices.tolist() != [expected_zero]:
                raise ValueError(f"invalid G2e zero-x term for {case.case_id!r}")
            if case.zero_term_index != expected_zero:
                raise ValueError(f"invalid G2e zero-term metadata for {case.case_id!r}")
            if case.solver_evaluable or case.search_policy != "record_only":
                raise ValueError(f"G2e must be record-only for {case.case_id!r}")
            if not (
                np.isnan(case.beta_values[expected_zero])
                and np.isnan(case.gamma_values[expected_zero])
            ):
                raise ValueError(f"G2e affine coordinates must be undefined")
        else:
            if len(zero_indices):
                raise ValueError(f"unexpected zero-x term for {case.case_id!r}")
            np.testing.assert_allclose(
                case.beta_values, case.b_values / case.a_values
            )
            np.testing.assert_allclose(
                case.gamma_values, case.c_values / case.a_values
            )

        if case.profile_id == "G2d" and not np.all(
            (np.abs(case.a_values) >= 1e-4)
            & (np.abs(case.a_values) <= 1e-2)
        ):
            raise ValueError(f"invalid G2d x coefficients for {case.case_id!r}")
        if case.profile_id == "G2b":
            expected_ratio = (10.0, 30.0, 100.0)[case.replicate % 3]
            actual_ratio = np.max(np.abs(case.lambda_values)) / np.min(
                np.abs(case.lambda_values)
            )
            if not np.isclose(actual_ratio, expected_ratio):
                raise ValueError(f"invalid G2b weight ratio for {case.case_id!r}")
        if case.profile_id in {"G2b", "G2c"}:
            lower, upper = (
                (0.01, 0.08) if case.profile_id == "G2b" else (1e-3, 1e-2)
            )
            separation = case.close_pair_affine_separation
            if separation is None or not lower <= separation <= upper:
                raise ValueError(f"invalid G2 close pair for {case.case_id!r}")


def generate_double_vandermonde_general_extension_v1_cases(
    global_seed: int = 2050,
) -> list[GeneralExtensionV1Case]:
    """Generate the complete deterministic 700-case mixed5000-v1 G2 layer."""

    if (
        isinstance(global_seed, bool)
        or not isinstance(global_seed, Integral)
        or global_seed < 0
    ):
        raise ValueError("global_seed must be a nonnegative integer")
    normalized_seed = int(global_seed)
    cases = [
        _generate_general_extension_v1_case(normalized_seed, spec)
        for spec in _general_extension_v1_specs()
    ]
    validate_double_vandermonde_general_extension_v1_manifest(cases)
    return cases


def select_double_vandermonde_general_extension_v1_pilot_cases(
    cases: Iterable[GeneralExtensionV1Case],
) -> list[GeneralExtensionV1Case]:
    """Select the frozen G2 pilot40 independently of input manifest order."""

    records = list(cases)
    validate_double_vandermonde_general_extension_v1_manifest(records)
    by_cell: dict[tuple[str, int, int], list[GeneralExtensionV1Case]] = {}
    for case in records:
        key = (case.profile_id, case.degree, case.planted_term_count)
        by_cell.setdefault(key, []).append(case)

    selected_ids: set[str] = set()
    for profile_id, degree, planted_term_count in (
        _GENERAL_EXTENSION_V1_PILOT_CELLS
    ):
        cell = (profile_id, degree, planted_term_count)
        eligible = by_cell[cell]
        if profile_id == "G2b":
            remainder = _GENERAL_EXTENSION_V1_G2B_PILOT_REMAINDERS[
                (degree, planted_term_count)
            ]
            eligible = [
                case for case in eligible if case.replicate % 3 == remainder
            ]
        elif profile_id == "G2e":
            zero_index = _GENERAL_EXTENSION_V1_G2E_PILOT_ZERO_INDICES[
                (degree, planted_term_count)
            ]
            eligible = [
                case
                for case in eligible
                if case.replicate % planted_term_count == zero_index
            ]
        if not eligible:
            raise ValueError(f"G2 pilot cell has no eligible case: {cell!r}")
        selected = min(
            eligible,
            key=lambda case: (
                _stable_sha256_score(
                    case.case_id, _GENERAL_EXTENSION_V1_PILOT_NAMESPACE
                ),
                case.case_id,
            ),
        )
        selected_ids.add(selected.case_id)

    canonical_ids = [
        _general_extension_v1_case_id(spec)
        for spec in _general_extension_v1_specs()
    ]
    by_id = {case.case_id: case for case in records}
    selected_cases = [
        by_id[case_id] for case_id in canonical_ids if case_id in selected_ids
    ]
    if len(selected_cases) != 40 or len(selected_ids) != 40:
        raise ValueError("general_extension_v1 pilot must contain 40 cases")
    return selected_cases


def generate_double_vandermonde_general_extension_v1_pilot_cases(
    global_seed: int = 2050,
) -> list[GeneralExtensionV1Case]:
    """Generate and select the deterministic 40-case mixed5000-v1 G2 pilot."""

    return select_double_vandermonde_general_extension_v1_pilot_cases(
        generate_double_vandermonde_general_extension_v1_cases(global_seed)
    )


def generate_general_waring_pilot_benchmark_cases(
    global_seed: int = 2060,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Adapt the general-Waring pilot to the shared benchmark runner.

    The polynomial remains the one generated directly from independent
    homogeneous factors.  ``true_*`` fields describe only the explicit
    diagonal matching-grid representation used for optional diagnostics;
    ``planted_term_count`` is not asserted to be the mathematical true rank.
    """
    general_cases = generate_general_waring_pilot_cases(global_seed)
    benchmark_cases: list[DoubleVandermondeBenchmarkCase] = []
    for case in general_cases:
        count = case.planted_term_count
        matching_gamma = np.diag(case.affine_weight_values)
        benchmark_cases.append(
            DoubleVandermondeBenchmarkCase(
                case_id=case.case_id,
                structure_class="general_waring",
                global_seed=int(global_seed),
                case_seed=case.case_seed,
                degree=case.degree,
                true_m=count,
                true_n=count,
                true_nnz=count,
                true_b=case.beta_values.copy(),
                true_c=case.gamma_values.copy(),
                true_Gamma=matching_gamma,
                true_support=tuple((index, index) for index in range(count)),
                polynomial=case.polynomial,
                difficulty_class=case.difficulty_class,
                search_max_m=case.search_max_m,
                search_max_n=case.search_max_n,
                planted_term_count=count,
                chart_compatible=case.chart_compatible,
            )
        )
    return benchmark_cases


def _adapt_general_waring_large_v1_benchmark_cases(
    general_cases: Iterable[GeneralWaringLargeV1Case],
) -> list[DoubleVandermondeBenchmarkCase]:
    """Adapt mixed5000-v1 G1 cases to the shared benchmark runner."""
    benchmark_cases = []
    for case in general_cases:
        if not isinstance(case, GeneralWaringLargeV1Case):
            raise TypeError("G1 generator returned an invalid case")
        count = case.planted_term_count
        benchmark_cases.append(
            DoubleVandermondeBenchmarkCase(
                case_id=case.case_id,
                structure_class="general_waring",
                global_seed=case.global_seed,
                case_seed=case.case_seed,
                degree=case.degree,
                true_m=count,
                true_n=count,
                true_nnz=count,
                true_b=case.beta_values.copy(),
                true_c=case.gamma_values.copy(),
                true_Gamma=np.diag(case.affine_weight_values),
                true_support=tuple((index, index) for index in range(count)),
                polynomial=case.polynomial,
                difficulty_class=case.difficulty_class,
                replicate=case.replicate,
                benchmark_layer=case.benchmark_layer,
                profile_id=case.profile_id,
                cost_class=case.cost_class,
                search_max_m=case.search_max_m,
                search_max_n=case.search_max_n,
                planted_term_count=count,
                chart_compatible=case.chart_compatible,
            )
        )
    return benchmark_cases


def generate_general_waring_large_v1_benchmark_cases(
    global_seed: int = 2050,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Adapt the complete 1500-case mixed5000-v1 G1 manifest."""
    return _adapt_general_waring_large_v1_benchmark_cases(
        generate_general_waring_large_v1_cases(global_seed)
    )


def generate_general_waring_large_v1_pilot_benchmark_cases(
    global_seed: int = 2050,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Adapt the deterministic mixed5000-v1 G1 pilot to the shared runner."""
    return _adapt_general_waring_large_v1_benchmark_cases(
        select_general_waring_large_v1_pilot_cases(
            generate_general_waring_large_v1_cases(global_seed)
        )
    )


def generate_double_vandermonde_stress_cases(
    global_seed: int = 2028,
) -> list[DoubleVandermondeBenchmarkCase]:
    """Generate six cases reserved for runtime and stability stress tests."""
    if (
        isinstance(global_seed, bool)
        or not isinstance(global_seed, Integral)
        or global_seed < 0
    ):
        raise ValueError("global_seed must be a nonnegative integer")
    normalized_seed = int(global_seed)
    return [
        _generate_stress_case(normalized_seed, degree, replicate)
        for degree in (5, 6)
        for replicate in range(len(_STRESS_CASE_SPECS))
    ]


def benchmark_double_vandermonde_case(
    case: DoubleVandermondeBenchmarkCase,
    *,
    max_m: int = 3,
    max_n: int = 3,
    n_starts: int = 8,
    init_scale: float = 1.0,
    residual_tol: float = 1e-8,
    catalecticant_guided_pruning: bool = False,
    adaptive_multistart: bool = False,
    optimizer_gtol: float = 1e-8,
    fixed_grid: bool = False,
) -> DoubleVandermondeBenchmarkResult:
    """Run one auto-grid or explicitly fixed-grid case and isolate failures.

    Wall-clock timing covers only the solver call.  Any solver exception is
    converted into a failed benchmark result so a future batch runner can
    continue with later cases.  When Catalecticant-guided pruning is requested,
    the lower bound computed before timing is passed into the grid search.
    """
    if not isinstance(case, DoubleVandermondeBenchmarkCase):
        raise TypeError("case must be a DoubleVandermondeBenchmarkCase")
    if not isinstance(fixed_grid, bool):
        raise TypeError("fixed_grid must be a boolean")

    diagnostic_rank_lower_bound = _safe_catalecticant_rank_lower_bound(
        case.polynomial
    )
    is_noisy_non_exact_case = (
        case.evaluation_denominator_class == "noisy_non_exact_boundary"
    )
    solver_rank_lower_bound = (
        None
        if is_noisy_non_exact_case
        else diagnostic_rank_lower_bound
    )
    started = time.perf_counter()
    try:
        solver_kwargs = {
            "n_starts": n_starts,
            "seed": case.case_seed,
            "init_scale": init_scale,
            "residual_tol": residual_tol,
            "optimizer_gtol": optimizer_gtol,
        }
        if catalecticant_guided_pruning or adaptive_multistart:
            solver_kwargs["rank_lower_bound"] = solver_rank_lower_bound
        if catalecticant_guided_pruning and not fixed_grid:
            solver_kwargs.update(
                catalecticant_guided_pruning=True,
            )
        if adaptive_multistart:
            solver_kwargs["adaptive_multistart"] = True
        if fixed_grid:
            fixed_result = solve_double_vandermonde_polynomial_auto_init(
                case.polynomial,
                m=max_m,
                n=max_n,
                **solver_kwargs,
            )
            solver_result = DoubleVandermondeMNSearchResult(
                **vars(fixed_result),
                selected_m=max_m,
                selected_n=max_n,
                grid_history=[
                    {
                        "m": max_m,
                        "n": max_n,
                        "success": fixed_result.success,
                        "evaluated": True,
                        "selected": True,
                    }
                ],
            )
        else:
            solver_result = solve_double_vandermonde_auto_mn(
                case.polynomial,
                max_m=max_m,
                max_n=max_n,
                **solver_kwargs,
            )
    except Exception as error:
        runtime_seconds = time.perf_counter() - started
        failure_reason = f"{type(error).__name__}: {error}"
        return DoubleVandermondeBenchmarkResult(
            case_id=case.case_id,
            structure_class=case.structure_class,
            degree=case.degree,
            true_m=case.true_m,
            true_n=case.true_n,
            true_nnz=case.true_nnz,
            selected_m=None,
            selected_n=None,
            recovered_nnz=None,
            success=False,
            moment_residual=None,
            polynomial_residual=None,
            runtime_seconds=runtime_seconds,
            successful_grid_count=0,
            support_recovery_evaluable=False,
            support_recovered=None,
            node_match_error=None,
            weight_match_error=None,
            message=(
                "The fixed-grid solver raised an exception."
                if fixed_grid
                else "The auto-mn solver raised an exception."
            ),
            failure_reason=failure_reason,
            difficulty_class=case.difficulty_class,
            replicate=case.replicate,
            rank_lower_bound=diagnostic_rank_lower_bound,
            scale_class=case.scale_class,
            benchmark_layer=case.benchmark_layer,
            profile_id=case.profile_id,
            cost_class=case.cost_class,
            search_max_m=case.search_max_m,
            search_max_n=case.search_max_n,
            planted_term_count=case.planted_term_count,
            chart_compatible=case.chart_compatible,
            noise_multiplier=case.noise_multiplier,
            target_noise_norm=case.target_noise_norm,
            coefficient_noise_norm=case.coefficient_noise_norm,
            clean_reference_available=case.clean_reference_available,
            exact_planted_decomposition=case.exact_planted_decomposition,
            diagnostic_rank_lower_bound=diagnostic_rank_lower_bound,
        )

    runtime_seconds = time.perf_counter() - started
    successful_grid_count = sum(
        bool(record.get("success", False))
        for record in solver_result.grid_history
    )
    success = bool(solver_result.success)
    support_metrics = _evaluate_support_recovery(case, solver_result)
    support_recovery_evaluable = (
        False if is_noisy_non_exact_case else support_metrics.evaluable
    )
    rank_gap, certified_optimal = _rank_gap_metrics(
        diagnostic_rank_lower_bound,
        solver_success=success,
        recovered_nnz=solver_result.nnz,
    )
    return DoubleVandermondeBenchmarkResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        true_m=case.true_m,
        true_n=case.true_n,
        true_nnz=case.true_nnz,
        selected_m=solver_result.selected_m,
        selected_n=solver_result.selected_n,
        recovered_nnz=solver_result.nnz,
        success=success,
        moment_residual=solver_result.residual_norm,
        polynomial_residual=solver_result.polynomial_residual,
        runtime_seconds=runtime_seconds,
        successful_grid_count=successful_grid_count,
        support_recovery_evaluable=support_recovery_evaluable,
        support_recovered=(
            None if is_noisy_non_exact_case else support_metrics.recovered
        ),
        node_match_error=(
            None if is_noisy_non_exact_case else support_metrics.node_error
        ),
        weight_match_error=(
            None if is_noisy_non_exact_case else support_metrics.weight_error
        ),
        message=solver_result.message,
        failure_reason=None if success else solver_result.message,
        difficulty_class=case.difficulty_class,
        replicate=case.replicate,
        rank_lower_bound=diagnostic_rank_lower_bound,
        rank_gap=rank_gap,
        certified_optimal=certified_optimal,
        scale_class=case.scale_class,
        benchmark_layer=case.benchmark_layer,
        profile_id=case.profile_id,
        cost_class=case.cost_class,
        search_max_m=case.search_max_m,
        search_max_n=case.search_max_n,
        planted_term_count=case.planted_term_count,
        chart_compatible=case.chart_compatible,
        noise_multiplier=case.noise_multiplier,
        target_noise_norm=case.target_noise_norm,
        coefficient_noise_norm=case.coefficient_noise_norm,
        clean_reference_available=case.clean_reference_available,
        exact_planted_decomposition=case.exact_planted_decomposition,
        diagnostic_rank_lower_bound=diagnostic_rank_lower_bound,
        selected_grid_matches_matching_grid=(
            solver_result.selected_m == case.planted_term_count
            and solver_result.selected_n == case.planted_term_count
            if case.planted_term_count is not None
            else None
        ),
    )


def _validate_retry_initialization_prefix(
    *,
    max_m: int,
    max_n: int,
    initial_n_starts: int,
    retry_n_starts: int,
    seed: int,
    init_scale: float,
) -> None:
    """Verify that retry manifests extend every stage-one grid manifest."""
    for m in range(1, max_m + 1):
        for n in range(1, max_n + 1):
            initial = generate_initial_bc(
                m,
                n,
                n_starts=initial_n_starts,
                seed=seed,
                scale=init_scale,
            )
            retry = generate_initial_bc(
                m,
                n,
                n_starts=retry_n_starts,
                seed=seed,
                scale=init_scale,
            )
            for index, ((initial_b, initial_c), (retry_b, retry_c)) in enumerate(
                zip(initial, retry[:initial_n_starts], strict=True)
            ):
                if not (
                    np.array_equal(initial_b, retry_b)
                    and np.array_equal(initial_c, retry_c)
                ):
                    raise RuntimeError(
                        "Retry initialization prefix differs from stage one "
                        f"for grid ({m}, {n}) at index {index}."
                    )


def benchmark_general_waring_case_with_retry(
    case: DoubleVandermondeBenchmarkCase,
    *,
    max_m: int,
    max_n: int,
    n_starts: int = 8,
    retry_n_starts: int | None = None,
    init_scale: float = 1.0,
    residual_tol: float = 1e-8,
    catalecticant_guided_pruning: bool = False,
    adaptive_multistart: bool = False,
    optimizer_gtol: float = 1e-8,
) -> DoubleVandermondeBenchmarkResult:
    """Run one general-Waring case with an optional failure-only retry."""
    if retry_n_starts is not None and retry_n_starts <= n_starts:
        raise ValueError("retry_n_starts must be greater than n_starts")

    common_kwargs = {
        "max_m": max_m,
        "max_n": max_n,
        "init_scale": init_scale,
        "residual_tol": residual_tol,
        "catalecticant_guided_pruning": catalecticant_guided_pruning,
        "adaptive_multistart": adaptive_multistart,
        "optimizer_gtol": optimizer_gtol,
    }
    first = benchmark_double_vandermonde_case(
        case,
        n_starts=n_starts,
        **common_kwargs,
    )
    first_runtime = first.runtime_seconds
    if retry_n_starts is None or first.success:
        return replace(
            first,
            initial_n_starts=n_starts,
            retry_n_starts=retry_n_starts,
            first_stage_success=first.success,
            retry_executed=False,
            final_success=first.success,
            first_stage_runtime_seconds=first_runtime,
            retry_runtime_seconds=None,
        )

    _validate_retry_initialization_prefix(
        max_m=max_m,
        max_n=max_n,
        initial_n_starts=n_starts,
        retry_n_starts=retry_n_starts,
        seed=case.case_seed,
        init_scale=init_scale,
    )
    retry = benchmark_double_vandermonde_case(
        case,
        n_starts=retry_n_starts,
        **common_kwargs,
    )
    return replace(
        retry,
        runtime_seconds=first_runtime + retry.runtime_seconds,
        initial_n_starts=n_starts,
        retry_n_starts=retry_n_starts,
        first_stage_success=False,
        retry_executed=True,
        final_success=retry.success,
        first_stage_runtime_seconds=first_runtime,
        retry_runtime_seconds=retry.runtime_seconds,
    )


def run_general_waring_pilot_benchmark(
    cases: Iterable[DoubleVandermondeBenchmarkCase],
    *,
    max_m: int = 4,
    max_n: int = 4,
    n_starts: int = 8,
    retry_n_starts: int | None = None,
    init_scale: float = 1.0,
    residual_tol: float = 1e-8,
    catalecticant_guided_pruning: bool = False,
    adaptive_multistart: bool = False,
    optimizer_gtol: float = 1e-8,
    progress_callback: Callable[
        [
            int,
            int,
            DoubleVandermondeBenchmarkCase,
            DoubleVandermondeBenchmarkResult,
        ],
        None,
    ]
    | None = None,
) -> list[DoubleVandermondeBenchmarkResult]:
    """Run general-Waring cases with isolated optional staged retries."""
    manifest = list(cases)
    results = []
    for index, case in enumerate(manifest, start=1):
        started = time.perf_counter()
        try:
            result = benchmark_general_waring_case_with_retry(
                case,
                max_m=max_m,
                max_n=max_n,
                n_starts=n_starts,
                retry_n_starts=retry_n_starts,
                init_scale=init_scale,
                residual_tol=residual_tol,
                catalecticant_guided_pruning=catalecticant_guided_pruning,
                adaptive_multistart=adaptive_multistart,
                optimizer_gtol=optimizer_gtol,
            )
        except Exception as error:
            result = _batch_failure_result(
                case,
                error,
                time.perf_counter() - started,
            )
            result.initial_n_starts = n_starts
            result.retry_n_starts = retry_n_starts
            result.first_stage_success = False
            result.final_success = False
        results.append(result)
        if progress_callback is not None:
            progress_callback(index, len(manifest), case, result)
    return results


def _batch_failure_result(
    case: DoubleVandermondeBenchmarkCase,
    error: Exception,
    runtime_seconds: float,
) -> DoubleVandermondeBenchmarkResult:
    """Convert an unexpected single-case runner error into a batch record."""
    failure_reason = f"{type(error).__name__}: {error}"
    return DoubleVandermondeBenchmarkResult(
        case_id=case.case_id,
        structure_class=case.structure_class,
        degree=case.degree,
        true_m=case.true_m,
        true_n=case.true_n,
        true_nnz=case.true_nnz,
        selected_m=None,
        selected_n=None,
        recovered_nnz=None,
        success=False,
        moment_residual=None,
        polynomial_residual=None,
        runtime_seconds=runtime_seconds,
        successful_grid_count=0,
        support_recovery_evaluable=False,
        support_recovered=None,
        node_match_error=None,
        weight_match_error=None,
        message="The single-case benchmark runner raised an exception.",
        failure_reason=failure_reason,
        difficulty_class=case.difficulty_class,
        replicate=case.replicate,
        scale_class=case.scale_class,
        benchmark_layer=case.benchmark_layer,
        profile_id=case.profile_id,
        cost_class=case.cost_class,
        search_max_m=case.search_max_m,
        search_max_n=case.search_max_n,
        planted_term_count=case.planted_term_count,
        chart_compatible=case.chart_compatible,
    )


def run_double_vandermonde_correctness_benchmark(
    cases: Iterable[DoubleVandermondeBenchmarkCase],
    *,
    max_m: int = 3,
    max_n: int = 3,
    n_starts: int = 8,
    init_scale: float = 1.0,
    residual_tol: float = 1e-8,
    catalecticant_guided_pruning: bool = False,
    adaptive_multistart: bool = False,
    optimizer_gtol: float = 1e-8,
    progress_callback: Callable[
        [
            int,
            int,
            DoubleVandermondeBenchmarkCase,
            DoubleVandermondeBenchmarkResult,
        ],
        None,
    ]
    | None = None,
) -> list[DoubleVandermondeBenchmarkResult]:
    """Run an in-memory correctness manifest without cross-case failure.

    Cases are returned in input order.  The single-case runner already
    isolates solver exceptions; this batch layer additionally catches an
    unexpected error in that runner so later manifest entries still run.
    """
    manifest = list(cases)
    results: list[DoubleVandermondeBenchmarkResult] = []
    for index, case in enumerate(manifest, start=1):
        started = time.perf_counter()
        try:
            benchmark_kwargs = {}
            if catalecticant_guided_pruning:
                benchmark_kwargs["catalecticant_guided_pruning"] = True
            if adaptive_multistart:
                benchmark_kwargs["adaptive_multistart"] = True
            result = benchmark_double_vandermonde_case(
                case,
                max_m=max_m,
                max_n=max_n,
                n_starts=n_starts,
                init_scale=init_scale,
                residual_tol=residual_tol,
                optimizer_gtol=optimizer_gtol,
                **benchmark_kwargs,
            )
        except Exception as error:
            result = _batch_failure_result(
                case,
                error,
                time.perf_counter() - started,
            )
        results.append(result)
        if progress_callback is not None:
            progress_callback(index, len(manifest), case, result)
    return results


def run_double_vandermonde_stability_benchmark(
    cases: Iterable[DoubleVandermondeBenchmarkCase],
    *,
    max_m: int = 3,
    max_n: int = 3,
    n_starts: int = 8,
    init_scale: float = 1.0,
    residual_tol: float = 1e-8,
    catalecticant_guided_pruning: bool = False,
    adaptive_multistart: bool = False,
    optimizer_gtol: float = 1e-8,
    progress_callback: Callable[
        [
            int,
            int,
            DoubleVandermondeBenchmarkCase,
            DoubleVandermondeBenchmarkResult,
        ],
        None,
    ]
    | None = None,
) -> list[DoubleVandermondeBenchmarkResult]:
    """Run stability cases through the existing isolated batch runner."""
    benchmark_kwargs = {}
    if catalecticant_guided_pruning:
        benchmark_kwargs["catalecticant_guided_pruning"] = True
    if adaptive_multistart:
        benchmark_kwargs["adaptive_multistart"] = True
    return run_double_vandermonde_correctness_benchmark(
        cases,
        max_m=max_m,
        max_n=max_n,
        n_starts=n_starts,
        init_scale=init_scale,
        residual_tol=residual_tol,
        optimizer_gtol=optimizer_gtol,
        progress_callback=progress_callback,
        **benchmark_kwargs,
    )


def run_double_vandermonde_high_degree_benchmark(
    cases: Iterable[DoubleVandermondeBenchmarkCase],
    *,
    max_m: int = 3,
    max_n: int = 3,
    n_starts: int = 8,
    init_scale: float = 1.0,
    residual_tol: float = 1e-8,
    catalecticant_guided_pruning: bool = False,
    adaptive_multistart: bool = False,
    optimizer_gtol: float = 1e-8,
    progress_callback: Callable[
        [
            int,
            int,
            DoubleVandermondeBenchmarkCase,
            DoubleVandermondeBenchmarkResult,
        ],
        None,
    ]
    | None = None,
) -> list[DoubleVandermondeBenchmarkResult]:
    """Run high-degree cases through the existing isolated batch runner."""
    benchmark_kwargs = {}
    if catalecticant_guided_pruning:
        benchmark_kwargs["catalecticant_guided_pruning"] = True
    if adaptive_multistart:
        benchmark_kwargs["adaptive_multistart"] = True
    return run_double_vandermonde_stability_benchmark(
        cases,
        max_m=max_m,
        max_n=max_n,
        n_starts=n_starts,
        init_scale=init_scale,
        residual_tol=residual_tol,
        optimizer_gtol=optimizer_gtol,
        progress_callback=progress_callback,
        **benchmark_kwargs,
    )


def run_double_vandermonde_scale_benchmark(
    cases: Iterable[DoubleVandermondeBenchmarkCase],
    *,
    max_m: int = 5,
    max_n: int = 5,
    n_starts: int = 8,
    init_scale: float = 1.0,
    residual_tol: float = 1e-8,
    catalecticant_guided_pruning: bool = False,
    adaptive_multistart: bool = False,
    optimizer_gtol: float = 1e-8,
    progress_callback: Callable[
        [
            int,
            int,
            DoubleVandermondeBenchmarkCase,
            DoubleVandermondeBenchmarkResult,
        ],
        None,
    ]
    | None = None,
) -> list[DoubleVandermondeBenchmarkResult]:
    """Run scale cases through the existing isolated batch runner."""
    benchmark_kwargs = {}
    if catalecticant_guided_pruning:
        benchmark_kwargs["catalecticant_guided_pruning"] = True
    if adaptive_multistart:
        benchmark_kwargs["adaptive_multistart"] = True
    return run_double_vandermonde_stability_benchmark(
        cases,
        max_m=max_m,
        max_n=max_n,
        n_starts=n_starts,
        init_scale=init_scale,
        residual_tol=residual_tol,
        optimizer_gtol=optimizer_gtol,
        progress_callback=progress_callback,
        **benchmark_kwargs,
    )


def _rate(numerator: int, denominator: int) -> float | None:
    """Return a rate, leaving an empty statistical population undefined."""
    return numerator / denominator if denominator else None


def _finite_metric_values(
    results: list[DoubleVandermondeBenchmarkResult],
    attribute: str,
) -> list[float]:
    """Collect finite numeric values for one optional result attribute."""
    values: list[float] = []
    for result in results:
        value = getattr(result, attribute)
        if value is not None and np.isfinite(value):
            values.append(float(value))
    return values


def _rank_gap_summary(
    records: list[DoubleVandermondeBenchmarkResult],
) -> dict[str, int | float | None]:
    """Summarize Catalecticant lower bounds and successful-solver gaps."""
    lower_bound_evaluable = [
        result for result in records if result.rank_lower_bound is not None
    ]
    gaps = [
        int(result.rank_gap)
        for result in records
        if result.rank_gap is not None
    ]
    gap_zero_count = sum(gap == 0 for gap in gaps)
    return {
        "rank_lower_bound_evaluable_count": len(lower_bound_evaluable),
        "rank_gap_evaluable_count": len(gaps),
        "certified_optimal_count": gap_zero_count,
        "certified_optimal_rate": _rate(gap_zero_count, len(gaps)),
        "rank_gap_zero_count": gap_zero_count,
        "rank_gap_zero_rate": _rate(gap_zero_count, len(gaps)),
        "rank_gap_one_count": sum(gap == 1 for gap in gaps),
        "rank_gap_two_plus_count": sum(gap >= 2 for gap in gaps),
        "median_rank_gap": float(np.median(gaps)) if gaps else None,
        "max_rank_gap": max(gaps) if gaps else None,
    }


def summarize_double_vandermonde_correctness_benchmark(
    results: Iterable[DoubleVandermondeBenchmarkResult],
) -> dict[str, object]:
    """Summarize correctness, structure recovery, residuals, and runtime."""
    records = list(results)
    total = len(records)
    success_count = sum(result.success for result in records)

    by_structure_class: dict[str, dict[str, int | float | None]] = {}
    for structure_class in sorted({result.structure_class for result in records}):
        class_records = [
            result
            for result in records
            if result.structure_class == structure_class
        ]
        class_success_count = sum(result.success for result in class_records)
        by_structure_class[structure_class] = {
            "total": len(class_records),
            "success_count": class_success_count,
            "success_rate": _rate(class_success_count, len(class_records)),
        }

    selected_grid_match_count = sum(
        result.selected_m == result.true_m and result.selected_n == result.true_n
        for result in records
    )
    recovered_nnz_match_count = sum(
        result.recovered_nnz == result.true_nnz
        for result in records
    )
    support_evaluable = [
        result for result in records if result.support_recovery_evaluable
    ]
    support_recovery_success_count = sum(
        result.support_recovered is True for result in support_evaluable
    )

    moment_residuals = _finite_metric_values(records, "moment_residual")
    polynomial_residuals = _finite_metric_values(records, "polynomial_residual")
    runtimes = _finite_metric_values(records, "runtime_seconds")

    summary = {
        "total": total,
        "success_count": success_count,
        "success_rate": _rate(success_count, total),
        "by_structure_class": by_structure_class,
        "selected_grid_match_count": selected_grid_match_count,
        "selected_grid_match_rate": _rate(selected_grid_match_count, total),
        "recovered_nnz_match_count": recovered_nnz_match_count,
        "recovered_nnz_match_rate": _rate(recovered_nnz_match_count, total),
        "support_recovery_evaluable_count": len(support_evaluable),
        "support_recovery_success_count": support_recovery_success_count,
        "support_recovery_success_rate": _rate(
            support_recovery_success_count, len(support_evaluable)
        ),
        "median_moment_residual": (
            float(np.median(moment_residuals)) if moment_residuals else None
        ),
        "max_moment_residual": max(moment_residuals) if moment_residuals else None,
        "median_polynomial_residual": (
            float(np.median(polynomial_residuals))
            if polynomial_residuals
            else None
        ),
        "max_polynomial_residual": (
            max(polynomial_residuals) if polynomial_residuals else None
        ),
        "total_runtime_seconds": sum(runtimes),
        "median_runtime_seconds": (
            float(np.median(runtimes)) if runtimes else None
        ),
    }
    summary.update(_rank_gap_summary(records))
    summary["by_degree"] = {
        degree: _rank_gap_summary(
            [result for result in records if result.degree == degree]
        )
        for degree in sorted({result.degree for result in records})
    }
    return summary


def _summarize_general_waring_group(
    records: list[DoubleVandermondeBenchmarkResult],
) -> dict[str, object]:
    """Summarize one population without treating planted terms as rank."""
    total = len(records)
    success_count = sum(result.success for result in records)
    certified_optimal_count = sum(result.certified_optimal for result in records)
    selected_grid_matching_count = sum(
        result.selected_grid_matches_matching_grid is True for result in records
    )
    moment_residuals = _finite_metric_values(records, "moment_residual")
    polynomial_residuals = _finite_metric_values(records, "polynomial_residual")
    runtimes = _finite_metric_values(records, "runtime_seconds")
    recovered_pairs = [
        (int(result.recovered_nnz), int(result.planted_term_count))
        for result in records
        if result.recovered_nnz is not None
        and result.planted_term_count is not None
    ]
    summary: dict[str, object] = {
        "total": total,
        "success_count": success_count,
        "success_rate": _rate(success_count, total),
        "certified_optimal_count": certified_optimal_count,
        "certified_optimal_rate": _rate(certified_optimal_count, total),
        "selected_grid_matching_count": selected_grid_matching_count,
        "selected_grid_matching_rate": _rate(
            selected_grid_matching_count, total
        ),
        "recovered_nnz_vs_planted_term_count": {
            "evaluable_count": len(recovered_pairs),
            "recovered_lt_planted": sum(
                recovered < planted for recovered, planted in recovered_pairs
            ),
            "recovered_eq_planted": sum(
                recovered == planted for recovered, planted in recovered_pairs
            ),
            "recovered_gt_planted": sum(
                recovered > planted for recovered, planted in recovered_pairs
            ),
        },
        "median_moment_residual": (
            float(np.median(moment_residuals)) if moment_residuals else None
        ),
        "max_moment_residual": (
            max(moment_residuals) if moment_residuals else None
        ),
        "median_polynomial_residual": (
            float(np.median(polynomial_residuals))
            if polynomial_residuals
            else None
        ),
        "max_polynomial_residual": (
            max(polynomial_residuals) if polynomial_residuals else None
        ),
        "total_runtime_seconds": sum(runtimes),
        "median_runtime_seconds": (
            float(np.median(runtimes)) if runtimes else None
        ),
        "max_runtime_seconds": max(runtimes) if runtimes else None,
    }
    rank_gap_summary = _rank_gap_summary(records)
    rank_gap_summary["certified_optimal_rate_among_rank_gap_evaluable"] = (
        rank_gap_summary.pop("certified_optimal_rate")
    )
    rank_gap_summary.pop("certified_optimal_count")
    summary.update(rank_gap_summary)
    return summary


def summarize_general_waring_pilot_benchmark(
    results: Iterable[DoubleVandermondeBenchmarkResult],
) -> dict[str, object]:
    """Summarize the 30-case general-Waring pilot and its subgroups."""
    records = list(results)

    def grouped(attribute: str) -> dict[object, dict[str, object]]:
        keys = sorted({getattr(result, attribute) for result in records})
        return {
            key: _summarize_general_waring_group(
                [result for result in records if getattr(result, attribute) == key]
            )
            for key in keys
        }

    overall = _summarize_general_waring_group(records)
    stage1_success_count = sum(
        (
            result.first_stage_success
            if result.first_stage_success is not None
            else result.success
        )
        is True
        for result in records
    )
    retry_records = [result for result in records if result.retry_executed]
    return {
        "total_cases": len(records),
        **overall,
        "stage1_success_count": stage1_success_count,
        "retry_case_count": len(retry_records),
        "retry_success_count": sum(result.success for result in retry_records),
        "final_success_count": sum(result.success for result in records),
        "by_degree": grouped("degree"),
        "by_planted_term_count": grouped("planted_term_count"),
        "by_difficulty": grouped("difficulty_class"),
    }


def summarize_double_vandermonde_stress_benchmark(
    results: Iterable[DoubleVandermondeBenchmarkResult],
) -> dict[str, object]:
    """Summarize stress runs using only success, residual, and runtime data."""
    records = list(results)
    total = len(records)
    success_count = sum(result.success for result in records)
    moment_residuals = _finite_metric_values(records, "moment_residual")
    polynomial_residuals = _finite_metric_values(records, "polynomial_residual")
    runtimes = _finite_metric_values(records, "runtime_seconds")
    summary = {
        "total": total,
        "success_count": success_count,
        "success_rate": _rate(success_count, total),
        "median_moment_residual": (
            float(np.median(moment_residuals)) if moment_residuals else None
        ),
        "max_moment_residual": max(moment_residuals) if moment_residuals else None,
        "median_polynomial_residual": (
            float(np.median(polynomial_residuals))
            if polynomial_residuals
            else None
        ),
        "max_polynomial_residual": (
            max(polynomial_residuals) if polynomial_residuals else None
        ),
        "total_runtime_seconds": sum(runtimes),
        "median_runtime_seconds": (
            float(np.median(runtimes)) if runtimes else None
        ),
        "max_runtime_seconds": max(runtimes) if runtimes else None,
    }
    summary.update(_rank_gap_summary(records))
    return summary


def _summarize_stability_group(
    records: list[DoubleVandermondeBenchmarkResult],
) -> dict[str, int | float | None]:
    """Compute the frozen stability metrics for one result population."""
    total = len(records)
    success_count = sum(result.success for result in records)
    selected_grid_match_count = sum(
        result.selected_m == result.true_m and result.selected_n == result.true_n
        for result in records
    )
    recovered_nnz_match_count = sum(
        result.recovered_nnz == result.true_nnz for result in records
    )
    support_evaluable = [
        result for result in records if result.support_recovery_evaluable
    ]
    support_success_count = sum(
        result.support_recovered is True for result in support_evaluable
    )
    moment_residuals = _finite_metric_values(records, "moment_residual")
    polynomial_residuals = _finite_metric_values(records, "polynomial_residual")
    runtimes = _finite_metric_values(records, "runtime_seconds")
    summary = {
        "total": total,
        "success_count": success_count,
        "success_rate": _rate(success_count, total),
        "selected_grid_match_count": selected_grid_match_count,
        "selected_grid_match_rate": _rate(selected_grid_match_count, total),
        "recovered_nnz_match_count": recovered_nnz_match_count,
        "recovered_nnz_match_rate": _rate(recovered_nnz_match_count, total),
        "support_recovery_evaluable_count": len(support_evaluable),
        "support_recovery_success_count": support_success_count,
        "support_recovery_success_rate": _rate(
            support_success_count, len(support_evaluable)
        ),
        "median_moment_residual": (
            float(np.median(moment_residuals)) if moment_residuals else None
        ),
        "max_moment_residual": max(moment_residuals) if moment_residuals else None,
        "median_polynomial_residual": (
            float(np.median(polynomial_residuals))
            if polynomial_residuals
            else None
        ),
        "max_polynomial_residual": (
            max(polynomial_residuals) if polynomial_residuals else None
        ),
        "median_runtime_seconds": (
            float(np.median(runtimes)) if runtimes else None
        ),
        "total_runtime_seconds": sum(runtimes),
    }
    summary.update(_rank_gap_summary(records))
    return summary


def summarize_double_vandermonde_stability_benchmark(
    results: Iterable[DoubleVandermondeBenchmarkResult],
) -> dict[str, object]:
    """Summarize stability outcomes overall and by all manifest dimensions."""
    records = list(results)

    def grouped(attribute: str) -> dict[object, dict[str, int | float | None]]:
        keys = sorted({getattr(result, attribute) for result in records})
        return {
            key: _summarize_stability_group(
                [result for result in records if getattr(result, attribute) == key]
            )
            for key in keys
        }

    return {
        "overall": _summarize_stability_group(records),
        "by_degree": grouped("degree"),
        "by_structure_class": grouped("structure_class"),
        "by_difficulty_class": grouped("difficulty_class"),
    }


def summarize_double_vandermonde_high_degree_benchmark(
    results: Iterable[DoubleVandermondeBenchmarkResult],
) -> dict[str, object]:
    """Summarize high-degree outcomes with the grouped stability metrics."""
    return summarize_double_vandermonde_stability_benchmark(results)


def summarize_double_vandermonde_scale_benchmark(
    results: Iterable[DoubleVandermondeBenchmarkResult],
) -> dict[str, object]:
    """Summarize scale outcomes overall, by degree, scale, and true grid."""
    records = list(results)

    def grouped(attribute: str) -> dict[object, dict[str, int | float | None]]:
        keys = sorted({getattr(result, attribute) for result in records})
        return {
            key: _summarize_stability_group(
                [result for result in records if getattr(result, attribute) == key]
            )
            for key in keys
        }

    true_grids = sorted({(result.true_m, result.true_n) for result in records})
    return {
        "overall": _summarize_stability_group(records),
        "by_degree": grouped("degree"),
        "by_scale_class": grouped("scale_class"),
        "by_true_grid": {
            f"{m}x{n}": _summarize_stability_group(
                [
                    result
                    for result in records
                    if (result.true_m, result.true_n) == (m, n)
                ]
            )
            for m, n in true_grids
        },
    }


__all__ = [
    "DoubleVandermondeBenchmarkCase",
    "DoubleVandermondeBenchmarkResult",
    "GeneralExtensionV1Case",
    "benchmark_double_vandermonde_case",
    "benchmark_general_waring_case_with_retry",
    "generate_general_waring_pilot_benchmark_cases",
    "generate_general_waring_large_v1_benchmark_cases",
    "generate_general_waring_large_v1_pilot_benchmark_cases",
    "generate_double_vandermonde_comparison_cases",
    "generate_double_vandermonde_correctness_cases",
    "generate_double_vandermonde_general_extension_v1_cases",
    "generate_double_vandermonde_general_extension_v1_pilot_cases",
    "generate_double_vandermonde_high_degree_cases",
    "generate_double_vandermonde_scale_cases",
    "generate_double_vandermonde_structured_extension_v1_cases",
    "generate_double_vandermonde_structured_extension_v1_pilot_cases",
    "generate_double_vandermonde_structured_large_v1_cases",
    "generate_double_vandermonde_stress_cases",
    "generate_double_vandermonde_stability_cases",
    "run_double_vandermonde_correctness_benchmark",
    "run_double_vandermonde_high_degree_benchmark",
    "run_double_vandermonde_scale_benchmark",
    "run_double_vandermonde_stability_benchmark",
    "run_general_waring_pilot_benchmark",
    "select_double_vandermonde_general_extension_v1_pilot_cases",
    "select_double_vandermonde_structured_extension_v1_pilot_cases",
    "summarize_double_vandermonde_correctness_benchmark",
    "summarize_general_waring_pilot_benchmark",
    "summarize_double_vandermonde_high_degree_benchmark",
    "summarize_double_vandermonde_scale_benchmark",
    "summarize_double_vandermonde_stability_benchmark",
    "summarize_double_vandermonde_stress_benchmark",
    "validate_double_vandermonde_structured_large_v1_manifest",
    "validate_double_vandermonde_structured_extension_v1_manifest",
    "validate_double_vandermonde_general_extension_v1_manifest",
]

_NUMERICAL_BOUNDARY_V1_FAMILY = "mixed5000_v1"
_NUMERICAL_BOUNDARY_V1_FAMILY_CODE = 5000
_NUMERICAL_BOUNDARY_V1_VERSION_CODE = 1
_NUMERICAL_BOUNDARY_V1_LAYER = "G3"
_NUMERICAL_BOUNDARY_V1_LAYER_CODE = 5
_NUMERICAL_BOUNDARY_V1_PROFILE_ORDER = (
    "G3a",
    "G3b",
    "G3c",
    "G3d",
    "G3e",
    "G3f",
)
_NUMERICAL_BOUNDARY_V1_DEGREES = (8, 12, 15, 20, 24)
_NUMERICAL_BOUNDARY_V1_REPLICATES_PER_CELL = 10
_NUMERICAL_BOUNDARY_V1_PROFILE_COUNTS = {
    profile_id: 50 for profile_id in _NUMERICAL_BOUNDARY_V1_PROFILE_ORDER
}
_NUMERICAL_BOUNDARY_V1_DEGREE_COUNTS = {
    degree: 60 for degree in _NUMERICAL_BOUNDARY_V1_DEGREES
}
_NUMERICAL_BOUNDARY_V1_R_COUNTS = {3: 150, 4: 100, 5: 50}
_NUMERICAL_BOUNDARY_V1_PILOT_NAMESPACE = (
    "mixed5000_v1_G3_pilot20_seed2050"
)
_NUMERICAL_BOUNDARY_V1_PILOT_QUOTAS = {
    "G3a": 4,
    "G3b": 4,
    "G3c": 3,
    "G3d": 3,
    "G3e": 3,
    "G3f": 3,
}
_NUMERICAL_BOUNDARY_V1_PILOT_CELLS = (
    ("G3a", 8, None),
    ("G3a", 15, None),
    ("G3a", 20, None),
    ("G3a", 24, None),
    ("G3b", 8, None),
    ("G3b", 15, None),
    ("G3b", 20, None),
    ("G3b", 24, None),
    ("G3c", 8, (0, 3)),
    ("G3c", 20, (4, 6)),
    ("G3c", 24, (7, 9)),
    ("G3d", 8, (0, 3)),
    ("G3d", 20, (4, 6)),
    ("G3d", 24, (7, 9)),
    ("G3e", 12, (0, 3)),
    ("G3e", 20, (4, 6)),
    ("G3e", 24, (7, 9)),
    ("G3f", 12, (0, 3)),
    ("G3f", 20, (4, 6)),
    ("G3f", 24, (7, 9)),
)
_NUMERICAL_BOUNDARY_V1_RESIDUAL_TOL = 1e-8
_NUMERICAL_BOUNDARY_V1_SEARCH_POLICY = "bounded_auto_mn"
_NUMERICAL_BOUNDARY_V1_PROFILE_CONFIGS = {
    "G3a": (
        501,
        "extremely_close_rank3",
        3,
        "general_representable_extreme_close_rank3",
        "in_model",
        "extreme",
        3,
        3,
    ),
    "G3b": (
        502,
        "extremely_close_rank4",
        4,
        "general_representable_extreme_close_rank4",
        "in_model",
        "extreme",
        4,
        4,
    ),
    "G3c": (
        503,
        "large_weight_range",
        4,
        "general_representable_large_weight_range",
        "in_model",
        "expensive",
        4,
        4,
    ),
    "G3d": (
        504,
        "large_coordinate_scale",
        3,
        "general_representable_large_coordinate_scale",
        "in_model",
        "expensive",
        3,
        3,
    ),
    "G3e": (
        505,
        "mixed_high_rank_stress",
        5,
        "general_representable_mixed_high_rank_stress",
        "in_model",
        "extreme",
        5,
        5,
    ),
    "G3f": (
        506,
        "noisy_tolerance_boundary",
        3,
        "noisy_non_exact_tolerance_boundary",
        "noisy_non_exact_boundary",
        "expensive",
        3,
        3,
    ),
}


@dataclass(frozen=True)
class _NumericalBoundaryV1Spec:
    """Complete immutable identity for one mixed5000-v1 G3 case."""

    profile_id: str
    profile_code: int
    difficulty_class: str
    degree: int
    planted_term_count: int
    replicate: int
    cost_class: str
    model_class: str
    solver_evaluable: bool
    evaluation_denominator_class: str
    search_policy: str
    search_max_m: int
    search_max_n: int
    node_scale_class: str
    factor_distribution_class: str


@dataclass(frozen=True)
class NumericalBoundaryV1Case:
    """One mixed5000-v1 G3 case and its clean or noisy solver input."""

    case_id: str
    benchmark_family: str
    benchmark_version: int
    benchmark_layer: str
    profile_id: str
    profile_code: int
    difficulty_class: str
    cost_class: str
    model_class: str
    solver_evaluable: bool
    evaluation_denominator_class: str
    search_policy: str
    global_seed: int
    case_seed: int
    replicate: int
    degree: int
    planted_term_count: int
    node_scale_class: str
    factor_distribution_class: str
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
    weight_imbalance_ratio: float | None
    coordinate_scale: float | None
    extreme_close_delta: float | None
    close_pair_affine_separations: tuple[float, ...]
    noise_multiplier: float | None
    target_noise_norm: float | None
    coefficient_noise_norm: float | None
    clean_reference_available: bool
    support_recovery_evaluable: bool
    search_max_m: int
    search_max_n: int
    chart_compatible: bool
    exact_planted_decomposition: bool
    search_envelope_contains_planted_representation: bool
    clean_polynomial: TernaryHomogeneousPolynomial | None
    polynomial: TernaryHomogeneousPolynomial

    @property
    def model_label(self) -> str:
        """Return the design-document name for ``model_class``."""

        return self.model_class

    @property
    def solver_should_run(self) -> bool:
        """Return whether the formal runner should execute this case."""

        return self.solver_evaluable


def _numerical_boundary_v1_specs() -> tuple[_NumericalBoundaryV1Spec, ...]:
    """Build the canonical 300-case mixed5000-v1 G3 manifest."""

    node_scale_names = tuple(_general_waring_large_v1._NODE_SCALE_VALUES)
    factor_distributions = _general_waring_large_v1._FACTOR_DISTRIBUTIONS
    specs: list[_NumericalBoundaryV1Spec] = []
    for profile_id in _NUMERICAL_BOUNDARY_V1_PROFILE_ORDER:
        (
            profile_code,
            difficulty_class,
            planted_term_count,
            model_class,
            denominator_class,
            cost_class,
            search_max_m,
            search_max_n,
        ) = _NUMERICAL_BOUNDARY_V1_PROFILE_CONFIGS[profile_id]
        for degree in _NUMERICAL_BOUNDARY_V1_DEGREES:
            for replicate in range(
                _NUMERICAL_BOUNDARY_V1_REPLICATES_PER_CELL
            ):
                specs.append(
                    _NumericalBoundaryV1Spec(
                        profile_id=profile_id,
                        profile_code=profile_code,
                        difficulty_class=difficulty_class,
                        degree=degree,
                        planted_term_count=planted_term_count,
                        replicate=replicate,
                        cost_class=cost_class,
                        model_class=model_class,
                        solver_evaluable=True,
                        evaluation_denominator_class=denominator_class,
                        search_policy=(_NUMERICAL_BOUNDARY_V1_SEARCH_POLICY),
                        search_max_m=search_max_m,
                        search_max_n=search_max_n,
                        node_scale_class=node_scale_names[
                            replicate % len(node_scale_names)
                        ],
                        factor_distribution_class=factor_distributions[
                            (replicate // len(node_scale_names))
                            % len(factor_distributions)
                        ],
                    )
                )
    return tuple(specs)


def _numerical_boundary_v1_entropy(
    global_seed: int,
    spec: _NumericalBoundaryV1Spec,
) -> tuple[int, ...]:
    """Return the frozen traversal-independent entropy for one G3 case."""

    return (
        global_seed,
        _NUMERICAL_BOUNDARY_V1_FAMILY_CODE,
        _NUMERICAL_BOUNDARY_V1_VERSION_CODE,
        _NUMERICAL_BOUNDARY_V1_LAYER_CODE,
        spec.profile_code,
        spec.degree,
        spec.planted_term_count,
        spec.profile_code,
        spec.replicate,
    )


def _derive_numerical_boundary_v1_case_seed(
    global_seed: int,
    spec: _NumericalBoundaryV1Spec,
) -> int:
    """Derive the stable 64-bit seed for one G3 case."""

    sequence = np.random.SeedSequence(
        _numerical_boundary_v1_entropy(global_seed, spec)
    )
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def _numerical_boundary_v1_case_id(spec: _NumericalBoundaryV1Spec) -> str:
    """Return the frozen parseable identifier for one G3 case."""

    return (
        f"dv5000_v1_G3_{spec.difficulty_class}_"
        f"d{spec.degree:02d}_r{spec.planted_term_count:02d}_"
        f"i{spec.replicate:04d}"
    )


def _append_numerical_boundary_v1_normal_factor(
    rng: np.random.Generator,
    spec: _NumericalBoundaryV1Spec,
    factors: list[np.ndarray],
    affine: list[tuple[float, float]],
) -> None:
    """Append one factor through the frozen G1 normal-factor helper."""

    direction, coordinates = _general_waring_large_v1._sample_normal_factor(
        rng, factors, affine, spec
    )
    factors.append(direction)
    affine.append(coordinates)


def _numerical_boundary_v1_coordinates_strictly_distinct(
    beta: float,
    gamma: float,
    affine: Iterable[tuple[float, float]],
) -> bool:
    """Check strict componentwise distinctness without a separation floor."""

    return all(
        beta != old_beta and gamma != old_gamma
        for old_beta, old_gamma in affine
    )


def _sample_numerical_boundary_v1_extreme_pair_partner(
    rng: np.random.Generator,
    center: tuple[float, float],
    cross_affine: Iterable[tuple[float, float]],
    cross_directions: Iterable[np.ndarray],
    separation_range: tuple[float, float],
) -> tuple[np.ndarray, tuple[float, float]]:
    """Sample one extreme close partner with a direction rejection rule."""

    cross_affine = tuple(cross_affine)
    cross_directions = tuple(cross_directions)
    lower, upper = separation_range
    for _ in range(_general_waring_large_v1._MAX_FACTOR_ATTEMPTS):
        separation = float(
            np.exp(rng.uniform(np.log(lower), np.log(upper)))
        )
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        cosine = float(np.cos(angle))
        sine = float(np.sin(angle))
        if abs(cosine) < 0.25 or abs(sine) < 0.25:
            continue
        beta = center[0] + separation * cosine
        gamma = center[1] + separation * sine
        direction = _general_waring_large_v1._canonical_direction(
            beta, gamma
        )
        if direction[0] < _general_waring_large_v1._MIN_ABS_A:
            continue
        if not _numerical_boundary_v1_coordinates_strictly_distinct(
            beta, gamma, cross_affine
        ):
            continue
        if any(
            _general_waring_large_v1._projective_distance(direction, old)
            < _general_waring_large_v1._NORMAL_PROJECTIVE_SEPARATION
            for old in cross_directions
        ):
            continue
        return direction, (float(beta), float(gamma))
    raise RuntimeError("could not sample a frozen G3 extreme close pair")


def _sample_numerical_boundary_v1_parameters(
    rng: np.random.Generator,
    spec: _NumericalBoundaryV1Spec,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float | None,
    tuple[float, ...],
    float | None,
]:
    """Sample G3 reference factors and weights for one profile."""

    factors: list[np.ndarray] = []
    affine: list[tuple[float, float]] = []
    close_pair_separations: tuple[float, ...] = ()
    coordinate_scale = None
    extreme_close_delta = None

    if spec.profile_id == "G3a":
        _append_numerical_boundary_v1_normal_factor(
            rng, spec, factors, affine
        )
        direction, coordinates = (
            _sample_numerical_boundary_v1_extreme_pair_partner(
                rng, affine[0], (), (), (1e-4, 1e-3)
            )
        )
        factors.append(direction)
        affine.append(coordinates)
        extreme_close_delta = float(
            np.linalg.norm(np.asarray(coordinates) - np.asarray(affine[0]))
        )
        close_pair_separations = (extreme_close_delta,)
        while len(factors) < spec.planted_term_count:
            _append_numerical_boundary_v1_normal_factor(
                rng, spec, factors, affine
            )
    elif spec.profile_id == "G3b":
        _append_numerical_boundary_v1_normal_factor(
            rng, spec, factors, affine
        )
        _append_numerical_boundary_v1_normal_factor(
            rng, spec, factors, affine
        )
        center_zero = affine[0]
        center_two = affine[1]
        direction_zero = factors[0]
        direction_two = factors[1]
        partner_zero, affine_zero = (
            _sample_numerical_boundary_v1_extreme_pair_partner(
                rng,
                center_zero,
                (center_two,),
                (direction_two,),
                (1e-4, 1e-3),
            )
        )
        partner_one, affine_one = (
            _sample_numerical_boundary_v1_extreme_pair_partner(
                rng,
                center_two,
                (center_zero, affine_zero),
                (direction_zero, partner_zero),
                (1e-4, 1e-3),
            )
        )
        factors = [
            direction_zero,
            partner_zero,
            direction_two,
            partner_one,
        ]
        affine = [center_zero, affine_zero, center_two, affine_one]
        close_pair_separations = (
            float(np.linalg.norm(np.asarray(affine_zero) - np.asarray(center_zero))),
            float(np.linalg.norm(np.asarray(affine_one) - np.asarray(center_two))),
        )
    elif spec.profile_id == "G3c":
        while len(factors) < spec.planted_term_count:
            _append_numerical_boundary_v1_normal_factor(
                rng, spec, factors, affine
            )
    elif spec.profile_id == "G3d":
        coordinate_scale = (
            (10.0, 30.0, 100.0)[spec.replicate // 4]
            if spec.replicate < 7
            else 100.0
        )
        for _ in range(spec.planted_term_count):
            for _ in range(_general_waring_large_v1._MAX_FACTOR_ATTEMPTS):
                radius = float(
                    rng.uniform(0.5 * coordinate_scale, coordinate_scale)
                )
                angle = float(rng.uniform(0.0, 2.0 * np.pi))
                beta = radius * float(np.cos(angle))
                gamma = radius * float(np.sin(angle))
                if not np.isfinite(beta) or not np.isfinite(gamma):
                    continue
                direction = _general_waring_large_v1._canonical_direction(
                    beta, gamma
                )
                if not _general_waring_large_v1._coordinates_are_distinct(
                    beta, gamma, affine
                ):
                    continue
                if any(
                    _general_waring_large_v1._projective_distance(
                        direction, old
                    )
                    < _general_waring_large_v1._NORMAL_PROJECTIVE_SEPARATION
                    for old in factors
                ):
                    continue
                factors.append(direction)
                affine.append((float(beta), float(gamma)))
                break
            else:
                raise RuntimeError("could not sample a separated G3d factor")
    elif spec.profile_id == "G3e":
        _append_numerical_boundary_v1_normal_factor(
            rng, spec, factors, affine
        )
        direction, coordinates = (
            _sample_numerical_boundary_v1_extreme_pair_partner(
                rng, affine[0], (), (), (1e-3, 1e-2)
            )
        )
        factors.append(direction)
        affine.append(coordinates)
        extreme_close_delta = float(
            np.linalg.norm(np.asarray(coordinates) - np.asarray(affine[0]))
        )
        close_pair_separations = (extreme_close_delta,)
        while len(factors) < spec.planted_term_count:
            _append_numerical_boundary_v1_normal_factor(
                rng, spec, factors, affine
            )
    elif spec.profile_id == "G3f":
        while len(factors) < spec.planted_term_count:
            _append_numerical_boundary_v1_normal_factor(
                rng, spec, factors, affine
            )
    else:  # pragma: no cover - protected by the frozen profile table
        raise ValueError(f"unknown G3 profile {spec.profile_id!r}")

    factor_array = np.asarray(factors, dtype=float)
    affine_array = np.asarray(affine, dtype=float)
    lambda_values = _sample_numerical_boundary_v1_weights(rng, spec)
    return (
        factor_array,
        affine_array[:, 0],
        affine_array[:, 1],
        lambda_values,
        coordinate_scale,
        close_pair_separations,
        extreme_close_delta,
    )


def _sample_numerical_boundary_v1_weights(
    rng: np.random.Generator,
    spec: _NumericalBoundaryV1Spec,
) -> np.ndarray:
    """Draw G1 normal weights or the frozen G3 weight-imbalance range."""

    if spec.profile_id not in {"G3c", "G3e"}:
        return _general_waring_large_v1._sample_weights(rng, spec)

    ratios = (
        (1e4, 1e5, 1e6)
        if spec.profile_id == "G3c"
        else (1e2, 1e3, 1e4)
    )
    ratio = ratios[spec.replicate // 4 if spec.replicate < 7 else 2]
    count = spec.planted_term_count
    signs = rng.choice(np.asarray((-1.0, 1.0)), size=count)
    base = rng.uniform(0.5, 1.0)
    magnitudes = base * np.geomspace(1.0, ratio, count)
    return signs * rng.permutation(magnitudes)


def _numerical_boundary_v1_noise_multiplier(replicate: int) -> float:
    """Return the frozen 4/3/3 G3f noise multiplier."""

    if replicate <= 3:
        return 0.5
    if replicate <= 6:
        return 1.0
    return 2.0


def _perturb_numerical_boundary_v1_polynomial(
    rng: np.random.Generator,
    clean_polynomial: TernaryHomogeneousPolynomial,
    noise_multiplier: float,
) -> tuple[TernaryHomogeneousPolynomial, float, float]:
    """Apply the frozen spherical coefficient perturbation for G3f."""

    clean_vector = np.asarray(
        clean_polynomial.normalized_vector(), dtype=float
    )
    clean_norm = float(np.linalg.norm(clean_vector))
    if not np.isfinite(clean_norm) or clean_norm == 0.0:
        raise ValueError("G3f clean coefficient vector must be nonzero")
    unit_clean = clean_vector / clean_norm
    for _ in range(_general_waring_large_v1._MAX_FACTOR_ATTEMPTS):
        random_vector = rng.normal(size=unit_clean.shape)
        orthogonal = random_vector - np.dot(
            random_vector, unit_clean
        ) * unit_clean
        orthogonal_norm = float(np.linalg.norm(orthogonal))
        if np.isfinite(orthogonal_norm) and orthogonal_norm > 0.0:
            unit_orthogonal = orthogonal / orthogonal_norm
            break
    else:
        raise RuntimeError("could not sample a G3f perturbation direction")

    target_noise_norm = float(
        noise_multiplier * _NUMERICAL_BOUNDARY_V1_RESIDUAL_TOL
    )
    rotation_angle = 2.0 * float(np.arcsin(target_noise_norm / 2.0))
    noisy_vector = (
        np.cos(rotation_angle) * unit_clean
        + np.sin(rotation_angle) * unit_orthogonal
    )
    coefficient_noise_norm = float(
        np.linalg.norm(noisy_vector - unit_clean)
    )
    noisy_polynomial = TernaryHomogeneousPolynomial.from_normalized_vector(
        clean_polynomial.degree, noisy_vector
    )
    return noisy_polynomial, target_noise_norm, coefficient_noise_norm


def _generate_numerical_boundary_v1_case(
    global_seed: int,
    spec: _NumericalBoundaryV1Spec,
) -> NumericalBoundaryV1Case:
    """Generate one G3 case solely from its immutable identity."""

    entropy = _numerical_boundary_v1_entropy(global_seed, spec)
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    (
        factors,
        beta_values,
        gamma_values,
        lambda_values,
        coordinate_scale,
        close_pair_separations,
        extreme_close_delta,
    ) = _sample_numerical_boundary_v1_parameters(rng, spec)
    a_values = factors[:, 0].copy()
    b_values = factors[:, 1].copy()
    c_values = factors[:, 2].copy()
    affine_weight_values = lambda_values * np.power(a_values, spec.degree)
    clean_polynomial = generate_waring_polynomial(
        spec.degree, lambda_values, factors
    )

    if spec.profile_id == "G3c":
        weight_ratio = (1e4, 1e5, 1e6)[
            spec.replicate // 4 if spec.replicate < 7 else 2
        ]
    elif spec.profile_id == "G3e":
        weight_ratio = (1e2, 1e3, 1e4)[
            spec.replicate // 4 if spec.replicate < 7 else 2
        ]
    else:
        weight_ratio = None

    if spec.profile_id == "G3f":
        noise_multiplier = _numerical_boundary_v1_noise_multiplier(
            spec.replicate
        )
        polynomial, target_noise_norm, coefficient_noise_norm = (
            _perturb_numerical_boundary_v1_polynomial(
                rng, clean_polynomial, noise_multiplier
            )
        )
        clean_reference_available = True
        support_recovery_evaluable = False
        exact_planted_decomposition = False
    else:
        noise_multiplier = None
        target_noise_norm = None
        coefficient_noise_norm = None
        polynomial = clean_polynomial
        clean_reference_available = False
        support_recovery_evaluable = True
        exact_planted_decomposition = True

    finite_affine = np.concatenate((beta_values, gamma_values))
    clean_polynomial_reference = (
        clean_polynomial if spec.profile_id == "G3f" else None
    )
    return NumericalBoundaryV1Case(
        case_id=_numerical_boundary_v1_case_id(spec),
        benchmark_family=_NUMERICAL_BOUNDARY_V1_FAMILY,
        benchmark_version=_NUMERICAL_BOUNDARY_V1_VERSION_CODE,
        benchmark_layer=_NUMERICAL_BOUNDARY_V1_LAYER,
        profile_id=spec.profile_id,
        profile_code=spec.profile_code,
        difficulty_class=spec.difficulty_class,
        cost_class=spec.cost_class,
        model_class=spec.model_class,
        solver_evaluable=spec.solver_evaluable,
        evaluation_denominator_class=spec.evaluation_denominator_class,
        search_policy=spec.search_policy,
        global_seed=global_seed,
        case_seed=_derive_numerical_boundary_v1_case_seed(global_seed, spec),
        replicate=spec.replicate,
        degree=spec.degree,
        planted_term_count=spec.planted_term_count,
        node_scale_class=spec.node_scale_class,
        factor_distribution_class=spec.factor_distribution_class,
        a_values=a_values,
        b_values=b_values,
        c_values=c_values,
        lambda_values=lambda_values,
        beta_values=beta_values,
        gamma_values=gamma_values,
        affine_weight_values=affine_weight_values,
        factor_min_projective_separation=(
            _general_waring_large_v1._minimum_projective_separation(factors)
        ),
        affine_node_scale=float(np.max(np.abs(finite_affine))),
        weight_dynamic_range=float(
            np.max(np.abs(lambda_values)) / np.min(np.abs(lambda_values))
        ),
        weight_imbalance_ratio=weight_ratio,
        coordinate_scale=coordinate_scale,
        extreme_close_delta=extreme_close_delta,
        close_pair_affine_separations=close_pair_separations,
        noise_multiplier=noise_multiplier,
        target_noise_norm=target_noise_norm,
        coefficient_noise_norm=coefficient_noise_norm,
        clean_reference_available=clean_reference_available,
        support_recovery_evaluable=support_recovery_evaluable,
        search_max_m=spec.search_max_m,
        search_max_n=spec.search_max_n,
        chart_compatible=bool(np.all(a_values != 0.0)),
        exact_planted_decomposition=exact_planted_decomposition,
        search_envelope_contains_planted_representation=(
            spec.profile_id != "G3f"
        ),
        clean_polynomial=clean_polynomial_reference,
        polynomial=polynomial,
    )


def validate_double_vandermonde_numerical_boundary_v1_manifest(
    cases: Iterable[NumericalBoundaryV1Case],
) -> None:
    """Validate the frozen 300-case mixed5000-v1 G3 manifest."""

    records = list(cases)
    if len(records) != 300:
        raise ValueError("numerical_boundary_v1 must contain 300 cases")
    if len({case.case_id for case in records}) != len(records):
        raise ValueError("numerical_boundary_v1 case_id values must be unique")
    if len({case.case_seed for case in records}) != len(records):
        raise ValueError("numerical_boundary_v1 case_seed values must be unique")
    if len({case.global_seed for case in records}) != 1:
        raise ValueError("numerical_boundary_v1 cases must share global_seed")
    if Counter(case.profile_id for case in records) != Counter(
        _NUMERICAL_BOUNDARY_V1_PROFILE_COUNTS
    ):
        raise ValueError("numerical_boundary_v1 profile allocation is incorrect")
    if Counter(case.degree for case in records) != Counter(
        _NUMERICAL_BOUNDARY_V1_DEGREE_COUNTS
    ):
        raise ValueError("numerical_boundary_v1 degree allocation is incorrect")
    if Counter(case.planted_term_count for case in records) != Counter(
        _NUMERICAL_BOUNDARY_V1_R_COUNTS
    ):
        raise ValueError("numerical_boundary_v1 r allocation is incorrect")

    expected_specs = {
        _numerical_boundary_v1_case_id(spec): spec
        for spec in _numerical_boundary_v1_specs()
    }
    if set(expected_specs) != {case.case_id for case in records}:
        raise ValueError("numerical_boundary_v1 case manifest is incomplete")

    for case in records:
        spec = expected_specs[case.case_id]
        if (
            case.benchmark_family,
            case.benchmark_version,
            case.benchmark_layer,
            case.profile_id,
            case.profile_code,
            case.difficulty_class,
            case.cost_class,
            case.model_class,
            case.solver_evaluable,
            case.evaluation_denominator_class,
            case.search_policy,
            case.degree,
            case.planted_term_count,
            case.replicate,
            case.search_max_m,
            case.search_max_n,
        ) != (
            _NUMERICAL_BOUNDARY_V1_FAMILY,
            _NUMERICAL_BOUNDARY_V1_VERSION_CODE,
            _NUMERICAL_BOUNDARY_V1_LAYER,
            spec.profile_id,
            spec.profile_code,
            spec.difficulty_class,
            spec.cost_class,
            spec.model_class,
            spec.solver_evaluable,
            spec.evaluation_denominator_class,
            spec.search_policy,
            spec.degree,
            spec.planted_term_count,
            spec.replicate,
            spec.search_max_m,
            spec.search_max_n,
        ):
            raise ValueError(f"G3 metadata mismatch for {case.case_id!r}")
        if case.case_seed != _derive_numerical_boundary_v1_case_seed(
            case.global_seed, spec
        ):
            raise ValueError(f"G3 case_seed mismatch for {case.case_id!r}")

        count = case.planted_term_count
        arrays = (
            case.a_values,
            case.b_values,
            case.c_values,
            case.lambda_values,
            case.beta_values,
            case.gamma_values,
            case.affine_weight_values,
        )
        if any(np.asarray(values).shape != (count,) for values in arrays):
            raise ValueError(f"G3 parameter shape mismatch for {case.case_id!r}")
        factors = np.column_stack(
            (case.a_values, case.b_values, case.c_values)
        )
        np.testing.assert_allclose(
            np.linalg.norm(factors, axis=1), 1.0, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(case.beta_values, case.b_values / case.a_values)
        np.testing.assert_allclose(case.gamma_values, case.c_values / case.a_values)
        if not case.chart_compatible:
            raise ValueError(f"G3 chart incompatibility for {case.case_id!r}")
        if not case.solver_evaluable or not case.solver_should_run:
            raise ValueError(f"G3 case must be solver-evaluable: {case.case_id!r}")
        for values in (case.beta_values, case.gamma_values):
            if len(set(float(value) for value in values)) != count:
                raise ValueError(f"G3 coordinates are not distinct for {case.case_id!r}")

        direct = generate_waring_polynomial(
            case.degree, case.lambda_values, factors
        )
        if case.profile_id == "G3f":
            if case.clean_polynomial is None or not case.clean_reference_available:
                raise ValueError(f"G3f clean reference is missing for {case.case_id!r}")
            np.testing.assert_allclose(
                direct.normalized_vector(),
                case.clean_polynomial.normalized_vector(),
                rtol=1e-11,
                atol=1e-11,
            )
        else:
            np.testing.assert_allclose(
                direct.normalized_vector(),
                case.polynomial.normalized_vector(),
                rtol=1e-11,
                atol=1e-11,
            )

        if case.profile_id == "G3a":
            if len(case.close_pair_affine_separations) != 1:
                raise ValueError(f"invalid G3a close pair for {case.case_id!r}")
            if not 1e-4 <= case.close_pair_affine_separations[0] <= 1e-3:
                raise ValueError(f"invalid G3a delta for {case.case_id!r}")
        elif case.profile_id == "G3b":
            if len(case.close_pair_affine_separations) != 2:
                raise ValueError(f"invalid G3b close pairs for {case.case_id!r}")
            if not all(
                1e-4 <= separation <= 1e-3
                for separation in case.close_pair_affine_separations
            ):
                raise ValueError(f"invalid G3b close pair for {case.case_id!r}")
        elif case.profile_id == "G3c":
            expected = (1e4, 1e5, 1e6)[
                case.replicate // 4 if case.replicate < 7 else 2
            ]
            if case.weight_imbalance_ratio != expected:
                raise ValueError(f"invalid G3c ratio for {case.case_id!r}")
            if not np.isclose(case.weight_dynamic_range, expected):
                raise ValueError(f"invalid G3c weight range for {case.case_id!r}")
        elif case.profile_id == "G3d":
            expected = (10.0, 30.0, 100.0)[
                case.replicate // 4 if case.replicate < 7 else 2
            ]
            if case.coordinate_scale != expected:
                raise ValueError(f"invalid G3d scale for {case.case_id!r}")
        elif case.profile_id == "G3e":
            if len(case.close_pair_affine_separations) != 1:
                raise ValueError(f"invalid G3e close pair for {case.case_id!r}")
            if not 1e-3 <= case.close_pair_affine_separations[0] <= 1e-2:
                raise ValueError(f"invalid G3e delta for {case.case_id!r}")
            expected = (1e2, 1e3, 1e4)[
                case.replicate // 4 if case.replicate < 7 else 2
            ]
            if case.weight_imbalance_ratio != expected:
                raise ValueError(f"invalid G3e ratio for {case.case_id!r}")
            if not np.isclose(case.weight_dynamic_range, expected):
                raise ValueError(f"invalid G3e weight range for {case.case_id!r}")
        elif case.profile_id == "G3f":
            expected_multiplier = _numerical_boundary_v1_noise_multiplier(
                case.replicate
            )
            expected_target = (
                expected_multiplier * _NUMERICAL_BOUNDARY_V1_RESIDUAL_TOL
            )
            if case.noise_multiplier != expected_multiplier:
                raise ValueError(f"invalid G3f multiplier for {case.case_id!r}")
            if case.target_noise_norm != expected_target:
                raise ValueError(f"invalid G3f target noise for {case.case_id!r}")
            if case.coefficient_noise_norm is None or not np.isclose(
                case.coefficient_noise_norm,
                expected_target,
                rtol=1e-6,
                atol=1e-15,
            ):
                raise ValueError(f"invalid G3f noise norm for {case.case_id!r}")
            if case.exact_planted_decomposition or case.support_recovery_evaluable:
                raise ValueError(f"invalid G3f exactness metadata for {case.case_id!r}")
        else:  # pragma: no cover - protected by the frozen profile table
            raise ValueError(f"unknown G3 profile {case.profile_id!r}")


def generate_double_vandermonde_numerical_boundary_v1_cases(
    global_seed: int = 2050,
) -> list[NumericalBoundaryV1Case]:
    """Generate the deterministic 300-case mixed5000-v1 G3 layer."""

    if (
        isinstance(global_seed, bool)
        or not isinstance(global_seed, Integral)
        or global_seed < 0
    ):
        raise ValueError("global_seed must be a nonnegative integer")
    normalized_seed = int(global_seed)
    cases = [
        _generate_numerical_boundary_v1_case(normalized_seed, spec)
        for spec in _numerical_boundary_v1_specs()
    ]
    validate_double_vandermonde_numerical_boundary_v1_manifest(cases)
    return cases


def select_double_vandermonde_numerical_boundary_v1_pilot_cases(
    cases: Iterable[NumericalBoundaryV1Case],
) -> list[NumericalBoundaryV1Case]:
    """Select the deterministic G3 pilot20 from the complete G3 manifest."""

    records = list(cases)
    validate_double_vandermonde_numerical_boundary_v1_manifest(records)
    selected_ids: set[str] = set()
    for profile_id, degree, replicate_class in (
        _NUMERICAL_BOUNDARY_V1_PILOT_CELLS
    ):
        eligible = [
            case
            for case in records
            if case.profile_id == profile_id and case.degree == degree
        ]
        if replicate_class is not None:
            start, end = replicate_class
            eligible = [
                case
                for case in eligible
                if start <= case.replicate <= end
            ]
        if not eligible:
            raise ValueError(
                f"G3 pilot cell has no eligible case: "
                f"{(profile_id, degree, replicate_class)!r}"
            )
        selected = min(
            eligible,
            key=lambda case: (
                _stable_sha256_score(
                    case.case_id, _NUMERICAL_BOUNDARY_V1_PILOT_NAMESPACE
                ),
                case.case_id,
            ),
        )
        selected_ids.add(selected.case_id)

    canonical_ids = [
        _numerical_boundary_v1_case_id(spec)
        for spec in _numerical_boundary_v1_specs()
    ]
    by_id = {case.case_id: case for case in records}
    selected_cases = [
        by_id[case_id] for case_id in canonical_ids if case_id in selected_ids
    ]
    if len(selected_cases) != 20 or len(selected_ids) != 20:
        raise ValueError("numerical_boundary_v1 pilot must contain 20 cases")
    if Counter(case.profile_id for case in selected_cases) != Counter(
        _NUMERICAL_BOUNDARY_V1_PILOT_QUOTAS
    ):
        raise ValueError("numerical_boundary_v1 pilot quota is incorrect")
    return selected_cases


def generate_double_vandermonde_numerical_boundary_v1_pilot_cases(
    global_seed: int = 2050,
) -> list[NumericalBoundaryV1Case]:
    """Generate and select the deterministic 20-case mixed5000-v1 G3 pilot."""

    return select_double_vandermonde_numerical_boundary_v1_pilot_cases(
        generate_double_vandermonde_numerical_boundary_v1_cases(global_seed)
    )


__all__ += [
    "NumericalBoundaryV1Case",
    "generate_double_vandermonde_numerical_boundary_v1_cases",
    "generate_double_vandermonde_numerical_boundary_v1_pilot_cases",
    "select_double_vandermonde_numerical_boundary_v1_pilot_cases",
    "validate_double_vandermonde_numerical_boundary_v1_manifest",
]
