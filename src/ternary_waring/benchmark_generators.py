"""Synthetic certified case generators for large-scale benchmarking.

Provides case data structures and generators that create reproducible,
independently addressable synthetic ternary Waring decomposition test
cases with Catalecticant lower-bound certification.

Each case can be reproduced individually via its (global_seed, degree,
rank, case_index) tuple without depending on the generation of any
other case.
"""

from dataclasses import dataclass, field

import numpy as np

from .polynomial import TernaryHomogeneousPolynomial
from .rank_diagnostics import catalecticant_rank_lower_bound
from .synthetic import generate_waring_polynomial

# ---------------------------------------------------------------------------
# Seed derivation
# ---------------------------------------------------------------------------

def _case_entropy(
    global_seed: int, degree: int, rank: int, case_index: int
) -> tuple[int, int, int, int]:
    """Return the deterministic entropy tuple for one case."""
    return (global_seed, degree, rank, case_index)


def derive_case_seed(
    global_seed: int, degree: int, rank: int, case_index: int
) -> int:
    """Derive a stable, case-specific 32-bit seed integer.

    Uses ``numpy.random.SeedSequence`` so that the seed depends only
    on the four identifying parameters, never on generation order.
    """
    entropy = _case_entropy(global_seed, degree, rank, case_index)
    ss = np.random.SeedSequence(entropy=entropy)
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _make_case_rng(
    global_seed: int, degree: int, rank: int, case_index: int
) -> np.random.Generator:
    """Create a deterministic ``numpy.random.Generator`` for one case."""
    entropy = _case_entropy(global_seed, degree, rank, case_index)
    ss = np.random.SeedSequence(entropy=entropy)
    return np.random.default_rng(ss)


# ---------------------------------------------------------------------------
# case_id formatting
# ---------------------------------------------------------------------------

def make_case_id(degree: int, rank: int, case_index: int) -> str:
    """Format a human-readable, sortable case identifier.

    Returns
    -------
    str
        e.g. ``"d04_r03_i0007"``.
    """
    return f"d{degree:02d}_r{rank:02d}_i{case_index:04d}"


# ---------------------------------------------------------------------------
# SyntheticCase dataclass
# ---------------------------------------------------------------------------

@dataclass
class SyntheticCase:
    """A single synthetic certified benchmark case.

    Attributes
    ----------
    case_id
        Human-readable stable identifier.
    seed
        Case-specific 32-bit seed (derived from global seed + params).
    degree
        Homogeneous degree.
    true_rank
        Number of Waring terms planted in the decomposition.
    weights
        Planted Waring weights.
    factors
        Planted Waring factors ``(a, b, c)``.
    polynomial
        The homogeneous ternary polynomial.
    catalecticant_lower_bound
        Maximum Catalecticant numerical rank across all ``p`` splits.
    rank_certified
        ``True`` when ``catalecticant_lower_bound == true_rank``.
    """

    case_id: str
    seed: int
    degree: int
    true_rank: int
    weights: list[float]
    factors: list[tuple[float, float, float]]
    polynomial: TernaryHomogeneousPolynomial
    catalecticant_lower_bound: int
    rank_certified: bool


# ---------------------------------------------------------------------------
# Internal helpers: weight / factor sampling
# ---------------------------------------------------------------------------

# Default sampling ranges, identical to those in the existing
# generate_benchmark_cases() smoke benchmark.

_DEFAULT_WEIGHT_CHOICES = [-3, -2, -1, 1, 2, 3]
_DEFAULT_COORD_CHOICES = list(range(-3, 4))  # -3 .. 3
_MAX_FACTOR_ATTEMPTS = 1000


def _sample_weights(
    rng: np.random.Generator,
    rank: int,
    choices: list[int] | None = None,
) -> list[float]:
    """Sample *rank* non-zero weights with replacement.

    Parameters
    ----------
    rng
        Seeded random generator.
    rank
        Number of weights to sample.
    choices
        Integer weight pool.  Defaults to ``[-3, -2, -1, 1, 2, 3]``.

    Returns
    -------
    list[float]
        Sampled weights.
    """
    if choices is None:
        choices = _DEFAULT_WEIGHT_CHOICES
    return [float(rng.choice(choices)) for _ in range(rank)]


def _is_projectively_equivalent(
    f1: tuple[float, float, float],
    f2: tuple[float, float, float],
    tol: float = 1e-10,
) -> bool:
    """Check whether two non-zero factors represent the same projective point."""
    ratios: list[float] = []
    for v1, v2 in zip(f1, f2):
        if abs(v1) < tol and abs(v2) < tol:
            continue
        if abs(v1) < tol or abs(v2) < tol:
            return False
        ratios.append(v1 / v2)
    return len(ratios) > 0 and all(abs(r - ratios[0]) < tol for r in ratios)


def _sample_factors(
    rng: np.random.Generator,
    rank: int,
    coord_choices: list[int] | None = None,
) -> list[tuple[float, float, float]]:
    """Sample *rank* projectively distinct, non-zero factors.

    Parameters
    ----------
    rng
        Seeded random generator.
    rank
        Number of factors to sample.
    coord_choices
        Integer coordinate pool.  Defaults to ``range(-3, 4)``.

    Returns
    -------
    list[tuple[float, float, float]]
        Sampled factors, each ``(a, b, c)``.

    Raises
    ------
    RuntimeError
        If *rank* distinct factors cannot be found within
        ``_MAX_FACTOR_ATTEMPTS`` attempts.
    """
    if coord_choices is None:
        coord_choices = _DEFAULT_COORD_CHOICES

    factors: list[tuple[float, float, float]] = []
    attempts = 0

    while len(factors) < rank and attempts < _MAX_FACTOR_ATTEMPTS:
        a = int(rng.choice(coord_choices))
        b = int(rng.choice(coord_choices))
        c = int(rng.choice(coord_choices))
        if a == 0 and b == 0 and c == 0:
            attempts += 1
            continue

        candidate = (float(a), float(b), float(c))
        duplicate = any(
            _is_projectively_equivalent(existing, candidate)
            for existing in factors
        )
        if not duplicate:
            factors.append(candidate)
        attempts += 1

    if len(factors) < rank:
        raise RuntimeError(
            f"Could not generate {rank} distinct factors "
            f"within {_MAX_FACTOR_ATTEMPTS} attempts"
        )

    return factors


# ---------------------------------------------------------------------------
# Single-case generator
# ---------------------------------------------------------------------------

def generate_synthetic_case(
    degree: int,
    rank: int,
    global_seed: int = 0,
    case_index: int = 0,
    *,
    weight_choices: list[int] | None = None,
    coord_choices: list[int] | None = None,
) -> SyntheticCase:
    """Generate a single reproducible synthetic benchmark case.

    The random state depends only on ``(global_seed, degree, rank,
    case_index)``, so the same case can be regenerated independently
    without replaying any other cases.

    Parameters
    ----------
    degree
        Homogeneous degree of the polynomial.
    rank
        Number of Waring terms to plant.
    global_seed
        Top-level seed for the benchmark configuration.
    case_index
        0-based index within the ``(degree, rank)`` group.
    weight_choices
        Integer weight pool (default ``[-3,-2,-1,1,2,3]``).
    coord_choices
        Integer coordinate pool (default ``range(-3, 4)``).

    Returns
    -------
    SyntheticCase
        The generated case with Catalecticant certification.
    """
    case_id = make_case_id(degree, rank, case_index)
    case_seed = derive_case_seed(global_seed, degree, rank, case_index)
    rng = _make_case_rng(global_seed, degree, rank, case_index)

    weights = _sample_weights(rng, rank, choices=weight_choices)
    factors = _sample_factors(rng, rank, coord_choices=coord_choices)

    poly = generate_waring_polynomial(degree, weights, factors)

    lower_bound, _ = catalecticant_rank_lower_bound(poly)
    rank_certified = (lower_bound == rank)

    return SyntheticCase(
        case_id=case_id,
        seed=case_seed,
        degree=degree,
        true_rank=rank,
        weights=weights,
        factors=factors,
        polynomial=poly,
        catalecticant_lower_bound=lower_bound,
        rank_certified=rank_certified,
    )


# ---------------------------------------------------------------------------
# Batch generator
# ---------------------------------------------------------------------------

def generate_synthetic_cases(
    degrees: list[int],
    ranks: list[int],
    samples_per_setting: int,
    global_seed: int = 0,
    *,
    weight_choices: list[int] | None = None,
    coord_choices: list[int] | None = None,
) -> list[SyntheticCase]:
    """Generate a batch of synthetic benchmark cases.

    Iterates every ``(degree, rank)`` combination and generates
    ``samples_per_setting`` cases per combination.  Each case can
    be individually regenerated via :func:`generate_synthetic_case`.

    Parameters
    ----------
    degrees
        Degrees to include.
    ranks
        Waring ranks to include per degree.
    samples_per_setting
        Number of cases per ``(degree, rank)`` pair.
    global_seed
        Top-level seed for the benchmark configuration.
    weight_choices
        Forwarded to :func:`generate_synthetic_case`.
    coord_choices
        Forwarded to :func:`generate_synthetic_case`.

    Returns
    -------
    list[SyntheticCase]
        Generated cases in iteration order (degree, rank, case_index).
    """
    cases: list[SyntheticCase] = []

    for degree in degrees:
        for rank in ranks:
            for case_index in range(samples_per_setting):
                sc = generate_synthetic_case(
                    degree=degree,
                    rank=rank,
                    global_seed=global_seed,
                    case_index=case_index,
                    weight_choices=weight_choices,
                    coord_choices=coord_choices,
                )
                cases.append(sc)

    return cases
