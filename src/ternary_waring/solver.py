"""End-to-end known-rank ternary Waring solver.

This module chains the full decomposition pipeline:
Catalecticant -> apolar relations -> dehomogenization ->
quotient basis -> multiplication matrices -> joint eigenvalues ->
weight recovery -> reconstruction verification.

Supports x, y, and z affine charts with automatic chart selection.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .affine import dehomogenize_relations
from .apolar import apolar_relations
from .joint_eigen import recover_affine_points
from .polynomial import TernaryHomogeneousPolynomial
from .quotient import multiplication_matrices, quotient_basis
from .weights import (
    decomposition_residual,
    reconstruct_from_affine_points,
    recover_weights,
)

_VALID_CHARTS = ("x", "y", "z")


@dataclass
class WaringResult:
    """Result of a known-rank ternary Waring decomposition.

    Attributes
    ----------
    rank
        The requested Waring rank.
    p
        The Catalecticant degree split parameter.
    chart
        The affine chart used.
    affine_points
        Recovered affine points in the chosen chart.
    weights
        Recovered Waring weights.
    quotient_basis
        Monomial basis of the quotient algebra.
    My
        Multiplication-by-first-affine-variable matrix.
    Mz
        Multiplication-by-second-affine-variable matrix.
    reconstructed
        Reconstructed polynomial.
    residual
        Relative residual from :func:`decomposition_residual`.
    """

    rank: int
    p: int
    chart: str
    affine_points: list[tuple[float, float]]
    weights: list[complex]
    quotient_basis: list[tuple[int, int]]
    My: np.ndarray
    Mz: np.ndarray
    reconstructed: TernaryHomogeneousPolynomial
    residual: float


def _validate_chart(chart: str) -> str:
    if chart not in _VALID_CHARTS:
        raise ValueError(f"chart must be one of {_VALID_CHARTS}, got {chart!r}")
    return chart


def solve_known_rank(
    poly: TernaryHomogeneousPolynomial,
    rank: int,
    p: int,
    chart: str = "x",
) -> WaringResult:
    """Decompose a ternary form with a known Waring rank.

    Parameters
    ----------
    poly
        Homogeneous ternary polynomial to decompose.
    rank
        Known Waring rank.
    p
        Catalecticant degree split.  Must satisfy ``dim(S_p) > rank``.
    chart
        Affine chart: ``"x"``, ``"y"``, or ``"z"``.

    Returns
    -------
    WaringResult
        The complete decomposition result.

    Raises
    ------
    ValueError
        If *chart* is invalid or any pipeline step fails.
    """
    _validate_chart(chart)

    # 1. Extract apolar relations.
    relations, _ = apolar_relations(poly, p)

    # 2. Dehomogenize to the affine chart.
    affine_relations = dehomogenize_relations(relations, chart=chart)

    # 3. Compute quotient-algebra monomial basis.
    basis = quotient_basis(affine_relations, rank)

    # 4. Build multiplication matrices.
    My, Mz = multiplication_matrices(affine_relations, basis)

    # 5. Recover affine points via joint eigenvectors.
    points = recover_affine_points(My, Mz)

    # 6. Recover weights.
    weights = recover_weights(poly, points, chart=chart)

    # 7. Reconstruct polynomial.
    reconstructed = reconstruct_from_affine_points(
        poly.degree, points, weights, chart=chart
    )

    # 8. Verify via residual.
    residual = decomposition_residual(poly, reconstructed)

    return WaringResult(
        rank=rank,
        p=p,
        chart=chart,
        affine_points=points,
        weights=weights,
        quotient_basis=basis,
        My=My,
        Mz=Mz,
        reconstructed=reconstructed,
        residual=residual,
    )


def solve_unknown_rank(
    poly: TernaryHomogeneousPolynomial,
    p: int,
    max_rank: int | None = None,
    residual_tol: float = 1e-10,
    chart: str = "x",
) -> WaringResult:
    """Decompose a ternary form with unknown Waring rank.

    Iterates candidate ranks from a Catalecticant lower bound upward,
    returning the first decomposition with a sufficiently small
    residual.

    Parameters
    ----------
    poly
        Homogeneous ternary polynomial to decompose.
    p
        Catalecticant degree split.
    max_rank
        Maximum rank to try.  If ``None``, defaults to the dimension
        of the degree-``p`` monomial space ``dim(S_p)``.
    residual_tol
        Relative residual threshold for accepting a decomposition.
    chart
        Affine chart: ``"x"``, ``"y"``, or ``"z"``.

    Returns
    -------
    WaringResult
        The first accepted decomposition.

    Raises
    ------
    ValueError
        If no candidate rank yields a valid decomposition.
    """
    _validate_chart(chart)

    from .multi_index import ternary_monomials  # noqa: PLC0415
    from .rank_diagnostics import catalecticant_rank_lower_bound  # noqa: PLC0415

    lower_bound, _ = catalecticant_rank_lower_bound(poly)

    if max_rank is None:
        max_rank = len(ternary_monomials(p))

    last_error: Exception | None = None

    for rank_candidate in range(lower_bound, max_rank + 1):
        try:
            result = solve_known_rank(poly, rank_candidate, p, chart=chart)
        except (ValueError, RuntimeError) as exc:
            last_error = exc
            continue

        if len(result.affine_points) != rank_candidate:
            continue

        if result.residual < residual_tol:
            return result

    raise ValueError(
        f"no valid decomposition found for ranks {lower_bound}..{max_rank}"
    ) from last_error


def candidate_p_values(degree: int) -> list[int]:
    """Return candidate Catalecticant splits sorted by preference.

    Candidates are ``p = 1, ..., degree - 1``, ordered by proximity
    to ``degree / 2`` (ties broken by smaller ``p`` first).

    Parameters
    ----------
    degree
        Degree of the homogeneous polynomial.

    Returns
    -------
    list[int]
        Preferred ``p`` values for decomposition.

    Raises
    ------
    ValueError
        If *degree* is too small to have any valid ``p``.
    """
    if degree < 2:
        raise ValueError(f"degree {degree} has no valid p in 1..d-1")
    candidates = list(range(1, degree))
    half = degree / 2
    candidates.sort(key=lambda p_val: (abs(p_val - half), p_val))
    return candidates


def candidate_chart_values() -> tuple[str, str, str]:
    """Return the preferred affine chart search order.

    Returns
    -------
    tuple[str, str, str]
        ``("x", "y", "z")``.
    """
    return ("x", "y", "z")


def solve_waring(
    poly: TernaryHomogeneousPolynomial,
    max_rank: int | None = None,
    residual_tol: float = 1e-10,
    p_candidates: list[int] | None = None,
    chart: str = "auto",
    chart_candidates: tuple[str, ...] | None = None,
) -> WaringResult:
    """One-click ternary Waring decomposition.

    Automatically selects the affine chart, Catalecticant degree
    split, and rank, returning the first verified decomposition.

    Parameters
    ----------
    poly
        Homogeneous ternary polynomial to decompose.
    max_rank
        Maximum rank to try per ``p``.  If ``None``, uses
        ``dim(S_p)`` as the upper bound.
    residual_tol
        Relative residual threshold for accepting a decomposition.
    p_candidates
        Catalecticant splits to try in order.  If ``None``, uses
        :func:`candidate_p_values` on ``poly.degree``.
    chart
        Affine chart.  ``"x"``, ``"y"``, ``"z"`` for a fixed chart,
        or ``"auto"`` to try all charts in order.
    chart_candidates
        Chart search order for ``chart="auto"``.  If ``None``, uses
        :func:`candidate_chart_values`.

    Returns
    -------
    WaringResult
        The verified decomposition.

    Raises
    ------
    RuntimeError
        If no chart/``p``/rank combination yields a verified
        decomposition.
    """
    from .rank_diagnostics import catalecticant_rank_lower_bound  # noqa: PLC0415

    lower_bound, _ = catalecticant_rank_lower_bound(poly)

    if chart == "auto":
        charts_to_try = list(chart_candidates or candidate_chart_values())
    else:
        _validate_chart(chart)
        charts_to_try = [chart]

    if p_candidates is None:
        p_candidates = candidate_p_values(poly.degree)

    last_error: Exception | None = None
    tried_charts: list[str] = []
    tried_p: list[int] = []

    for ch in charts_to_try:
        tried_charts.append(ch)
        for p_val in p_candidates:
            tried_p.append(p_val)
            try:
                result = solve_unknown_rank(
                    poly,
                    p=p_val,
                    max_rank=max_rank,
                    residual_tol=residual_tol,
                    chart=ch,
                )
            except (ValueError, RuntimeError) as exc:
                last_error = exc
                continue
            except Exception:
                continue

            # Validate the result.
            if result.rank < lower_bound:
                continue
            if len(result.affine_points) != result.rank:
                continue
            if len(result.weights) != result.rank:
                continue
            if not np.isfinite(result.residual):
                continue
            if result.residual >= residual_tol:
                continue

            return WaringResult(
                rank=result.rank,
                p=p_val,
                chart=ch,
                affine_points=result.affine_points,
                weights=result.weights,
                quotient_basis=result.quotient_basis,
                My=result.My,
                Mz=result.Mz,
                reconstructed=result.reconstructed,
                residual=result.residual,
            )

    raise RuntimeError(
        f"No verified Waring decomposition found. "
        f"lower_bound={lower_bound}, "
        f"tried charts={tried_charts}, tried p={list(dict.fromkeys(tried_p))}"
    ) from last_error
