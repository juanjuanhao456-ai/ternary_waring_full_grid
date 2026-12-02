"""Sparse full-grid candidates from known moments, without planted parameters.

This is a separate support proposal, not a modification of greedy pruning.
For generic x-chart terms with distinct b or c coordinates, a univariate
annihilating polynomial recovers one coordinate. Mixed moments then pair the
other coordinate and weights. The result is embedded in a (d+1)^2 Gamma grid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ternary_waring.double_vandermonde_sparse.moments import (
    moment_indices, polynomial_to_moment_vector,
)
from ternary_waring.multi_index import multinomial_coefficient
from ternary_waring.polynomial import TernaryHomogeneousPolynomial


@dataclass
class SparseCandidate:
    rank: int
    axis: str
    recurrence: str
    weights: np.ndarray
    b: np.ndarray
    c: np.ndarray
    moment_error: float
    ordinary_relative_error: float
    refined: bool
    nfev: int


def _moment_map(poly: TernaryHomogeneousPolynomial) -> dict[tuple[int, int], float]:
    vector, indices = polynomial_to_moment_vector(poly)
    if not np.isrealobj(vector) or not np.all(np.isfinite(vector)):
        raise ValueError("This pilot supports finite real moment vectors")
    return {index: float(value) for index, value in zip(indices, vector)}


def _reconstruct_errors(poly: TernaryHomogeneousPolynomial,
                        weights: np.ndarray, b: np.ndarray, c: np.ndarray,
                        moments: dict[tuple[int, int], float]) -> tuple[float, float]:
    def one(j: int, k: int) -> float:
        return math.fsum(float(w) * float(x) ** j * float(y) ** k
                         for w, x, y in zip(weights, b, c))

    rebuilt_moments = np.asarray([one(j, k) for j, k in moment_indices(poly.degree)])
    expected_moments = np.asarray([moments[index]
                                   for index in moment_indices(poly.degree)])
    moment_error = float(np.linalg.norm(rebuilt_moments - expected_moments))
    rebuilt_ordinary = np.asarray([
        multinomial_coefficient(alpha) * one(alpha[1], alpha[2])
        for alpha in poly.basis], dtype=float)
    expected_ordinary = np.asarray(poly.ordinary_vector(), dtype=float)
    ordinary_error = float(np.linalg.norm(rebuilt_ordinary - expected_ordinary)
                           / max(float(np.linalg.norm(expected_ordinary)),
                                 np.finfo(float).eps))
    return moment_error, ordinary_error


def _refine(poly: TernaryHomogeneousPolynomial, weights: np.ndarray,
            b: np.ndarray, c: np.ndarray,
            moments: dict[tuple[int, int], float]) -> tuple[np.ndarray, np.ndarray,
                                                              np.ndarray, int]:
    rank = len(weights)
    indices = moment_indices(poly.degree)
    target = np.asarray([moments[index] for index in indices])
    js = np.asarray([index[0] for index in indices])
    ks = np.asarray([index[1] for index in indices])

    def residual(theta: np.ndarray) -> np.ndarray:
        w = theta[:rank]
        x = theta[rank:2 * rank]
        y = theta[2 * rank:]
        return (np.power(x[None, :], js[:, None])
                * np.power(y[None, :], ks[:, None])) @ w - target

    initial = np.concatenate((weights, b, c))
    fit = least_squares(residual, initial, method="trf", max_nfev=1000,
                        ftol=1e-13, xtol=1e-13, gtol=1e-13)
    return (fit.x[:rank], fit.x[rank:2 * rank], fit.x[2 * rank:],
            int(fit.nfev))


def _axis_candidate(poly: TernaryHomogeneousPolynomial,
                    moments: dict[tuple[int, int], float], rank: int,
                    axis: str, recurrence: str) -> SparseCandidate:
    degree = poly.degree
    if degree < 2 * rank - 1:
        raise ValueError("Insufficient degree for this annihilating recurrence")
    if axis == "b":
        main = np.asarray([moments[(j, 0)] for j in range(degree + 1)])
        mixed = np.asarray([moments[(j, 1)] for j in range(degree)])
    else:
        main = np.asarray([moments[(0, j)] for j in range(degree + 1)])
        mixed = np.asarray([moments[(1, j)] for j in range(degree)])
    nrows = rank if recurrence == "square" else degree - rank + 1
    hankel = np.asarray([[main[i + j] for j in range(rank)]
                         for i in range(nrows)])
    rhs = -main[rank:rank + nrows]
    q = np.linalg.lstsq(hankel, rhs, rcond=None)[0]
    roots = np.roots(np.concatenate(([1.0], q[::-1])))
    if (len(roots) != rank or not np.all(np.isfinite(roots)) or
            np.max(np.abs(roots.imag)) > 1e-5):
        raise ValueError("Annihilating polynomial has nonreal or invalid roots")
    axis_nodes = np.sort(roots.real)
    vandermonde = np.vander(axis_nodes, N=degree + 1, increasing=True).T
    weights = np.linalg.lstsq(vandermonde, main, rcond=None)[0]
    weighted_other = np.linalg.lstsq(vandermonde[:-1], mixed, rcond=None)[0]
    if np.min(np.abs(weights)) < 1e-14:
        raise ValueError("Extracted weight is too small to pair nodes")
    other_nodes = weighted_other / weights
    if not (np.all(np.isfinite(weights)) and np.all(np.isfinite(other_nodes))):
        raise ValueError("Nonfinite extracted parameters")
    if axis == "b":
        b, c = axis_nodes, other_nodes
    else:
        b, c = other_nodes, axis_nodes
    moment_error, ordinary_error = _reconstruct_errors(
        poly, weights, b, c, moments)
    refined = False
    nfev = 0
    if not (moment_error <= 1e-8 and ordinary_error <= 1e-8):
        weights, b, c, nfev = _refine(poly, weights, b, c, moments)
        moment_error, ordinary_error = _reconstruct_errors(
            poly, weights, b, c, moments)
        refined = True
    if not (math.isfinite(moment_error) and math.isfinite(ordinary_error)):
        raise ValueError("Nonfinite reconstruction error")
    return SparseCandidate(
        rank=rank, axis=axis, recurrence=recurrence,
        weights=np.asarray(weights), b=np.asarray(b), c=np.asarray(c),
        moment_error=moment_error, ordinary_relative_error=ordinary_error,
        refined=refined, nfev=nfev)


def extract_sparse_candidates(poly: TernaryHomogeneousPolynomial,
                              lower_bound: int, *, extra_ranks: int = 2
                              ) -> tuple[list[SparseCandidate], list[dict]]:
    """Try rank lower bound first, then a few larger ranks, using only moments."""
    if lower_bound < 1 or extra_ranks < 0:
        raise ValueError("Invalid rank search bounds")
    moments = _moment_map(poly)
    accepted: list[SparseCandidate] = []
    attempts: list[dict] = []
    maximum = min(lower_bound + extra_ranks, (poly.degree + 1) // 2)
    for rank in range(lower_bound, maximum + 1):
        for axis in ("b", "c"):
            for recurrence in ("square", "all"):
                try:
                    candidate = _axis_candidate(poly, moments, rank, axis,
                                                recurrence)
                    valid = bool(candidate.moment_error <= 1e-8 and
                                 candidate.ordinary_relative_error <= 1e-8)
                    attempts.append({
                        "rank": rank, "axis": axis, "recurrence": recurrence,
                        "status": "accepted" if valid else "residual_failure",
                        "moment_error": candidate.moment_error,
                        "ordinary_relative_error": candidate.ordinary_relative_error,
                        "refined": candidate.refined, "nfev": candidate.nfev,
                    })
                    if valid:
                        accepted.append(candidate)
                except Exception as error:
                    attempts.append({"rank": rank, "axis": axis,
                                     "recurrence": recurrence,
                                     "status": "exception",
                                     "exception_type": type(error).__name__,
                                     "exception": str(error)})
        if accepted:
            break
    accepted.sort(key=lambda item: (item.rank, item.moment_error))
    return accepted, attempts


def embed_full_grid(candidate: SparseCandidate, degree: int) -> dict:
    """Pad inactive nodes and place candidate terms on Gamma's diagonal."""
    rank = candidate.rank
    if rank > degree + 1:
        raise ValueError("Candidate exceeds full-grid dimensions")

    def pad(values: np.ndarray) -> list[float]:
        output = [float(value) for value in values]
        for value in np.linspace(-0.999, 0.999, 2 * degree + 3):
            if len(output) == degree + 1:
                break
            if all(abs(float(value) - used) > 1e-7 for used in output):
                output.append(float(value))
        if len(output) != degree + 1:
            raise RuntimeError("Could not pad nodes to full grid")
        return output

    b = pad(candidate.b)
    c = pad(candidate.c)
    terms = [{"p": i, "q": i, "b": b[i], "c": c[i],
              "weight": {"real": float(candidate.weights[i]), "imag": 0.0}}
             for i in range(rank)]
    return {"grid_m": degree + 1, "grid_n": degree + 1,
            "b": b, "c": c, "terms_data": terms, "terms": rank,
            "gamma_support": [[i, i] for i in range(rank)]}
