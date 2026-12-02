"""Adaptive joint-moment extraction with a rank-checked monomial basis."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr

from sparse_moment_seed import _moment_map, _reconstruct_errors, _refine
from ternary_waring.double_vandermonde_sparse.moments import moment_indices
from ternary_waring.polynomial import TernaryHomogeneousPolynomial


@dataclass
class AdaptiveCandidate:
    rank: int
    basis_degree: int
    mixing: float
    weights: np.ndarray
    b: np.ndarray
    c: np.ndarray
    moment_error: float
    ordinary_relative_error: float
    refined: bool
    nfev: int


def _monomials(max_degree: int) -> list[tuple[int, int]]:
    return [(total - k, k) for total in range(max_degree + 1)
            for k in range(total + 1)]


def _candidate(poly: TernaryHomogeneousPolynomial,
               moments: dict[tuple[int, int], float], rank: int,
               basis_degree: int, mixing: float) -> AdaptiveCandidate:
    if poly.degree < 2 * basis_degree + 1:
        raise ValueError("Input lacks moments for shifted Hankel blocks")
    pool = _monomials(basis_degree)
    if len(pool) < rank:
        raise ValueError("Monomial pool is smaller than target rank")

    def hankel(basis: list[tuple[int, int]], shift: tuple[int, int]) -> np.ndarray:
        return np.asarray([[moments[(a[0] + b[0] + shift[0],
                                     a[1] + b[1] + shift[1])]
                            for b in basis] for a in basis])

    full = hankel(pool, (0, 0))
    _, _, pivots = qr(full, pivoting=True, mode="economic")
    basis = [pool[int(index)] for index in pivots[:rank]]
    h0 = hankel(basis, (0, 0))
    condition = float(np.linalg.cond(h0))
    if not math.isfinite(condition) or condition > 1e16:
        raise ValueError("No numerically invertible rank-sized Hankel basis")
    hb = hankel(basis, (1, 0))
    hc = hankel(basis, (0, 1))
    xb = np.linalg.solve(h0, hb)
    xc = np.linalg.solve(h0, hc)
    _, eigenvectors = np.linalg.eig(xb + mixing * xc)
    inverse = np.linalg.inv(eigenvectors)
    b_complex = np.diag(inverse @ xb @ eigenvectors)
    c_complex = np.diag(inverse @ xc @ eigenvectors)
    if (np.max(np.abs(b_complex.imag)) > 1e-5 or
            np.max(np.abs(c_complex.imag)) > 1e-5):
        raise ValueError("Joint eigenvectors produced nonreal nodes")
    b, c = b_complex.real, c_complex.real
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(c))):
        raise ValueError("Joint eigenvectors produced nonfinite nodes")
    order = np.lexsort((c, b))
    b, c = b[order], c[order]
    indices = moment_indices(poly.degree)
    design = np.asarray([[x ** j * y ** k for x, y in zip(b, c)]
                         for j, k in indices])
    target = np.asarray([moments[index] for index in indices])
    weights = np.linalg.lstsq(design, target, rcond=None)[0]
    if not np.all(np.isfinite(weights)):
        raise ValueError("Nonfinite least-squares weights")
    moment_error, ordinary_error = _reconstruct_errors(poly, weights, b, c, moments)
    refined = False
    nfev = 0
    if not (moment_error <= 1e-8 and ordinary_error <= 1e-8):
        weights, b, c, nfev = _refine(poly, weights, b, c, moments)
        moment_error, ordinary_error = _reconstruct_errors(poly, weights, b, c,
                                                            moments)
        refined = True
    if not (math.isfinite(moment_error) and math.isfinite(ordinary_error)):
        raise ValueError("Nonfinite reconstruction error")
    return AdaptiveCandidate(
        rank=rank, basis_degree=basis_degree, mixing=mixing,
        weights=np.asarray(weights), b=np.asarray(b), c=np.asarray(c),
        moment_error=moment_error, ordinary_relative_error=ordinary_error,
        refined=refined, nfev=nfev)


def extract_adaptive_candidates(poly: TernaryHomogeneousPolynomial,
                                lower_bound: int, *, extra_ranks: int = 0
                                ) -> tuple[list[AdaptiveCandidate], list[dict]]:
    """Increase basis degree until a rank-sized moment block is usable."""
    if lower_bound < 1 or extra_ranks < 0:
        raise ValueError("Invalid rank search bounds")
    moments = _moment_map(poly)
    attempts: list[dict] = []
    for rank in range(lower_bound, lower_bound + extra_ranks + 1):
        minimum = 0
        while (minimum + 1) * (minimum + 2) // 2 < rank:
            minimum += 1
        for basis_degree in range(minimum, (poly.degree - 1) // 2 + 1):
            accepted: list[AdaptiveCandidate] = []
            for mixing in (0.37, 1.13, -0.71):
                try:
                    candidate = _candidate(poly, moments, rank, basis_degree,
                                           mixing)
                    valid = bool(candidate.moment_error <= 1e-8 and
                                 candidate.ordinary_relative_error <= 1e-8)
                    attempts.append({
                        "rank": rank, "basis_degree": basis_degree,
                        "mixing": mixing,
                        "status": "accepted" if valid else "residual_failure",
                        "moment_error": candidate.moment_error,
                        "ordinary_relative_error": candidate.ordinary_relative_error,
                        "refined": candidate.refined, "nfev": candidate.nfev,
                    })
                    if valid:
                        accepted.append(candidate)
                except Exception as error:
                    attempts.append({
                        "rank": rank, "basis_degree": basis_degree,
                        "mixing": mixing, "status": "exception",
                        "exception_type": type(error).__name__,
                        "exception": str(error),
                    })
            if accepted:
                accepted.sort(key=lambda row: row.moment_error)
                return accepted, attempts
    return [], attempts
