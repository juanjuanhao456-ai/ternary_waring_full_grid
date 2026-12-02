"""Joint-moment sparse candidates when neither coordinate axis separates nodes."""

from __future__ import annotations

import itertools
import math

import numpy as np

from sparse_moment_seed import (
    SparseCandidate, _moment_map, _reconstruct_errors, _refine,
)
from ternary_waring.double_vandermonde_sparse.moments import moment_indices
from ternary_waring.polynomial import TernaryHomogeneousPolynomial


def _basis_degree(rank: int) -> int:
    degree = 0
    while (degree + 1) * (degree + 2) // 2 < rank:
        degree += 1
    return degree


def _monomials(max_degree: int) -> list[tuple[int, int]]:
    return [(total - k, k) for total in range(max_degree + 1)
            for k in range(total + 1)]


def _one_candidate(poly: TernaryHomogeneousPolynomial,
                   moments: dict[tuple[int, int], float], rank: int,
                   mixing: float) -> SparseCandidate:
    basis_degree = _basis_degree(rank)
    if poly.degree < 2 * basis_degree + 1:
        raise ValueError("Insufficient degree for joint multiplication matrices")
    pool = _monomials(basis_degree)

    def hankel(basis: tuple[tuple[int, int], ...], shift: tuple[int, int]) -> np.ndarray:
        return np.asarray([[moments[(a[0] + b[0] + shift[0],
                                     a[1] + b[1] + shift[1])]
                            for b in basis] for a in basis])

    choices = []
    for basis in itertools.combinations(pool, rank):
        h0 = hankel(basis, (0, 0))
        condition = float(np.linalg.cond(h0))
        if math.isfinite(condition):
            choices.append((condition, basis, h0))
    if not choices:
        raise ValueError("No finite moment-Hankel basis")
    condition, basis, h0 = min(choices, key=lambda item: item[0])
    if condition > 1e16:
        raise ValueError("All candidate Hankel bases are numerically singular")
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
        raise ValueError("Joint moment matrices produced nonreal nodes")
    b = b_complex.real
    c = c_complex.real
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(c))):
        raise ValueError("Nonfinite joint nodes")
    order = np.lexsort((c, b))
    b, c = b[order], c[order]
    indices = moment_indices(poly.degree)
    design = np.asarray([[x ** j * y ** k for x, y in zip(b, c)]
                         for j, k in indices])
    target = np.asarray([moments[index] for index in indices])
    weights = np.linalg.lstsq(design, target, rcond=None)[0]
    if not np.all(np.isfinite(weights)):
        raise ValueError("Nonfinite joint weights")
    moment_error, ordinary_error = _reconstruct_errors(poly, weights, b, c, moments)
    refined = False
    nfev = 0
    if not (moment_error <= 1e-8 and ordinary_error <= 1e-8):
        weights, b, c, nfev = _refine(poly, weights, b, c, moments)
        moment_error, ordinary_error = _reconstruct_errors(poly, weights, b, c, moments)
        refined = True
    if not (math.isfinite(moment_error) and math.isfinite(ordinary_error)):
        raise ValueError("Nonfinite joint reconstruction error")
    return SparseCandidate(
        rank=rank, axis="joint", recurrence=f"mixing={mixing}",
        weights=np.asarray(weights), b=np.asarray(b), c=np.asarray(c),
        moment_error=moment_error, ordinary_relative_error=ordinary_error,
        refined=refined, nfev=nfev)


def extract_joint_candidates(poly: TernaryHomogeneousPolynomial,
                             lower_bound: int, *, extra_ranks: int = 2
                             ) -> tuple[list[SparseCandidate], list[dict]]:
    """Recover sparse affine points by jointly diagonalizing moment shifts."""
    moments = _moment_map(poly)
    accepted: list[SparseCandidate] = []
    attempts: list[dict] = []
    for rank in range(lower_bound, lower_bound + extra_ranks + 1):
        if poly.degree < 2 * _basis_degree(rank) + 1:
            attempts.append({"rank": rank, "status": "insufficient_degree"})
            continue
        for mixing in (0.37, 1.13, -0.71):
            try:
                candidate = _one_candidate(poly, moments, rank, mixing)
                valid = bool(candidate.moment_error <= 1e-8 and
                             candidate.ordinary_relative_error <= 1e-8)
                attempts.append({
                    "rank": rank, "mixing": mixing,
                    "status": "accepted" if valid else "residual_failure",
                    "moment_error": candidate.moment_error,
                    "ordinary_relative_error": candidate.ordinary_relative_error,
                    "refined": candidate.refined, "nfev": candidate.nfev,
                })
                if valid:
                    accepted.append(candidate)
            except Exception as error:
                attempts.append({"rank": rank, "mixing": mixing,
                                 "status": "exception",
                                 "exception_type": type(error).__name__,
                                 "exception": str(error)})
        if accepted:
            break
    accepted.sort(key=lambda item: (item.rank, item.moment_error))
    return accepted, attempts
