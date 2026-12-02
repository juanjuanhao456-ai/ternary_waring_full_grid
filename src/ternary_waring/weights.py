"""Weight recovery from affine Waring points.

Given the original homogeneous polynomial and the recovered affine
points, this module solves for the Waring weights via a moment
Vandermonde linear system.  Supports x, y, and z affine charts.
"""

import numpy as np

from .multi_index import ternary_monomials
from .polynomial import TernaryHomogeneousPolynomial


_CHART_COORDINATE_INDICES = {
    "x": (1, 2),  # (y, z) when x=1
    "y": (0, 2),  # (x, z) when y=1
    "z": (0, 1),  # (x, y) when z=1
}


def affine_point_to_factor(
    point: tuple[float, float],
    chart: str = "x",
) -> tuple[float, float, float]:
    """Convert an affine point to a full projective factor.

    Parameters
    ----------
    point
        Affine coordinates ``(u, v)``.
    chart
        Affine chart: ``"x"``, ``"y"``, or ``"z"``.

    Returns
    -------
    tuple[float, float, float]
        Full factor ``(a, b, c)`` in homogeneous coordinates.

    Raises
    ------
    ValueError
        If *chart* is not one of ``"x"``, ``"y"``, ``"z"``.
    """
    if chart not in _CHART_COORDINATE_INDICES:
        raise ValueError(f"chart must be one of 'x', 'y', 'z', got {chart!r}")

    u, v = point
    if chart == "x":
        return (1.0, float(u), float(v))
    elif chart == "y":
        return (float(u), 1.0, float(v))
    else:  # chart == "z"
        return (float(u), float(v), 1.0)


def recover_weights(
    poly: TernaryHomogeneousPolynomial,
    affine_points: list[tuple[float, float]],
    chart: str = "x",
) -> list[complex]:
    """Recover Waring weights from affine factor points.

    Parameters
    ----------
    poly
        Original homogeneous ternary polynomial.
    affine_points
        Recovered affine points ``[(u_1, v_1), ..., (u_r, v_r)]``.
    chart
        Affine chart: ``"x"``, ``"y"``, or ``"z"``.

    Returns
    -------
    list[complex]
        Recovered weights ``[lambda_1, ..., lambda_r]``.

    Raises
    ------
    ValueError
        If *chart* is not supported or the linear system is
        inconsistent.
    """
    if chart not in _CHART_COORDINATE_INDICES:
        raise ValueError(f"chart must be one of 'x', 'y', 'z', got {chart!r}")

    if not affine_points:
        return []

    # Convert affine points to full factors.
    factors = [affine_point_to_factor(p, chart) for p in affine_points]

    degree = poly.degree
    monomials = ternary_monomials(degree)
    moments = np.asarray(poly.normalized_vector(), dtype=complex)

    # Build Vandermonde matrix: V[alpha, s] = a_s^i * b_s^j * c_s^k
    num_eqs = len(monomials)
    r = len(affine_points)
    V = np.ones((num_eqs, r), dtype=complex)
    for row, (i, j, k) in enumerate(monomials):
        for col, (a, b, c) in enumerate(factors):
            V[row, col] = (a ** i) * (b ** j) * (c ** k)

    # Solve V @ lambdas = moments via least squares.
    result = np.linalg.lstsq(V, moments, rcond=None)
    weights = result[0]
    residuals = result[1]

    if len(residuals) > 0:
        residual_norm = float(np.sqrt(residuals[0])) if residuals[0] > 0 else 0.0
    else:
        residual_norm = float(np.linalg.norm(V @ weights - moments))

    if residual_norm > 1e-6:
        raise ValueError(
            f"weight recovery residual too large: {residual_norm:.2e}"
        )

    return [complex(w) for w in weights]


def reconstruct_from_affine_points(
    degree: int,
    affine_points: list[tuple[float, float]],
    weights: list[complex],
    chart: str = "x",
) -> "TernaryHomogeneousPolynomial":
    """Reconstruct a polynomial from affine points and weights.

    Parameters
    ----------
    degree
        Homogeneous degree of the polynomial.
    affine_points
        Affine points ``[(u_1, v_1), ..., (u_r, v_r)]``.
    weights
        Waring weights ``[lambda_1, ..., lambda_r]``.
    chart
        Affine chart: ``"x"``, ``"y"``, or ``"z"``.

    Returns
    -------
    TernaryHomogeneousPolynomial
        The reconstructed polynomial.

    Raises
    ------
    ValueError
        If *chart* is not supported or lengths mismatch.
    """
    if chart not in _CHART_COORDINATE_INDICES:
        raise ValueError(f"chart must be one of 'x', 'y', 'z', got {chart!r}")

    if len(affine_points) != len(weights):
        raise ValueError(
            f"number of points ({len(affine_points)}) must equal "
            f"number of weights ({len(weights)})"
        )

    factors = [affine_point_to_factor(p, chart) for p in affine_points]

    from .synthetic import generate_waring_polynomial

    return generate_waring_polynomial(degree, weights, factors)


def decomposition_residual(
    original: TernaryHomogeneousPolynomial,
    reconstructed: TernaryHomogeneousPolynomial,
) -> float:
    """Relative 2-norm error between ordinary coefficient vectors.

    Parameters
    ----------
    original
        The original polynomial.
    reconstructed
        The reconstructed polynomial.

    Returns
    -------
    float
        ``||v_orig - v_recon|| / max(||v_orig||, epsilon)``
        where *epsilon* guards against division by zero.
    """
    v_orig = np.asarray(original.ordinary_vector(), dtype=complex)
    v_recon = np.asarray(reconstructed.ordinary_vector(), dtype=complex)

    diff_norm = float(np.linalg.norm(v_orig - v_recon))
    orig_norm = float(np.linalg.norm(v_orig))
    epsilon = float(np.finfo(float).eps)

    if orig_norm < epsilon:
        if diff_norm < epsilon:
            return 0.0
        return float("inf")

    return diff_norm / orig_norm
