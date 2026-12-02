"""Joint eigenvalue recovery from commuting multiplication matrices.

Given the multiplication matrices :math:M_y and :math:M_z for the
quotient algebra, this module recovers the affine coordinates of the
Waring factor points via joint eigenvectors.
"""

import numpy as np


def recover_affine_points(
    My: np.ndarray,
    Mz: np.ndarray,
    tol: float = 1e-8,
) -> list[tuple[float, float]]:
    """Recover affine (y, z) points from multiplication matrices.

    Parameters
    ----------
    My
        Multiplication-by-`y` matrix, shape `(r, r)`.
    Mz
        Multiplication-by-`z` matrix, shape `(r, r)`.
    tol
        Absolute tolerance for residual checks and eigenvalue
        distinctness.

    Returns
    -------
    list[tuple[float, float]]
        Recovered points `[(y_1, z_1), ..., (y_r, z_r)]`.

    Raises
    ------
    ValueError
        If `My` eigenvalues are not distinct, or if the `Mz`
        residual is too large for any eigenvector.
    """
    if My.shape != Mz.shape or My.ndim != 2:
        raise ValueError("My and Mz must be square matrices of the same size")
    r = My.shape[0]
    if r == 0:
        return []

    # Eigen-decomposition of My.
    eigvals, eigvecs = np.linalg.eig(My)

    # Check that My eigenvalues are distinct.
    sorted_vals = np.sort(eigvals)
    for i in range(r - 1):
        if abs(sorted_vals[i] - sorted_vals[i + 1]) < tol:
            raise ValueError(
                f"My eigenvalues are not distinct within tolerance {tol}: "
                f"near-repeated value {sorted_vals[i]:.6g}"
            )

    # Check that My and Mz commute (sanity check).
    commutator = My @ Mz - Mz @ My
    if np.linalg.norm(commutator) > tol:
        raise ValueError(
            f"My and Mz do not commute within tolerance {tol}: "
            f"||[My, Mz]|| = {np.linalg.norm(commutator):.2e}"
        )

    points: list[tuple[float, float]] = []

    for col in range(r):
        y_val = eigvals[col]
        v = eigvecs[:, col]

        # Rayleigh quotient for z.
        vh = v.conj().T
        vhv = vh @ v
        if abs(vhv) < tol:
            raise ValueError(f"eigenvector {col} has near-zero norm")
        z_val = (vh @ Mz @ v) / vhv

        # Residual check: Mz @ v should equal z_val * v.
        residual = np.linalg.norm(Mz @ v - z_val * v)
        if residual > tol:
            raise ValueError(
                f"joint eigenpair check failed for y={y_val:.6g}: "
                f"||Mz v - z v|| = {residual:.2e} > tol = {tol}"
            )

        # Clean near-zero imaginary parts.
        y_real = float(y_val.real)
        z_real = float(z_val.real)
        if abs(y_val.imag) > tol or abs(z_val.imag) > tol:
            raise ValueError(
                f"recovered point ({y_val:.6g}, {z_val:.6g}) has "
                f"significant imaginary part"
            )

        points.append((y_real, z_real))

    return points
