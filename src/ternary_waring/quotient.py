"""Quotient algebra basis from affine apolar relations via Gröbner bases.

Given affine (y, z) polynomial relations that vanish on the Waring
factor points, this module computes the finite-dimensional quotient
algebra basis.  Floating-point coefficients from the SVD pipeline are
first cleaned by computing the RREF of the coefficient matrix, which
reveals exact rational relations suitable for a SymPy Gröbner basis.
"""

from collections.abc import Iterable, Mapping
from fractions import Fraction
from typing import Any

import numpy as np
import sympy as sp

from .affine import AffineExponent


def _monomial_grevlex_key(mono: AffineExponent) -> tuple[int, int]:
    """Sort key: descending total degree, then descending y exponent."""
    j, k = mono
    return (-(j + k), -j)


def _monomial_ascending_key(mono: AffineExponent) -> tuple[int, int]:
    """Sort key: increasing total degree, then descending y exponent."""
    j, k = mono
    return (j + k, -j)


def _rref(
    A: np.ndarray, tol: float = 1e-10
) -> tuple[np.ndarray, list[int]]:
    """Compute reduced row echelon form with tolerance."""
    A = A.copy()
    m, n = A.shape
    pivot_cols: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        # Find pivot row
        pivot_row = None
        max_val = 0.0
        for r in range(row, m):
            if abs(A[r, col]) > max_val:
                max_val = abs(A[r, col])
                pivot_row = r
        if max_val < tol:
            continue
        # Swap
        A[[row, pivot_row]] = A[[pivot_row, row]]
        # Normalize
        A[row] /= A[row, col]
        # Eliminate
        for r in range(m):
            if r != row and abs(A[r, col]) > tol:
                A[r] -= A[r, col] * A[row]
        pivot_cols.append(col)
        row += 1
    return A, pivot_cols


def quotient_basis(
    relations: Iterable[Mapping[AffineExponent, Any]],
    rank: int,
    *,
    tolerance: float = 1e-10,
) -> list[AffineExponent]:
    """Compute a monomial basis for the quotient algebra.

    Parameters
    ----------
    relations
        Affine polynomial relations in (y, z) from the `x = 1` chart.
        Coefficients may be floating-point from the SVD pipeline.
    rank
        Expected Waring rank; the quotient algebra must have exactly this
        dimension.
    tolerance
        Numerical tolerance for rank decisions and coefficient cleaning.

    Returns
    -------
    list[AffineExponent]
        Standard monomials sorted by increasing total degree.
        The constant monomial `(0, 0)` is always included.

    Raises
    ------
    ValueError
        If the quotient-algebra dimension does not equal *rank* or if the
        ideal appears to be infinite-dimensional.
    """
    if rank < 1:
        raise ValueError("rank must be a positive integer")

    # Collect all monomials appearing in the relations.
    relation_list: list[dict[AffineExponent, Any]] = []
    all_monomials: set[AffineExponent] = set()
    for rel in relations:
        cleaned: dict[AffineExponent, Any] = {}
        for mono, coeff in rel.items():
            if abs(complex(coeff)) > tolerance:
                cleaned[mono] = coeff
                all_monomials.add(mono)
        if cleaned:
            relation_list.append(cleaned)

    if not relation_list:
        raise ValueError(
            "no non-zero relations provided; "
            "cannot compute a finite-dimensional quotient basis"
        )

    # Sort monomials by descending grevlex so that pivot columns
    # correspond to leading monomials of the Gröbner basis.
    sorted_monomials = sorted(all_monomials, key=_monomial_grevlex_key)

    # Build coefficient matrix.
    num_rels = len(relation_list)
    num_monos = len(sorted_monomials)
    M = np.zeros((num_rels, num_monos), dtype=complex)
    for i, rel in enumerate(relation_list):
        for j, mono in enumerate(sorted_monomials):
            M[i, j] = rel.get(mono, 0.0)

    # Numerical rank check.
    singular_values = np.linalg.svd(M, compute_uv=False)
    numerical_rank = int(np.sum(singular_values > tolerance * max(singular_values[0], 1.0)))
    if numerical_rank < rank:
        raise ValueError(
            f"coefficient matrix rank {numerical_rank} is less than "
            f"expected rank {rank}; the ideal may be too large"
        )

    # RREF reveals which monomials reduce to others.
    M_rref, pivot_cols = _rref(M, tol=tolerance)
    numerical_rref_rank = len(pivot_cols)

    # Non-pivot columns are candidate standard monomials.
    non_pivot_cols = [c for c in range(num_monos) if c not in pivot_cols]

    if len(non_pivot_cols) < rank:
        raise ValueError(
            f"only {len(non_pivot_cols)} standard monomial candidates "
            f"for expected rank {rank}; the ideal may contain 1"
        )

    # Build cleaned (exact rational) relations from the RREF form.
    y, z_sym = sp.symbols("y z")
    sympy_polys: list[sp.Expr] = []
    for row_idx in range(numerical_rref_rank):
        rref_row = M_rref[row_idx]
        # Find the largest-magnitude entry in non-pivot columns to scale.
        non_pivot_entries = [abs(rref_row[c]) for c in non_pivot_cols]
        if not non_pivot_entries:
            continue
        # Convert coefficients to simple rationals via Fraction.limit_denominator.
        terms: list[sp.Expr] = []
        for col_idx in range(num_monos):
            val = rref_row[col_idx]
            if abs(val) < tolerance:
                continue
            val_float = float(val.real)
            f = Fraction(val_float).limit_denominator(10**6)
            rat = sp.Rational(f.numerator, f.denominator)
            j, k = sorted_monomials[col_idx]
            terms.append(rat * y**j * z_sym**k)
        if terms:
            sympy_polys.append(sum(terms))

    if not sympy_polys:
        raise ValueError("could not construct non-zero polynomial relations")

    # Compute Gröbner basis with exact rational arithmetic.
    groebner_exprs = sp.groebner(sympy_polys, y, z_sym, order="grevlex")
    # Extract leading monomial exponents using grevlex order.
    leading_monomials: list[tuple[int, int]] = []
    for g in groebner_exprs:
        if g == 0:
            continue
        # Get leading term with respect to grevlex.
        lt = sp.LT(g, y, z_sym, order="grevlex")
        # Extract y and z exponents.
        lt_expanded = sp.expand(lt)
        j_lead = lt_expanded.as_powers_dict().get(y, 0)
        k_lead = lt_expanded.as_powers_dict().get(z_sym, 0)
        if (j_lead, k_lead) == (0, 0):
            raise ValueError(
                "the ideal contains 1; the quotient algebra has dimension 0"
            )
        leading_monomials.append((j_lead, k_lead))

    # Enumerate standard monomials by increasing total degree.
    standard: list[tuple[int, int]] = []
    max_deg = 0
    while True:
        found_new = False
        for j in range(max_deg, -1, -1):
            k = max_deg - j
            divisible = any(
                j >= j_lm and k >= k_lm for j_lm, k_lm in leading_monomials
            )
            if not divisible:
                standard.append((j, k))
                found_new = True
                if len(standard) > rank:
                    raise ValueError(
                        f"quotient algebra dimension exceeds expected rank "
                        f"{rank}; found at least {len(standard)} standard "
                        f"monomials"
                    )

        if not found_new:
            break

        max_deg += 1
        if max_deg > max(rank * 4, 32):
            raise ValueError(
                f"quotient algebra appears infinite-dimensional; "
                f"could not find a finite basis of dimension {rank}"
            )

    if len(standard) != rank:
        raise ValueError(
            f"quotient algebra dimension {len(standard)} does not match "
            f"expected rank {rank}"
        )

    standard.sort(key=_monomial_ascending_key)

    if (0, 0) not in standard:
        raise ValueError("quotient basis does not include the constant term 1")

    return standard


def multiplication_matrices(
    relations: Iterable[Mapping[AffineExponent, Any]],
    basis: Iterable[AffineExponent],
    *,
    tolerance: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute multiplication matrices :math:`M_y` and :math:`M_z`.

    Parameters
    ----------
    relations
        Affine polynomial relations in (y, z) from the ``x = 1`` chart.
    basis
        Quotient-algebra monomial basis, e.g. from :func:`quotient_basis`.
    tolerance
        Numerical tolerance for coefficient cleaning.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(My, Mz)``, each an ``r × r`` complex matrix where column *j*
        holds the coordinates of ``y * basis[j]`` (resp. ``z * basis[j]``)
        expressed in the given *basis* modulo the Gröbner ideal.

    Raises
    ------
    ValueError
        If a product remainder cannot be expressed in the given *basis*.
    """
    basis_list = list(basis)
    if not basis_list:
        raise ValueError("basis must be non-empty")
    r = len(basis_list)

    # Validate basis entries.
    for mono in basis_list:
        if not isinstance(mono, tuple) or len(mono) != 2:
            raise TypeError("each basis element must be an (y_exp, z_exp) pair")

    # Collect relations and build Gröbner basis (shared logic).
    relation_list: list[dict[AffineExponent, Any]] = []
    all_monomials: set[AffineExponent] = set()
    for rel in relations:
        cleaned: dict[AffineExponent, Any] = {}
        for mono, coeff in rel.items():
            if abs(complex(coeff)) > tolerance:
                cleaned[mono] = coeff
                all_monomials.add(mono)
        if cleaned:
            relation_list.append(cleaned)

    if not relation_list:
        raise ValueError(
            "no non-zero relations provided; cannot compute multiplication matrices"
        )

    sorted_monomials = sorted(all_monomials, key=_monomial_grevlex_key)
    num_rels = len(relation_list)
    num_monos = len(sorted_monomials)
    M = np.zeros((num_rels, num_monos), dtype=complex)
    for i, rel in enumerate(relation_list):
        for j, mono in enumerate(sorted_monomials):
            M[i, j] = rel.get(mono, 0.0)

    M_rref, pivot_cols = _rref(M, tol=tolerance)
    numerical_rref_rank = len(pivot_cols)

    y_sym, z_sym = sp.symbols("y z")
    sympy_polys: list[sp.Expr] = []
    for row_idx in range(numerical_rref_rank):
        rref_row = M_rref[row_idx]
        terms: list[sp.Expr] = []
        for col_idx in range(num_monos):
            val = rref_row[col_idx]
            if abs(val) < tolerance:
                continue
            val_float = float(val.real)
            f = Fraction(val_float).limit_denominator(10**6)
            rat = sp.Rational(f.numerator, f.denominator)
            j, k = sorted_monomials[col_idx]
            terms.append(rat * y_sym**j * z_sym**k)
        if terms:
            sympy_polys.append(sum(terms))

    if not sympy_polys:
        raise ValueError("could not construct non-zero polynomial relations")

    # Compute Gröbner basis.
    GB = sp.groebner(sympy_polys, y_sym, z_sym, order="grevlex")

    # Build multiplication matrices.
    My = np.zeros((r, r), dtype=complex)
    Mz = np.zeros((r, r), dtype=complex)
    basis_set = set(basis_list)

    for col_idx, (bj, bk) in enumerate(basis_list):
        mono_expr = y_sym**bj * z_sym**bk

        # --- My column ---
        y_prod = y_sym * mono_expr
        _, y_rem = GB.reduce(y_prod)
        y_rem_poly = sp.Poly(y_rem, y_sym, z_sym)
        y_rem_dict = y_rem_poly.as_dict()  # {(j_exp, k_exp): coeff}

        # Check that all monomials in the remainder are in the basis.
        for (j_exp, k_exp), coeff in y_rem_dict.items():
            if coeff == 0:
                continue
            if (j_exp, k_exp) not in basis_set:
                raise ValueError(
                    f"y * y^{bj} z^{bk} reduced to monomial "
                    f"y^{j_exp} z^{k_exp} which is not in the basis"
                )

        for row_idx, (rj, rk) in enumerate(basis_list):
            coeff = y_rem_dict.get((rj, rk), sp.Integer(0))
            My[row_idx, col_idx] = complex(sp.N(coeff)) if coeff != 0 else 0.0

        # --- Mz column ---
        z_prod = z_sym * mono_expr
        _, z_rem = GB.reduce(z_prod)
        z_rem_poly = sp.Poly(z_rem, y_sym, z_sym)
        z_rem_dict = z_rem_poly.as_dict()

        for (j_exp, k_exp), coeff in z_rem_dict.items():
            if coeff == 0:
                continue
            if (j_exp, k_exp) not in basis_set:
                raise ValueError(
                    f"z * y^{bj} z^{bk} reduced to monomial "
                    f"y^{j_exp} z^{k_exp} which is not in the basis"
                )

        for row_idx, (rj, rk) in enumerate(basis_list):
            coeff = z_rem_dict.get((rj, rk), sp.Integer(0))
            Mz[row_idx, col_idx] = complex(sp.N(coeff)) if coeff != 0 else 0.0

    return My, Mz