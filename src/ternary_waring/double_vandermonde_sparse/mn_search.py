"""Exhaustive grid-size search for Double Vandermonde decomposition."""

from dataclasses import dataclass, field
from numbers import Integral

from ..polynomial import TernaryHomogeneousPolynomial
from .solver import (
    DoubleVandermondeSparseResult,
    solve_double_vandermonde_polynomial_auto_init,
)
from .variable_projection import _validate_optimizer_gtol


@dataclass
class DoubleVandermondeMNSearchResult(DoubleVandermondeSparseResult):
    """Selected sparse result plus diagnostics for every tested grid."""

    selected_m: int = 0
    selected_n: int = 0
    grid_history: list[dict[str, object]] = field(default_factory=list)


def _validate_grid_maximum(value: object, *, name: str) -> int:
    """Return a positive integer grid maximum, rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _validate_rank_lower_bound(value: object) -> int | None:
    """Return a nonnegative integer rank lower bound when supplied."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("rank_lower_bound must be a nonnegative integer or None")
    return int(value)


def _skipped_grid_record(m: int, n: int, reason: str) -> dict[str, object]:
    """Return an explicit diagnostic record for one unevaluated grid."""
    return {
        "m": m,
        "n": n,
        "success": None,
        "nnz": None,
        "moment_residual": None,
        "polynomial_residual": None,
        "best_initialization_index": None,
        "evaluated": False,
        "skip_reason": reason,
    }


def solve_double_vandermonde_auto_mn(
    poly: TernaryHomogeneousPolynomial,
    max_m: int,
    max_n: int,
    *,
    n_starts: int = 8,
    seed: int = 2026,
    init_scale: float = 1.0,
    residual_tol: float = 1e-8,
    rank_lower_bound: int | None = None,
    catalecticant_guided_pruning: bool = False,
    adaptive_multistart: bool = False,
    optimizer_gtol: float = 1e-8,
) -> DoubleVandermondeMNSearchResult:
    """Evaluate every grid through ``max_m,max_n`` and select the sparsest.

    Every candidate delegates to the existing automatic-initialization
    polynomial solver.  Successful candidates are ordered by ``nnz``, then
    by ``m*n``, ``m+n``, and moment residual.  If no candidate succeeds, the
    smallest-residual failure is returned for diagnosis.  Catalecticant-guided
    pruning is opt-in and requires an externally supplied rank lower bound;
    the default path remains exhaustive.
    """
    max_m = _validate_grid_maximum(max_m, name="max_m")
    max_n = _validate_grid_maximum(max_n, name="max_n")
    rank_lower_bound = _validate_rank_lower_bound(rank_lower_bound)
    optimizer_gtol = _validate_optimizer_gtol(optimizer_gtol)
    if not isinstance(catalecticant_guided_pruning, bool):
        raise TypeError("catalecticant_guided_pruning must be a boolean")
    if not isinstance(adaptive_multistart, bool):
        raise TypeError("adaptive_multistart must be a boolean")
    candidates: list[tuple[int, int, DoubleVandermondeSparseResult]] = []
    grid_history: list[dict[str, object]] = []
    certified_structural_key: tuple[int, int] | None = None

    for m in range(1, max_m + 1):
        for n in range(1, max_n + 1):
            structural_key = (m * n, m + n)
            if catalecticant_guided_pruning and rank_lower_bound is not None:
                if m * n < rank_lower_bound:
                    grid_history.append(
                        _skipped_grid_record(m, n, "capacity_below_rank_lower_bound")
                    )
                    continue
                if (
                    certified_structural_key is not None
                    and structural_key > certified_structural_key
                ):
                    grid_history.append(
                        _skipped_grid_record(
                            m, n, "structurally_worse_than_certified_candidate"
                        )
                    )
                    continue

            candidate = solve_double_vandermonde_polynomial_auto_init(
                poly,
                m=m,
                n=n,
                n_starts=n_starts,
                seed=seed,
                init_scale=init_scale,
                residual_tol=residual_tol,
                rank_lower_bound=rank_lower_bound,
                adaptive_multistart=adaptive_multistart,
                optimizer_gtol=optimizer_gtol,
            )
            candidates.append((m, n, candidate))
            grid_history.append(
                {
                    "m": m,
                    "n": n,
                    "success": candidate.success,
                    "nnz": candidate.nnz,
                    "moment_residual": candidate.residual_norm,
                    "polynomial_residual": candidate.polynomial_residual,
                    "best_initialization_index": (
                        candidate.best_initialization_index
                    ),
                    "requested_n_starts": getattr(
                        candidate, "requested_n_starts", n_starts
                    ),
                    "executed_n_starts": getattr(
                        candidate, "executed_n_starts", n_starts
                    ),
                    "adaptive_multistart": getattr(
                        candidate, "adaptive_multistart", False
                    ),
                    "early_stopped": getattr(
                        candidate, "early_stopped", False
                    ),
                    "early_stop_stage": getattr(
                        candidate, "early_stop_stage", None
                    ),
                    "early_stop_reason": getattr(
                        candidate, "early_stop_reason", None
                    ),
                    "evaluated": True,
                    "skip_reason": None,
                }
            )

            if (
                catalecticant_guided_pruning
                and rank_lower_bound is not None
                and candidate.success
                and candidate.nnz == rank_lower_bound
                and (
                    certified_structural_key is None
                    or structural_key < certified_structural_key
                )
            ):
                certified_structural_key = structural_key

    if not candidates:
        raise ValueError(
            "rank_lower_bound exceeds every candidate grid capacity; "
            "no grid was evaluated"
        )

    successful = [item for item in candidates if item[2].success]
    if successful:
        selected_m, selected_n, selected = min(
            successful,
            key=lambda item: (
                item[2].nnz,
                item[0] * item[1],
                item[0] + item[1],
                item[2].residual_norm,
            ),
        )
        message = (
            f"Selected successful grid ({selected_m}, {selected_n}) from "
            f"{len(candidates)} candidates: {selected.message}"
        )
    else:
        selected_m, selected_n, selected = min(
            candidates, key=lambda item: item[2].residual_norm
        )
        message = (
            f"All {len(candidates)} grids failed; selected minimum-residual "
            f"grid ({selected_m}, {selected_n})."
        )

    for record in grid_history:
        record["selected"] = bool(
            record["m"] == selected_m and record["n"] == selected_n
        )

    return DoubleVandermondeMNSearchResult(
        success=selected.success,
        b=selected.b.copy(),
        c=selected.c.copy(),
        Gamma=selected.Gamma.copy(),
        support=tuple(selected.support),
        nnz=selected.nnz,
        residual_norm=selected.residual_norm,
        best_restart=selected.best_restart,
        history=list(selected.history),
        message=message,
        reconstructed=selected.reconstructed,
        polynomial_residual=selected.polynomial_residual,
        best_initialization_index=selected.best_initialization_index,
        requested_n_starts=getattr(selected, "requested_n_starts", n_starts),
        executed_n_starts=getattr(selected, "executed_n_starts", n_starts),
        adaptive_multistart=getattr(selected, "adaptive_multistart", False),
        early_stopped=getattr(selected, "early_stopped", False),
        early_stop_stage=getattr(selected, "early_stop_stage", None),
        early_stop_reason=getattr(selected, "early_stop_reason", None),
        selected_m=selected_m,
        selected_n=selected_n,
        grid_history=grid_history,
    )
