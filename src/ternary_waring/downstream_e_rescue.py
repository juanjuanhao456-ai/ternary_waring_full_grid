"""Downstream E_joint_eigen reuse for C-coordinate-rescue checkpoints.

For each C-coordinate-rescue checkpoint whose transformed polynomial
escaped the quotient-basis stage but failed downstream at
``E_joint_eigen``, this module rebuilds the quotient algebra of the
escaping coordinate transform and re-applies the joint-eigenvalue
rescue strategies from :mod:`ternary_waring.joint_eigen_experiments`:

    Strategy 0: My-only eigenvectors
    Strategy A: adaptive My/Mz selection (larger eigengap)
    Strategy B: fixed linear-combination search M = alpha*My + beta*Mz

A case is declared rescued only when the recovered decomposition
inverse-maps back to the original coordinates and passes the
reconstruction residual check against the original polynomial.

This module does **not** modify solver.py, quotient.py, affine.py,
apolar.py, joint_eigen.py, or weights.py.
"""

import csv
import hashlib
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

for _blas_env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_env_var, "1")

import numpy as np

from .affine import dehomogenize_relations
from .apolar import apolar_relations
from .benchmark_generators import generate_synthetic_case
from .coordinate_rescue_experiments import (
    TRANSFORM_MATRICES,
    _inverse_map_decomposition,
    file_sha256,
    transform_polynomial,
)
from .joint_eigen_experiments import (
    FIXED_COEFFICIENTS,
    _min_eigenvalue_gap,
    run_strategy_0_my_only,
    run_strategy_A_adaptive,
    run_strategy_B_linear_combination,
)
from .quotient import multiplication_matrices, quotient_basis
from .solver import WaringResult, candidate_chart_values, candidate_p_values
from .weights import (
    decomposition_residual,
    reconstruct_from_affine_points,
    recover_weights,
)

CHECKPOINT_VERSION = 1
_CODE_VERSION = "13A.1.0"

DEFAULT_SOURCE_DIR = "results/quotient_coordinate_rescue_seed2027_clean"
DEFAULT_GLOBAL_SEED = 2027
DEFAULT_RESIDUAL_TOL = 1e-10
DEFAULT_EIGEN_TOL = 1e-8


# ---------------------------------------------------------------------------
# Source checkpoint selection
# ---------------------------------------------------------------------------

def _source_checkpoint_dir(source_dir: str) -> str:
    return os.path.join(source_dir, "checkpoints")


def load_source_checkpoint(source_dir: str, case_id: str) -> dict | None:
    """Load one completed C-coordinate-rescue checkpoint without
    re-validating the upstream experiment fingerprint."""
    path = os.path.join(_source_checkpoint_dir(source_dir), f"{case_id}.json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None
    if data.get("completed") is not True:
        return None
    return data


def select_downstream_cases(
    source_dir: str,
    *,
    e_stage_only: bool = True,
) -> list[dict]:
    """Select escaped-but-unrescued cases from C-rescue checkpoints.

    With ``e_stage_only=True`` only cases whose downstream failure
    stage starts with ``E_`` are selected (the joint-eigenvalue reuse
    target).  Otherwise every escaped-but-unrescued case is selected.
    """
    cases: list[dict] = []
    cdir = _source_checkpoint_dir(source_dir)
    if not os.path.isdir(cdir):
        return cases
    for name in sorted(os.listdir(cdir)):
        if not name.endswith(".json"):
            continue
        case_id = name[:-5]
        data = load_source_checkpoint(source_dir, case_id)
        if data is None:
            continue
        if not data.get("c_stage_escaped", False):
            continue
        if data.get("full_rescued", False):
            continue
        stage = data.get("downstream_failure_stage") or ""
        if e_stage_only and not stage.startswith("E_"):
            continue
        cases.append(data)
    return cases


def _parse_case_index(case_id: str) -> int:
    try:
        return int(case_id.split("_i")[-1])
    except (ValueError, IndexError):
        return 0


def _escape_transform_candidates(checkpoint: dict) -> list[str]:
    """Return escaping transform ids in deterministic attempt order."""
    ids: list[str] = []
    for ar in checkpoint.get("attempt_results") or []:
        if ar.get("c_stage_passed") and not ar.get("solver_success"):
            transform_id = ar.get("transform_id")
            if transform_id and transform_id not in ids:
                ids.append(transform_id)
    first = checkpoint.get("first_c_escape_transform") or ""
    if first and first not in ids:
        ids.append(first)
    return ids


def _transform_matrix_by_id() -> dict[str, np.ndarray]:
    return {tm["id"]: np.array(tm["A"], dtype=float) for tm in TRANSFORM_MATRICES}


# ---------------------------------------------------------------------------
# Experiment fingerprint
# ---------------------------------------------------------------------------

def _sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_downstream_e_fingerprint(
    *,
    source_dir: str,
    expected_case_count: int,
    residual_tol: float,
    case_timeout_seconds: float | None,
    coefficient_grid: list[tuple[float, float]] | None = None,
) -> str:
    """Fingerprint all inputs that define the downstream-E reuse run."""
    if coefficient_grid is None:
        coefficient_grid = FIXED_COEFFICIENTS
    manifest: dict[str, str] = {}
    cdir = _source_checkpoint_dir(source_dir)
    if os.path.isdir(cdir):
        for name in sorted(os.listdir(cdir)):
            if name.endswith(".json"):
                manifest[name[:-5]] = file_sha256(os.path.join(cdir, name))
    return _sha256_json({
        "code_version": _CODE_VERSION,
        "source_dir": os.path.abspath(source_dir),
        "source_checkpoint_manifest": manifest,
        "expected_case_count": expected_case_count,
        "residual_tol": residual_tol,
        "case_timeout_seconds": case_timeout_seconds,
        "coefficient_grid": [list(pair) for pair in coefficient_grid],
    })


# ---------------------------------------------------------------------------
# Quotient-algebra reconstruction for the escaping transform
# ---------------------------------------------------------------------------

def find_escape_combos(
    transformed_poly: Any,
    true_rank: int,
) -> list[tuple[str, int, np.ndarray, np.ndarray, list]]:
    """Recompute quotient-algebra combos that pass the C stage.

    Enumerates charts and Catalecticant splits in the same order as
    :func:`ternary_waring.solver.solve_waring` and returns
    ``(chart, p, My, Mz, basis)`` for every combination where
    ``quotient_basis`` and ``multiplication_matrices`` succeed.
    """
    combos: list[tuple[str, int, np.ndarray, np.ndarray, list]] = []
    for chart in candidate_chart_values():
        for p_val in candidate_p_values(transformed_poly.degree):
            try:
                relations, _ = apolar_relations(transformed_poly, p_val)
                affine_relations = dehomogenize_relations(relations, chart=chart)
                basis = quotient_basis(affine_relations, true_rank)
                My, Mz = multiplication_matrices(affine_relations, basis)
            except Exception:
                continue
            combos.append((chart, p_val, My, Mz, basis))
    return combos


def _run_strategy(
    strategy_name: str,
    My: np.ndarray,
    Mz: np.ndarray,
    tol: float,
) -> tuple[list[tuple[float, float]], float, float, float, str, int] | None:
    """Normalize the three E-rescue strategies to one return shape.

    Returns ``(points, joint_eigen_residual, alpha, beta, used_matrix,
    combination_attempts)`` or ``None`` when the strategy fails.
    """
    if strategy_name == "strategy_0":
        out = run_strategy_0_my_only(My, Mz, tol)
        if out is None:
            return None
        points, max_res, used = out
        return points, max_res, 1.0, 0.0, used, 0
    if strategy_name == "strategy_A":
        out = run_strategy_A_adaptive(My, Mz, tol)
        if out is None:
            return None
        points, max_res, used = out
        alpha = 1.0 if used == "My" else 0.0
        beta = 0.0 if used == "My" else 1.0
        return points, max_res, alpha, beta, used, 0
    out = run_strategy_B_linear_combination(My, Mz, tol=tol)
    if out is None:
        return None
    points, max_res, used, alpha, beta, n_attempts = out
    return points, max_res, float(alpha), float(beta), used, n_attempts


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class DownstreamAttemptRow:
    case_id: str
    transform_id: str
    combo_index: int
    chart: str
    p: int
    strategy: str
    rescued: bool = False
    alpha: float | None = None
    beta: float | None = None
    used_matrix: str = ""
    min_gap_used: float | None = None
    joint_eigen_residual: float | None = None
    weight_recovery_success: bool = False
    reconstruction_residual: float | None = None
    original_space_success: bool = False
    original_space_residual: float | None = None
    runtime_seconds: float = 0.0
    error_message: str = ""


@dataclass
class DownstreamERescueResult:
    case_id: str
    degree: int
    true_rank: int
    downstream_failure_stage: str = ""
    rescued: bool = False
    escape_transform_used: str = ""
    escape_chart: str = ""
    escape_p: int | None = None
    best_strategy: str = ""
    best_alpha: float | None = None
    best_beta: float | None = None
    combination_attempts: int = 0
    transformed_residual: float | None = None
    original_space_residual: float | None = None
    runtime_seconds: float = 0.0
    error_message: str = ""
    worker_error: bool = False
    worker_exception_type: str = ""
    worker_exception_message: str = ""
    timed_out: bool = False
    timeout_seconds: float | None = None
    attempt_rows: list[DownstreamAttemptRow] = field(default_factory=list)


@dataclass
class DownstreamERescueRun:
    """Aggregate outcome for a parallel downstream-E reuse invocation."""

    completed_results: list[DownstreamERescueResult] = field(default_factory=list)
    timed_out_results: list[DownstreamERescueResult] = field(default_factory=list)
    worker_error_results: list[DownstreamERescueResult] = field(default_factory=list)
    expected_case_count: int = 0

    @property
    def all_results(self) -> list[DownstreamERescueResult]:
        return (
            self.completed_results
            + self.timed_out_results
            + self.worker_error_results
        )

    @property
    def is_complete(self) -> bool:
        return (
            len(self.completed_results) == self.expected_case_count
            and not self.timed_out_results
            and not self.worker_error_results
        )


# ---------------------------------------------------------------------------
# Single-case downstream E reuse
# ---------------------------------------------------------------------------

def run_downstream_e_rescue_on_case(
    checkpoint: dict,
    *,
    global_seed: int = DEFAULT_GLOBAL_SEED,
    residual_tol: float = DEFAULT_RESIDUAL_TOL,
    tol: float = DEFAULT_EIGEN_TOL,
) -> DownstreamERescueResult:
    """Apply the E-rescue strategies to one escaped-but-unrescued case."""
    case_id = checkpoint["case_id"]
    degree = int(checkpoint["degree"])
    true_rank = int(checkpoint["true_rank"])
    ci = _parse_case_index(case_id)

    result = DownstreamERescueResult(
        case_id=case_id,
        degree=degree,
        true_rank=true_rank,
        downstream_failure_stage=checkpoint.get("downstream_failure_stage") or "",
    )

    try:
        sc = generate_synthetic_case(degree, true_rank, global_seed, ci)
        original_poly = sc.polynomial
    except Exception as exc:
        result.error_message = f"regeneration_failed: {exc}"
        return result

    matrices = _transform_matrix_by_id()
    start = time.perf_counter()

    for transform_id in _escape_transform_candidates(checkpoint):
        A = matrices.get(transform_id)
        if A is None:
            continue
        try:
            transformed_poly = transform_polynomial(original_poly, A)
        except Exception as exc:
            result.attempt_rows.append(DownstreamAttemptRow(
                case_id=case_id, transform_id=transform_id, combo_index=-1,
                chart="", p=0, strategy="none",
                error_message=f"transform_failed: {exc}",
            ))
            continue

        combos = find_escape_combos(transformed_poly, true_rank)
        for combo_index, (chart, p_val, My, Mz, basis) in enumerate(combos):
            for strategy_name in ("strategy_0", "strategy_A", "strategy_B"):
                t0 = time.perf_counter()
                try:
                    out = _run_strategy(strategy_name, My, Mz, tol)
                except Exception as exc:
                    dt = time.perf_counter() - t0
                    result.attempt_rows.append(DownstreamAttemptRow(
                        case_id=case_id, transform_id=transform_id,
                        combo_index=combo_index, chart=chart, p=p_val,
                        strategy=strategy_name, runtime_seconds=dt,
                        error_message=f"strategy_failed: {exc}",
                    ))
                    continue
                dt = time.perf_counter() - t0

                if out is None:
                    result.attempt_rows.append(DownstreamAttemptRow(
                        case_id=case_id, transform_id=transform_id,
                        combo_index=combo_index, chart=chart, p=p_val,
                        strategy=strategy_name, runtime_seconds=dt,
                        error_message="joint_eigen_failed",
                    ))
                    continue

                points, max_res, alpha, beta, used, n_attempts = out
                try:
                    min_gap = _min_eigenvalue_gap(
                        np.linalg.eigvals(alpha * My + beta * Mz), tol)
                except Exception:
                    min_gap = None

                try:
                    weights = recover_weights(
                        transformed_poly, points, chart=chart)
                    reconstructed = reconstruct_from_affine_points(
                        transformed_poly.degree, points, weights, chart=chart)
                    t_resid = decomposition_residual(
                        transformed_poly, reconstructed)
                except Exception as exc:
                    result.attempt_rows.append(DownstreamAttemptRow(
                        case_id=case_id, transform_id=transform_id,
                        combo_index=combo_index, chart=chart, p=p_val,
                        strategy=strategy_name, alpha=alpha, beta=beta,
                        used_matrix=used, min_gap_used=min_gap,
                        joint_eigen_residual=max_res, runtime_seconds=dt,
                        error_message=f"downstream_pipeline: {exc}",
                    ))
                    continue

                if not np.isfinite(t_resid) or t_resid >= residual_tol:
                    result.attempt_rows.append(DownstreamAttemptRow(
                        case_id=case_id, transform_id=transform_id,
                        combo_index=combo_index, chart=chart, p=p_val,
                        strategy=strategy_name, alpha=alpha, beta=beta,
                        used_matrix=used, min_gap_used=min_gap,
                        joint_eigen_residual=max_res,
                        weight_recovery_success=False,
                        reconstruction_residual=t_resid,
                        runtime_seconds=dt,
                        error_message="transformed_residual_too_large",
                    ))
                    continue

                waring_result = WaringResult(
                    rank=true_rank,
                    p=p_val,
                    chart=chart,
                    affine_points=points,
                    weights=weights,
                    quotient_basis=basis,
                    My=My,
                    Mz=Mz,
                    reconstructed=reconstructed,
                    residual=t_resid,
                )
                orig_ok, orig_resid, _ = _inverse_map_decomposition(
                    waring_result, A, original_poly, residual_tol)

                result.attempt_rows.append(DownstreamAttemptRow(
                    case_id=case_id, transform_id=transform_id,
                    combo_index=combo_index, chart=chart, p=p_val,
                    strategy=strategy_name, alpha=alpha, beta=beta,
                    used_matrix=used, min_gap_used=min_gap,
                    joint_eigen_residual=max_res,
                    weight_recovery_success=True,
                    reconstruction_residual=t_resid,
                    original_space_success=orig_ok,
                    original_space_residual=orig_resid,
                    runtime_seconds=dt,
                    error_message="" if orig_ok else "original_space_residual_too_large",
                ))

                if orig_ok:
                    result.rescued = True
                    result.escape_transform_used = transform_id
                    result.escape_chart = chart
                    result.escape_p = p_val
                    result.best_strategy = strategy_name
                    result.best_alpha = alpha
                    result.best_beta = beta
                    result.combination_attempts = n_attempts
                    result.transformed_residual = t_resid
                    result.original_space_residual = orig_resid
                    result.runtime_seconds = time.perf_counter() - start
                    return result

    result.runtime_seconds = time.perf_counter() - start
    if not result.rescued:
        result.error_message = "no_strategy_rescued_case"
    return result


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------

def _checkpoint_dir(output_dir: str) -> str:
    return os.path.join(output_dir, "checkpoints")


def _checkpoint_path(output_dir: str, case_id: str) -> str:
    return os.path.join(_checkpoint_dir(output_dir), f"{case_id}.json")


def _atomic_write_json(data: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
    os.replace(tmp_path, path)


def downstream_e_result_to_dict(r: DownstreamERescueResult) -> dict[str, Any]:
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "completed": True,
        "case_id": r.case_id,
        "degree": r.degree,
        "true_rank": r.true_rank,
        "downstream_failure_stage": r.downstream_failure_stage,
        "rescued": r.rescued,
        "escape_transform_used": r.escape_transform_used,
        "escape_chart": r.escape_chart,
        "escape_p": r.escape_p,
        "best_strategy": r.best_strategy,
        "best_alpha": r.best_alpha,
        "best_beta": r.best_beta,
        "combination_attempts": r.combination_attempts,
        "transformed_residual": r.transformed_residual,
        "original_space_residual": r.original_space_residual,
        "runtime_seconds": r.runtime_seconds,
        "error_message": r.error_message,
        "worker_error": r.worker_error,
        "worker_exception_type": r.worker_exception_type,
        "worker_exception_message": r.worker_exception_message,
        "timed_out": r.timed_out,
        "timeout_seconds": r.timeout_seconds,
        "worker_host": socket.gethostname(),
        "worker_pid": os.getpid(),
        "recorded_at_utc_iso": datetime.now(timezone.utc).isoformat(),
        "attempt_rows": [
            {
                "case_id": row.case_id,
                "transform_id": row.transform_id,
                "combo_index": row.combo_index,
                "chart": row.chart,
                "p": row.p,
                "strategy": row.strategy,
                "rescued": row.rescued,
                "alpha": row.alpha,
                "beta": row.beta,
                "used_matrix": row.used_matrix,
                "min_gap_used": row.min_gap_used,
                "joint_eigen_residual": row.joint_eigen_residual,
                "weight_recovery_success": row.weight_recovery_success,
                "reconstruction_residual": row.reconstruction_residual,
                "original_space_success": row.original_space_success,
                "original_space_residual": row.original_space_residual,
                "runtime_seconds": row.runtime_seconds,
                "error_message": row.error_message,
            }
            for row in r.attempt_rows
        ],
    }


def save_downstream_e_checkpoint(
    output_dir: str,
    result: DownstreamERescueResult,
    *,
    experiment_fingerprint: str,
) -> str:
    """Persist one downstream-E reuse result as a JSON checkpoint."""
    path = _checkpoint_path(output_dir, result.case_id)
    data = downstream_e_result_to_dict(result)
    data["experiment_fingerprint"] = experiment_fingerprint
    _atomic_write_json(data, path)
    return path


def load_downstream_e_checkpoint(
    output_dir: str,
    case_id: str,
    *,
    expected_fingerprint: str | None = None,
    strict: bool = False,
) -> dict | None:
    """Load a completed downstream-E checkpoint and validate its fingerprint."""
    path = _checkpoint_path(output_dir, case_id)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None
    if data.get("completed") is not True:
        return None
    if expected_fingerprint is not None:
        if data.get("experiment_fingerprint") != expected_fingerprint:
            if strict:
                raise ValueError(
                    f"checkpoint fingerprint mismatch for {case_id}; refusing resume"
                )
            return None
    return data


def downstream_e_dict_to_result(data: dict) -> DownstreamERescueResult:
    result = DownstreamERescueResult(
        case_id=data["case_id"],
        degree=data["degree"],
        true_rank=data["true_rank"],
        downstream_failure_stage=data.get("downstream_failure_stage", ""),
        rescued=data.get("rescued", False),
        escape_transform_used=data.get("escape_transform_used", ""),
        escape_chart=data.get("escape_chart", ""),
        escape_p=data.get("escape_p"),
        best_strategy=data.get("best_strategy", ""),
        best_alpha=data.get("best_alpha"),
        best_beta=data.get("best_beta"),
        combination_attempts=data.get("combination_attempts", 0),
        transformed_residual=data.get("transformed_residual"),
        original_space_residual=data.get("original_space_residual"),
        runtime_seconds=data.get("runtime_seconds", 0.0),
        error_message=data.get("error_message", ""),
    )
    result.worker_error = data.get("worker_error", False)
    result.worker_exception_type = data.get("worker_exception_type", "")
    result.worker_exception_message = data.get("worker_exception_message", "")
    result.timed_out = data.get("timed_out", False)
    result.timeout_seconds = data.get("timeout_seconds")
    for row_data in data.get("attempt_rows", []):
        result.attempt_rows.append(DownstreamAttemptRow(
            case_id=row_data["case_id"],
            transform_id=row_data["transform_id"],
            combo_index=row_data["combo_index"],
            chart=row_data.get("chart", ""),
            p=row_data.get("p", 0),
            strategy=row_data["strategy"],
            rescued=row_data.get("rescued", False),
            alpha=row_data.get("alpha"),
            beta=row_data.get("beta"),
            used_matrix=row_data.get("used_matrix", ""),
            min_gap_used=row_data.get("min_gap_used"),
            joint_eigen_residual=row_data.get("joint_eigen_residual"),
            weight_recovery_success=row_data.get("weight_recovery_success", False),
            reconstruction_residual=row_data.get("reconstruction_residual"),
            original_space_success=row_data.get("original_space_success", False),
            original_space_residual=row_data.get("original_space_residual"),
            runtime_seconds=row_data.get("runtime_seconds", 0.0),
            error_message=row_data.get("error_message", ""),
        ))
    return result


# ---------------------------------------------------------------------------
# Parallel case runner with checkpointing
# ---------------------------------------------------------------------------

def _worker_run_one_case(payload: dict[str, Any]) -> DownstreamERescueResult:
    result = run_downstream_e_rescue_on_case(
        payload["checkpoint"],
        global_seed=payload["global_seed"],
        residual_tol=payload["residual_tol"],
        tol=payload["tol"],
    )
    save_downstream_e_checkpoint(
        payload["output_dir"],
        result,
        experiment_fingerprint=payload["experiment_fingerprint"],
    )
    return result


def _timeout_result(payload: dict[str, Any], timeout_seconds: float) -> DownstreamERescueResult:
    checkpoint = payload["checkpoint"]
    result = DownstreamERescueResult(
        case_id=checkpoint["case_id"],
        degree=int(checkpoint["degree"]),
        true_rank=int(checkpoint["true_rank"]),
        downstream_failure_stage=checkpoint.get("downstream_failure_stage") or "",
        timed_out=True,
        timeout_seconds=timeout_seconds,
        error_message="case_timeout",
    )
    save_downstream_e_checkpoint(
        payload["output_dir"],
        result,
        experiment_fingerprint=payload["experiment_fingerprint"],
    )
    return result


def _worker_error_result(
    payload: dict[str, Any],
    message: str,
    exception_type: str,
) -> DownstreamERescueResult:
    checkpoint = payload["checkpoint"]
    result = DownstreamERescueResult(
        case_id=checkpoint["case_id"],
        degree=int(checkpoint["degree"]),
        true_rank=int(checkpoint["true_rank"]),
        downstream_failure_stage=checkpoint.get("downstream_failure_stage") or "",
        worker_error=True,
        worker_exception_type=exception_type,
        worker_exception_message=message[:500],
        error_message="worker_error",
    )
    save_downstream_e_checkpoint(
        payload["output_dir"],
        result,
        experiment_fingerprint=payload["experiment_fingerprint"],
    )
    return result


def _run_case_with_timeout(
    payload: dict[str, Any],
    timeout_seconds: float | None,
) -> tuple[str, DownstreamERescueResult]:
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_worker_run_one_case, payload)
        try:
            result = future.result(timeout=timeout_seconds)
            return "completed", result
        except TimeoutError:
            return "timeout", _timeout_result(payload, timeout_seconds)
        except Exception as exc:
            return "error", _worker_error_result(
                payload, str(exc), type(exc).__name__)


def run_downstream_e_rescue_cases(
    cases: list[dict],
    *,
    source_dir: str = DEFAULT_SOURCE_DIR,
    output_dir: str,
    global_seed: int = DEFAULT_GLOBAL_SEED,
    workers: int | None = None,
    resume: bool = True,
    residual_tol: float = DEFAULT_RESIDUAL_TOL,
    tol: float = DEFAULT_EIGEN_TOL,
    case_timeout_seconds: float | None = None,
) -> DownstreamERescueRun:
    """Run the downstream-E reuse over selected C-rescue cases."""
    if workers is None:
        workers = os.cpu_count() or 4
    if case_timeout_seconds is not None and case_timeout_seconds <= 0:
        raise ValueError("case_timeout_seconds must be positive or None")

    experiment_fingerprint = build_downstream_e_fingerprint(
        source_dir=source_dir,
        expected_case_count=len(cases),
        residual_tol=residual_tol,
        case_timeout_seconds=case_timeout_seconds,
        coefficient_grid=FIXED_COEFFICIENTS,
    )

    os.makedirs(_checkpoint_dir(output_dir), exist_ok=True)

    already_done: list[DownstreamERescueResult] = []
    pending: list[dict] = []
    for case in cases:
        if resume:
            ckpt = load_downstream_e_checkpoint(
                output_dir,
                case["case_id"],
                expected_fingerprint=experiment_fingerprint,
                strict=True,
            )
            if ckpt is not None:
                already_done.append(downstream_e_dict_to_result(ckpt))
                continue
        pending.append(case)

    if not pending:
        return DownstreamERescueRun(
            completed_results=already_done,
            expected_case_count=len(cases),
        )

    payloads = [
        {
            "checkpoint": case,
            "global_seed": global_seed,
            "residual_tol": residual_tol,
            "tol": tol,
            "output_dir": output_dir,
            "experiment_fingerprint": experiment_fingerprint,
        }
        for case in pending
    ]

    completed = list(already_done)
    timed_out: list[DownstreamERescueResult] = []
    worker_errors: list[DownstreamERescueResult] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(_run_case_with_timeout, payload, case_timeout_seconds): payload
            for payload in payloads
        }
        for future in as_completed(future_map):
            payload = future_map[future]
            try:
                outcome, result = future.result()
            except Exception as exc:
                worker_errors.append(_worker_error_result(
                    payload, str(exc), type(exc).__name__))
                continue
            if outcome == "completed":
                completed.append(result)
            elif outcome == "timeout":
                timed_out.append(result)
            else:
                worker_errors.append(result)

    return DownstreamERescueRun(
        completed_results=completed,
        timed_out_results=timed_out,
        worker_error_results=worker_errors,
        expected_case_count=len(cases),
    )


# ---------------------------------------------------------------------------
# Status and materialization
# ---------------------------------------------------------------------------

def compute_downstream_e_status(
    source_dir: str,
    output_dir: str,
    *,
    e_stage_only: bool = True,
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Count selected / completed / rescued cases from checkpoints."""
    cases = select_downstream_cases(source_dir, e_stage_only=e_stage_only)
    completed = 0
    rescued = 0
    for case in cases:
        ckpt = load_downstream_e_checkpoint(
            output_dir, case["case_id"], expected_fingerprint=expected_fingerprint)
        if ckpt is not None:
            completed += 1
            if ckpt.get("rescued"):
                rescued += 1
    remaining = max(0, len(cases) - completed)
    pct = (completed / len(cases) * 100.0) if cases else 0.0
    return {
        "total_cases": len(cases),
        "completed": completed,
        "completed_rescued": rescued,
        "remaining": remaining,
        "pct_complete": pct,
    }


_CASE_COLS = [
    "case_id", "degree", "true_rank", "downstream_failure_stage",
    "rescued", "escape_transform_used", "escape_chart", "escape_p",
    "best_strategy", "best_alpha", "best_beta", "combination_attempts",
    "transformed_residual", "original_space_residual", "runtime_seconds",
    "error_message",
]

_ATTEMPT_COLS = [
    "case_id", "transform_id", "combo_index", "chart", "p", "strategy",
    "rescued", "alpha", "beta", "used_matrix", "min_gap_used",
    "joint_eigen_residual", "weight_recovery_success",
    "reconstruction_residual", "original_space_success",
    "original_space_residual", "runtime_seconds", "error_message",
]


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    return repr(value)


def write_downstream_e_case_csv(
    results: list[DownstreamERescueResult],
    path: str,
) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_CASE_COLS)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "case_id": r.case_id,
                "degree": r.degree,
                "true_rank": r.true_rank,
                "downstream_failure_stage": r.downstream_failure_stage,
                "rescued": _fmt(r.rescued),
                "escape_transform_used": r.escape_transform_used,
                "escape_chart": r.escape_chart,
                "escape_p": _fmt(r.escape_p),
                "best_strategy": r.best_strategy,
                "best_alpha": _fmt(r.best_alpha),
                "best_beta": _fmt(r.best_beta),
                "combination_attempts": r.combination_attempts,
                "transformed_residual": _fmt(r.transformed_residual),
                "original_space_residual": _fmt(r.original_space_residual),
                "runtime_seconds": _fmt(r.runtime_seconds),
                "error_message": r.error_message,
            })


def write_downstream_e_attempts_csv(
    results: list[DownstreamERescueResult],
    path: str,
) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_ATTEMPT_COLS)
        writer.writeheader()
        for r in results:
            for row in r.attempt_rows:
                writer.writerow({
                    "case_id": row.case_id,
                    "transform_id": row.transform_id,
                    "combo_index": row.combo_index,
                    "chart": row.chart,
                    "p": row.p,
                    "strategy": row.strategy,
                    "rescued": _fmt(row.rescued),
                    "alpha": _fmt(row.alpha),
                    "beta": _fmt(row.beta),
                    "used_matrix": row.used_matrix,
                    "min_gap_used": _fmt(row.min_gap_used),
                    "joint_eigen_residual": _fmt(row.joint_eigen_residual),
                    "weight_recovery_success": _fmt(row.weight_recovery_success),
                    "reconstruction_residual": _fmt(row.reconstruction_residual),
                    "original_space_success": _fmt(row.original_space_success),
                    "original_space_residual": _fmt(row.original_space_residual),
                    "runtime_seconds": _fmt(row.runtime_seconds),
                    "error_message": row.error_message,
                })


def materialize_downstream_e_results(
    source_dir: str,
    output_dir: str,
    *,
    e_stage_only: bool = True,
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Rebuild summary CSVs from downstream-E checkpoints."""
    cases = select_downstream_cases(source_dir, e_stage_only=e_stage_only)
    results: list[DownstreamERescueResult] = []
    for case in cases:
        ckpt = load_downstream_e_checkpoint(
            output_dir, case["case_id"], expected_fingerprint=expected_fingerprint)
        if ckpt is not None:
            results.append(downstream_e_dict_to_result(ckpt))
    if results:
        os.makedirs(output_dir, exist_ok=True)
        write_downstream_e_case_csv(
            results, os.path.join(output_dir, "downstream_e_rescue_cases.csv"))
        write_downstream_e_attempts_csv(
            results, os.path.join(output_dir, "downstream_e_strategy_attempts.csv"))
    rescued = sum(1 for r in results if r.rescued)
    return {
        "total_cases": len(cases),
        "materialized": len(results),
        "rescued": rescued,
        "pct_rescued": (rescued / len(results) * 100.0) if results else 0.0,
    }
