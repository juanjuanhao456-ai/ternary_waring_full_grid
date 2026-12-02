"""Coordinate-transformation rescue experiments for C_quotient_basis failures.

Applies a fixed set of GL(3) unimodular linear coordinate transformations
to original polynomials, re-runs solve_waring, and inverse-maps
recovered decompositions back to the original coordinate system.

Supports:
- Single-case rescue (original design)
- Per-case JSON checkpointing with atomic write
- ProcessPoolExecutor-based parallel case execution
- Resume from checkpoints
- Status-only mode (count completed/remaining)
- Materialization (reconstruct summary CSVs from checkpoints)

This module does **not** modify solver.py, quotient.py, affine.py,
apolar.py, or joint_eigen.py.
"""

import contextlib
import contextvars
import csv
import hashlib
import json
import multiprocessing as mp
import os
import queue
import socket
import time
import traceback
from collections import Counter, defaultdict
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
import sympy as sp

from .benchmark_generators import generate_synthetic_case
from .benchmark_runner import LargeBenchmarkResult
from .multi_index import ternary_monomials, MultiIndex
from .polynomial import TernaryHomogeneousPolynomial
from . import solver as _solver_module
from .solver import solve_waring, WaringResult
from .weights import (
    affine_point_to_factor,
    decomposition_residual,
)

# ---------------------------------------------------------------------------
# Fixed GL(3) transformation set (unimodular, det = ±1)
# ---------------------------------------------------------------------------
# Each matrix A is applied as: (x,y,z)^T = A · (x',y',z')^T
# i.e. f_A(x',y',z') = f(A · (x',y',z'))

TRANSFORM_MATRICES: list[dict[str, Any]] = [
    {"id": "I", "desc": "identity", "A": np.array([[1,0,0],[0,1,0],[0,0,1]], dtype=float)},
    {"id": "XpY", "desc": "x->x+y", "A": np.array([[1,1,0],[0,1,0],[0,0,1]], dtype=float)},
    {"id": "XpZ", "desc": "x->x+z", "A": np.array([[1,0,1],[0,1,0],[0,0,1]], dtype=float)},
    {"id": "YpZ", "desc": "y->y+z", "A": np.array([[1,0,0],[0,1,1],[0,0,1]], dtype=float)},
    {"id": "YpX", "desc": "y->x+y", "A": np.array([[1,0,0],[1,1,0],[0,0,1]], dtype=float)},
    {"id": "ZpX", "desc": "z->x+z", "A": np.array([[1,0,0],[0,1,0],[1,0,1]], dtype=float)},
    {"id": "ZpY", "desc": "z->y+z", "A": np.array([[1,0,0],[0,1,0],[0,1,1]], dtype=float)},
    {"id": "XY", "desc": "swap x,y", "A": np.array([[0,1,0],[1,0,0],[0,0,1]], dtype=float)},
    {"id": "XZ", "desc": "swap x,z", "A": np.array([[0,0,1],[0,1,0],[1,0,0]], dtype=float)},
    {"id": "YZ", "desc": "swap y,z", "A": np.array([[1,0,0],[0,0,1],[0,1,0]], dtype=float)},
    {"id": "XpY_YpZ","desc":"x->x+y,y->y+z","A": np.array([[1,1,0],[0,1,1],[0,0,1]], dtype=float)},
    {"id": "XYZ_YpZ","desc":"x->x+y+z,y->y+z","A": np.array([[1,1,1],[0,1,1],[0,0,1]], dtype=float)},
    {"id": "YpXYZ","desc":"y->x+y+z","A": np.array([[1,0,0],[1,1,1],[0,0,1]], dtype=float)},
    {"id": "ZpXYZ","desc":"z->x+y+z","A": np.array([[1,0,0],[0,1,0],[1,1,1]], dtype=float)},
    {"id": "Full3","desc":"three-coordinate mixing","A": np.array([[1,1,1],[1,0,1],[0,1,1]], dtype=float)},
]

for _tm in TRANSFORM_MATRICES:
    _det = np.linalg.det(_tm["A"])
    assert abs(abs(_det) - 1.0) < 1e-10, (
        f"Transform {_tm['id']} is not unimodular: det={_det}"
    )
    _tm["det"] = float(_det)
    _tm["A_inv"] = np.linalg.inv(_tm["A"])
del _tm, _det

# ---------------------------------------------------------------------------
# Code version for fingerprint
# ---------------------------------------------------------------------------
_COORDINATE_RESCUE_CODE_VERSION = "7B.2b.1"
DEFAULT_FORMAL_RESULTS_PATH = "results/formal_seed2027/raw_results.csv"
DEFAULT_EXPECTED_C_FAILURE_COUNT = 482


# ---------------------------------------------------------------------------
# Experiment fingerprint
# ---------------------------------------------------------------------------

def compute_experiment_fingerprint() -> str:
    """Return the legacy transform-and-code fingerprint.

    This remains useful for lightweight inspection, but checkpoints use
    :func:`build_experiment_fingerprint` so they also bind the formal input
    dataset and execution-relevant configuration.
    """
    return _sha256_json({
        "code_version": _COORDINATE_RESCUE_CODE_VERSION,
        "transforms": _canonical_transform_definitions(),
    })


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _canonical_transform_definitions() -> list[dict[str, Any]]:
    return [
        {"id": tm["id"], "desc": tm["desc"], "A": tm["A"].tolist()}
        for tm in TRANSFORM_MATRICES
    ]


def file_sha256(path: str) -> str:
    """Return the SHA256 digest of a file without parsing its contents."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_experiment_fingerprint(
    *,
    global_seed: int,
    residual_tol: float,
    formal_results_path: str,
    expected_case_count: int,
    case_timeout_seconds: float | None,
) -> str:
    """Fingerprint all inputs that define a controlled rescue experiment."""
    return _sha256_json({
        "code_version": _COORDINATE_RESCUE_CODE_VERSION,
        "transforms": _canonical_transform_definitions(),
        "global_seed": global_seed,
        "residual_tol": residual_tol,
        "formal_results_path": os.path.abspath(formal_results_path),
        "formal_results_sha256": file_sha256(formal_results_path),
        "expected_case_count": expected_case_count,
        "case_timeout_seconds": case_timeout_seconds,
    })


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------

CHECKPOINT_VERSION = 1

def _checkpoint_dir(output_dir: str) -> str:
    return os.path.join(output_dir, "checkpoints")


def _checkpoint_path(output_dir: str, case_id: str) -> str:
    return os.path.join(_checkpoint_dir(output_dir), f"{case_id}.json")


def _timeout_dir(output_dir: str) -> str:
    return os.path.join(output_dir, "timeouts")


def _timeout_path(output_dir: str, case_id: str) -> str:
    return os.path.join(_timeout_dir(output_dir), f"{case_id}.json")


def _worker_error_dir(output_dir: str) -> str:
    return os.path.join(output_dir, "worker_errors")


def _worker_error_path(output_dir: str, case_id: str) -> str:
    return os.path.join(_worker_error_dir(output_dir), f"{case_id}.json")


def _atomic_write_json(data: dict, path: str) -> None:
    """Write JSON atomically via temp-file + rename."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True, default=str)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.isfile(tmp_path):
            os.unlink(tmp_path)
        raise


def _save_noncompleted_record(
    output_dir: str,
    result: "CoordinateRescueResult",
    *,
    experiment_fingerprint: str,
) -> str:
    """Persist a timeout or worker-error record without marking it complete."""
    path = (
        _timeout_path(output_dir, result.case_id)
        if result.timed_out
        else _worker_error_path(output_dir, result.case_id)
    )
    _atomic_write_json({
        "completed": False,
        "experiment_fingerprint": experiment_fingerprint,
        "case_id": result.case_id,
        "degree": result.degree,
        "true_rank": result.true_rank,
        "timed_out": result.timed_out,
        "timeout_seconds": result.timeout_seconds,
        "worker_error": result.worker_error,
        "worker_exception_type": result.worker_exception_type,
        "worker_exception_message": result.worker_exception_message,
        "recorded_at_utc_iso": datetime.now(timezone.utc).isoformat(),
    }, path)
    return path


def save_checkpoint(
    output_dir: str,
    cr: "CoordinateRescueResult",
    *,
    experiment_fingerprint: str | None = None,
) -> str:
    """Persist one case result as a JSON checkpoint.

    Returns the checkpoint file path.
    """
    path = _checkpoint_path(output_dir, cr.case_id)
    data = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "experiment_fingerprint": (
            experiment_fingerprint or compute_experiment_fingerprint()
        ),
        "completed": True,
        "case_id": cr.case_id,
        "degree": cr.degree,
        "true_rank": cr.true_rank,
        "rank_certified": cr.rank_certified,
        "baseline_failure_stage": cr.baseline_failure_stage,
        "baseline_failure_reason": cr.baseline_failure_reason,
        "transformations_attempted": cr.transformations_attempted,
        "c_stage_escaped": cr.c_stage_escaped,
        "full_rescued": cr.rescued,
        "first_c_escape_transform": cr.first_c_escape_transform or "",
        "first_full_rescue_transform": cr.first_success_transform_id,
        "recovered_rank": cr.recovered_rank,
        "selected_p": cr.selected_p_after_transform,
        "selected_chart": cr.selected_chart_after_transform,
        "original_space_residual": cr.original_space_residual,
        "runtime_seconds": cr.runtime_seconds,
        "downstream_failure_stage": cr.downstream_failure_stage or "",
        "failure_reason_if_unrescued": cr.failure_reason_if_unrescued,
        "worker_error": cr.worker_error,
        "worker_exception_type": cr.worker_exception_type,
        "worker_exception_message": cr.worker_exception_message,
        "timed_out": cr.timed_out,
        "timeout_seconds": cr.timeout_seconds,
        "worker_host": socket.gethostname(),
        "worker_pid": os.getpid(),
        "completed_at_utc_iso": datetime.now(timezone.utc).isoformat(),
        "attempt_results": [
            {
                "transform_id": ar.transform_id,
                "transform_desc": ar.transform_desc,
                "solver_success": ar.solver_success,
                "c_stage_passed": ar.c_stage_passed,
                "recovered_rank": ar.recovered_rank,
                "selected_p": ar.selected_p,
                "selected_chart": ar.selected_chart,
                "transformed_residual": ar.transformed_residual,
                "original_space_residual": ar.original_space_residual,
                "original_space_success": ar.original_space_success,
                "runtime_seconds": ar.runtime_seconds,
                "error_message": ar.error_message,
                "failure_classification": ar.failure_classification,
            }
            for ar in cr.attempt_results
        ],
    }
    _atomic_write_json(data, path)
    return path


def load_checkpoint(
    output_dir: str,
    case_id: str,
    *,
    expected_fingerprint: str | None = None,
    strict: bool = False,
) -> dict | None:
    """Load a completed checkpoint and validate its experiment fingerprint."""
    path = _checkpoint_path(output_dir, case_id)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None

    expected = expected_fingerprint or compute_experiment_fingerprint()
    if data.get("experiment_fingerprint") != expected:
        if strict:
            raise ValueError(
                f"checkpoint fingerprint mismatch for {case_id}; refusing resume"
            )
        return None
    if data.get("completed") is not True:
        return None
    return data


def checkpoint_to_result(data: dict) -> "CoordinateRescueResult":
    """Reconstruct a CoordinateRescueResult from checkpoint data."""
    cr = CoordinateRescueResult(
        case_id=data["case_id"],
        degree=data["degree"],
        true_rank=data["true_rank"],
        rank_certified=data.get("rank_certified", True),
        baseline_failure_stage=data.get("baseline_failure_stage", "C_quotient_basis"),
        baseline_failure_reason=data.get("baseline_failure_reason", ""),
        transformations_attempted=data.get("transformations_attempted", 0),
        rescued=data.get("full_rescued", False),
        c_stage_escaped=data.get("c_stage_escaped", False),
        first_success_transform_id=data.get("first_full_rescue_transform", ""),
        first_c_escape_transform=data.get("first_c_escape_transform", ""),
        selected_p_after_transform=data.get("selected_p"),
        selected_chart_after_transform=data.get("selected_chart", ""),
        recovered_rank=data.get("recovered_rank"),
        original_space_residual=data.get("original_space_residual"),
        runtime_seconds=data.get("runtime_seconds", 0.0),
        downstream_failure_stage=data.get("downstream_failure_stage", ""),
        failure_reason_if_unrescued=data.get("failure_reason_if_unrescued", ""),
    )
    for ar_data in data.get("attempt_results", []):
        cr.attempt_results.append(TransformAttemptResult(
            transform_id=ar_data["transform_id"],
            transform_desc=ar_data.get("transform_desc", ""),
            solver_success=ar_data.get("solver_success", False),
            c_stage_passed=ar_data.get("c_stage_passed", False),
            recovered_rank=ar_data.get("recovered_rank"),
            selected_p=ar_data.get("selected_p"),
            selected_chart=ar_data.get("selected_chart", ""),
            transformed_residual=ar_data.get("transformed_residual"),
            original_space_residual=ar_data.get("original_space_residual"),
            original_space_success=ar_data.get("original_space_success", False),
            runtime_seconds=ar_data.get("runtime_seconds", 0.0),
            error_message=ar_data.get("error_message"),
            failure_classification=ar_data.get("failure_classification", ""),
        ))
    cr.worker_error = data.get("worker_error", False)
    cr.worker_exception_type = data.get("worker_exception_type", "")
    cr.worker_exception_message = data.get("worker_exception_message", "")
    cr.timed_out = data.get("timed_out", False)
    cr.timeout_seconds = data.get("timeout_seconds")
    return cr


# ---------------------------------------------------------------------------
# Polynomial coordinate transformation (unchanged math)
# ---------------------------------------------------------------------------

def transform_polynomial(
    poly: TernaryHomogeneousPolynomial,
    A: np.ndarray,
) -> TernaryHomogeneousPolynomial:
    """Apply linear coordinate change f_A(x') = f(A x')."""
    d = poly.degree
    basis = ternary_monomials(d)
    new_coeffs: dict[MultiIndex, complex] = {}

    x_s, y_s, z_s = sp.symbols("x y z")
    xp_s, yp_s, zp_s = sp.symbols("xp yp zp")

    x_expr = A[0,0]*xp_s + A[0,1]*yp_s + A[0,2]*zp_s
    y_expr = A[1,0]*xp_s + A[1,1]*yp_s + A[1,2]*zp_s
    z_expr = A[2,0]*xp_s + A[2,1]*yp_s + A[2,2]*zp_s

    for (i, j, k) in basis:
        coeff = poly.coefficient((i, j, k))
        if abs(complex(coeff)) < 1e-30:
            continue
        term = complex(coeff) * (x_expr**i) * (y_expr**j) * (z_expr**k)
        expanded = sp.expand(term)
        poly_expanded = sp.Poly(expanded, xp_s, yp_s, zp_s)
        for (ip, jp, kp), c in poly_expanded.as_dict().items():
            key = (int(ip), int(jp), int(kp))
            new_coeffs[key] = new_coeffs.get(key, 0.0) + complex(c)

    return TernaryHomogeneousPolynomial(d, new_coeffs)


# ---------------------------------------------------------------------------
# Inverse mapping of Waring decomposition (unchanged math)
# ---------------------------------------------------------------------------

def _inverse_map_decomposition(
    result: WaringResult,
    A: np.ndarray,
    original_poly: TernaryHomogeneousPolynomial,
    residual_tol: float = 1e-10,
) -> tuple[bool, float, TernaryHomogeneousPolynomial | None]:
    """Map recovered decomposition back to original coordinates."""
    from .synthetic import generate_waring_polynomial as gwp
    A_inv_T = np.linalg.inv(A).T

    transformed_factors = [
        affine_point_to_factor(pt, result.chart) for pt in result.affine_points
    ]
    original_factors = []
    for (a, b, c) in transformed_factors:
        v = np.array([a, b, c], dtype=float)
        v_orig = A_inv_T @ v
        original_factors.append(tuple(float(x) for x in v_orig))

    try:
        reconstructed = gwp(
            original_poly.degree,
            [complex(w) for w in result.weights],
            original_factors,
        )
    except Exception:
        return False, float("inf"), None

    resid = decomposition_residual(original_poly, reconstructed)
    return resid < residual_tol, resid, reconstructed


# ---------------------------------------------------------------------------
# Data classes (enhanced)
# ---------------------------------------------------------------------------

@dataclass
class TransformAttemptResult:
    transform_id: str
    transform_desc: str = ""
    solver_success: bool = False
    c_stage_passed: bool = False
    recovered_rank: int | None = None
    selected_p: int | None = None
    selected_chart: str | None = None
    transformed_residual: float | None = None
    original_space_residual: float | None = None
    original_space_success: bool = False
    runtime_seconds: float = 0.0
    error_message: str | None = None
    failure_classification: str = ""


@dataclass
class CoordinateRescueResult:
    case_id: str
    degree: int
    true_rank: int
    rank_certified: bool = True
    baseline_failure_stage: str = "C_quotient_basis"
    baseline_failure_reason: str = ""
    transformations_attempted: int = 0
    rescued: bool = False
    c_stage_escaped: bool = False
    first_success_transform_id: str = ""
    first_c_escape_transform: str = ""
    selected_p_after_transform: int | None = None
    selected_chart_after_transform: str = ""
    recovered_rank: int | None = None
    transformed_residual: float | None = None
    original_space_residual: float | None = None
    runtime_seconds: float = 0.0
    downstream_failure_stage: str = ""
    failure_reason_if_unrescued: str = ""
    worker_error: bool = False
    worker_exception_type: str = ""
    worker_exception_message: str = ""
    timed_out: bool = False
    timeout_seconds: float | None = None
    attempt_results: list[TransformAttemptResult] = field(default_factory=list)


@dataclass
class StageTrace:
    """Observation-only record of the deepest baseline stage reached."""

    apolar_relations_succeeded: bool = False
    dehomogenization_succeeded: bool = False
    quotient_basis_succeeded: bool = False
    multiplication_matrices_succeeded: bool = False
    joint_eigen_succeeded: bool = False
    weights_succeeded: bool = False
    reconstruction_succeeded: bool = False
    residual_succeeded: bool = False

    @property
    def deepest_stage(self) -> str:
        if not self.apolar_relations_succeeded or not self.dehomogenization_succeeded:
            return "other"
        if not self.quotient_basis_succeeded:
            return "C_quotient_basis"
        if not self.joint_eigen_succeeded:
            return "E_joint_eigen"
        if not self.weights_succeeded:
            return "F_weights"
        if not self.residual_succeeded:
            return "G_reconstruct"
        return "solver_success"


@dataclass
class CoordinateRescueRun:
    """Aggregate outcome for a parallel controlled-rescue invocation."""

    completed_results: list[CoordinateRescueResult] = field(default_factory=list)
    timed_out_results: list[CoordinateRescueResult] = field(default_factory=list)
    worker_error_results: list[CoordinateRescueResult] = field(default_factory=list)
    expected_case_count: int = 0

    @property
    def all_results(self) -> list[CoordinateRescueResult]:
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


@contextlib.contextmanager
def observe_solver_stages() -> Any:
    """Trace baseline stage completion without changing solver behavior.

    ``solve_known_rank`` obtains these names from its own module globals.
    Replacing them temporarily with pass-through wrappers records a stage only
    after the original function returns successfully, then restores every
    original callable in ``finally``.  No solver inputs, candidates, or
    tolerances are changed.
    """
    trace = StageTrace()
    observed = {
        "apolar_relations": "apolar_relations_succeeded",
        "dehomogenize_relations": "dehomogenization_succeeded",
        "quotient_basis": "quotient_basis_succeeded",
        "multiplication_matrices": "multiplication_matrices_succeeded",
        "recover_affine_points": "joint_eigen_succeeded",
        "recover_weights": "weights_succeeded",
        "reconstruct_from_affine_points": "reconstruction_succeeded",
        "decomposition_residual": "residual_succeeded",
    }
    originals = {name: getattr(_solver_module, name) for name in observed}

    def make_wrapper(name: str, original: Any) -> Any:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            value = original(*args, **kwargs)
            setattr(trace, observed[name], True)
            return value
        return wrapped

    try:
        for name, original in originals.items():
            setattr(_solver_module, name, make_wrapper(name, original))
        yield trace
    finally:
        for name, original in originals.items():
            setattr(_solver_module, name, original)


def classify_trace(trace: StageTrace, *, solver_succeeded: bool) -> str:
    """Classify an attempt from observed successful baseline stages."""
    if solver_succeeded:
        return "solver_success"
    if not trace.apolar_relations_succeeded or not trace.dehomogenization_succeeded:
        return "other"
    if not trace.quotient_basis_succeeded:
        return "C_quotient_basis"
    if not trace.joint_eigen_succeeded:
        return "E_joint_eigen"
    if not trace.weights_succeeded:
        return "F_weights"
    return "G_reconstruct"


# ---------------------------------------------------------------------------
# Case index parser
# ---------------------------------------------------------------------------

def _parse_case_index(case_id: str) -> int:
    try:
        return int(case_id.split("_i")[-1])
    except (ValueError, IndexError):
        return 0


# ---------------------------------------------------------------------------
# Single-case rescue (existing logic, now returns detailed failure info)
# ---------------------------------------------------------------------------

def run_coordinate_rescue_on_case(
    case_result: LargeBenchmarkResult,
    global_seed: int = 2027,
    residual_tol: float = 1e-10,
) -> CoordinateRescueResult:
    """Apply coordinate transformations to attempt rescue of a C failure case."""
    ci = _parse_case_index(case_result.case_id)
    d = case_result.degree
    rk = case_result.true_rank

    cr = CoordinateRescueResult(
        case_id=case_result.case_id,
        degree=d,
        true_rank=rk,
        rank_certified=case_result.rank_certified,
        baseline_failure_stage=case_result.failure_stage or "C_quotient_basis",
        baseline_failure_reason=case_result.failure_reason or "",
    )

    try:
        sc = generate_synthetic_case(d, rk, global_seed, ci)
        original_poly = sc.polynomial
    except Exception as exc:
        cr.failure_reason_if_unrescued = f"regeneration_failed: {exc}"
        return cr

    cr.transformations_attempted = 0
    total_time = 0.0
    first_c_escape = ""

    for tm in TRANSFORM_MATRICES:
        cr.transformations_attempted += 1
        A = np.array(tm["A"], dtype=float)
        transform_id = tm["id"]

        t0 = time.perf_counter()

        try:
            transformed_poly = transform_polynomial(original_poly, A)
        except Exception as exc:
            dt = time.perf_counter() - t0
            total_time += dt
            cr.attempt_results.append(TransformAttemptResult(
                transform_id=transform_id, transform_desc=tm["desc"],
                runtime_seconds=dt,
                error_message=f"transform_failed: {exc}",
            ))
            continue

        solver_ok = False
        c_stage_ok = False
        result = None
        err_msg = ""

        with observe_solver_stages() as trace:
            try:
                result = solve_waring(transformed_poly, residual_tol=residual_tol)
                solver_ok = True
            except Exception as exc:
                err_msg = str(exc)

        c_stage_ok = trace.quotient_basis_succeeded
        stage_classification = classify_trace(trace, solver_succeeded=solver_ok)

        dt = time.perf_counter() - t0
        total_time += dt

        if solver_ok and result is not None:
            orig_ok, orig_resid, _ = _inverse_map_decomposition(
                result, A, original_poly, residual_tol)

            cr.attempt_results.append(TransformAttemptResult(
                transform_id=transform_id, transform_desc=tm["desc"],
                solver_success=True, c_stage_passed=True,
                recovered_rank=result.rank,
                selected_p=result.p,
                selected_chart=result.chart,
                transformed_residual=result.residual,
                original_space_residual=orig_resid,
                original_space_success=orig_ok,
                runtime_seconds=dt,
                failure_classification=(
                    "solver_success" if orig_ok else "G_reconstruct"
                ),
            ))

            cr.c_stage_escaped = True
            if not first_c_escape:
                first_c_escape = transform_id
                cr.first_c_escape_transform = transform_id

            if orig_ok:
                cr.rescued = True
                cr.first_success_transform_id = transform_id
                cr.selected_p_after_transform = result.p
                cr.selected_chart_after_transform = result.chart
                cr.recovered_rank = result.rank
                cr.transformed_residual = result.residual
                cr.original_space_residual = orig_resid
                cr.runtime_seconds = total_time
                return cr
            cr.downstream_failure_stage = "G_reconstruct"
        else:
            cr.attempt_results.append(TransformAttemptResult(
                transform_id=transform_id, transform_desc=tm["desc"],
                solver_success=False, c_stage_passed=c_stage_ok,
                runtime_seconds=dt,
                error_message=err_msg[:200] if err_msg else "solver_failed",
                failure_classification=stage_classification,
            ))
            if c_stage_ok:
                cr.c_stage_escaped = True
                if not first_c_escape:
                    first_c_escape = transform_id
                    cr.first_c_escape_transform = transform_id
                if not solver_ok:
                    cr.downstream_failure_stage = stage_classification

    cr.runtime_seconds = total_time
    if not cr.rescued:
        if cr.c_stage_escaped:
            cr.failure_reason_if_unrescued = "C_escaped_but_downstream_failure"
        else:
            cr.failure_reason_if_unrescued = "all_transforms_fail_at_C"
    return cr




# ---------------------------------------------------------------------------
# Pilot selection
# ---------------------------------------------------------------------------

def select_pilot_c_cases(
    c_failure_results: list[LargeBenchmarkResult],
    pilot_count: int = 60,
    seed: int = 42,
) -> list[LargeBenchmarkResult]:
    """Deterministically select a stratified pilot set of C failures."""
    by_cell: dict[tuple[int, int], list[LargeBenchmarkResult]] = defaultdict(list)
    for r in c_failure_results:
        by_cell[(r.degree, r.true_rank)].append(r)
    for key in by_cell:
        by_cell[key].sort(key=lambda x: x.case_id)

    selected: list[LargeBenchmarkResult] = []
    for key in sorted(by_cell):
        selected.append(by_cell[key][0])

    remaining = []
    for key in sorted(by_cell):
        remaining.extend(by_cell[key][1:])
    remaining.sort(key=lambda x: (x.degree, x.true_rank, x.case_id))

    while len(selected) < pilot_count and remaining:
        selected.append(remaining.pop(0))

    selected.sort(key=lambda x: (x.degree, x.true_rank, x.case_id))
    return selected[:pilot_count]


# ---------------------------------------------------------------------------
# Worker payload builder (for ProcessPoolExecutor)
# ---------------------------------------------------------------------------

def _worker_case_payload(
    case_result: LargeBenchmarkResult,
    global_seed: int = 2027,
    residual_tol: float = 1e-10,
    output_dir: str = "",
    experiment_fingerprint: str = "",
) -> dict[str, Any]:
    """Build a picklable payload dict for the worker process."""
    return {
        "case_id": case_result.case_id,
        "degree": case_result.degree,
        "true_rank": case_result.true_rank,
        "rank_certified": case_result.rank_certified,
        "failure_stage": case_result.failure_stage,
        "failure_reason": case_result.failure_reason,
        "global_seed": global_seed,
        "residual_tol": residual_tol,
        "output_dir": output_dir,
        "experiment_fingerprint": experiment_fingerprint,
    }


# ---------------------------------------------------------------------------
# Module-level worker function (Windows multiprocessing safe)
# ---------------------------------------------------------------------------

def _worker_run_one_case(payload: dict[str, Any]) -> dict[str, Any]:
    """Run coordinate rescue on a single C-failure case inside a worker process."""
    for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                      "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                      "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_env_var, "1")

    output_dir = payload.get("output_dir", "")
    case_id = payload["case_id"]

    bench_result = LargeBenchmarkResult(
        case_id=case_id,
        seed=0,
        degree=payload["degree"],
        true_rank=payload["true_rank"],
        catalecticant_lower_bound=payload["true_rank"],
        rank_certified=payload.get("rank_certified", True),
        failure_stage=payload.get("failure_stage", "C_quotient_basis"),
        failure_reason=payload.get("failure_reason", ""),
    )

    try:
        cr = run_coordinate_rescue_on_case(
            bench_result,
            global_seed=payload["global_seed"],
            residual_tol=payload.get("residual_tol", 1e-10),
        )
        if output_dir:
            save_checkpoint(
                output_dir,
                cr,
                experiment_fingerprint=payload.get("experiment_fingerprint") or None,
            )
        return _coordinate_rescue_result_to_dict(cr)
    except Exception as exc:
        return {
            "case_id": case_id,
            "degree": payload["degree"],
            "true_rank": payload["true_rank"],
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }


def _case_process_entry(payload: dict[str, Any], result_queue: Any) -> None:
    """Process entry point for a single killable case attempt."""
    try:
        result_queue.put(_worker_run_one_case(payload))
    except BaseException as exc:
        result_queue.put({
            "case_id": payload["case_id"],
            "degree": payload["degree"],
            "true_rank": payload["true_rank"],
            "error": str(exc),
            "exception_type": type(exc).__name__,
            "traceback": traceback.format_exc(),
        })


def _timeout_result(payload: dict[str, Any], timeout_seconds: float) -> CoordinateRescueResult:
    return CoordinateRescueResult(
        case_id=payload["case_id"],
        degree=payload["degree"],
        true_rank=payload["true_rank"],
        rank_certified=payload.get("rank_certified", True),
        baseline_failure_stage=payload.get("failure_stage", "C_quotient_basis") or "C_quotient_basis",
        baseline_failure_reason=payload.get("failure_reason", "") or "",
        timed_out=True,
        timeout_seconds=timeout_seconds,
        failure_reason_if_unrescued="case_timeout",
    )


def _worker_error_result(payload: dict[str, Any], message: str, exception_type: str = "WorkerError") -> CoordinateRescueResult:
    return CoordinateRescueResult(
        case_id=payload["case_id"],
        degree=payload["degree"],
        true_rank=payload["true_rank"],
        rank_certified=payload.get("rank_certified", True),
        baseline_failure_stage=payload.get("failure_stage", "C_quotient_basis") or "C_quotient_basis",
        baseline_failure_reason=payload.get("failure_reason", "") or "",
        worker_error=True,
        worker_exception_type=exception_type,
        worker_exception_message=message,
        failure_reason_if_unrescued="worker_infrastructure_error",
    )


def _run_case_with_timeout(
    payload: dict[str, Any],
    timeout_seconds: float | None,
    process_target: Any | None = None,
) -> tuple[str, CoordinateRescueResult]:
    """Run one case in a child process and terminate it on timeout.

    A separate child process is required because cancelling a running
    ``Future`` does not stop native/SymPy computation.  This function is used
    by the bounded worker pool, so one permanently stuck case cannot block the
    parent experiment.
    """
    context = mp.get_context("spawn")
    result_queue = context.Queue(maxsize=1)
    target = process_target or _case_process_entry
    process = context.Process(target=target, args=(payload, result_queue))
    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join()
        result_queue.close()
        return "timeout", _timeout_result(payload, float(timeout_seconds))

    try:
        result_dict = result_queue.get(timeout=1.0)
    except queue.Empty:
        result_queue.close()
        return "worker_error", _worker_error_result(
            payload,
            f"case subprocess exited with code {process.exitcode} without a result",
            "WorkerExitError",
        )
    finally:
        result_queue.close()

    if "error" in result_dict:
        return "worker_error", _worker_error_result(
            payload,
            result_dict.get("error", "unknown worker error"),
            result_dict.get("exception_type", "WorkerError"),
        )
    return "completed", _dict_to_coordinate_rescue_result(result_dict)


def _coordinate_rescue_result_to_dict(cr: CoordinateRescueResult) -> dict[str, Any]:
    """Convert a CoordinateRescueResult to a serialisable dict."""
    return {
        "case_id": cr.case_id,
        "degree": cr.degree,
        "true_rank": cr.true_rank,
        "rank_certified": cr.rank_certified,
        "baseline_failure_stage": cr.baseline_failure_stage,
        "baseline_failure_reason": cr.baseline_failure_reason,
        "transformations_attempted": cr.transformations_attempted,
        "c_stage_escaped": cr.c_stage_escaped,
        "full_rescued": cr.rescued,
        "first_c_escape_transform": cr.first_c_escape_transform,
        "first_full_rescue_transform": cr.first_success_transform_id,
        "selected_p_after_transform": cr.selected_p_after_transform,
        "selected_chart_after_transform": cr.selected_chart_after_transform,
        "recovered_rank": cr.recovered_rank,
        "original_space_residual": cr.original_space_residual,
        "runtime_seconds": cr.runtime_seconds,
        "downstream_failure_stage": cr.downstream_failure_stage,
        "failure_reason_if_unrescued": cr.failure_reason_if_unrescued,
        "worker_error": cr.worker_error,
        "worker_exception_type": cr.worker_exception_type,
        "worker_exception_message": cr.worker_exception_message,
        "timed_out": cr.timed_out,
        "timeout_seconds": cr.timeout_seconds,
        "attempt_results": [
            {
                "transform_id": ar.transform_id,
                "transform_desc": ar.transform_desc,
                "solver_success": ar.solver_success,
                "c_stage_passed": ar.c_stage_passed,
                "recovered_rank": ar.recovered_rank,
                "selected_p": ar.selected_p,
                "selected_chart": ar.selected_chart,
                "transformed_residual": ar.transformed_residual,
                "original_space_residual": ar.original_space_residual,
                "original_space_success": ar.original_space_success,
                "runtime_seconds": ar.runtime_seconds,
                "error_message": ar.error_message,
                "failure_classification": ar.failure_classification,
            }
            for ar in cr.attempt_results
        ],
    }


# ---------------------------------------------------------------------------
# Parallel case runner with checkpointing
# ---------------------------------------------------------------------------

def run_coordinate_rescue_cases(
    cases: list[LargeBenchmarkResult],
    *,
    output_dir: str = "results/quotient_coordinate_rescue_seed2027_clean",
    global_seed: int = 2027,
    workers: int | None = None,
    resume: bool = True,
    residual_tol: float = 1e-10,
    formal_results_path: str = DEFAULT_FORMAL_RESULTS_PATH,
    expected_case_count: int = DEFAULT_EXPECTED_C_FAILURE_COUNT,
    case_timeout_seconds: float | None = None,
) -> CoordinateRescueRun:
    """Run a controlled rescue experiment with killable case watchdogs.

    Completed cases are checkpointed atomically.  Timeouts and worker
    infrastructure errors remain separate from completed solver outcomes and
    therefore cannot be mistaken for ordinary C-stage failures.
    """
    if workers is None:
        workers = os.cpu_count() or 4

    if case_timeout_seconds is not None and case_timeout_seconds <= 0:
        raise ValueError("case_timeout_seconds must be positive or None")

    if len(cases) != expected_case_count:
        raise ValueError(
            f"expected {expected_case_count} cases, got {len(cases)}; refusing controlled run"
        )

    experiment_fingerprint = build_experiment_fingerprint(
        global_seed=global_seed,
        residual_tol=residual_tol,
        formal_results_path=formal_results_path,
        expected_case_count=expected_case_count,
        case_timeout_seconds=case_timeout_seconds,
    )

    os.makedirs(_checkpoint_dir(output_dir), exist_ok=True)

    already_done: list[CoordinateRescueResult] = []
    pending: list[LargeBenchmarkResult] = []

    for case in cases:
        if resume:
            ckpt = load_checkpoint(
                output_dir,
                case.case_id,
                expected_fingerprint=experiment_fingerprint,
                strict=True,
            )
            if ckpt is not None:
                already_done.append(checkpoint_to_result(ckpt))
                continue
        pending.append(case)

    if not pending:
        return CoordinateRescueRun(
            completed_results=already_done,
            expected_case_count=expected_case_count,
        )

    payloads = [
        _worker_case_payload(
            case,
            global_seed,
            residual_tol,
            output_dir,
            experiment_fingerprint,
        )
        for case in pending
    ]

    completed = list(already_done)
    timed_out: list[CoordinateRescueResult] = []
    worker_errors: list[CoordinateRescueResult] = []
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
                    payload,
                    str(exc),
                    type(exc).__name__,
                ))
                continue
            if outcome == "completed":
                completed.append(result)
            elif outcome == "timeout":
                _save_noncompleted_record(
                    output_dir,
                    result,
                    experiment_fingerprint=experiment_fingerprint,
                )
                timed_out.append(result)
            else:
                _save_noncompleted_record(
                    output_dir,
                    result,
                    experiment_fingerprint=experiment_fingerprint,
                )
                worker_errors.append(result)

    return CoordinateRescueRun(
        completed_results=completed,
        timed_out_results=timed_out,
        worker_error_results=worker_errors,
        expected_case_count=expected_case_count,
    )


def _dict_to_coordinate_rescue_result(d: dict[str, Any]) -> CoordinateRescueResult:
    """Reconstruct CoordinateRescueResult from worker return dict."""
    cr = CoordinateRescueResult(
        case_id=d["case_id"],
        degree=d["degree"],
        true_rank=d["true_rank"],
        rank_certified=d.get("rank_certified", True),
        baseline_failure_stage=d.get("baseline_failure_stage", "C_quotient_basis"),
        baseline_failure_reason=d.get("baseline_failure_reason", ""),
        transformations_attempted=d.get("transformations_attempted", 0),
        rescued=d.get("full_rescued", False),
        c_stage_escaped=d.get("c_stage_escaped", False),
        first_success_transform_id=d.get("first_full_rescue_transform", ""),
        first_c_escape_transform=d.get("first_c_escape_transform", ""),
        selected_p_after_transform=d.get("selected_p_after_transform"),
        selected_chart_after_transform=d.get("selected_chart_after_transform", ""),
        recovered_rank=d.get("recovered_rank"),
        original_space_residual=d.get("original_space_residual"),
        runtime_seconds=d.get("runtime_seconds", 0.0),
        downstream_failure_stage=d.get("downstream_failure_stage", ""),
        failure_reason_if_unrescued=d.get("failure_reason_if_unrescued", ""),
    )
    for ar_data in d.get("attempt_results", []):
        cr.attempt_results.append(TransformAttemptResult(
            transform_id=ar_data["transform_id"],
            transform_desc=ar_data.get("transform_desc", ""),
            solver_success=ar_data.get("solver_success", False),
            c_stage_passed=ar_data.get("c_stage_passed", False),
            recovered_rank=ar_data.get("recovered_rank"),
            selected_p=ar_data.get("selected_p"),
            selected_chart=ar_data.get("selected_chart", ""),
            transformed_residual=ar_data.get("transformed_residual"),
            original_space_residual=ar_data.get("original_space_residual"),
            original_space_success=ar_data.get("original_space_success", False),
            runtime_seconds=ar_data.get("runtime_seconds", 0.0),
            error_message=ar_data.get("error_message"),
        ))
    return cr


# ---------------------------------------------------------------------------
# Status computation (no solver runs)
# ---------------------------------------------------------------------------

def compute_rescue_status(
    cases: list[LargeBenchmarkResult],
    output_dir: str,
    *,
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Count completed / rescued / remaining from checkpoints."""
    total = len(cases)
    completed = 0
    rescued = 0
    unrescued = 0
    c_escaped = 0

    for case in cases:
        ckpt = load_checkpoint(
            output_dir,
            case.case_id,
            expected_fingerprint=expected_fingerprint,
        )
        if ckpt is None:
            continue
        completed += 1
        if ckpt.get("full_rescued", False):
            rescued += 1
            c_escaped += 1
        else:
            unrescued += 1
            if ckpt.get("c_stage_escaped", False):
                c_escaped += 1

    remaining = total - completed
    pct = (completed / total * 100.0) if total > 0 else 0.0

    return {
        "total_cases": total,
        "completed": completed,
        "completed_rescued": rescued,
        "completed_unrescued": unrescued,
        "completed_c_stage_escaped": c_escaped,
        "remaining": remaining,
        "pct_complete": round(pct, 1),
    }


# ---------------------------------------------------------------------------
# Materialize
# ---------------------------------------------------------------------------

def materialize_checkpoints(
    cases: list[LargeBenchmarkResult],
    output_dir: str,
    *,
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Reconstruct aggregate statistics from all available checkpoints."""
    total = len(cases)
    ckpt_dir = _checkpoint_dir(output_dir)
    if not os.path.isdir(ckpt_dir):
        return {"error": f"Checkpoint directory not found: {ckpt_dir}"}

    found = 0
    rescued = 0
    unrescued = 0
    c_escaped = 0
    downstream_fails = 0
    by_cell: dict[tuple[int, int], dict[str, int]] = defaultdict(
        lambda: {"total": 0, "rescued": 0, "unrescued": 0, "c_escaped": 0}
    )

    for case in cases:
        ckpt = load_checkpoint(
            output_dir,
            case.case_id,
            expected_fingerprint=expected_fingerprint,
        )
        if ckpt is None:
            continue
        found += 1
        cell = (case.degree, case.true_rank)
        by_cell[cell]["total"] += 1

        if ckpt.get("full_rescued", False):
            rescued += 1
            c_escaped += 1
            by_cell[cell]["rescued"] += 1
            by_cell[cell]["c_escaped"] += 1
        else:
            unrescued += 1
            by_cell[cell]["unrescued"] += 1
            if ckpt.get("c_stage_escaped", False):
                c_escaped += 1
                by_cell[cell]["c_escaped"] += 1
            if ckpt.get("downstream_failure_stage"):
                downstream_fails += 1

    return {
        "total_cases": total,
        "checkpoints_found": found,
        "rescued": rescued,
        "unrescued": unrescued,
        "c_stage_escaped": c_escaped,
        "downstream_failures": downstream_fails,
        "by_cell": {
            f"d{d}_r{r}": stats
            for (d, r), stats in sorted(by_cell.items())
        },
    }


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------

def write_case_rescue_csv(
    results: list[CoordinateRescueResult],
    path: str,
) -> None:
    """Write per-case rescue summary CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        "case_id", "degree", "true_rank", "rank_certified",
        "transformations_attempted",
        "rescued", "c_stage_escaped",
        "first_c_escape_transform", "first_full_rescue_transform",
        "recovered_rank", "selected_p", "selected_chart",
        "original_space_residual",
        "downstream_failure_stage", "failure_reason_if_unrescued",
        "worker_error", "worker_exception_type", "worker_exception_message",
        "timed_out", "timeout_seconds",
        "runtime_seconds",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for cr in sorted(results, key=lambda x: x.case_id):
            writer.writerow({
                "case_id": cr.case_id,
                "degree": cr.degree,
                "true_rank": cr.true_rank,
                "rank_certified": cr.rank_certified,
                "transformations_attempted": cr.transformations_attempted,
                "rescued": cr.rescued,
                "c_stage_escaped": cr.c_stage_escaped,
                "first_c_escape_transform": cr.first_c_escape_transform,
                "first_full_rescue_transform": cr.first_success_transform_id,
                "recovered_rank": cr.recovered_rank,
                "selected_p": cr.selected_p_after_transform,
                "selected_chart": cr.selected_chart_after_transform,
                "original_space_residual": (
                    f"{cr.original_space_residual:.6e}"
                    if cr.original_space_residual is not None else ""
                ),
                "downstream_failure_stage": cr.downstream_failure_stage,
                "failure_reason_if_unrescued": cr.failure_reason_if_unrescued,
                "worker_error": cr.worker_error,
                "worker_exception_type": cr.worker_exception_type,
                "worker_exception_message": cr.worker_exception_message,
                "timed_out": cr.timed_out,
                "timeout_seconds": cr.timeout_seconds,
                "runtime_seconds": f"{cr.runtime_seconds:.3f}",
            })


def write_transform_attempts_csv(
    results: list[CoordinateRescueResult],
    path: str,
) -> None:
    """Write per-transform-attempt detail CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        "case_id", "degree", "true_rank",
        "transform_id", "transform_desc",
        "solver_success", "c_stage_passed",
        "recovered_rank", "selected_p", "selected_chart",
        "transformed_residual", "original_space_residual",
        "original_space_success",
        "runtime_seconds", "error_message", "failure_classification",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for cr in sorted(results, key=lambda x: x.case_id):
            for ar in cr.attempt_results:
                writer.writerow({
                    "case_id": cr.case_id,
                    "degree": cr.degree,
                    "true_rank": cr.true_rank,
                    "transform_id": ar.transform_id,
                    "transform_desc": ar.transform_desc,
                    "solver_success": ar.solver_success,
                    "c_stage_passed": ar.c_stage_passed,
                    "recovered_rank": ar.recovered_rank,
                    "selected_p": ar.selected_p,
                    "selected_chart": ar.selected_chart or "",
                    "transformed_residual": (
                        f"{ar.transformed_residual:.6e}"
                        if ar.transformed_residual is not None else ""
                    ),
                    "original_space_residual": (
                        f"{ar.original_space_residual:.6e}"
                        if ar.original_space_residual is not None else ""
                    ),
                    "original_space_success": ar.original_space_success,
                    "runtime_seconds": f"{ar.runtime_seconds:.3f}",
                    "error_message": ar.error_message or "",
                    "failure_classification": ar.failure_classification,
                })
