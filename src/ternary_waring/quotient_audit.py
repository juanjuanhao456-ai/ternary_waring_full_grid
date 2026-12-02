"""Quotient-basis internal failure audit.

Deep-dive into C_quotient_basis failures using diagnose_case's
StageResult.error_type and error_message — NOT the outer
solve_waring RuntimeError.

This module does **not** modify any solver, quotient, or benchmark logic.
"""

import csv
import hashlib
import json
import os
import re as _re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .benchmark import diagnose_case, DiagnoseResult, StageResult
from .benchmark_generators import generate_synthetic_case
from .benchmark_runner import (
    LargeBenchmarkResult,
    read_benchmark_results_csv,
)

# Message normalization
_NUMBER_PATTERN = _re.compile(r"\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b")

def _norm(msg):
    if msg is None:
        return None
    return _NUMBER_PATTERN.sub("{n}", msg)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class QuotientDiagnosticRecord:
    """One chart/p/rank attempt from diagnose_case."""
    case_id: str
    degree: int
    true_rank: int
    chart: str
    p: int
    attempted_rank: int
    A_apolar_success: bool
    B_dehomogenize_success: bool
    C_quotient_basis_success: bool
    C_error_type: str | None = None
    C_error_message: str | None = None
    C_normalized_message: str | None = None
    D_mult_matrices_success: bool | None = None
    D_error_type: str | None = None
    D_error_message: str | None = None
    E_joint_eigen_success: bool | None = None
    E_error_type: str | None = None
    E_error_message: str | None = None
    F_weights_success: bool | None = None
    F_error_type: str | None = None
    F_error_message: str | None = None
    quotient_basis: list | None = None
    quotient_basis_dimension: int | None = None
    commutator_norm: float | None = None
    my_eigenvalues: list | None = None
    mz_eigenvalues: list | None = None
    min_eigenvalue_gap: float | None = None


@dataclass
class CaseQuotientSummary:
    """Aggregate quotient diagnostics for one case across all attempts."""
    case_id: str
    degree: int
    true_rank: int
    total_attempts: int
    c_success_attempts: int
    c_failure_attempts: int
    all_charts_fail_at_C: bool
    all_p_fail_at_C: bool
    attempts: list[QuotientDiagnosticRecord] = field(default_factory=list)



# ---------------------------------------------------------------------------
# Deterministic stratified C-failure sampling
# ---------------------------------------------------------------------------

def select_stratified_c_failures(
    results: list[LargeBenchmarkResult],
    sampling_seed: int = 42,
    target_total: int = 60,
) -> list[LargeBenchmarkResult]:
    """Select a deterministic stratified sample of C_quotient_basis failures.

    Stratifies by (degree, true_rank), then takes a proportional sample
    from each cell, ensuring at least 1 case per cell with any C failures.

    Returns
    -------
    list[LargeBenchmarkResult]
        Selected C-failure cases, sorted by (degree, true_rank, case_id).
    """
    # Collect C failures by cell.
    c_failures = [
        r for r in results
        if not r.solver_success and r.failure_stage
        and "C_quotient" in r.failure_stage
    ]
    by_cell: dict[tuple[int, int], list[LargeBenchmarkResult]] = defaultdict(list)
    for r in c_failures:
        by_cell[(r.degree, r.true_rank)].append(r)

    # Sort cases within each cell deterministically by case_id.
    for key in by_cell:
        by_cell[key].sort(key=lambda r: r.case_id)

    # Build stratified sample.
    n_cells = len(by_cell)
    per_cell_base = max(1, target_total // n_cells)
    rng = np.random.default_rng(sampling_seed)

    selected: list[LargeBenchmarkResult] = []
    for key in sorted(by_cell):
        pool = by_cell[key]
        n_take = min(per_cell_base, len(pool))
        # Deterministic: take first n_take (by case_id order),
        # plus any extras up to proportional allocation.
        extra = min(
            max(0, int(len(pool) / len(c_failures) * target_total) - n_take),
            len(pool) - n_take,
        )
        n_take += extra
        n_take = min(n_take, len(pool))
        taken = pool[:n_take]
        selected.extend(taken)

    selected.sort(key=lambda r: (r.degree, r.true_rank, r.case_id))
    return selected


def write_selected_cases_csv(
    selected: list[LargeBenchmarkResult],
    path: str,
) -> None:
    """Write selected C-failure cases to CSV."""
    cols = ["case_id", "degree", "true_rank", "seed", "catalecticant_lower_bound",
            "rank_certified", "failure_stage", "failure_reason"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in selected:
            w.writerow({
                "case_id": r.case_id,
                "degree": str(r.degree),
                "true_rank": str(r.true_rank),
                "seed": str(r.seed),
                "catalecticant_lower_bound": str(r.catalecticant_lower_bound),
                "rank_certified": "True" if r.rank_certified else "False",
                "failure_stage": r.failure_stage or "",
                "failure_reason": r.failure_reason or "",
            })


# ---------------------------------------------------------------------------
# Case index parser
# ---------------------------------------------------------------------------

def _parse_case_index(case_id: str) -> int:
    try:
        return int(case_id.split("_i")[-1])
    except (ValueError, IndexError):
        return 0


# ---------------------------------------------------------------------------
# Diagnostic replay
# ---------------------------------------------------------------------------

def run_quotient_diagnostics(
    selected: list[LargeBenchmarkResult],
    global_seed: int = 2027,
) -> list[CaseQuotientSummary]:
    """Run diagnose_case on each selected C failure and extract per-stage results.

    For each case, regenerates the polynomial via generate_synthetic_case,
    runs diagnose_case, and parses every chart/p/rank attempt into
    QuotientDiagnosticRecord.

    Returns
    -------
    list[CaseQuotientSummary]
        One per case, with per-attempt breakdown.
    """
    summaries: list[CaseQuotientSummary] = []

    for i, r in enumerate(selected):
        case_index = _parse_case_index(r.case_id)
        try:
            sc = generate_synthetic_case(
                r.degree, r.true_rank, global_seed, case_index)
        except Exception:
            continue

        try:
            diag = diagnose_case(
                sc.polynomial, r.true_rank, sc.weights, sc.factors)
        except Exception:
            continue

        attempts: list[QuotientDiagnosticRecord] = []
        c_ok = 0
        c_fail = 0

        for trace in diag.traces:
            chart = trace["chart"]
            p_val = trace["p"]
            rank_val = trace["rank"]
            stages = trace["stages"]

            # Find C stage.
            c_stage = None
            d_stage = None
            e_stage = None
            f_stage = None
            for s in stages:
                if s.stage == "C_quotient_basis":
                    c_stage = s
                elif s.stage == "D_mult_matrices":
                    d_stage = s
                elif s.stage == "E_joint_eigen":
                    e_stage = s
                elif s.stage == "F_weights":
                    f_stage = s

            # Collect earlier stages.
            a_ok = any(s.stage == "A_apolar" and s.success for s in stages)
            b_ok = any(s.stage == "B_dehomogenize" and s.success for s in stages)

            c_ok_flag = c_stage.success if c_stage else False
            if c_ok_flag:
                c_ok += 1
            else:
                c_fail += 1

            qdr = QuotientDiagnosticRecord(
                case_id=r.case_id,
                degree=r.degree,
                true_rank=r.true_rank,
                chart=chart,
                p=p_val,
                attempted_rank=rank_val,
                A_apolar_success=a_ok,
                B_dehomogenize_success=b_ok,
                C_quotient_basis_success=c_ok_flag,
                C_error_type=c_stage.error_type if c_stage and not c_stage.success else None,
                C_error_message=c_stage.error_message if c_stage and not c_stage.success else None,
                C_normalized_message=_norm(c_stage.error_message) if c_stage and not c_stage.success else None,
                D_mult_matrices_success=d_stage.success if d_stage else None,
                D_error_type=d_stage.error_type if d_stage and not d_stage.success else None,
                D_error_message=d_stage.error_message if d_stage and not d_stage.success else None,
                E_joint_eigen_success=e_stage.success if e_stage else None,
                E_error_type=e_stage.error_type if e_stage and not e_stage.success else None,
                E_error_message=e_stage.error_message if e_stage and not e_stage.success else None,
                F_weights_success=f_stage.success if f_stage else None,
                F_error_type=f_stage.error_type if f_stage and not f_stage.success else None,
                F_error_message=f_stage.error_message if f_stage and not f_stage.success else None,
                quotient_basis=c_stage.quotient_basis if c_stage and c_stage.success else None,
                quotient_basis_dimension=len(c_stage.quotient_basis) if c_stage and c_stage.success and c_stage.quotient_basis else None,
                commutator_norm=d_stage.commutator_norm if d_stage and d_stage.success else None,
                my_eigenvalues=d_stage.my_eigenvalues if d_stage and d_stage.success else None,
                mz_eigenvalues=d_stage.mz_eigenvalues if d_stage and d_stage.success else None,
                min_eigenvalue_gap=d_stage.min_eigenvalue_gap if d_stage and d_stage.success else None,
            )
            attempts.append(qdr)

        summaries.append(CaseQuotientSummary(
            case_id=r.case_id,
            degree=r.degree,
            true_rank=r.true_rank,
            total_attempts=len(attempts),
            c_success_attempts=c_ok,
            c_failure_attempts=c_fail,
            all_charts_fail_at_C=(c_ok == 0),
            all_p_fail_at_C=(c_ok == 0),
            attempts=attempts,
        ))

    return summaries



# ---------------------------------------------------------------------------
# CSV writers for diagnostic data
# ---------------------------------------------------------------------------

_ATTEMPT_COLS = [
    "case_id", "degree", "true_rank", "chart", "p", "attempted_rank",
    "A_apolar_success", "B_dehomogenize_success", "C_quotient_basis_success",
    "C_error_type", "C_error_message", "C_normalized_message",
    "D_mult_matrices_success", "D_error_type", "D_error_message",
    "E_joint_eigen_success", "E_error_type", "E_error_message",
    "F_weights_success", "F_error_type", "F_error_message",
    "quotient_basis_dimension", "commutator_norm",
    "min_eigenvalue_gap",
]

def write_attempts_csv(summaries: list, path: str) -> None:
    """Write all diagnostic attempts to CSV."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_ATTEMPT_COLS, extrasaction="ignore")
        w.writeheader()
        for cs in summaries:
            for a in cs.attempts:
                row = {
                    "case_id": a.case_id,
                    "degree": str(a.degree),
                    "true_rank": str(a.true_rank),
                    "chart": a.chart,
                    "p": str(a.p),
                    "attempted_rank": str(a.attempted_rank),
                    "A_apolar_success": "True" if a.A_apolar_success else "False",
                    "B_dehomogenize_success": "True" if a.B_dehomogenize_success else "False",
                    "C_quotient_basis_success": "True" if a.C_quotient_basis_success else "False",
                    "C_error_type": a.C_error_type or "",
                    "C_error_message": a.C_error_message or "",
                    "C_normalized_message": a.C_normalized_message or "",
                    "D_mult_matrices_success": "True" if a.D_mult_matrices_success else ("False" if a.D_mult_matrices_success is False else ""),
                    "D_error_type": a.D_error_type or "",
                    "D_error_message": a.D_error_message or "",
                    "E_joint_eigen_success": "True" if a.E_joint_eigen_success else ("False" if a.E_joint_eigen_success is False else ""),
                    "E_error_type": a.E_error_type or "",
                    "E_error_message": a.E_error_message or "",
                    "F_weights_success": "True" if a.F_weights_success else ("False" if a.F_weights_success is False else ""),
                    "F_error_type": a.F_error_type or "",
                    "F_error_message": a.F_error_message or "",
                    "quotient_basis_dimension": str(a.quotient_basis_dimension) if a.quotient_basis_dimension is not None else "",
                    "commutator_norm": repr(a.commutator_norm) if a.commutator_norm is not None else "",
                    "min_eigenvalue_gap": repr(a.min_eigenvalue_gap) if a.min_eigenvalue_gap is not None else "",
                }
                w.writerow(row)


# ---------------------------------------------------------------------------
# Internal C error taxonomy
# ---------------------------------------------------------------------------

def build_internal_c_taxonomy(
    summaries: list[CaseQuotientSummary],
) -> list[dict[str, Any]]:
    """Build taxonomy from internal C_quotient_basis StageResult errors.

    Only counts C-failure attempts (C_quotient_basis_success=False).
    Groups by (C_error_type, C_normalized_message).

    Returns
    -------
    list[dict]
        Sorted by count descending.
    """
    counter: Counter = Counter()
    for cs in summaries:
        for a in cs.attempts:
            if not a.C_quotient_basis_success:
                key = (
                    a.C_error_type or "(no exception)",
                    a.C_normalized_message or a.C_error_message or "(no message)",
                )
                counter[key] += 1

    rows = []
    total_c_fails = sum(counter.values())
    for (exc_type, msg), count in counter.most_common():
        rows.append({
            "internal_exception_type": exc_type,
            "internal_message_pattern": msg,
            "attempt_count": count,
            "pct_of_C_failures": count / total_c_fails if total_c_fails > 0 else None,
        })
    return rows


def write_internal_c_taxonomy_csv(rows: list[dict], path: str) -> None:
    """Write internal C error taxonomy to CSV."""
    cols = ["internal_exception_type", "internal_message_pattern",
            "attempt_count", "pct_of_C_failures"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({
                "internal_exception_type": row["internal_exception_type"],
                "internal_message_pattern": row["internal_message_pattern"],
                "attempt_count": str(row["attempt_count"]),
                "pct_of_C_failures": f"{row['pct_of_C_failures']:.4f}" if row["pct_of_C_failures"] is not None else "",
            })


# ---------------------------------------------------------------------------
# Chart/p analysis
# ---------------------------------------------------------------------------

def analyze_chart_p_patterns(
    summaries: list[CaseQuotientSummary],
) -> dict[str, Any]:
    """Analyze which chart/p combinations survive C_quotient_basis.

    Returns
    -------
    dict
        With keys: chart_stats, p_stats, degree_rank_stats.
    """
    # chart x success/failure
    chart_counter: dict[str, dict] = defaultdict(lambda: {"ok": 0, "fail": 0})
    p_counter: dict[int, dict] = defaultdict(lambda: {"ok": 0, "fail": 0})
    dr_counter: dict[tuple[int, int], dict] = defaultdict(lambda: {"ok": 0, "fail": 0})

    for cs in summaries:
        for a in cs.attempts:
            ch = a.chart
            pv = a.p
            dr = (a.degree, a.true_rank)
            if a.C_quotient_basis_success:
                chart_counter[ch]["ok"] += 1
                p_counter[pv]["ok"] += 1
                dr_counter[dr]["ok"] += 1
            else:
                chart_counter[ch]["fail"] += 1
                p_counter[pv]["fail"] += 1
                dr_counter[dr]["fail"] += 1

    def _make_chart_rows():
        rows = []
        for ch in sorted(chart_counter):
            s = chart_counter[ch]
            total = s["ok"] + s["fail"]
            rows.append({
                "chart": ch,
                "C_success": s["ok"],
                "C_failure": s["fail"],
                "total": total,
                "C_success_rate": s["ok"] / total if total > 0 else None,
            })
        return rows

    def _make_p_rows():
        rows = []
        for pv in sorted(p_counter):
            s = p_counter[pv]
            total = s["ok"] + s["fail"]
            rows.append({
                "p": pv,
                "C_success": s["ok"],
                "C_failure": s["fail"],
                "total": total,
                "C_success_rate": s["ok"] / total if total > 0 else None,
            })
        return rows

    def _make_dr_rows():
        rows = []
        for (d, rk) in sorted(dr_counter):
            s = dr_counter[(d, rk)]
            total = s["ok"] + s["fail"]
            rows.append({
                "degree": d,
                "true_rank": rk,
                "C_success": s["ok"],
                "C_failure": s["fail"],
                "total": total,
                "C_success_rate": s["ok"] / total if total > 0 else None,
            })
        return rows

    return {
        "chart_stats": _make_chart_rows(),
        "p_stats": _make_p_rows(),
        "degree_rank_stats": _make_dr_rows(),
    }


def write_chart_p_summary_csv(patterns: dict, path: str) -> None:
    """Write chart/p analysis to CSV with sections."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)

        w.writerow(["=== Chart x C success/failure ==="])
        w.writerow(["chart", "C_success", "C_failure", "total", "C_success_rate"])
        for r in patterns["chart_stats"]:
            w.writerow([r["chart"], r["C_success"], r["C_failure"],
                         r["total"], r["C_success_rate"]])

        w.writerow([])
        w.writerow(["=== p x C success/failure ==="])
        w.writerow(["p", "C_success", "C_failure", "total", "C_success_rate"])
        for r in patterns["p_stats"]:
            w.writerow([r["p"], r["C_success"], r["C_failure"],
                         r["total"], r["C_success_rate"]])

        w.writerow([])
        w.writerow(["=== (degree, rank) x C success/failure ==="])
        w.writerow(["degree", "true_rank", "C_success", "C_failure", "total", "C_success_rate"])
        for r in patterns["degree_rank_stats"]:
            w.writerow([r["degree"], r["true_rank"], r["C_success"],
                         r["C_failure"], r["total"], r["C_success_rate"]])


# ---------------------------------------------------------------------------
# 100%-failure cell analysis
# ---------------------------------------------------------------------------

def analyze_100pct_failure_cells(
    summaries: list[CaseQuotientSummary],
    results: list[LargeBenchmarkResult],
) -> list[dict[str, Any]]:
    """Check whether 100%-failure cells truly have zero C-success across all attempts."""
    # Identify 100%-failure cells from formal results.
    by_cell: dict[tuple[int, int], dict] = defaultdict(lambda: {"N": 0, "success": 0})
    for r in results:
        key = (r.degree, r.true_rank)
        by_cell[key]["N"] += 1
        if r.solver_success:
            by_cell[key]["success"] += 1

    hundred_pct_cells = {
        key for key, s in by_cell.items()
        if s["N"] == 25 and s["success"] == 0
    }

    # Check sampled cases from those cells.
    rows = []
    for cs in summaries:
        key = (cs.degree, cs.true_rank)
        if key not in hundred_pct_cells:
            continue
        c_ok = cs.c_success_attempts
        c_fail = cs.c_failure_attempts
        any_c_ok = (c_ok > 0)
        rows.append({
            "case_id": cs.case_id,
            "degree": cs.degree,
            "true_rank": cs.true_rank,
            "total_attempts": cs.total_attempts,
            "C_success_attempts": c_ok,
            "C_failure_attempts": c_fail,
            "any_attempt_survives_C": any_c_ok,
            "all_attempts_fail_at_C": (c_ok == 0),
        })
    return rows


# ---------------------------------------------------------------------------
# Mixed-outcome comparison
# ---------------------------------------------------------------------------

def run_mixed_outcome_comparison(
    results: list[LargeBenchmarkResult],
    summaries: list[CaseQuotientSummary],
    global_seed: int = 2027,
    max_pairs_per_cell: int = 2,
) -> list[dict[str, Any]]:
    """Compare C-failure diagnostics against success diagnostics in same (d,r) cell.

    For mixed-outcome cells (both successes and C failures exist),
    runs diagnose_case on matched success cases and compares
    per-stage statistics.
    """
    # Identify mixed-outcome cells.
    by_cell: dict[tuple[int, int], dict] = defaultdict(
        lambda: {"success_ids": [], "c_fail_ids": []})
    for r in results:
        key = (r.degree, r.true_rank)
        if r.solver_success:
            by_cell[key]["success_ids"].append(r)
        elif r.failure_stage and "C_quotient" in (r.failure_stage or ""):
            by_cell[key]["c_fail_ids"].append(r)

    rows = []
    for (d, rk), slot in sorted(by_cell.items()):
        if not slot["success_ids"] or not slot["c_fail_ids"]:
            continue
        n_pairs = min(max_pairs_per_cell, len(slot["success_ids"]),
                       len(slot["c_fail_ids"]))

        for i in range(n_pairs):
            sr = slot["success_ids"][i]
            fr = slot["c_fail_ids"][i]

            # Run diagnostics on success case.
            sci = _parse_case_index(sr.case_id)
            try:
                sc_s = generate_synthetic_case(d, rk, global_seed, sci)
                diag_s = diagnose_case(sc_s.polynomial, rk, sc_s.weights, sc_s.factors)
            except Exception:
                diag_s = None

            # Find matching C-failure summary.
            cs = next((s for s in summaries if s.case_id == fr.case_id), None)

            s_c_attempts = 0
            s_apolar_count = 0
            s_basis_sizes = []
            if diag_s:
                for t in diag_s.traces:
                    for s in t["stages"]:
                        if s.stage == "C_quotient_basis" and s.success:
                            s_c_attempts += 1
                            if s.quotient_basis:
                                s_basis_sizes.append(len(s.quotient_basis))
                        if s.stage == "A_apolar" and s.success:
                            s_apolar_count += 1

            f_c_attempts = cs.c_success_attempts if cs else 0
            f_basis_sizes = []
            if cs:
                for a in cs.attempts:
                    if a.C_quotient_basis_success and a.quotient_basis_dimension:
                        f_basis_sizes.append(a.quotient_basis_dimension)

            rows.append({
                "degree": d, "true_rank": rk, "pair_index": i,
                "success_case_id": sr.case_id,
                "success_C_passes": s_c_attempts,
                "success_mean_basis_size": (
                    np.mean(s_basis_sizes) if s_basis_sizes else None),
                "failure_case_id": fr.case_id,
                "failure_C_passes": f_c_attempts,
                "failure_mean_basis_size": (
                    np.mean(f_basis_sizes) if f_basis_sizes else None),
            })
    return rows


def write_mixed_comparison_csv(rows: list[dict], path: str) -> None:
    """Write mixed-outcome comparison to CSV."""
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            fh.write("No mixed-outcome cells with both success and C failure.\n")
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: str(v) if v is not None else "" for k, v in row.items()})


# ---------------------------------------------------------------------------
# Quotient dimension evidence
# ---------------------------------------------------------------------------

def extract_quotient_dimension_evidence(
    summaries: list[CaseQuotientSummary],
) -> list[dict[str, Any]]:
    """Extract expected vs observed quotient dimensions from error messages.

    Parses C_error_message for patterns like:
    - "coefficient matrix rank {n} is less than expected rank {n}"
    - "only {n} standard monomial candidates for expected rank {n}"
    """
    rows = []
    for cs in summaries:
        for a in cs.attempts:
            if a.C_quotient_basis_success:
                continue
            msg = a.C_error_message or ""
            expected_dim = None
            observed_dim = None
            dim_note = ""

            # Pattern: "coefficient matrix rank N is less than expected rank M"
            import re
            m1 = re.search(
                r"coefficient matrix rank (\d+) is less than expected rank (\d+)",
                msg,
            )
            if m1:
                observed_dim = int(m1.group(1))
                expected_dim = int(m1.group(2))
                dim_note = "matrix_rank_insufficient"

            # Pattern: "only N standard monomial candidates for expected rank M"
            m2 = re.search(
                r"only (\d+) standard monomial candidates for expected rank (\d+)",
                msg,
            )
            if m2:
                observed_dim = int(m2.group(1))
                expected_dim = int(m2.group(2))
                dim_note = "insufficient_standard_monomials"

            if expected_dim is not None:
                rows.append({
                    "case_id": a.case_id,
                    "degree": a.degree,
                    "true_rank": a.true_rank,
                    "chart": a.chart,
                    "p": a.p,
                    "attempted_rank": a.attempted_rank,
                    "expected_quotient_dim": expected_dim,
                    "observed_quotient_dim": observed_dim,
                    "dimension_note": dim_note,
                })
    return rows


def write_quotient_dimension_csv(rows: list[dict], path: str) -> None:
    """Write quotient dimension evidence to CSV."""
    cols = ["case_id", "degree", "true_rank", "chart", "p",
            "attempted_rank", "expected_quotient_dim",
            "observed_quotient_dim", "dimension_note"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: str(v) if v is not None else "" for k, v in row.items()})


# ---------------------------------------------------------------------------
# Ground-truth factor descriptors (C-failure focused)
# ---------------------------------------------------------------------------

def compute_factor_descriptors_for_cases(
    selected: list[LargeBenchmarkResult],
    global_seed: int = 2027,
) -> list[dict[str, Any]]:
    """Compute geometric descriptors of planted factors for selected C failures."""
    rows = []
    for r in selected:
        ci = _parse_case_index(r.case_id)
        try:
            sc = generate_synthetic_case(
                r.degree, r.true_rank, global_seed, ci)
            factors = sc.factors

            # Zero-coordinate count.
            zero_counts = [
                sum(1 for coord in f if abs(coord) < 1e-12)
                for f in factors
            ]
            total_zero = sum(zero_counts)

            # Per-chart boundary point count.
            # Chart x: x=1 => check if a (x-coordinate of factor) is ~0
            # Chart y: y=1 => check if b ~0
            # Chart z: z=1 => check if c ~0
            x_boundary = sum(1 for f in factors if abs(f[0]) < 1e-12)
            y_boundary = sum(1 for f in factors if abs(f[1]) < 1e-12)
            z_boundary = sum(1 for f in factors if abs(f[2]) < 1e-12)

            # Pairwise projective separation.
            pairwise_seps = []
            for i in range(len(factors)):
                for j in range(i + 1, len(factors)):
                    fi = np.array(factors[i], dtype=float)
                    fj = np.array(factors[j], dtype=float)
                    ni = fi / (np.linalg.norm(fi) + 1e-30)
                    nj = fj / (np.linalg.norm(fj) + 1e-30)
                    sep = np.linalg.norm(np.cross(ni, nj))
                    pairwise_seps.append(float(sep))
            min_sep = min(pairwise_seps) if pairwise_seps else None

            # Factor matrix rank.
            F = np.array(factors, dtype=float)
            _, sv, _ = np.linalg.svd(F)
            fm_rank = int(np.sum(sv > 1e-10))

            rows.append({
                "case_id": r.case_id,
                "degree": r.degree,
                "true_rank": r.true_rank,
                "zero_coordinate_count": total_zero,
                "x_boundary_points": x_boundary,
                "y_boundary_points": y_boundary,
                "z_boundary_points": z_boundary,
                "min_pairwise_projective_separation": min_sep,
                "factor_matrix_numerical_rank": fm_rank,
            })
        except Exception:
            rows.append({
                "case_id": r.case_id,
                "degree": r.degree,
                "true_rank": r.true_rank,
                "zero_coordinate_count": None,
                "x_boundary_points": None,
                "y_boundary_points": None,
                "z_boundary_points": None,
                "min_pairwise_projective_separation": None,
                "factor_matrix_numerical_rank": None,
            })
    return rows


def write_factor_descriptors_csv(rows: list[dict], path: str) -> None:
    """Write factor descriptors to CSV."""
    cols = ["case_id", "degree", "true_rank", "zero_coordinate_count",
            "x_boundary_points", "y_boundary_points", "z_boundary_points",
            "min_pairwise_projective_separation", "factor_matrix_numerical_rank"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: str(v) if v is not None else "" for k, v in row.items()})


# ---------------------------------------------------------------------------
# F_weights internal diagnostic
# ---------------------------------------------------------------------------

def run_f_weights_internal_diagnostic(
    case_id: str,
    degree: int,
    true_rank: int,
    global_seed: int = 2027,
) -> dict[str, Any]:
    """Run diagnose_case on the F_weights failure case and extract F stage details."""
    ci = _parse_case_index(case_id)
    try:
        sc = generate_synthetic_case(degree, true_rank, global_seed, ci)
        diag = diagnose_case(sc.polynomial, true_rank, sc.weights, sc.factors)
    except Exception as exc:
        return {"case_id": case_id, "error": str(exc), "found": False}

    # Collect all F_weights failures across all chart/p/rank attempts.
    f_fail_attempts = []
    for trace in diag.traces:
        for s in trace["stages"]:
            if s.stage == "F_weights" and not s.success:
                f_fail_attempts.append({
                    "chart": trace["chart"],
                    "p": trace["p"],
                    "rank": trace["rank"],
                    "error_type": s.error_type,
                    "error_message": s.error_message,
                })

    # Also collect C and E successes for context.
    c_ok_count = sum(
        1 for t in diag.traces
        for s in t["stages"]
        if s.stage == "C_quotient_basis" and s.success
    )
    e_ok_count = sum(
        1 for t in diag.traces
        for s in t["stages"]
        if s.stage == "E_joint_eigen" and s.success
    )

    return {
        "case_id": case_id,
        "degree": degree,
        "true_rank": true_rank,
        "found": True,
        "total_attempts": len(diag.traces),
        "C_success_count": c_ok_count,
        "E_success_count": e_ok_count,
        "F_failure_attempts": f_fail_attempts,
        "f_failure_count": len(f_fail_attempts),
        "is_repeated_eigenvalue": diag.is_repeated_eigenvalue,
        "lower_bound": diag.lower_bound,
        "ranks_by_p": {str(k): v for k, v in diag.ranks_by_p.items()},
    }


def write_f_weights_internal_csv(report: dict, path: str) -> None:
    """Write F_weights internal diagnostic to CSV."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        for k in ["case_id", "degree", "true_rank", "found", "total_attempts",
                   "C_success_count", "E_success_count", "f_failure_count",
                   "is_repeated_eigenvalue", "lower_bound"]:
            w.writerow([k, str(report.get(k, ""))])
        w.writerow(["ranks_by_p", str(report.get("ranks_by_p", {}))])
        w.writerow([])
        w.writerow(["chart", "p", "rank", "F_error_type", "F_error_message"])
        for fa in report.get("F_failure_attempts", []):
            w.writerow([
                fa["chart"], fa["p"], fa["rank"],
                fa["error_type"] or "", fa["error_message"] or "",
            ])


# ---------------------------------------------------------------------------
# Mechanism summary
# ---------------------------------------------------------------------------

def build_mechanism_summary(
    taxonomy: list[dict],
    summaries: list[CaseQuotientSummary],
    patterns: dict,
) -> list[dict[str, Any]]:
    """Build the final mechanism summary table.

    For each distinct internal C error mechanism, records:
    - mechanism_label (from internal message pattern)
    - sampled_cases (list of case_ids exhibiting this mechanism)
    - affected_degree_rank
    - all_charts_fail / all_p_fail
    """
    # Index summaries by case_id.
    case_index: dict[str, CaseQuotientSummary] = {
        cs.case_id: cs for cs in summaries
    }

    rows = []
    for taxon in taxonomy:
        msg = taxon["internal_message_pattern"]
        # Find which cases exhibit this mechanism.
        affected_cases = []
        affected_dr = set()
        all_charts_fail = []
        all_p_fail = []

        for cs in summaries:
            has_mechanism = any(
                not a.C_quotient_basis_success
                and (a.C_normalized_message or a.C_error_message or "") == msg
                for a in cs.attempts
            )
            if has_mechanism:
                affected_cases.append(cs.case_id)
                affected_dr.add((cs.degree, cs.true_rank))
                all_charts_fail.append(cs.all_charts_fail_at_C)
                all_p_fail.append(cs.all_p_fail_at_C)

        all_charts_fail_frac = (
            sum(all_charts_fail) / len(all_charts_fail)
            if all_charts_fail else None
        )
        all_p_fail_frac = (
            sum(all_p_fail) / len(all_p_fail)
            if all_p_fail else None
        )

        rows.append({
            "mechanism_label": msg[:120],
            "internal_exception_type": taxon["internal_exception_type"],
            "internal_message_pattern": msg,
            "attempt_count": taxon["attempt_count"],
            "sampled_cases": ",".join(affected_cases[:10]),
            "n_sampled_cases": len(affected_cases),
            "affected_degree_rank": ",".join(
                f"({d},{rk})" for d, rk in sorted(affected_dr)[:10]),
            "all_charts_fail_fraction": all_charts_fail_frac,
            "all_p_fail_fraction": all_p_fail_frac,
            "evidence": (
                "All sampled cases exhibiting this mechanism fail at C "
                "for every chart/p combination attempted."
                if all_charts_fail_frac == 1.0 and all_p_fail_frac == 1.0
                else "Mixed: some chart/p combos survive C."
            ),
        })
    return rows


def write_mechanism_summary_csv(rows: list[dict], path: str) -> None:
    """Write mechanism summary to CSV."""
    cols = ["mechanism_label", "internal_exception_type",
            "internal_message_pattern", "attempt_count",
            "n_sampled_cases", "affected_degree_rank",
            "all_charts_fail_fraction", "all_p_fail_fraction",
            "evidence", "sampled_cases"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: str(v) if v is not None else "" for k, v in row.items()})


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_quotient_failure_audit(
    formal_results_dir: str = "results/formal_seed2027",
    output_dir: str = "results/quotient_failure_audit_seed2027",
    global_seed: int = 2027,
    sampling_seed: int = 42,
    target_sample_size: int = 60,
    run_mixed_comparison: bool = True,
) -> dict[str, Any]:
    """Orchestrate the full quotient-basis internal failure audit."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(formal_results_dir, "raw_results.csv")

    # Load results.
    results = read_benchmark_results_csv(csv_path)

    # 1. Checksum reference.
    raw_sha = hashlib.sha256()
    with open(csv_path, "rb") as fh:
        while True:
            chunk = fh.read(8192)
            if not chunk:
                break
            raw_sha.update(chunk)
    raw_checksum = raw_sha.hexdigest()

    # 2. Select stratified C failures.
    selected = select_stratified_c_failures(
        results, sampling_seed=sampling_seed, target_total=target_sample_size)
    write_selected_cases_csv(
        selected, os.path.join(output_dir, "selected_c_failure_cases.csv"))

    # 3. Run diagnostics.
    summaries = run_quotient_diagnostics(selected, global_seed=global_seed)

    # Write attempts CSV.
    write_attempts_csv(
        summaries, os.path.join(output_dir, "quotient_diagnostic_attempts.csv"))

    # Write traces JSON.
    # Convert summaries to serializable dicts.
    traces_data = []
    for cs in summaries:
        td = {
            "case_id": cs.case_id,
            "degree": cs.degree,
            "true_rank": cs.true_rank,
            "total_attempts": cs.total_attempts,
            "c_success_attempts": cs.c_success_attempts,
            "c_failure_attempts": cs.c_failure_attempts,
            "all_charts_fail_at_C": cs.all_charts_fail_at_C,
            "all_p_fail_at_C": cs.all_p_fail_at_C,
            "attempts": [],
        }
        for a in cs.attempts:
            td["attempts"].append({
                "chart": a.chart, "p": a.p, "attempted_rank": a.attempted_rank,
                "A_apolar_success": a.A_apolar_success,
                "B_dehomogenize_success": a.B_dehomogenize_success,
                "C_quotient_basis_success": a.C_quotient_basis_success,
                "C_error_type": a.C_error_type,
                "C_error_message": a.C_error_message,
                "C_normalized_message": a.C_normalized_message,
                "D_mult_matrices_success": a.D_mult_matrices_success,
                "E_joint_eigen_success": a.E_joint_eigen_success,
                "F_weights_success": a.F_weights_success,
                "quotient_basis_dimension": a.quotient_basis_dimension,
            })
        traces_data.append(td)

    class _NumpyEncoder(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return super().default(o)

    with open(os.path.join(output_dir, "quotient_diagnostic_traces.json"),
              "w", encoding="utf-8") as fh:
        json.dump(traces_data, fh, indent=2, cls=_NumpyEncoder)

    # 4. Internal C taxonomy.
    taxonomy = build_internal_c_taxonomy(summaries)
    write_internal_c_taxonomy_csv(
        taxonomy, os.path.join(output_dir, "quotient_internal_error_taxonomy.csv"))

    # 5. Chart/p analysis.
    patterns = analyze_chart_p_patterns(summaries)
    write_chart_p_summary_csv(
        patterns, os.path.join(output_dir, "quotient_chart_p_summary.csv"))

    # 6. 100%-failure cell analysis.
    hundred_pct = analyze_100pct_failure_cells(summaries, results)

    # 7. Mixed-outcome comparison.
    mixed_rows = []
    if run_mixed_comparison:
        mixed_rows = run_mixed_outcome_comparison(
            results, summaries, global_seed=global_seed, max_pairs_per_cell=2)
        write_mixed_comparison_csv(
            mixed_rows, os.path.join(output_dir, "mixed_outcome_comparison.csv"))

    # 8. Quotient dimension evidence.
    dim_rows = extract_quotient_dimension_evidence(summaries)
    write_quotient_dimension_csv(
        dim_rows, os.path.join(output_dir, "quotient_dimension_summary.csv"))

    # 9. Factor descriptors.
    factor_rows = compute_factor_descriptors_for_cases(selected, global_seed)
    write_factor_descriptors_csv(
        factor_rows, os.path.join(output_dir, "c_failure_factor_descriptors.csv"))

    # 10. Mechanism summary.
    mech_rows = build_mechanism_summary(taxonomy, summaries, patterns)
    write_mechanism_summary_csv(
        mech_rows, os.path.join(output_dir, "quotient_mechanism_summary.csv"))

    # 11. F_weights internal diagnostic.
    f_report = run_f_weights_internal_diagnostic(
        "d07_r06_i0001", 7, 6, global_seed=global_seed)
    write_f_weights_internal_csv(
        f_report, os.path.join(output_dir, "f_weights_internal_diagnostic.csv"))

    return {
        "raw_checksum": raw_checksum,
        "n_selected": len(selected),
        "n_summaries": len(summaries),
        "taxonomy": taxonomy,
        "patterns": patterns,
        "hundred_pct": hundred_pct,
        "mixed_rows": mixed_rows,
        "dim_rows": dim_rows,
        "factor_rows": factor_rows,
        "mech_rows": mech_rows,
        "f_report": f_report,
    }
