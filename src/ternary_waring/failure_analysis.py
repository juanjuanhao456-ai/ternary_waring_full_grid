"""Failure characterization for frozen baseline benchmark results.

Provides read-only analysis of formal benchmark CSV results,
failure-level dataset construction, stratified failure-rate analysis,
success-transition detection, message taxonomy, case-control
comparison, and targeted diagnostic replay.

This module does **not** modify any solver logic or raw results.
"""

import csv
import hashlib
import json
import os
import re as _re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from .benchmark_generators import generate_synthetic_case
from .benchmark_runner import (
    LargeBenchmarkResult,
    read_benchmark_results_csv,
)

# Message normalization
_NUMBER_PATTERN = _re.compile(r"\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b")

def _normalize_reason(reason):
    if reason is None:
        return None
    return _NUMBER_PATTERN.sub("{n}", reason)


# FailureCharacterizationRecord
@dataclass
class FailureCharacterizationRecord:
    case_id: str
    seed: int
    degree: int
    true_rank: int
    catalecticant_lower_bound: int
    rank_certified: bool
    failure_stage: "str | None"
    failure_reason: "str | None"
    exception_type: "str | None"
    repeated_eigenvalue_detected: bool
    runtime_seconds: float
    diagnostics_runtime_seconds: float
    selected_p: "int | None" = None
    selected_chart: "str | None" = None
    quotient_basis_dimension: "int | None" = None
    multiplication_matrix_dimension: "int | None" = None
    normalized_reason: "str | None" = None

    @classmethod
    def from_large_result(cls, result):
        return cls(
            case_id=result.case_id,
            seed=result.seed,
            degree=result.degree,
            true_rank=result.true_rank,
            catalecticant_lower_bound=result.catalecticant_lower_bound,
            rank_certified=result.rank_certified,
            failure_stage=result.failure_stage,
            failure_reason=result.failure_reason,
            exception_type=result.exception_type,
            repeated_eigenvalue_detected=result.repeated_eigenvalue_detected,
            runtime_seconds=result.runtime_seconds,
            diagnostics_runtime_seconds=result.diagnostics_runtime_seconds,
            selected_p=result.selected_p,
            selected_chart=result.selected_chart,
            quotient_basis_dimension=result.quotient_basis_dimension,
            multiplication_matrix_dimension=result.multiplication_matrix_dimension,
            normalized_reason=_normalize_reason(result.failure_reason),
        )


_FC_COLS = [
    "case_id", "seed", "degree", "true_rank", "catalecticant_lower_bound",
    "rank_certified", "failure_stage", "failure_reason", "exception_type",
    "repeated_eigenvalue_detected", "runtime_seconds", "diagnostics_runtime_seconds",
    "selected_p", "selected_chart", "quotient_basis_dimension",
    "multiplication_matrix_dimension", "normalized_reason",
]


# ---------------------------------------------------------------------------
# Checksum freezing
# ---------------------------------------------------------------------------

def freeze_formal_checksums(results_dir):
    """Compute SHA256 checksums of formal result files."""
    files = ["experiment_manifest.json", "case_manifest.csv", "raw_results.csv"]
    checksums = {}
    for filename in files:
        filepath = os.path.join(results_dir, filename)
        sha = hashlib.sha256()
        with open(filepath, "rb") as fh:
            while True:
                chunk = fh.read(8192)
                if not chunk:
                    break
                sha.update(chunk)
        checksums[filename] = sha.hexdigest()

    out_path = os.path.join(results_dir, "CHECKSUMS.sha256")
    with open(out_path, "w", encoding="utf-8") as fh:
        for filename in files:
            fh.write(f"{checksums[filename]}  {filename}\n")
    return checksums


# ---------------------------------------------------------------------------
# Load and verify
# ---------------------------------------------------------------------------

def load_and_verify_formal(csv_path, expected_total=1125, expected_success=494,
                           expected_failure=631):
    """Load formal raw results and verify expected counts."""
    results = read_benchmark_results_csv(csv_path)
    total = len(results)
    successes = sum(1 for r in results if r.solver_success)
    failures = total - successes
    if total != expected_total:
        raise ValueError(f"Expected {expected_total} cases, got {total}")
    if successes != expected_success:
        raise ValueError(f"Expected {expected_success} successes, got {successes}")
    if failures != expected_failure:
        raise ValueError(f"Expected {expected_failure} failures, got {failures}")
    return results


# ---------------------------------------------------------------------------
# Build failure dataset
# ---------------------------------------------------------------------------

def build_failure_dataset(results):
    """Extract and enrich solver failure cases."""
    return [
        FailureCharacterizationRecord.from_large_result(r)
        for r in results if not r.solver_success
    ]


def write_failure_cases_csv(failures, path):
    """Write the failure-level dataset to CSV."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_FC_COLS)
        w.writeheader()
        for fc in failures:
            w.writerow({
                "case_id": fc.case_id,
                "seed": str(fc.seed),
                "degree": str(fc.degree),
                "true_rank": str(fc.true_rank),
                "catalecticant_lower_bound": str(fc.catalecticant_lower_bound),
                "rank_certified": "True" if fc.rank_certified else "False",
                "failure_stage": fc.failure_stage or "",
                "failure_reason": fc.failure_reason or "",
                "exception_type": fc.exception_type or "",
                "repeated_eigenvalue_detected": (
                    "True" if fc.repeated_eigenvalue_detected else "False"
                ),
                "runtime_seconds": repr(fc.runtime_seconds),
                "diagnostics_runtime_seconds": repr(fc.diagnostics_runtime_seconds),
                "selected_p": str(fc.selected_p) if fc.selected_p is not None else "",
                "selected_chart": fc.selected_chart or "",
                "quotient_basis_dimension": (
                    str(fc.quotient_basis_dimension)
                    if fc.quotient_basis_dimension is not None else ""
                ),
                "multiplication_matrix_dimension": (
                    str(fc.multiplication_matrix_dimension)
                    if fc.multiplication_matrix_dimension is not None else ""
                ),
                "normalized_reason": fc.normalized_reason or "",
            })


# ---------------------------------------------------------------------------
# Failure rates by (degree, rank)
# ---------------------------------------------------------------------------

def compute_failure_rates_by_dr(results):
    """Compute per-(d,r) failure rates using cell N as denominator."""
    cells = {}
    for r in results:
        key = (r.degree, r.true_rank)
        if key not in cells:
            cells[key] = {"N": 0, "success": 0, "failure": 0,
                          "C_fail": 0, "E_fail": 0, "F_fail": 0}
        slot = cells[key]
        slot["N"] += 1
        if r.solver_success:
            slot["success"] += 1
        else:
            slot["failure"] += 1
            stage = r.failure_stage or ""
            if "C_quotient" in stage:
                slot["C_fail"] += 1
            elif "E_joint" in stage:
                slot["E_fail"] += 1
            elif "F_weight" in stage:
                slot["F_fail"] += 1

    rows = []
    for (d, rk), slot in sorted(cells.items()):
        n = slot["N"]
        rows.append({
            "degree": d, "true_rank": rk, "N": n,
            "success_count": slot["success"],
            "failure_count": slot["failure"],
            "failure_rate": slot["failure"] / n if n > 0 else None,
            "C_quotient_basis_failure_rate": slot["C_fail"] / n if n > 0 else None,
            "E_joint_eigen_failure_rate": slot["E_fail"] / n if n > 0 else None,
            "F_weights_failure_rate": slot["F_fail"] / n if n > 0 else None,
        })
    return rows


def write_failure_rates_csv(rows, path):
    """Write failure-rate-by-(d,r) table to CSV."""
    cols = [
        "degree", "true_rank", "N",
        "success_count", "failure_count", "failure_rate",
        "C_quotient_basis_failure_rate",
        "E_joint_eigen_failure_rate",
        "F_weights_failure_rate",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            out = {}
            for k in cols:
                val = row.get(k)
                if val is None:
                    out[k] = ""
                elif isinstance(val, float):
                    out[k] = f"{val:.6f}"
                else:
                    out[k] = str(val)
            w.writerow(out)


# ---------------------------------------------------------------------------
# Success transitions
# ---------------------------------------------------------------------------

def compute_success_transitions(results):
    """Find empirical success-rate cliffs per degree."""
    from collections import defaultdict
    by_dr = defaultdict(dict)
    for r in results:
        d, rk = r.degree, r.true_rank
        if rk not in by_dr[d]:
            by_dr[d][rk] = {"N": 0, "success": 0}
        by_dr[d][rk]["N"] += 1
        if r.solver_success:
            by_dr[d][rk]["success"] += 1

    rows = []
    for d in sorted(by_dr):
        rank_rates = []
        for rk in sorted(by_dr[d]):
            slot = by_dr[d][rk]
            rate = slot["success"] / slot["N"] if slot["N"] > 0 else None
            rank_rates.append((rk, rate))

        first_below_80 = None
        first_below_50 = None
        first_zero = None
        for rk, rate in rank_rates:
            if rate is not None:
                if first_below_80 is None and rate < 0.80:
                    first_below_80 = rk
                if first_below_50 is None and rate < 0.50:
                    first_below_50 = rk
                if first_zero is None and rate == 0.0:
                    first_zero = rk

        rows.append({
            "degree": d,
            "ranks_tested": [rk for rk, _ in rank_rates],
            "success_rate_sequence": [
                round(rate, 4) if rate is not None else None
                for _, rate in rank_rates
            ],
            "empirical_success_transition_80pct": first_below_80,
            "empirical_success_transition_50pct": first_below_50,
            "empirical_success_transition_0pct": first_zero,
        })
    return rows


def write_success_transitions_csv(rows, path):
    """Write success transition summary to CSV."""
    cols = [
        "degree",
        "empirical_success_transition_80pct",
        "empirical_success_transition_50pct",
        "empirical_success_transition_0pct",
        "success_rate_sequence",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({
                "degree": str(row["degree"]),
                "empirical_success_transition_80pct": (
                    str(row["empirical_success_transition_80pct"])
                    if row["empirical_success_transition_80pct"] is not None else ""
                ),
                "empirical_success_transition_50pct": (
                    str(row["empirical_success_transition_50pct"])
                    if row["empirical_success_transition_50pct"] is not None else ""
                ),
                "empirical_success_transition_0pct": (
                    str(row["empirical_success_transition_0pct"])
                    if row["empirical_success_transition_0pct"] is not None else ""
                ),
                "success_rate_sequence": ",".join(
                    str(v) if v is not None else ""
                    for v in row["success_rate_sequence"]
                ),
            })


# ---------------------------------------------------------------------------
# C_quotient_basis message taxonomy
# ---------------------------------------------------------------------------

def c_quotient_basis_message_taxonomy(failures):
    """Group C_quotient_basis failures by normalized failure message."""
    c_failures = [
        f for f in failures
        if f.failure_stage and "C_quotient" in f.failure_stage
    ]
    total_c = len(c_failures)
    counter = Counter()
    for f in c_failures:
        key = (
            f.exception_type or "(no exception)",
            f.normalized_reason or f.failure_reason or "(no reason)",
        )
        counter[key] += 1

    rows = []
    for (exc_type, reason), count in counter.most_common():
        rows.append({
            "exception_type": exc_type,
            "failure_reason": reason,
            "count": count,
            "percentage_of_C_failures": (
                count / total_c if total_c > 0 else None
            ),
        })
    return rows


def write_quotient_basis_message_summary_csv(rows, path):
    """Write message taxonomy to CSV."""
    cols = ["exception_type", "failure_reason", "count", "percentage_of_C_failures"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({
                "exception_type": row["exception_type"],
                "failure_reason": row["failure_reason"],
                "count": str(row["count"]),
                "percentage_of_C_failures": (
                    f"{row['percentage_of_C_failures']:.4f}"
                    if row["percentage_of_C_failures"] is not None else ""
                ),
            })


def c_failure_concentration(failures):
    """Break down C_quotient_basis failures by (degree, true_rank)."""
    c_failures = [
        f for f in failures
        if f.failure_stage and "C_quotient" in f.failure_stage
    ]
    cells = Counter()
    for f in c_failures:
        cells[(f.degree, f.true_rank)] += 1
    rows = []
    for (d, rk), count in sorted(cells.items()):
        rows.append({"degree": d, "true_rank": rk, "C_failure_count": count})
    return rows


# ---------------------------------------------------------------------------
# E_joint_eigen characterization
# ---------------------------------------------------------------------------

def characterize_joint_eigen_failures(failures):
    """Analyze E_joint_eigen failures with key fields."""
    e_failures = [
        f for f in failures
        if f.failure_stage and "E_joint" in f.failure_stage
    ]
    rows = []
    for f in e_failures:
        rows.append({
            "case_id": f.case_id,
            "degree": f.degree,
            "true_rank": f.true_rank,
            "failure_reason": f.failure_reason or "",
            "exception_type": f.exception_type or "",
            "repeated_eigenvalue_detected": f.repeated_eigenvalue_detected,
            "selected_p": f.selected_p,
            "selected_chart": f.selected_chart or "",
            "multiplication_matrix_dimension": f.multiplication_matrix_dimension,
        })
    return rows


def write_joint_eigen_failure_summary_csv(rows, path):
    """Write E_joint_eigen failure details to CSV."""
    cols = [
        "case_id", "degree", "true_rank",
        "failure_reason", "exception_type",
        "repeated_eigenvalue_detected",
        "selected_p", "selected_chart",
        "multiplication_matrix_dimension",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: str(v) if v is not None else "" for k, v in row.items()})


# ---------------------------------------------------------------------------
# Repeated eigenvalue discrepancy: 149 vs 148
# ---------------------------------------------------------------------------

def find_repeated_eigenvalue_discrepancy(results, failures):
    """Explain why repeated_eigenvalue_detected (149) != E_joint_eigen failures (148)."""
    repeated_cases = [r for r in results if r.repeated_eigenvalue_detected]
    e_only = [r for r in results
              if r.failure_stage and "E_joint" in r.failure_stage]
    extra = []
    for r in repeated_cases:
        if r.failure_stage is None or "E_joint" not in r.failure_stage:
            extra.append({
                "case_id": r.case_id,
                "degree": r.degree,
                "true_rank": r.true_rank,
                "solver_success": r.solver_success,
                "failure_stage": r.failure_stage or "",
                "failure_reason": r.failure_reason or "",
            })
    return {
        "total_repeated_eigenvalue": len(repeated_cases),
        "e_joint_eigen_count": len(e_only),
        "extra_cases": extra,
        "explanation": (
            f"There are {len(repeated_cases)} cases with "
            f"repeated_eigenvalue_detected=True but only "
            f"{len(e_only)} E_joint_eigen failures. "
            f"The extra {len(extra)} case(s) failed at a different "
            f"stage but still showed repeated eigenvalues during diagnostics."
        ),
    }


def write_repeated_eigenvalue_discrepancy_csv(discrepancy, path):
    """Write discrepancy report to CSV."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        w.writerow(["total_repeated_eigenvalue", discrepancy["total_repeated_eigenvalue"]])
        w.writerow(["e_joint_eigen_failure_count", discrepancy["e_joint_eigen_count"]])
        w.writerow(["difference",
                     discrepancy["total_repeated_eigenvalue"] - discrepancy["e_joint_eigen_count"]])
        w.writerow(["explanation", discrepancy["explanation"]])
        w.writerow([])
        w.writerow(["extra_case_id", "degree", "true_rank",
                     "solver_success", "failure_stage", "failure_reason"])
        for c in discrepancy["extra_cases"]:
            w.writerow([
                c["case_id"], c["degree"], c["true_rank"],
                c["solver_success"], c["failure_stage"], c["failure_reason"],
            ])


# ---------------------------------------------------------------------------
# F_weights case report
# ---------------------------------------------------------------------------

def report_f_weights_case(results):
    """Full report on the single F_weights failure case."""
    f_cases = [r for r in results
               if r.failure_stage and "F_weight" in r.failure_stage]
    if not f_cases:
        return {"found": False, "count": 0}
    r = f_cases[0]
    return {
        "found": True, "count": len(f_cases),
        "case_id": r.case_id, "seed": r.seed,
        "degree": r.degree, "true_rank": r.true_rank,
        "catalecticant_lower_bound": r.catalecticant_lower_bound,
        "rank_certified": r.rank_certified,
        "failure_stage": r.failure_stage,
        "failure_reason": r.failure_reason,
        "exception_type": r.exception_type,
        "repeated_eigenvalue_detected": r.repeated_eigenvalue_detected,
        "runtime_seconds": r.runtime_seconds,
        "diagnostics_runtime_seconds": r.diagnostics_runtime_seconds,
        "selected_p": r.selected_p,
        "selected_chart": r.selected_chart,
        "quotient_basis_dimension": r.quotient_basis_dimension,
        "multiplication_matrix_dimension": r.multiplication_matrix_dimension,
    }


def write_f_weights_case_report_csv(report, path):
    """Write F_weights report to CSV."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        for k, v in report.items():
            w.writerow([k, str(v)])


# ---------------------------------------------------------------------------
# Diagnostic replay helpers
# ---------------------------------------------------------------------------

def _parse_case_index(case_id):
    """Extract case_index from case_id like 'd04_r03_i0007'."""
    try:
        return int(case_id.split("_i")[-1])
    except (ValueError, IndexError):
        return 0


def _run_diagnostic_for_case(case_id, degree, true_rank, global_seed, case_index):
    """Re-run diagnose_case for a single case using ground truth."""
    try:
        from .benchmark import diagnose_case

        sc = generate_synthetic_case(degree, true_rank, global_seed, case_index)
        diag = diagnose_case(sc.polynomial, true_rank, sc.weights, sc.factors)

        traces_data = []
        for trace in diag.traces:
            stages_ok = sum(1 for s in trace["stages"] if s.success)
            my_eig = None
            mz_eig = None
            commutator = None
            for s in trace["stages"]:
                if s.my_eigenvalues is not None:
                    my_eig = [complex(v).real for v in s.my_eigenvalues]
                if s.mz_eigenvalues is not None:
                    mz_eig = [complex(v).real for v in s.mz_eigenvalues]
                if s.commutator_norm is not None:
                    commutator = s.commutator_norm

            traces_data.append({
                "chart": trace["chart"],
                "p": trace["p"],
                "rank": trace["rank"],
                "stages_ok": stages_ok,
                "my_eigenvalues": my_eig,
                "mz_eigenvalues": mz_eig,
                "commutator_norm": commutator,
            })

        return {
            "case_id": case_id, "degree": degree, "true_rank": true_rank,
            "lower_bound": diag.lower_bound,
            "ranks_by_p": {str(k): v for k, v in diag.ranks_by_p.items()},
            "furthest_stage": diag.furthest_stage,
            "first_failure_stage": diag.first_failure_stage,
            "is_repeated_eigenvalue": diag.is_repeated_eigenvalue,
            "traces": traces_data,
        }
    except Exception:
        return None


def run_targeted_diagnostic_replays(failures, global_seed,
                                   c_sample_per_cell=1, e_sample_total=5):
    """Run targeted diagnostic replays on representative failure samples."""
    c_failures = [f for f in failures
                  if f.failure_stage and "C_quotient" in f.failure_stage]
    e_failures = [f for f in failures
                  if f.failure_stage and "E_joint" in f.failure_stage]

    # Deterministic sampling: first per cell for C, first N for E.
    c_by_cell = {}
    for f in c_failures:
        key = (f.degree, f.true_rank)
        c_by_cell.setdefault(key, []).append(f)

    c_sample = []
    for key in sorted(c_by_cell):
        c_sample.extend(c_by_cell[key][:c_sample_per_cell])

    e_sample = e_failures[:e_sample_total]

    c_replays = []
    for f in c_sample:
        ci = _parse_case_index(f.case_id)
        trace_data = _run_diagnostic_for_case(
            f.case_id, f.degree, f.true_rank, global_seed, ci)
        if trace_data:
            c_replays.append(trace_data)

    e_replays = []
    for f in e_sample:
        ci = _parse_case_index(f.case_id)
        trace_data = _run_diagnostic_for_case(
            f.case_id, f.degree, f.true_rank, global_seed, ci)
        if trace_data:
            e_replays.append(trace_data)

    return {"c_replays": c_replays, "e_replays": e_replays}


def _classify_eigen_spectrum(my_eig, mz_eig, tol=1e-8):
    """Classify a My/Mz eigenvalue pair into spectral categories."""
    if my_eig is None or mz_eig is None:
        return "no_data"

    def _has_repeated(eigs):
        if len(eigs) < 2:
            return False
        s = sorted(eigs)
        for i in range(len(s) - 1):
            if abs(s[i] - s[i + 1]) < tol:
                return True
        return False

    my_rep = _has_repeated(my_eig)
    mz_rep = _has_repeated(mz_eig)

    if my_rep and mz_rep:
        return "both_repeated"
    elif my_rep:
        return "My_repeated_Mz_distinct"
    elif mz_rep:
        return "Mz_repeated_My_distinct"
    else:
        return "both_distinct"


def compute_spectral_categories(replay_data):
    """Count spectral categories from diagnostic replay data."""
    counts = Counter()
    for replay in replay_data.get("e_replays", []):
        for trace in replay.get("traces", []):
            cat = _classify_eigen_spectrum(
                trace.get("my_eigenvalues"),
                trace.get("mz_eigenvalues"),
            )
            counts[cat] += 1
    return dict(counts)


# ---------------------------------------------------------------------------
# Factor geometric descriptors
# ---------------------------------------------------------------------------

def compute_factor_descriptors(case_id, degree, true_rank, global_seed, case_index):
    """Compute geometric descriptors of planted factors for one case."""
    try:
        sc = generate_synthetic_case(degree, true_rank, global_seed, case_index)
        factors = sc.factors

        zero_counts = [
            sum(1 for coord in f if abs(coord) < 1e-12)
            for f in factors
        ]
        total_zero = sum(zero_counts)
        any_zero = any(zc > 0 for zc in zero_counts)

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
        mean_sep = float(np.mean(pairwise_seps)) if pairwise_seps else None

        all_coords = [abs(coord) for f in factors for coord in f]
        max_mag = max(all_coords) if all_coords else None

        F = np.array(factors, dtype=float)
        _, sv, _ = np.linalg.svd(F)
        factor_matrix_rank = int(np.sum(sv > 1e-10))

        return {
            "case_id": case_id, "degree": degree, "true_rank": true_rank,
            "zero_coordinate_count": total_zero,
            "any_factor_has_zero_coordinate": any_zero,
            "min_pairwise_projective_separation": min_sep,
            "mean_pairwise_projective_separation": mean_sep,
            "max_coordinate_magnitude": max_mag,
            "factor_matrix_numerical_rank": factor_matrix_rank,
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Case-control comparison
# ---------------------------------------------------------------------------

def compute_case_control_descriptors(results, global_seed, max_pairs_per_cell=3):
    """Compare C-failure vs success descriptors within the same (d,r) cells."""
    cells = {}
    for r in results:
        key = (r.degree, r.true_rank)
        if key not in cells:
            cells[key] = {"success_ids": [], "c_fail_ids": []}
        if r.solver_success:
            cells[key]["success_ids"].append(
                (r.case_id, r.seed, r.degree, r.true_rank))
        elif r.failure_stage and "C_quotient" in (r.failure_stage or ""):
            cells[key]["c_fail_ids"].append(
                (r.case_id, r.seed, r.degree, r.true_rank))

    rows = []
    for (d, rk), slot in sorted(cells.items()):
        if not slot["success_ids"] or not slot["c_fail_ids"]:
            continue

        n_pairs = min(max_pairs_per_cell,
                      len(slot["success_ids"]), len(slot["c_fail_ids"]))
        for i in range(n_pairs):
            scid, sseed, sd, sr = slot["success_ids"][i]
            si = _parse_case_index(scid)
            s_desc = compute_factor_descriptors(scid, sd, sr, global_seed, si)

            fcid, fseed, fd, fr = slot["c_fail_ids"][i]
            fi = _parse_case_index(fcid)
            f_desc = compute_factor_descriptors(fcid, fd, fr, global_seed, fi)

            rows.append({
                "degree": d, "true_rank": rk, "pair_index": i,
                "success_case_id": scid,
                "success_zero_coordinate_count": (
                    s_desc["zero_coordinate_count"] if s_desc else None),
                "success_any_zero": (
                    s_desc["any_factor_has_zero_coordinate"] if s_desc else None),
                "success_min_separation": (
                    s_desc["min_pairwise_projective_separation"] if s_desc else None),
                "success_max_magnitude": (
                    s_desc["max_coordinate_magnitude"] if s_desc else None),
                "success_factor_rank": (
                    s_desc["factor_matrix_numerical_rank"] if s_desc else None),
                "failure_case_id": fcid,
                "failure_zero_coordinate_count": (
                    f_desc["zero_coordinate_count"] if f_desc else None),
                "failure_any_zero": (
                    f_desc["any_factor_has_zero_coordinate"] if f_desc else None),
                "failure_min_separation": (
                    f_desc["min_pairwise_projective_separation"] if f_desc else None),
                "failure_max_magnitude": (
                    f_desc["max_coordinate_magnitude"] if f_desc else None),
                "failure_factor_rank": (
                    f_desc["factor_matrix_numerical_rank"] if f_desc else None),
            })
    return rows


def write_case_control_csv(rows, path):
    """Write case-control comparison to CSV."""
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            fh.write("No mixed-outcome cells found.\n")
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({k: str(v) if v is not None else "" for k, v in row.items()})


# ---------------------------------------------------------------------------
# Step 7A orchestration
# ---------------------------------------------------------------------------

class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def run_step7a_analysis(
    formal_results_dir="results/formal_seed2027",
    output_dir="results/failure_characterization_seed2027",
    run_diagnostic_replays=True,
    run_case_control=True,
    global_seed=2027,
):
    """Orchestrate the full Step 7A failure characterization pipeline."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(formal_results_dir, "raw_results.csv")

    # 1. Checksums
    checksums = freeze_formal_checksums(formal_results_dir)

    # 2. Load and verify
    results = load_and_verify_formal(csv_path)

    # 3. Build failure dataset
    failures = build_failure_dataset(results)
    write_failure_cases_csv(failures, os.path.join(output_dir, "failure_cases.csv"))

    # 4. Failure rates by (d,r)
    failure_rates = compute_failure_rates_by_dr(results)
    write_failure_rates_csv(failure_rates,
                            os.path.join(output_dir, "failure_rate_by_degree_rank.csv"))

    # 5. Success transitions
    transitions = compute_success_transitions(results)
    write_success_transitions_csv(transitions,
                                  os.path.join(output_dir, "success_transition_summary.csv"))

    # 6. C_quotient_basis message taxonomy
    c_messages = c_quotient_basis_message_taxonomy(failures)
    write_quotient_basis_message_summary_csv(
        c_messages, os.path.join(output_dir, "quotient_basis_message_summary.csv"))

    # 7. E_joint_eigen characterization
    e_rows = characterize_joint_eigen_failures(failures)
    write_joint_eigen_failure_summary_csv(
        e_rows, os.path.join(output_dir, "joint_eigen_failure_summary.csv"))

    # 8. Repeated eigenvalue discrepancy
    discrepancy = find_repeated_eigenvalue_discrepancy(results, failures)
    write_repeated_eigenvalue_discrepancy_csv(
        discrepancy, os.path.join(output_dir, "repeated_eigenvalue_discrepancy.csv"))

    # 9. F_weights case
    f_report = report_f_weights_case(results)
    write_f_weights_case_report_csv(f_report,
                                    os.path.join(output_dir, "f_weights_case_report.csv"))

    # 10. C failure concentration
    c_conc = c_failure_concentration(failures)

    # 11. Targeted diagnostic replays
    replay_data = None
    if run_diagnostic_replays:
        replay_data = run_targeted_diagnostic_replays(
            failures, global_seed, c_sample_per_cell=1, e_sample_total=5)

        traces_path = os.path.join(output_dir, "targeted_diagnostic_traces.json")
        with open(traces_path, "w", encoding="utf-8") as fh:
            json.dump(replay_data, fh, indent=2, cls=_NumpyEncoder)

        # Write summary CSV
        replay_rows = []
        for replay in replay_data.get("c_replays", []):
            replay_rows.append({
                "type": "C_quotient_basis",
                "case_id": replay["case_id"],
                "degree": replay["degree"],
                "true_rank": replay["true_rank"],
                "lower_bound": replay["lower_bound"],
                "furthest_stage": replay.get("furthest_stage", ""),
                "first_failure_stage": replay.get("first_failure_stage", ""),
                "is_repeated_eigenvalue": replay.get("is_repeated_eigenvalue", False),
                "num_traces": len(replay.get("traces", [])),
                "ranks_by_p": str(replay.get("ranks_by_p", {})),
            })
        for replay in replay_data.get("e_replays", []):
            replay_rows.append({
                "type": "E_joint_eigen",
                "case_id": replay["case_id"],
                "degree": replay["degree"],
                "true_rank": replay["true_rank"],
                "lower_bound": replay["lower_bound"],
                "furthest_stage": replay.get("furthest_stage", ""),
                "first_failure_stage": replay.get("first_failure_stage", ""),
                "is_repeated_eigenvalue": replay.get("is_repeated_eigenvalue", False),
                "num_traces": len(replay.get("traces", [])),
                "ranks_by_p": str(replay.get("ranks_by_p", {})),
            })

        if replay_rows:
            rcols = ["type", "case_id", "degree", "true_rank",
                      "lower_bound", "furthest_stage", "first_failure_stage",
                      "is_repeated_eigenvalue", "num_traces", "ranks_by_p"]
            with open(os.path.join(output_dir, "targeted_diagnostic_replays.csv"),
                      "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=rcols)
                w.writeheader()
                for row in replay_rows:
                    w.writerow(row)

    # 12. Case-control comparison
    case_control_rows = []
    if run_case_control:
        case_control_rows = compute_case_control_descriptors(
            results, global_seed, max_pairs_per_cell=3)
        write_case_control_csv(
            case_control_rows,
            os.path.join(output_dir, "quotient_case_control_summary.csv"))

    # Spectral categories from E replays
    spectral_cats = {}
    if replay_data:
        spectral_cats = compute_spectral_categories(replay_data)

    return {
        "checksums": checksums,
        "N": len(results),
        "successes": sum(1 for r in results if r.solver_success),
        "failures": len(failures),
        "failure_rates": failure_rates,
        "transitions": transitions,
        "c_messages": c_messages,
        "e_failure_count": len(e_rows),
        "discrepancy": discrepancy,
        "f_report": f_report,
        "replay_data": replay_data,
        "case_control_rows": case_control_rows,
        "c_concentration": c_conc,
        "spectral_categories": spectral_cats,
    }
