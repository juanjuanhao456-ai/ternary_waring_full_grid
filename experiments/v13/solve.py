"""Coefficient-only v13 proposal with optional free-node refinement."""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _part in ("src", "experiments/v1", "experiments/v2", "experiments/v6",
              "experiments/v7", "experiments/v10", "experiments/v13"):
    sys.path.insert(0, str(ROOT / _part))

from audit_pilot import check_success  # noqa: E402
from adaptive_joint import extract_adaptive_candidates  # noqa: E402
from cartesian_refine import refine as refine_cartesian  # noqa: E402
from free_node_refine import refine as refine_free_nodes  # noqa: E402
from diagnostic_adaptive import _pack_grid  # noqa: E402
from run import _original_audit, to_dense_chart  # noqa: E402
from sparse_moment_seed import extract_sparse_candidates  # noqa: E402
from ternary_waring.polynomial import TernaryHomogeneousPolynomial  # noqa: E402
from ternary_waring.rank_diagnostics import catalecticant_rank_lower_bound  # noqa: E402


def _audit_candidate(original, transformed, candidate, chart, case_id):
    grid = _pack_grid(candidate, original.degree)
    row = {"case_id": case_id, "degree": original.degree,
           "ordinary_coefficients": list(transformed.ordinary_vector())}
    chart_audit = check_success(row, grid)
    original_audit = _original_audit(original, candidate, chart)
    return grid, chart_audit, original_audit


def solve_case(row: dict) -> dict:
    began = time.perf_counter()
    case_id = row["case_id"]
    original = TernaryHomogeneousPolynomial.from_ordinary_vector(
        row["degree"], row["ordinary_coefficients"])
    lower_bound, _ = catalecticant_rank_lower_bound(original, rtol=1e-10)
    if lower_bound != row["numerical_rank_lower_bound"]:
        raise ValueError("Input's numerical rank lower bound changed")
    attempts = []
    for target_rank in (lower_bound, lower_bound + 1):
        if target_rank > original.degree + 1:
            break
        for chart in ("identity", "dense_xy_z"):
            transformed = original if chart == "identity" else to_dense_chart(original)
            for branch in ("axial", "adaptive_joint"):
                if branch == "axial":
                    candidates, extraction = extract_sparse_candidates(
                        transformed, target_rank, extra_ranks=0)
                else:
                    candidates, extraction = extract_adaptive_candidates(
                        transformed, target_rank, extra_ranks=0)
                attempt = {"target_rank": target_rank, "chart": chart,
                           "branch": branch, "extraction": extraction,
                           "candidate_count": len(candidates),
                           "audit_rejections": [], "refinement_trials": []}
                attempts.append(attempt)
                for candidate in sorted(candidates, key=lambda item: item.moment_error):
                    def accepted(proposal, method, diagnostics):
                        grid, chart_audit, original_audit = _audit_candidate(
                            original, transformed, proposal, chart, case_id)
                        return {
                            "case_id": case_id, "degree": original.degree,
                            "group": row["group"],
                            "construction_terms": row["construction_terms"],
                            "numerical_rank_lower_bound": lower_bound,
                            "status": "success", "terms": proposal.rank,
                            "chart": chart, "branch": branch,
                            "refinement": method,
                            "refinement_diagnostics": diagnostics,
                            "grid": grid, "transformed_audit": chart_audit,
                            "original_audit": original_audit,
                            "runtime_seconds": time.perf_counter() - began,
                            "tried": attempts,
                        }

                    try:
                        return accepted(candidate, "direct", None)
                    except Exception as error:
                        attempt["audit_rejections"].append({
                            "method": "direct", "error": str(error)})
                    if candidate.rank != 6:
                        continue
                    for shape in ((2, 3), (3, 2)):
                        try:
                            refined, diagnostics = refine_cartesian(
                                transformed, candidate, *shape)
                            return accepted(refined, "shared_cartesian",
                                            diagnostics)
                        except Exception as error:
                            attempt["refinement_trials"].append({
                                "shape": list(shape), "status": "rejected",
                                "error": str(error)})
                        try:
                            refined, diagnostics = refine_free_nodes(
                                transformed, candidate, *shape)
                            return accepted(refined, "free_nodes_after_grid_seed",
                                            diagnostics)
                        except Exception as error:
                            attempt["refinement_trials"].append({
                                "shape": list(shape), "method": "free_nodes",
                                "status": "rejected", "error": str(error)})
    return {"case_id": case_id, "degree": original.degree,
            "group": row["group"],
            "construction_terms": row["construction_terms"],
            "numerical_rank_lower_bound": lower_bound,
            "status": "no_candidate", "terms": None,
            "runtime_seconds": time.perf_counter() - began, "tried": attempts}
