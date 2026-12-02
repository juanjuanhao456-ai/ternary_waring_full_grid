"""Research tools for ternary Waring decomposition."""

from .affine import dehomogenize_relation, dehomogenize_relations
from .apolar import apolar_relations, kernel_vector_to_polynomial
from .benchmark_generators import (
    SyntheticCase,
    derive_case_seed,
    generate_synthetic_case,
    generate_synthetic_cases,
    make_case_id,
)

from .formal_benchmark import (
    FORMAL_CELLS,
    FormalBenchmarkConfig,
    RUNTIME_STRESS_CELLS,
    assert_git_clean_for_formal_run,
    generate_experiment_manifest,
    write_experiment_manifest_json,
    generate_formal_manifest,
    run_formal_benchmark,
    validate_formal_results,
    write_formal_manifest_csv,
)

from .benchmark_runner import (
    LargeBenchmarkResult,
    run_synthetic_benchmark,
    run_synthetic_case,
    summarize_synthetic_benchmark,
    analyze_benchmark_results,
    read_benchmark_results_csv,
    write_analysis_summary_csv,
    PilotConfig,
    default_pilot_config,
    generate_pilot_grid_recommendation,
    run_stage_a_certification_scan,
    run_stage_b_solver_pilot,
    write_benchmark_results_csv,
    write_pilot_recommendation_csv,
    write_stage_a_csv,
)

from .benchmark import (
    BenchmarkResult,
    benchmark_case,
    generate_benchmark_cases,
    run_exact_benchmark,
    summarize_benchmark,
)
from .catalecticant import build_catalecticant
from .joint_eigen import recover_affine_points
from .multi_index import multinomial_coefficient, ternary_monomials
from .polynomial import TernaryHomogeneousPolynomial
from .quotient import multiplication_matrices, quotient_basis
from .rank_diagnostics import (
    SVDDiagnostics,
    catalecticant_rank_lower_bound,
    left_nullspace,
    right_nullspace,
    svd_diagnostics,
)
from .solver import (
    WaringResult,
    candidate_chart_values,
    candidate_p_values,
    solve_known_rank,
    solve_unknown_rank,
    solve_waring,
)
from .synthetic import generate_waring_polynomial
from .weights import (
    affine_point_to_factor,
    decomposition_residual,
    reconstruct_from_affine_points,
    recover_weights,
)

__all__ = [
    "FORMAL_CELLS",
    "FormalBenchmarkConfig",
    "BenchmarkResult",
    "RUNTIME_STRESS_CELLS",
    "LargeBenchmarkResult",
    "PilotConfig",
    "analyze_benchmark_results",
    "default_pilot_config",
    "generate_pilot_grid_recommendation",
    "SyntheticCase",
    "TernaryHomogeneousPolynomial",
    "SVDDiagnostics",
    "assert_git_clean_for_formal_run",
    "WaringResult",
    "affine_point_to_factor",
    "apolar_relations",
    "benchmark_case",
    "build_catalecticant",
    "candidate_chart_values",
    "candidate_p_values",
    "catalecticant_rank_lower_bound",
    "decomposition_residual",
    "derive_case_seed",
    "dehomogenize_relation",
    "dehomogenize_relations",
    "generate_benchmark_cases",
    "generate_experiment_manifest",
    "generate_formal_manifest",
    "generate_synthetic_case",
    "generate_synthetic_cases",
    "generate_waring_polynomial",
    "left_nullspace",
    "kernel_vector_to_polynomial",
    "make_case_id",
    "multiplication_matrices",
    "multinomial_coefficient",
    "read_benchmark_results_csv",
    "quotient_basis",
    "reconstruct_from_affine_points",
    "run_stage_a_certification_scan",
    "run_stage_b_solver_pilot",
    "recover_affine_points",
    "recover_weights",
    "run_synthetic_benchmark",
    "run_formal_benchmark",
    "run_synthetic_case",
    "right_nullspace",
    "run_exact_benchmark",
    "solve_known_rank",
    "solve_unknown_rank",
    "solve_waring",
    "summarize_benchmark",
    "summarize_synthetic_benchmark",
    "validate_formal_results",
    "svd_diagnostics",
    "write_analysis_summary_csv",
    "write_pilot_recommendation_csv",
    "write_experiment_manifest_json",
    "write_formal_manifest_csv",
    "write_stage_a_csv",
    "write_benchmark_results_csv",
    "ternary_monomials",
]






