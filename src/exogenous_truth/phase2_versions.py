PROBLEM_DSL_VERSION = "exogenous_truth.problem.v1"
PROPOSER_VIEW_VERSION = "exogenous_truth.proposer_view.v1"
TYPED_AST_VERSION = "exogenous_truth.typed_ast.v1"
EVALUATE_PROFILE_ID = "exogenous_truth.capability.evaluate_exact_arithmetic.v1"
SOLVE_PROFILE_ID = "exogenous_truth.capability.solve_univariate_affine.v1"
CHECK_RESULT_VERSION = "exogenous_truth.check_result.v1"
RENDER_SEMANTICS_VERSION = "exogenous_truth.render_semantics.v1"
RENDERER_VERSION = "exogenous_truth.renderer.en_math.v1"
SOLVER_HANDOFF_VERSION = "exogenous_truth.solver_handoff.v1"

PHASE2_PUBLIC_REGISTRY = (
    PROBLEM_DSL_VERSION,
    PROPOSER_VIEW_VERSION,
    TYPED_AST_VERSION,
    EVALUATE_PROFILE_ID,
    SOLVE_PROFILE_ID,
    CHECK_RESULT_VERSION,
    RENDER_SEMANTICS_VERSION,
    RENDERER_VERSION,
    SOLVER_HANDOFF_VERSION,
)

MAX_NODES = 256
MAX_DEPTH = 32
