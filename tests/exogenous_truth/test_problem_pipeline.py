import json

import pytest

from exogenous_truth.models import (
    AnswerClass,
    AnswerType,
    CoreDomain,
    DomainControl,
    IntegerTruth,
    ProblemContract,
    RootTask,
    TaskFamilyControl,
)
from exogenous_truth.problem_checker import CheckSuccess, check_problem_output
from exogenous_truth.problem_pipeline import (
    CheckedProposalContext,
    _reduce_verification_result,
    process_proposal,
)
from exogenous_truth.problem_renderer import RendererConfig
from exogenous_truth.problem_results import TerminalCategory
from exogenous_truth.problem_verifier import (
    ProblemVerificationCode,
    ProblemVerificationResult,
)
from exogenous_truth.proposer_view import build_proposer_view
from exogenous_truth.solver_handoff import SolverHandoff


@pytest.fixture
def contract():
    return ProblemContract(
        contract_id="pipeline-2",
        seed=2,
        answer_class=AnswerClass.EXACT_SCALAR,
        answer_type=AnswerType.INTEGER,
        ground_truth=IntegerTruth(value=2),
        truth_invariants={"answer_type": "integer", "sign": "positive"},
        domain=CoreDomain.ARITHMETIC_PREALGEBRA,
        task_family=None,
        domain_control=DomainControl.SAMPLED,
        task_family_control=TaskFamilyControl.DERIVED,
        compatible_domains=(CoreDomain.ARITHMETIC_PREALGEBRA,),
        compatible_task_families=(RootTask.EVALUATE,),
        verifier_id="typed-exact-v1",
        sampler_metadata={"integer_branch": "nonzero"},
    )


def output(target):
    return json.dumps(
        {
            "dsl_version": "exogenous_truth.problem.v1",
            "domain": "arithmetic_prealgebra",
            "declarations": [],
            "definitions": [],
            "constraints": [],
            "task": {"kind": "evaluate", "target": target},
        }
    )


@pytest.mark.parametrize(
    ("raw", "status", "reward"),
    [
        ("{bad", TerminalCategory.PARSE_FAILURE, -1.0),
        (
            output({"kind": "symbol_ref", "name": "missing"}),
            TerminalCategory.STATIC_INVALID,
            -0.8,
        ),
        (
            output({"kind": "integer_literal", "value": 3}),
            TerminalCategory.ANSWER_MISMATCH,
            -0.4,
        ),
    ],
)
def test_public_rejected_proposal_is_retained_without_solver_handoff(
    contract, raw, status, reward
):
    trajectory = process_proposal(contract, raw)

    assert trajectory.terminal_category is status
    assert trajectory.validity_reward == reward
    assert trajectory.solver_handoff is None
    assert trajectory.contract is contract
    assert trajectory.raw_proposer_output == raw


def test_unknown_verifier_result_maps_at_internal_boundary_without_rendering(
    contract, monkeypatch
):
    raw = output({"kind": "integer_literal", "value": 2})
    reduced_view = build_proposer_view(contract)
    checked = check_problem_output(raw, reduced_view)
    assert isinstance(checked, CheckSuccess)
    context = CheckedProposalContext(contract, reduced_view, raw, checked)

    def forbidden_renderer(*args, **kwargs):
        raise AssertionError("UNKNOWN must not call renderer")

    monkeypatch.setattr(
        "exogenous_truth.problem_pipeline.render_verified_problem",
        forbidden_renderer,
    )
    verification = ProblemVerificationResult(
        code=ProblemVerificationCode.UNKNOWN,
        backend_result=None,
        derived_truth=None,
        detail="synthetic contract-boundary result",
    )

    trajectory = _reduce_verification_result(
        context, verification, RendererConfig()
    )

    assert trajectory.terminal_category is TerminalCategory.VERIFIER_UNKNOWN
    assert trajectory.validity_reward == -0.6
    assert trajectory.solver_handoff is None
    assert trajectory.render is None


def test_only_verified_and_roundtripped_problem_reaches_solver(contract):
    raw = output({"kind": "integer_literal", "value": 2})

    trajectory = process_proposal(contract, raw)

    assert trajectory.terminal_category is TerminalCategory.VERIFIED_VALID
    assert trajectory.validity_reward is None
    assert trajectory.round_trip_succeeded is True
    assert isinstance(trajectory.solver_handoff, SolverHandoff)
    assert tuple(SolverHandoff.model_fields) == (
        "handoff_version",
        "contract_id",
        "truth_schema_version",
        "problem_dsl_version",
        "typed_ast_version",
        "capability_profile_id",
        "render_semantics_version",
        "renderer_version",
        "canonical_problem_hash",
        "render_semantic_hash",
        "answer_type",
        "ground_truth",
        "question_text",
    )
    assert trajectory.solver_handoff.handoff_version == (
        "exogenous_truth.solver_handoff.v1"
    )
    assert trajectory.solver_handoff.truth_schema_version == (
        "exogenous_truth.phase1.v1"
    )
    assert trajectory.solver_handoff.problem_dsl_version == (
        "exogenous_truth.problem.v1"
    )
    assert trajectory.solver_handoff.typed_ast_version == (
        "exogenous_truth.typed_ast.v1"
    )
    assert trajectory.solver_handoff.capability_profile_id == (
        "exogenous_truth.capability.evaluate_exact_arithmetic.v1"
    )
    assert trajectory.solver_handoff.render_semantics_version == (
        "exogenous_truth.render_semantics.v1"
    )
    assert trajectory.solver_handoff.renderer_version == (
        "exogenous_truth.renderer.en_math.v1"
    )
    assert trajectory.solver_handoff.question_text == trajectory.render.question_text
    assert trajectory.solver_handoff.answer_type is contract.answer_type
    assert trajectory.solver_handoff.ground_truth == contract.ground_truth
    assert trajectory.solver_handoff.contract_id == contract.contract_id
    assert trajectory.solver_handoff.canonical_problem_hash == (
        trajectory.canonical_problem_hash
    )
    assert trajectory.solver_handoff.render_semantic_hash == (
        trajectory.render_semantic_hash
    )
    assert (
        SolverHandoff.model_validate_json(
            trajectory.solver_handoff.canonical_json_bytes()
        )
        == trajectory.solver_handoff
    )


@pytest.mark.parametrize(
    ("expression", "code"),
    [
        (
            {
                "kind": "mul",
                "operands": [
                    {
                        "kind": "add",
                        "operands": [
                            {"kind": "symbol_ref", "name": "x"},
                            {
                                "kind": "neg",
                                "operand": {"kind": "symbol_ref", "name": "x"},
                            },
                        ],
                    },
                    {"kind": "symbol_ref", "name": "x"},
                ],
            },
            "capability.nonlinear_product",
        ),
        (
            {
                "kind": "div",
                "numerator": {"kind": "symbol_ref", "name": "x"},
                "denominator": {
                    "kind": "add",
                    "operands": [
                        {"kind": "symbol_ref", "name": "x"},
                        {
                            "kind": "neg",
                            "operand": {"kind": "symbol_ref", "name": "x"},
                        },
                        {"kind": "integer_literal", "value": 1},
                    ],
                },
            },
            "capability.variable_denominator",
        ),
    ],
)
def test_public_pipeline_rejects_cancelled_structural_dependency(
    contract, expression, code
):
    solve_contract = contract.model_copy(
        update={
            "contract_id": "pipeline-affine",
            "domain": CoreDomain.ALGEBRA,
            "compatible_domains": (CoreDomain.ALGEBRA,),
            "compatible_task_families": (RootTask.SOLVE,),
        }
    )
    raw = json.dumps(
        {
            "dsl_version": "exogenous_truth.problem.v1",
            "domain": "algebra",
            "declarations": [
                {"name": "x", "sort": "rational", "base_domain": {"kind": "all"}}
            ],
            "definitions": [],
            "constraints": [
                {
                    "kind": "eq",
                    "left": expression,
                    "right": {"kind": "integer_literal", "value": 0},
                }
            ],
            "task": {"kind": "solve", "targets": ["x"]},
        }
    )

    trajectory = process_proposal(solve_contract, raw)

    assert trajectory.terminal_category is TerminalCategory.STATIC_INVALID
    assert trajectory.check_result.stable_error_code == code
    assert trajectory.solver_handoff is None
