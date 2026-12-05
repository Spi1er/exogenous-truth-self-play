import importlib
import json
from dataclasses import replace

import pytest
from pydantic import ValidationError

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
from exogenous_truth.problem_renderer import RendererSystemError, render_verified_problem
from exogenous_truth.problem_verifier import (
    ProblemVerificationCode,
    verify_checked_problem,
)
from exogenous_truth.proposer_view import build_proposer_view


EXPECTED_FIELDS = (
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


def _module():
    return importlib.import_module("exogenous_truth.solver_handoff")


def _valid_values() -> dict[str, object]:
    return {
        "handoff_version": "exogenous_truth.solver_handoff.v1",
        "contract_id": "pipeline-2",
        "truth_schema_version": "exogenous_truth.phase1.v1",
        "problem_dsl_version": "exogenous_truth.problem.v1",
        "typed_ast_version": "exogenous_truth.typed_ast.v1",
        "capability_profile_id": (
            "exogenous_truth.capability.evaluate_exact_arithmetic.v1"
        ),
        "render_semantics_version": "exogenous_truth.render_semantics.v1",
        "renderer_version": "exogenous_truth.renderer.en_math.v1",
        "canonical_problem_hash": (
            "ae5b7c318e49a39f9bc70112e93500fcca75ee05e98dc9af834176f3e607987f"
        ),
        "render_semantic_hash": (
            "edfd95914fd05462d66058b61660438990d3f6373ab84b891068e6aaa5a68e99"
        ),
        "answer_type": AnswerType.INTEGER,
        "ground_truth": IntegerTruth(value=2),
        "question_text": "Evaluate the following expression exactly:\n\\[\n2\n\\]",
    }


def _contract() -> ProblemContract:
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


def _verified_render():
    contract = _contract()
    view = build_proposer_view(contract)
    raw = json.dumps(
        {
            "dsl_version": "exogenous_truth.problem.v1",
            "domain": "arithmetic_prealgebra",
            "declarations": [],
            "definitions": [],
            "constraints": [],
            "task": {
                "kind": "evaluate",
                "target": {"kind": "integer_literal", "value": 2},
            },
        },
        separators=(",", ":"),
    )
    checked = check_problem_output(raw, view)
    assert isinstance(checked, CheckSuccess)
    verification = verify_checked_problem(checked, view)
    assert verification.code is ProblemVerificationCode.VERIFIED_EQUAL
    artifact = verification.verified_equal_artifact
    assert artifact is not None
    return contract, checked, artifact, render_verified_problem(artifact)


def test_solver_handoff_has_exact_field_order_and_canonical_bytes():
    SolverHandoff = _module().SolverHandoff
    handoff = SolverHandoff(**_valid_values())

    assert tuple(SolverHandoff.model_fields) == EXPECTED_FIELDS
    assert handoff.canonical_json_bytes() == (
        '{"handoff_version":"exogenous_truth.solver_handoff.v1",'
        '"contract_id":"pipeline-2",'
        '"truth_schema_version":"exogenous_truth.phase1.v1",'
        '"problem_dsl_version":"exogenous_truth.problem.v1",'
        '"typed_ast_version":"exogenous_truth.typed_ast.v1",'
        '"capability_profile_id":"exogenous_truth.capability.evaluate_exact_arithmetic.v1",'
        '"render_semantics_version":"exogenous_truth.render_semantics.v1",'
        '"renderer_version":"exogenous_truth.renderer.en_math.v1",'
        '"canonical_problem_hash":"ae5b7c318e49a39f9bc70112e93500fcca75ee05e98dc9af834176f3e607987f",'
        '"render_semantic_hash":"edfd95914fd05462d66058b61660438990d3f6373ab84b891068e6aaa5a68e99",'
        '"answer_type":"integer",'
        '"ground_truth":{"answer_type":"integer","value":2},'
        '"question_text":"Evaluate the following expression exactly:\\n\\\\[\\n2\\n\\\\]"}'
    ).encode("utf-8")


def test_solver_handoff_strict_round_trip_uses_public_readers():
    SolverHandoff = _module().SolverHandoff
    handoff = SolverHandoff(**_valid_values())

    assert SolverHandoff.model_validate(handoff.model_dump()) == handoff
    assert (
        SolverHandoff.model_validate(json.loads(handoff.canonical_json_bytes()))
        == handoff
    )
    assert SolverHandoff.model_validate_json(handoff.canonical_json_bytes()) == handoff


@pytest.mark.parametrize("field", EXPECTED_FIELDS)
def test_solver_handoff_requires_every_field(field):
    SolverHandoff = _module().SolverHandoff
    values = _valid_values()
    values.pop(field)

    with pytest.raises(ValidationError):
        SolverHandoff.model_validate(values)


def test_solver_handoff_is_frozen_strict_and_forbids_extra_fields():
    SolverHandoff = _module().SolverHandoff
    values = _valid_values()
    values["renderer_trace"] = {"style": "canonical_latex"}
    with pytest.raises(ValidationError):
        SolverHandoff.model_validate(values)

    values = _valid_values()
    values["contract_id"] = 2
    with pytest.raises(ValidationError):
        SolverHandoff.model_validate(values)

    handoff = SolverHandoff(**_valid_values())
    with pytest.raises(ValidationError):
        handoff.question_text = "changed"


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("handoff_version", "exogenous_truth.solver_handoff.dev.v1"),
        ("problem_dsl_version", "exogenous_truth.problem.dev.v1"),
        ("typed_ast_version", "exogenous_truth.typed_ast.dev.v1"),
        (
            "capability_profile_id",
            "exogenous_truth.capability.dev.evaluate_exact_arithmetic.v1",
        ),
        ("render_semantics_version", "exogenous_truth.render_semantics.dev.v1"),
        ("renderer_version", "exogenous_truth.renderer.en_math.dev.v1"),
    ),
)
def test_solver_handoff_rejects_every_dev_component_id(field, value):
    SolverHandoff = _module().SolverHandoff
    values = _valid_values()
    values[field] = value
    with pytest.raises(ValidationError):
        SolverHandoff.model_validate(values)


@pytest.mark.parametrize(
    "value",
    (
        "a" * 63,
        "A" * 64,
        "g" * 64,
    ),
)
@pytest.mark.parametrize("field", ("canonical_problem_hash", "render_semantic_hash"))
def test_solver_handoff_requires_lowercase_sha256_hex(field, value):
    SolverHandoff = _module().SolverHandoff
    values = _valid_values()
    values[field] = value
    with pytest.raises(ValidationError):
        SolverHandoff.model_validate(values)


def test_solver_handoff_requires_answer_type_to_match_truth():
    SolverHandoff = _module().SolverHandoff
    values = _valid_values()
    values["answer_type"] = AnswerType.NONINTEGER_RATIONAL
    with pytest.raises(ValidationError):
        SolverHandoff.model_validate(values)


@pytest.mark.parametrize("value", (1, True, "INTEGER", " integer"))
def test_solver_handoff_does_not_coerce_noncanonical_answer_types(value):
    SolverHandoff = _module().SolverHandoff
    values = _valid_values()
    values["answer_type"] = value
    with pytest.raises(ValidationError):
        SolverHandoff.model_validate(values)


@pytest.mark.parametrize(
    "name",
    (
        "raw_proposer_output",
        "proposer_view",
        "checker_evidence",
        "backend_result",
        "verified_artifact",
        "sampler_metadata",
        "renderer_trace",
        "contract",
    ),
)
def test_solver_handoff_excludes_internal_payloads(name):
    assert name not in _module().SolverHandoff.model_fields


def test_private_builder_requires_real_verified_artifact_and_strict_round_trip():
    module = _module()
    contract, checked, artifact, rendered = _verified_render()

    handoff = module._build_solver_handoff(contract, artifact, rendered)
    assert handoff.contract_id == contract.contract_id
    assert handoff.answer_type is contract.answer_type
    assert handoff.ground_truth == contract.ground_truth
    assert handoff.question_text == rendered.question_text

    with pytest.raises(TypeError):
        module._build_solver_handoff(contract, checked, rendered)

    tampered = replace(rendered, question_text=rendered.question_text + " ")
    with pytest.raises(RendererSystemError):
        module._build_solver_handoff(contract, artifact, tampered)
