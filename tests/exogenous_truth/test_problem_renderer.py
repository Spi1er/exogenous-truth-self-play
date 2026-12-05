import json

import pytest

from exogenous_truth.models import (
    AnswerType,
    CoreDomain,
    DomainControl,
    IntegerTruth,
    RationalTruth,
    RationalValue,
    RootTask,
    TaskFamilyControl,
)
from exogenous_truth.problem_canonical import render_semantic_hash
from exogenous_truth.problem_checker import CheckSuccess, check_problem_output
from exogenous_truth.problem_renderer import (
    RendererConfig,
    inverse_parse_rendered_problem,
    render_verified_problem,
    validate_render_round_trip,
)
from exogenous_truth.problem_verifier import (
    ProblemVerificationCode,
    VerifiedEqualArtifact,
    verify_checked_problem,
)
from exogenous_truth.proposer_view import ProposerContractView


def integer(value):
    return {"kind": "integer_literal", "value": value}


def rational(numerator, denominator):
    return {
        "kind": "rational_literal",
        "numerator": numerator,
        "denominator": denominator,
    }


def ref(name):
    return {"kind": "symbol_ref", "name": name}


def add(*items):
    return {"kind": "add", "operands": list(items)}


def mul(*items):
    return {"kind": "mul", "operands": list(items)}


def div(left, right):
    return {"kind": "div", "numerator": left, "denominator": right}


def neg(item):
    return {"kind": "neg", "operand": item}


def eq(left, right):
    return {"kind": "eq", "left": left, "right": right}


def view(truth, domain, task):
    if isinstance(truth, int):
        answer_type = AnswerType.INTEGER
        ground_truth = IntegerTruth(value=truth)
    else:
        answer_type = AnswerType.NONINTEGER_RATIONAL
        ground_truth = RationalTruth(
            value=RationalValue(numerator=truth[0], denominator=truth[1])
        )
    return ProposerContractView(
        answer_type=answer_type,
        ground_truth=ground_truth,
        truth_invariants={"answer_type": answer_type.value},
        domain_control=DomainControl.SAMPLED,
        domain=domain,
        compatible_domains=(domain,),
        task_family_control=TaskFamilyControl.DERIVED,
        task_family=None,
        compatible_task_families=(task,),
    )


def checked(candidate, contract_view):
    result = check_problem_output(json.dumps(candidate), contract_view)
    assert isinstance(result, CheckSuccess)
    verification = verify_checked_problem(result, contract_view)
    assert verification.code is ProblemVerificationCode.VERIFIED_EQUAL
    assert verification.verified_equal_artifact is not None
    return verification.verified_equal_artifact


def evaluate(target, truth, definitions=()):
    candidate = {
        "dsl_version": "exogenous_truth.problem.v1",
        "domain": "arithmetic_prealgebra",
        "declarations": [],
        "definitions": list(definitions),
        "constraints": [],
        "task": {"kind": "evaluate", "target": target},
    }
    return checked(
        candidate,
        view(truth, CoreDomain.ARITHMETIC_PREALGEBRA, RootTask.EVALUATE),
    )


def solve(constraints, truth, carrier="rational", definitions=(), target_name="x"):
    candidate = {
        "dsl_version": "exogenous_truth.problem.v1",
        "domain": "algebra",
        "declarations": [
            {"name": target_name, "sort": carrier, "base_domain": {"kind": "all"}}
        ],
        "definitions": list(definitions),
        "constraints": list(constraints),
        "task": {"kind": "solve", "targets": [target_name]},
    }
    return checked(candidate, view(truth, CoreDomain.ALGEBRA, RootTask.SOLVE))


def test_evaluate_without_definitions_has_exact_bytes_and_round_trips():
    verified = evaluate(integer(2), 2)
    rendered = render_verified_problem(verified, RendererConfig())

    assert rendered.style == "canonical_latex"
    assert RendererConfig().language == "en"
    assert rendered.question_text == "Evaluate the following expression exactly:\n\\[\n2\n\\]"
    assert "answer" not in rendered.question_text.lower()
    assert "ground_truth" not in rendered.question_text
    rebuilt = inverse_parse_rendered_problem(rendered.question_text, rendered.style)
    assert render_semantic_hash(rebuilt) == verified.render_semantic_hash
    assert validate_render_round_trip(rendered, verified)


def test_evaluate_definition_prelude_is_exact_and_topological():
    verified = evaluate(
        add(ref("a"), integer(1)),
        4,
        definitions=(
            {"name": "a", "expression": add(ref("b"), integer(1))},
            {"name": "b", "expression": integer(2)},
        ),
    )

    text = render_verified_problem(verified).question_text

    assert text == (
        "Use the following definitions:\n\\[\na = 2\n\\]\n"
        "\\[\nb = \\left(1 + a\\right)\n\\]\n"
        "Evaluate the following expression exactly:\n\\[\n\\left(1 + b\\right)\n\\]"
    )


def test_single_rational_solve_has_exact_bytes():
    verified = solve([eq(mul(integer(2), ref("x")), integer(4))], 2)
    rendered = render_verified_problem(verified, RendererConfig())

    assert rendered.question_text == (
        "Over the rational numbers (\\(\\mathbb{Q}\\)), solve the following equation for \\(x\\):\n"
        "\\[\n\\left(2 \\cdot x\\right) = 4\n\\]"
    )
    assert validate_render_round_trip(rendered, verified)


def test_renderer_names_ignore_proposer_names():
    left = solve([eq(ref("x"), integer(1))], 1, target_name="x")
    right = solve([eq(ref("renamed"), integer(1))], 1, target_name="renamed")

    assert render_verified_problem(left).question_text == render_verified_problem(right).question_text


def test_seed_scan_covers_all_multi_constraint_styles_and_round_trips():
    verified = solve(
        [eq(mul(integer(2), ref("x")), integer(4)), eq(ref("x"), integer(2))],
        2,
    )
    rendered_by_style = {}
    for seed in range(100):
        rendered = render_verified_problem(verified, RendererConfig(seed=seed))
        rendered_by_style.setdefault(rendered.style, rendered)
        if len(rendered_by_style) == 3:
            break

    assert list(sorted(rendered_by_style)) == [
        "canonical_latex",
        "multiline_constraints",
        "reordered_conditions",
    ]
    for rendered in rendered_by_style.values():
        assert validate_render_round_trip(rendered, verified)
    assert "\\qquad " in rendered_by_style["canonical_latex"].question_text
    assert "\\begin{aligned}" in rendered_by_style["multiline_constraints"].question_text
    reordered = rendered_by_style["reordered_conditions"].question_text
    assert reordered.index("x = 2") < reordered.index("\\left(2 \\cdot x\\right) = 4")


def test_rational_literal_and_integer_division_alias_round_trip():
    rational = evaluate({"kind": "rational_literal", "numerator": 1, "denominator": 2}, (1, 2))
    divided = evaluate(div(integer(1), integer(2)), (1, 2))

    assert render_verified_problem(rational).question_text == render_verified_problem(divided).question_text
    assert validate_render_round_trip(render_verified_problem(rational), rational)
    assert validate_render_round_trip(render_verified_problem(divided), divided)


def test_rational_literal_inside_commutative_expression_round_trips():
    rational_form = evaluate(
        add(rational(194, 43), ref("c"), neg(ref("c"))),
        (194, 43),
        definitions=(
            {"name": "a", "expression": rational(3, 7)},
            {"name": "b", "expression": rational(5, 11)},
            {"name": "c", "expression": mul(ref("a"), ref("b"))},
        ),
    )
    division_form = evaluate(
        add(div(integer(194), integer(43)), ref("c"), neg(ref("c"))),
        (194, 43),
        definitions=(
            {"name": "a", "expression": rational(3, 7)},
            {"name": "b", "expression": rational(5, 11)},
            {"name": "c", "expression": mul(ref("a"), ref("b"))},
        ),
    )

    rational_rendered = render_verified_problem(rational_form)
    division_rendered = render_verified_problem(division_form)

    assert rational_rendered.question_text == division_rendered.question_text
    assert validate_render_round_trip(rational_rendered, rational_form)
    assert validate_render_round_trip(division_rendered, division_form)


def test_signed_literal_and_negation_both_round_trip_under_shared_semantics():
    signed = evaluate(integer(-2), -2)
    negated = evaluate({"kind": "neg", "operand": integer(2)}, -2)

    assert signed.render_semantic_hash == negated.render_semantic_hash
    assert validate_render_round_trip(render_verified_problem(signed), signed)
    assert validate_render_round_trip(render_verified_problem(negated), negated)


def test_variadic_expression_starting_with_negative_literal_round_trips():
    verified = solve([eq(add(integer(-2), ref("x")), integer(0))], 2)
    rendered = render_verified_problem(verified)

    assert "\\left(-2 + x\\right) = 0" in rendered.question_text
    assert validate_render_round_trip(rendered, verified)


def test_public_renderer_requires_verifier_issued_artifact():
    candidate = {
        "dsl_version": "exogenous_truth.problem.v1",
        "domain": "arithmetic_prealgebra",
        "declarations": [],
        "definitions": [],
        "constraints": [],
        "task": {"kind": "evaluate", "target": integer(3)},
    }
    contract_view = view(
        2, CoreDomain.ARITHMETIC_PREALGEBRA, RootTask.EVALUATE
    )
    mismatch = check_problem_output(json.dumps(candidate), contract_view)
    assert isinstance(mismatch, CheckSuccess)
    verification = verify_checked_problem(mismatch, contract_view)
    assert verification.code is ProblemVerificationCode.VERIFIED_NOT_EQUAL
    assert verification.verified_equal_artifact is None

    with pytest.raises(TypeError):
        render_verified_problem(mismatch)
    with pytest.raises(TypeError):
        VerifiedEqualArtifact(mismatch)


def test_verified_equal_artifact_preserves_modular_public_rendering():
    candidate = {
        "dsl_version": "exogenous_truth.problem.v1",
        "domain": "arithmetic_prealgebra",
        "declarations": [],
        "definitions": [],
        "constraints": [],
        "task": {"kind": "evaluate", "target": integer(2)},
    }
    contract_view = view(
        2, CoreDomain.ARITHMETIC_PREALGEBRA, RootTask.EVALUATE
    )
    success = check_problem_output(json.dumps(candidate), contract_view)
    assert isinstance(success, CheckSuccess)
    verification = verify_checked_problem(success, contract_view)

    rendered = render_verified_problem(verification.verified_equal_artifact)

    assert rendered.question_text == "Evaluate the following expression exactly:\n\\[\n2\n\\]"
