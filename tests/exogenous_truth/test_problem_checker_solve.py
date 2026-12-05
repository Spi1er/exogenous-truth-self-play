import json

import pytest

from exogenous_truth.models import (
    AnswerType,
    CoreDomain,
    DomainControl,
    IntegerTruth,
    RootTask,
    TaskFamilyControl,
)
from exogenous_truth.phase2_versions import SOLVE_PROFILE_ID
from exogenous_truth.problem_checker import CheckSuccess, check_problem_output
from exogenous_truth.problem_results import CheckFailure, CheckStage
from exogenous_truth.proposer_view import ProposerContractView


def integer(value):
    return {"kind": "integer_literal", "value": value}


def symbol(name="x"):
    return {"kind": "symbol_ref", "name": name}


def add(*operands):
    return {"kind": "add", "operands": list(operands)}


def mul(*operands):
    return {"kind": "mul", "operands": list(operands)}


def div(numerator, denominator):
    return {"kind": "div", "numerator": numerator, "denominator": denominator}


def eq(left, right):
    return {"kind": "eq", "left": left, "right": right}


def solve_candidate(constraints, *, carrier="rational", extra_declaration=False):
    declarations = [
        {"name": "x", "sort": carrier, "base_domain": {"kind": "all"}}
    ]
    if extra_declaration:
        declarations.append(
            {"name": "y", "sort": carrier, "base_domain": {"kind": "all"}}
        )
    return {
        "dsl_version": "exogenous_truth.problem.v1",
        "domain": "algebra",
        "declarations": declarations,
        "definitions": [],
        "constraints": constraints,
        "task": {"kind": "solve", "targets": ["x"]},
    }


def solve_view(truth=2):
    return ProposerContractView(
        answer_type=AnswerType.INTEGER,
        ground_truth=IntegerTruth(value=truth),
        truth_invariants={"answer_type": "integer", "sign": "positive"},
        domain_control=DomainControl.SAMPLED,
        domain=CoreDomain.ALGEBRA,
        compatible_domains=(CoreDomain.ALGEBRA,),
        task_family_control=TaskFamilyControl.DERIVED,
        task_family=None,
        compatible_task_families=(RootTask.SOLVE,),
    )


def check(data, contract_view=None):
    return check_problem_output(json.dumps(data), contract_view or solve_view())


def test_accepts_nested_surface_expression_proven_affine():
    data = solve_candidate(
        [eq(mul(integer(2), add(symbol(), integer(3))), integer(10))]
    )

    result = check(data)

    assert isinstance(result, CheckSuccess)
    assert result._evidence.capability_profile_id == SOLVE_PROFILE_ID


def test_definition_may_reference_target_when_expansion_is_affine():
    data = solve_candidate([eq(mul(integer(2), symbol("a")), integer(10))])
    data["definitions"] = [
        {"name": "a", "expression": add(symbol("x"), integer(3))}
    ]

    assert isinstance(check(data), CheckSuccess)


@pytest.mark.parametrize(
    ("constraint", "code"),
    [
        (eq(mul(symbol(), symbol()), integer(1)), "capability.nonlinear_product"),
        (eq(div(integer(1), symbol()), integer(2)), "capability.variable_denominator"),
    ],
)
def test_rejects_out_of_profile_algebra(constraint, code):
    failure = check(solve_candidate([constraint]))

    assert isinstance(failure, CheckFailure)
    assert failure.stage is CheckStage.CAPABILITY
    assert failure.stable_error_code == code
    assert failure.json_path == (
        "$.constraints[0].left"
        if code == "capability.nonlinear_product"
        else "$.constraints[0].left.denominator"
    )


@pytest.mark.parametrize(
    ("constraint", "code"),
    [
        (
            eq(mul(add(symbol(), {"kind": "neg", "operand": symbol()}), symbol()), integer(0)),
            "capability.nonlinear_product",
        ),
        (
            eq(
                div(symbol(), add(symbol(), {"kind": "neg", "operand": symbol()}, integer(1))),
                integer(0),
            ),
            "capability.variable_denominator",
        ),
    ],
)
def test_structural_variable_dependency_survives_affine_cancellation(
    constraint, code
):
    failure = check(solve_candidate([constraint]))

    assert isinstance(failure, CheckFailure)
    assert failure.stage is CheckStage.CAPABILITY
    assert failure.stable_error_code == code


def test_standalone_affine_cancellation_remains_in_the_solve_capability():
    cancellation = add(symbol(), {"kind": "neg", "operand": symbol()})

    assert isinstance(
        check(solve_candidate([eq(cancellation, integer(0))])), CheckSuccess
    )


def test_closed_zero_denominator_is_semantic_not_affine_failure():
    failure = check(
        solve_candidate(
            [eq(div(symbol(), add(integer(1), integer(-1))), integer(2))]
        )
    )

    assert isinstance(failure, CheckFailure)
    assert failure.stage is CheckStage.SEMANTIC
    assert failure.stable_error_code == "semantic.division_by_zero"
    assert failure.json_path == "$.constraints[0].left.denominator"


def test_extra_declaration_fails_at_capability_stage():
    failure = check(
        solve_candidate([eq(symbol(), integer(1))], extra_declaration=True),
        solve_view(truth=1),
    )

    assert isinstance(failure, CheckFailure)
    assert failure.stage is CheckStage.CAPABILITY
    assert failure.stable_error_code == "capability.invalid_slice_shape"
    assert failure.json_path == "$.declarations"


def test_binding_visits_each_constraint_left_then_right():
    data = solve_candidate(
        [
            eq(symbol(), symbol("missing_right")),
            eq(symbol("missing_left"), integer(1)),
        ]
    )

    failure = check(data)

    assert isinstance(failure, CheckFailure)
    assert failure.stage is CheckStage.BINDING
    assert failure.stable_error_code == "binding.unbound_symbol"
    assert failure.json_path == "$.constraints[0].right.name"


def test_binding_definition_precedes_unbound_solve_target():
    data = solve_candidate([eq(symbol("x"), integer(1))])
    data["definitions"] = [
        {"name": "a", "expression": symbol("missing_definition")}
    ]
    data["task"]["targets"] = ["missing_target"]

    failure = check(data)

    assert isinstance(failure, CheckFailure)
    assert failure.stage is CheckStage.BINDING
    assert failure.stable_error_code == "binding.unbound_symbol"
    assert failure.json_path == "$.definitions[0].expression.name"


def test_binding_cycle_precedes_later_constraint_error():
    data = solve_candidate([eq(symbol("missing_constraint"), integer(1))])
    data["definitions"] = [
        {"name": "a", "expression": symbol("b")},
        {"name": "b", "expression": symbol("a")},
    ]

    failure = check(data)

    assert isinstance(failure, CheckFailure)
    assert failure.stage is CheckStage.BINDING
    assert failure.stable_error_code == "binding.definition_cycle"
    assert failure.json_path == "$.definitions"


@pytest.mark.parametrize(
    ("mutate", "path"),
    [
        (lambda data: data.update({"constraints": []}), "$.constraints"),
        (lambda data: data["task"].update({"targets": []}), "$.task.targets"),
        (
            lambda data: data["task"].update({"targets": ["x", "x"]}),
            "$.task.targets",
        ),
    ],
)
def test_solve_requires_one_target_and_nonempty_constraints(mutate, path):
    data = solve_candidate([eq(symbol(), integer(1))])
    mutate(data)

    failure = check(data, solve_view(truth=1))

    assert isinstance(failure, CheckFailure)
    assert failure.stage is CheckStage.CAPABILITY
    assert failure.stable_error_code == "capability.invalid_slice_shape"
    assert failure.json_path == path


@pytest.mark.parametrize(
    ("mutate", "code", "path"),
    [
        (
            lambda data: (
                data["declarations"].append(
                    {
                        "name": "y",
                        "sort": "rational",
                        "base_domain": {"kind": "all"},
                    }
                ),
                data.update(
                    {
                        "definitions": [
                            {
                                "name": "a",
                                "expression": div(integer(1), symbol()),
                            }
                        ]
                    }
                ),
                data["task"].update({"targets": []}),
            ),
            "capability.invalid_slice_shape",
            "$.declarations",
        ),
        (
            lambda data: (
                data.update({"constraints": []}),
                data["task"].update({"targets": []}),
            ),
            "capability.invalid_slice_shape",
            "$.constraints",
        ),
        (
            lambda data: (
                data.update(
                    {
                        "definitions": [
                            {
                                "name": "a",
                                "expression": mul(symbol(), symbol()),
                            }
                        ]
                    }
                ),
                data["task"].update({"targets": []}),
            ),
            "capability.nonlinear_product",
            "$.definitions[0].expression",
        ),
        (
            lambda data: (
                data.update(
                    {
                        "definitions": [
                            {
                                "name": "a",
                                "expression": div(integer(1), symbol()),
                            }
                        ]
                    }
                ),
                data["task"].update({"targets": []}),
            ),
            "capability.variable_denominator",
            "$.definitions[0].expression.denominator",
        ),
        (
            lambda data: data["task"].update({"targets": []}),
            "capability.nonlinear_product",
            "$.constraints[0].left",
        ),
    ],
)
def test_capability_primary_error_follows_public_field_traversal(
    mutate, code, path
):
    data = solve_candidate([eq(mul(symbol(), symbol()), integer(1))])
    mutate(data)

    failure = check(data)

    assert isinstance(failure, CheckFailure)
    assert failure.stage is CheckStage.CAPABILITY
    assert failure.stable_error_code == code
    assert failure.json_path == path


def test_all_three_confirmed_carriers_are_admitted():
    for carrier in ("integer", "rational", "real"):
        result = check(
            solve_candidate([eq(symbol(), integer(1))], carrier=carrier),
            solve_view(truth=1),
        )
        assert isinstance(result, CheckSuccess)
