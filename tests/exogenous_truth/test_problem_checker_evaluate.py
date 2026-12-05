import json

import pytest

from exogenous_truth.models import (
    AnswerType,
    CoreDomain,
    DomainControl,
    IntegerTruth,
    QuadraticSurdTruth,
    RationalValue,
    RootTask,
    TaskFamilyControl,
)
from exogenous_truth.phase2_versions import EVALUATE_PROFILE_ID
from exogenous_truth.problem_ast import Sort
from exogenous_truth.problem_checker import CheckSuccess, check_problem_output
from exogenous_truth.problem_results import CheckFailure, CheckStage
from exogenous_truth.proposer_view import ProposerContractView


def integer(value):
    return {"kind": "integer_literal", "value": value}


def symbol(name):
    return {"kind": "symbol_ref", "name": name}


def add(*operands):
    return {"kind": "add", "operands": list(operands)}


def div(numerator, denominator):
    return {"kind": "div", "numerator": numerator, "denominator": denominator}


def candidate(target=None):
    return {
        "dsl_version": "exogenous_truth.problem.v1",
        "domain": "arithmetic_prealgebra",
        "declarations": [],
        "definitions": [],
        "constraints": [],
        "task": {"kind": "evaluate", "target": target or integer(1)},
    }


def view(
    truth=1,
    *,
    domain=CoreDomain.ARITHMETIC_PREALGEBRA,
    domain_control=DomainControl.SAMPLED,
    compatible_domains=(CoreDomain.ARITHMETIC_PREALGEBRA,),
    task_family=None,
    task_family_control=TaskFamilyControl.DERIVED,
    compatible_families=(RootTask.EVALUATE,),
):
    return ProposerContractView(
        answer_type=AnswerType.INTEGER,
        ground_truth=IntegerTruth(value=truth),
        truth_invariants={"answer_type": "integer", "sign": "positive"},
        domain_control=domain_control,
        domain=domain,
        compatible_domains=compatible_domains,
        task_family_control=task_family_control,
        task_family=task_family,
        compatible_task_families=compatible_families,
    )


def check(data, contract_view=None):
    return check_problem_output(json.dumps(data), contract_view or view())


def assert_failure(result, stage, code):
    assert isinstance(result, CheckFailure)
    assert result.stage is stage
    assert result.stable_error_code == code


def test_evaluate_slice_builds_checked_ast():
    result = check(candidate(add(integer(2), integer(3))), view(truth=5))

    assert isinstance(result, CheckSuccess)
    assert result._evidence.capability_profile_id == EVALUATE_PROFILE_ID
    assert result._evidence.resource_usage.node_count == 3
    assert result._evidence.inferred_root_sort is Sort.INTEGER
    assert result.canonical_json.startswith(b'{"typed_ast_version"')


def test_definition_order_is_dependency_driven():
    data = candidate(add(symbol("a"), integer(1)))
    data["definitions"] = [
        {"name": "a", "expression": add(symbol("b"), integer(1))},
        {"name": "b", "expression": integer(2)},
    ]

    result = check(data, view(truth=4))

    assert isinstance(result, CheckSuccess)
    assert [item.symbol.original_name for item in result._checked_ast.definitions] == ["b", "a"]


def test_evaluate_requires_empty_declarations_and_constraints():
    data = candidate(symbol("x"))
    data["declarations"] = [
        {"name": "x", "sort": "integer", "base_domain": {"kind": "all"}}
    ]
    data["constraints"] = [
        {"kind": "eq", "left": symbol("x"), "right": integer(1)}
    ]

    failure = check(data)

    assert_failure(failure, CheckStage.CAPABILITY, "capability.invalid_slice_shape")
    assert failure.json_path == "$.declarations"


def test_earlier_binding_error_wins_over_later_contract_error():
    bad_view = view(
        domain=CoreDomain.ALGEBRA,
        compatible_domains=(CoreDomain.ALGEBRA,),
    )

    failure = check(candidate(symbol("missing")), bad_view)
    assert_failure(failure, CheckStage.BINDING, "binding.unbound_symbol")
    assert failure.json_path == "$.task.target.name"


@pytest.mark.parametrize(
    ("make_data", "code", "path"),
    [
        (
            lambda: {
                **candidate(),
                "definitions": [
                    {"name": "a", "expression": integer(1)},
                    {"name": "a", "expression": integer(2)},
                ],
            },
            "binding.duplicate_name",
            "$.definitions[1].name",
        ),
        (
            lambda: {
                **candidate(symbol("x")),
                "declarations": [
                    {"name": "x", "sort": "integer", "base_domain": {"kind": "all"}}
                ],
                "definitions": [{"name": "x", "expression": integer(1)}],
            },
            "binding.name_collision",
            "$.definitions[0].name",
        ),
        (
            lambda: candidate(symbol("missing")),
            "binding.unbound_symbol",
            "$.task.target.name",
        ),
        (
            lambda: {
                **candidate(symbol("a")),
                "definitions": [
                    {"name": "a", "expression": symbol("b")},
                    {"name": "b", "expression": symbol("a")},
                ],
            },
            "binding.definition_cycle",
            "$.definitions",
        ),
    ],
)
def test_binding_failures_have_stable_codes(make_data, code, path):
    failure = check(make_data())
    assert_failure(failure, CheckStage.BINDING, code)
    assert failure.json_path == path


@pytest.mark.parametrize(
    ("make_data", "code", "path"),
    [
        (
            lambda: {
                **candidate(symbol("a")),
                "definitions": [
                    {"name": "a", "expression": symbol("missing")},
                    {"name": "a", "expression": integer(2)},
                ],
            },
            "binding.unbound_symbol",
            "$.definitions[0].expression.name",
        ),
        (
            lambda: {
                **candidate(symbol("a")),
                "declarations": [
                    {"name": "z", "sort": "integer", "base_domain": {"kind": "all"}},
                    {"name": "a", "sort": "integer", "base_domain": {"kind": "all"}},
                ],
                "definitions": [
                    {"name": "z", "expression": integer(1)},
                    {"name": "a", "expression": integer(2)},
                ],
            },
            "binding.name_collision",
            "$.definitions[0].name",
        ),
    ],
)
def test_binding_primary_error_follows_public_definition_traversal(
    make_data, code, path
):
    failure = check(make_data())

    assert_failure(failure, CheckStage.BINDING, code)
    assert failure.json_path == path


def test_resource_limits_run_before_binding():
    too_wide = candidate({"kind": "add", "operands": [symbol("missing")] * 256})
    deep = integer(1)
    for _ in range(32):
        deep = {"kind": "neg", "operand": deep}

    assert_failure(
        check(too_wide), CheckStage.RESOURCE, "resource.max_nodes_exceeded"
    )
    assert_failure(
        check(candidate(deep)), CheckStage.RESOURCE, "resource.max_depth_exceeded"
    )
    assert check(too_wide).json_path == "$"
    assert check(candidate(deep)).json_path == "$"


def test_unimplemented_root_is_capability_failure():
    data = candidate()
    data["domain"] = "algebra"

    failure = check(data)
    assert_failure(failure, CheckStage.CAPABILITY, "capability.unsupported_node")
    assert failure.json_path == "$.task.kind"


@pytest.mark.parametrize(
    ("contract_view", "code", "path"),
    [
        (
            view(domain=CoreDomain.ALGEBRA, compatible_domains=(CoreDomain.ALGEBRA,)),
            "contract.domain_mismatch",
            "$.domain",
        ),
        (
            view(
                domain=None,
                domain_control=DomainControl.FREE,
                compatible_domains=(CoreDomain.ALGEBRA,),
            ),
            "contract.domain_not_compatible",
            "$.domain",
        ),
        (
            view(
                task_family=RootTask.SOLVE,
                task_family_control=TaskFamilyControl.SAMPLED,
                compatible_families=(RootTask.EVALUATE, RootTask.SOLVE),
            ),
            "contract.task_family_mismatch",
            "$.task.kind",
        ),
        (
            view(compatible_families=(RootTask.SOLVE,)),
            "contract.task_family_not_compatible",
            "$.task.kind",
        ),
    ],
)
def test_contract_control_failures(contract_view, code, path):
    failure = check(candidate(), contract_view)
    assert_failure(failure, CheckStage.CONTRACT, code)
    assert failure.json_path == path


def test_rejects_answer_types_outside_the_slice():
    surd_view = ProposerContractView(
        answer_type=AnswerType.QUADRATIC_SURD,
        ground_truth=QuadraticSurdTruth(
            a=RationalValue(numerator=0, denominator=1),
            b=RationalValue(numerator=1, denominator=1),
            radicand=2,
        ),
        truth_invariants={"answer_type": "quadratic_surd", "radicand": 2},
        domain_control=DomainControl.SAMPLED,
        domain=CoreDomain.ARITHMETIC_PREALGEBRA,
        compatible_domains=(CoreDomain.ARITHMETIC_PREALGEBRA,),
        task_family_control=TaskFamilyControl.DERIVED,
        task_family=None,
        compatible_task_families=(RootTask.EVALUATE,),
    )

    failure = check(candidate(), surd_view)
    assert_failure(
        failure, CheckStage.CONTRACT, "contract.answer_type_mismatch"
    )
    assert failure.json_path == "$.task"


def test_closed_zero_divisor_is_semantic_failure():
    data = candidate(div(integer(1), add(integer(2), integer(-2))))

    failure = check(data)
    assert_failure(failure, CheckStage.SEMANTIC, "semantic.division_by_zero")
    assert failure.json_path == "$.task.target.denominator"
