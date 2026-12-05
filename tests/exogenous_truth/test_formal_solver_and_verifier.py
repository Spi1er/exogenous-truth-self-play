import ast
import json
from fractions import Fraction
from pathlib import Path

import pytest
from sympy import EmptySet, FiniteSet, S, solveset, symbols

from exogenous_truth.formal_solver import BackendKind, solve_checked_ast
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
from exogenous_truth.problem_checker import CheckSuccess, check_problem_output
from exogenous_truth.problem_verifier import (
    ProblemVerificationCode,
    ProblemVerificationResult,
    verify_checked_problem,
)
from exogenous_truth.proposer_view import ProposerContractView


def integer(value):
    return {"kind": "integer_literal", "value": value}


def symbol():
    return {"kind": "symbol_ref", "name": "x"}


def add(*items):
    return {"kind": "add", "operands": list(items)}


def mul(*items):
    return {"kind": "mul", "operands": list(items)}


def div(left, right):
    return {"kind": "div", "numerator": left, "denominator": right}


def eq(left, right):
    return {"kind": "eq", "left": left, "right": right}


def contract_view(truth, domain, task):
    if isinstance(truth, int):
        answer_type = AnswerType.INTEGER
        ground_truth = IntegerTruth(value=truth)
    else:
        answer_type = AnswerType.NONINTEGER_RATIONAL
        ground_truth = RationalTruth(
            value=RationalValue(numerator=truth.numerator, denominator=truth.denominator)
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


def checked_evaluate(target, truth=0):
    candidate = {
        "dsl_version": "exogenous_truth.problem.v1",
        "domain": "arithmetic_prealgebra",
        "declarations": [],
        "definitions": [],
        "constraints": [],
        "task": {"kind": "evaluate", "target": target},
    }
    view = contract_view(truth, CoreDomain.ARITHMETIC_PREALGEBRA, RootTask.EVALUATE)
    result = check_problem_output(json.dumps(candidate), view)
    assert isinstance(result, CheckSuccess)
    return result, view


def checked_solve(constraints, carrier="integer", truth=0):
    candidate = {
        "dsl_version": "exogenous_truth.problem.v1",
        "domain": "algebra",
        "declarations": [
            {"name": "x", "sort": carrier, "base_domain": {"kind": "all"}}
        ],
        "definitions": [],
        "constraints": constraints,
        "task": {"kind": "solve", "targets": ["x"]},
    }
    view = contract_view(truth, CoreDomain.ALGEBRA, RootTask.SOLVE)
    result = check_problem_output(json.dumps(candidate), view)
    assert isinstance(result, CheckSuccess)
    return result, view


def test_evaluate_backend_uses_exact_fraction():
    checked, _ = checked_evaluate(
        add(div(integer(1), integer(3)), div(integer(1), integer(6))),
        truth=Fraction(1, 2),
    )

    result = solve_checked_ast(checked._checked_ast)

    assert result.kind is BackendKind.SINGLETON
    assert result.value == Fraction(1, 2)


@pytest.mark.parametrize(
    ("constraints", "kind", "value"),
    [
        (
            [eq(mul(integer(2), symbol()), integer(4)), eq(mul(integer(3), symbol()), integer(6))],
            BackendKind.SINGLETON,
            Fraction(2),
        ),
        ([eq(symbol(), integer(1)), eq(symbol(), integer(2))], BackendKind.EMPTY, None),
        ([eq(mul(integer(0), symbol()), integer(0))], BackendKind.NON_SINGLETON, None),
        ([eq(mul(integer(2), symbol()), integer(1))], BackendKind.OUT_OF_CARRIER, None),
    ],
)
def test_integer_affine_projection_is_complete(constraints, kind, value):
    checked, _ = checked_solve(constraints)

    result = solve_checked_ast(checked._checked_ast)

    assert (result.kind, result.value) == (kind, value)


def test_problem_verifier_compares_exact_typed_truth():
    equal_checked, equal_view = checked_evaluate(
        div(integer(1), integer(2)), truth=Fraction(1, 2)
    )
    unequal_checked, unequal_view = checked_evaluate(
        div(integer(1), integer(3)), truth=Fraction(1, 2)
    )

    equal = verify_checked_problem(equal_checked, equal_view)
    unequal = verify_checked_problem(unequal_checked, unequal_view)

    assert equal.code is ProblemVerificationCode.VERIFIED_EQUAL
    assert equal.derived_truth == RationalTruth(value=RationalValue(numerator=1, denominator=2))
    assert equal.verified_equal_artifact is not None
    assert unequal.code is ProblemVerificationCode.VERIFIED_NOT_EQUAL
    assert unequal.verified_equal_artifact is None


def test_unknown_verification_result_has_no_verified_equal_artifact():
    unknown = ProblemVerificationResult(
        code=ProblemVerificationCode.UNKNOWN,
        backend_result=None,
        derived_truth=None,
        detail="future backend boundary",
    )

    assert unknown.verified_equal_artifact is None


def test_dedicated_affine_backend_matches_sympy_grid():
    x = symbols("x")
    for coefficient in range(-5, 6):
        for constant in range(-5, 6):
            constraint = eq(
                add(mul(integer(coefficient), symbol()), integer(constant)),
                integer(0),
            )
            checked, _ = checked_solve([constraint], carrier="rational")
            actual = solve_checked_ast(checked._checked_ast)
            expected = solveset(coefficient * x + constant, x, domain=S.Rationals)
            if expected is EmptySet:
                assert actual.kind is BackendKind.EMPTY
            elif expected is S.Rationals:
                assert actual.kind is BackendKind.NON_SINGLETON
            else:
                assert isinstance(expected, FiniteSet) and len(expected) == 1
                expected_value = next(iter(expected))
                assert actual.kind is BackendKind.SINGLETON
                assert actual.value == Fraction(int(expected_value.p), int(expected_value.q))


def test_production_solver_modules_do_not_import_sympy():
    package = Path(__file__).parents[2] / "src" / "exogenous_truth"
    for filename in ("formal_solver.py", "problem_verifier.py"):
        tree = ast.parse((package / filename).read_text(encoding="utf-8"))
        imports = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        assert all(
            not (
                (isinstance(node, ast.ImportFrom) and node.module == "sympy")
                or (
                    isinstance(node, ast.Import)
                    and any(alias.name == "sympy" for alias in node.names)
                )
            )
            for node in imports
        )
