from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from exogenous_truth.phase2_versions import EVALUATE_PROFILE_ID, SOLVE_PROFILE_ID
from exogenous_truth.problem_ast import (
    Add,
    CheckedTypedAST,
    Div,
    EvaluateTask,
    IntegerLiteral,
    Mul,
    Neg,
    NumericExpr,
    RationalLiteral,
    SolveTask,
    Sort,
    SymbolRef,
)


class BackendKind(str, Enum):
    SINGLETON = "singleton"
    EMPTY = "empty"
    NON_SINGLETON = "non_singleton"
    OUT_OF_CARRIER = "out_of_carrier"


@dataclass(frozen=True)
class BackendResult:
    kind: BackendKind
    value: Fraction | None
    capability_profile_id: str


class BackendUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class _AffineValue:
    coefficient: Fraction
    constant: Fraction


def _evaluate(expression: NumericExpr, values: dict[int, Fraction]) -> Fraction:
    if isinstance(expression, IntegerLiteral):
        return Fraction(expression.value)
    if isinstance(expression, RationalLiteral):
        return expression.value
    if isinstance(expression, SymbolRef):
        return values[expression.symbol_id]
    if isinstance(expression, Add):
        return sum((_evaluate(item, values) for item in expression.operands), Fraction())
    if isinstance(expression, Mul):
        result = Fraction(1)
        for operand in expression.operands:
            result *= _evaluate(operand, values)
        return result
    if isinstance(expression, Neg):
        return -_evaluate(expression.operand, values)
    if isinstance(expression, Div):
        return _evaluate(expression.numerator, values) / _evaluate(
            expression.denominator, values
        )
    raise TypeError(f"unhandled exact-evaluator node: {type(expression).__name__}")


def _affine(
    expression: NumericExpr, values: dict[int, _AffineValue]
) -> _AffineValue:
    if isinstance(expression, IntegerLiteral):
        return _AffineValue(Fraction(), Fraction(expression.value))
    if isinstance(expression, RationalLiteral):
        return _AffineValue(Fraction(), expression.value)
    if isinstance(expression, SymbolRef):
        return values[expression.symbol_id]
    if isinstance(expression, Add):
        operands = [_affine(item, values) for item in expression.operands]
        return _AffineValue(
            sum((item.coefficient for item in operands), Fraction()),
            sum((item.constant for item in operands), Fraction()),
        )
    if isinstance(expression, Neg):
        operand = _affine(expression.operand, values)
        return _AffineValue(-operand.coefficient, -operand.constant)
    if isinstance(expression, Mul):
        result = _AffineValue(Fraction(), Fraction(1))
        for operand_node in expression.operands:
            operand = _affine(operand_node, values)
            result = _AffineValue(
                result.coefficient * operand.constant
                + result.constant * operand.coefficient,
                result.constant * operand.constant,
            )
        return result
    if isinstance(expression, Div):
        numerator = _affine(expression.numerator, values)
        denominator = _affine(expression.denominator, values)
        return _AffineValue(
            numerator.coefficient / denominator.constant,
            numerator.constant / denominator.constant,
        )
    raise TypeError(f"unhandled affine-solver node: {type(expression).__name__}")


def _solve_evaluate(ast: CheckedTypedAST) -> BackendResult:
    if not isinstance(ast.task, EvaluateTask):
        raise TypeError("evaluate backend received a non-evaluate task")
    values: dict[int, Fraction] = {}
    for definition in ast.definitions:
        values[definition.symbol.symbol_id] = _evaluate(definition.expression, values)
    return BackendResult(
        BackendKind.SINGLETON,
        _evaluate(ast.task.target, values),
        EVALUATE_PROFILE_ID,
    )


def _solve_affine(ast: CheckedTypedAST) -> BackendResult:
    if not isinstance(ast.task, SolveTask):
        raise TypeError("solve backend received a non-solve task")
    target_id = ast.task.targets[0]
    values: dict[int, _AffineValue] = {
        target_id: _AffineValue(Fraction(1), Fraction())
    }
    for definition in ast.definitions:
        values[definition.symbol.symbol_id] = _affine(definition.expression, values)

    solution: Fraction | None = None
    for constraint in ast.constraints:
        left = _affine(constraint.left, values)
        right = _affine(constraint.right, values)
        coefficient = left.coefficient - right.coefficient
        constant = left.constant - right.constant
        if coefficient == 0:
            if constant != 0:
                return BackendResult(BackendKind.EMPTY, None, SOLVE_PROFILE_ID)
            continue
        candidate = -constant / coefficient
        if solution is not None and candidate != solution:
            return BackendResult(BackendKind.EMPTY, None, SOLVE_PROFILE_ID)
        solution = candidate

    if solution is None:
        return BackendResult(BackendKind.NON_SINGLETON, None, SOLVE_PROFILE_ID)
    carrier = ast.declarations[0].symbol.sort
    if carrier is Sort.INTEGER and solution.denominator != 1:
        return BackendResult(BackendKind.OUT_OF_CARRIER, None, SOLVE_PROFILE_ID)
    return BackendResult(BackendKind.SINGLETON, solution, SOLVE_PROFILE_ID)


def solve_checked_ast(ast: CheckedTypedAST) -> BackendResult:
    if isinstance(ast.task, EvaluateTask):
        return _solve_evaluate(ast)
    if isinstance(ast.task, SolveTask):
        return _solve_affine(ast)
    raise BackendUnavailable(f"no backend for task {type(ast.task).__name__}")
