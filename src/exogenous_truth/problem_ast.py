from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Literal, TypeAlias

from exogenous_truth.models import CoreDomain
from exogenous_truth.phase2_versions import TYPED_AST_VERSION


class Sort(str, Enum):
    INTEGER = "integer"
    RATIONAL = "rational"
    REAL = "real"
    BOOLEAN = "boolean"


@dataclass(frozen=True)
class Symbol:
    symbol_id: int
    role: Literal["declaration", "definition"]
    sort: Sort
    original_name: str = field(compare=False, hash=False, repr=False)


@dataclass(frozen=True)
class IntegerLiteral:
    value: int
    inferred_sort: Sort = Sort.INTEGER


@dataclass(frozen=True)
class RationalLiteral:
    value: Fraction
    inferred_sort: Sort = Sort.RATIONAL


@dataclass(frozen=True)
class SymbolRef:
    symbol_id: int
    inferred_sort: Sort


@dataclass(frozen=True)
class Add:
    operands: tuple[NumericExpr, ...]
    inferred_sort: Sort


@dataclass(frozen=True)
class Mul:
    operands: tuple[NumericExpr, ...]
    inferred_sort: Sort


@dataclass(frozen=True)
class Neg:
    operand: NumericExpr
    inferred_sort: Sort


@dataclass(frozen=True)
class Div:
    numerator: NumericExpr
    denominator: NumericExpr
    inferred_sort: Sort


NumericExpr: TypeAlias = IntegerLiteral | RationalLiteral | SymbolRef | Add | Mul | Neg | Div


@dataclass(frozen=True)
class Eq:
    left: NumericExpr
    right: NumericExpr
    inferred_sort: Sort = Sort.BOOLEAN


@dataclass(frozen=True)
class TypedDeclaration:
    symbol: Symbol
    base_domain_kind: Literal["all"]


@dataclass(frozen=True)
class TypedDefinition:
    symbol: Symbol
    expression: NumericExpr


@dataclass(frozen=True)
class EvaluateTask:
    target: NumericExpr
    kind: Literal["evaluate"] = "evaluate"


@dataclass(frozen=True)
class SolveTask:
    targets: tuple[int, ...]
    kind: Literal["solve"] = "solve"


TypedTask: TypeAlias = EvaluateTask | SolveTask


@dataclass(frozen=True)
class CheckedTypedAST:
    domain: CoreDomain
    declarations: tuple[TypedDeclaration, ...]
    definitions: tuple[TypedDefinition, ...]
    constraints: tuple[Eq, ...]
    task: TypedTask
    typed_ast_version: str = TYPED_AST_VERSION


def numeric_lub(*sorts: Sort) -> Sort:
    if any(sort is Sort.REAL for sort in sorts):
        return Sort.REAL
    if any(sort is Sort.RATIONAL for sort in sorts):
        return Sort.RATIONAL
    return Sort.INTEGER
