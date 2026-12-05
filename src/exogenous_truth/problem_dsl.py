from __future__ import annotations

import math
from typing import Annotated, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from exogenous_truth.models import CoreDomain
from exogenous_truth.phase2_versions import PROBLEM_DSL_VERSION


class CandidateModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class IntegerLiteralCandidate(CandidateModel):
    kind: Literal["integer_literal"]
    value: StrictInt


class RationalLiteralCandidate(CandidateModel):
    kind: Literal["rational_literal"]
    numerator: StrictInt
    denominator: StrictInt

    @model_validator(mode="after")
    def validate_canonical(self) -> RationalLiteralCandidate:
        if self.denominator < 2:
            raise ValueError("rational denominator must be at least two")
        if self.numerator == 0:
            raise ValueError("zero must use integer_literal")
        if math.gcd(abs(self.numerator), self.denominator) != 1:
            raise ValueError("rational literal must be reduced")
        return self


class SymbolRefCandidate(CandidateModel):
    kind: Literal["symbol_ref"]
    name: str = Field(min_length=1)


class AddCandidate(CandidateModel):
    kind: Literal["add"]
    operands: tuple[Expression, ...] = Field(min_length=2)


class MulCandidate(CandidateModel):
    kind: Literal["mul"]
    operands: tuple[Expression, ...] = Field(min_length=2)


class NegCandidate(CandidateModel):
    kind: Literal["neg"]
    operand: Expression


class DivCandidate(CandidateModel):
    kind: Literal["div"]
    numerator: Expression
    denominator: Expression


Expression: TypeAlias = Annotated[
    IntegerLiteralCandidate
    | RationalLiteralCandidate
    | SymbolRefCandidate
    | AddCandidate
    | MulCandidate
    | NegCandidate
    | DivCandidate,
    Field(discriminator="kind"),
]


class AllBaseDomainCandidate(CandidateModel):
    kind: Literal["all"]


class DeclarationCandidate(CandidateModel):
    name: str = Field(min_length=1)
    sort: Literal["integer", "rational", "real"]
    base_domain: AllBaseDomainCandidate


class DefinitionCandidate(CandidateModel):
    name: str = Field(min_length=1)
    expression: Expression


class EqCandidate(CandidateModel):
    kind: Literal["eq"]
    left: Expression
    right: Expression


class EvaluateTaskCandidate(CandidateModel):
    kind: Literal["evaluate"]
    target: Expression


class SolveTaskCandidate(CandidateModel):
    kind: Literal["solve"]
    targets: tuple[str, ...]


TaskCandidate: TypeAlias = Annotated[
    EvaluateTaskCandidate | SolveTaskCandidate,
    Field(discriminator="kind"),
]


class ParsedProblemCandidate(CandidateModel):
    dsl_version: Literal[PROBLEM_DSL_VERSION]
    domain: CoreDomain
    declarations: tuple[DeclarationCandidate, ...]
    definitions: tuple[DefinitionCandidate, ...]
    constraints: tuple[EqCandidate, ...]
    task: TaskCandidate


for model in (
    AddCandidate,
    MulCandidate,
    NegCandidate,
    DivCandidate,
    DefinitionCandidate,
    EqCandidate,
    EvaluateTaskCandidate,
    ParsedProblemCandidate,
):
    model.model_rebuild(_types_namespace={"Expression": Expression})
