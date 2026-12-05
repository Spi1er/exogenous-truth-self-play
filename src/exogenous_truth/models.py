from __future__ import annotations

import math
from enum import Enum
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    model_validator,
)
from sympy import Integer as SympyInteger
from sympy import Rational as SympyRational
from sympy import oo, sqrt


class AnswerClass(str, Enum):
    EXACT_SCALAR = "exact_scalar"
    EXACT_STRUCTURE = "exact_structure"


class AnswerType(str, Enum):
    INTEGER = "integer"
    NONINTEGER_RATIONAL = "noninteger_rational"
    QUADRATIC_SURD = "quadratic_surd"
    RESTRICTED_EXACT_CONSTANT = "restricted_exact_constant"
    ORDERED_TUPLE = "ordered_tuple"
    FINITE_SET = "finite_set"
    INTERVAL_UNION = "interval_union"


class CoreDomain(str, Enum):
    ARITHMETIC_PREALGEBRA = "arithmetic_prealgebra"
    ALGEBRA = "algebra"
    NUMBER_THEORY = "number_theory"
    COUNTING_PROBABILITY = "counting_probability"
    COORDINATE_GEOMETRY = "coordinate_geometry"
    PRECALCULUS = "precalculus"


class RootTask(str, Enum):
    EVALUATE = "evaluate"
    SOLVE = "solve"
    COUNT = "count"
    OPTIMIZE = "optimize"


class DomainControl(str, Enum):
    SAMPLED = "sampled"
    FREE = "free"


class TaskFamilyControl(str, Enum):
    SAMPLED = "sampled"
    DERIVED = "derived"


class VerificationCode(str, Enum):
    VALID = "valid"
    FORMAT_MISSING_BOX = "format_missing_box"
    FORMAT_MULTIPLE_BOXES = "format_multiple_boxes"
    PARSE_ERROR = "parse_error"
    TYPE_MISMATCH = "type_mismatch"
    NON_FINITE = "non_finite"
    NOT_EQUIVALENT = "not_equivalent"


class ExactModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RationalValue(ExactModel):
    numerator: StrictInt
    denominator: StrictInt

    @model_validator(mode="after")
    def validate_reduced_value(self) -> RationalValue:
        if self.denominator <= 0:
            raise ValueError("denominator must be positive")
        if math.gcd(self.numerator, self.denominator) != 1:
            raise ValueError("rational value must be reduced")
        return self

    @property
    def canonical(self) -> str:
        if self.denominator == 1:
            return str(self.numerator)
        return f"{self.numerator}/{self.denominator}"


class TruthModel(ExactModel):
    @property
    def answer_class(self) -> AnswerClass:
        raise NotImplementedError

    @property
    def canonical(self) -> str:
        raise NotImplementedError


class IntegerTruth(TruthModel):
    answer_type: Literal[AnswerType.INTEGER] = AnswerType.INTEGER
    value: StrictInt

    @property
    def answer_class(self) -> AnswerClass:
        return AnswerClass.EXACT_SCALAR

    @property
    def canonical(self) -> str:
        return str(self.value)


class RationalTruth(TruthModel):
    answer_type: Literal[AnswerType.NONINTEGER_RATIONAL] = (
        AnswerType.NONINTEGER_RATIONAL
    )
    value: RationalValue

    @model_validator(mode="after")
    def validate_noninteger(self) -> RationalTruth:
        if self.value.denominator == 1:
            raise ValueError("rational truth must be non-integer")
        return self

    @property
    def answer_class(self) -> AnswerClass:
        return AnswerClass.EXACT_SCALAR

    @property
    def canonical(self) -> str:
        return self.value.canonical


def _is_square_free(value: int) -> bool:
    factor = 2
    while factor * factor <= value:
        if value % (factor * factor) == 0:
            return False
        factor += 1
    return True


def _coefficient_times_base(coefficient: RationalValue, base: str) -> str:
    numerator = coefficient.numerator
    denominator = coefficient.denominator
    if numerator == 1 and denominator == 1:
        return base
    if numerator == -1 and denominator == 1:
        return f"-{base}"
    if denominator == 1:
        return f"{numerator}*{base}"
    if numerator == 1:
        return f"{base}/{denominator}"
    if numerator == -1:
        return f"-{base}/{denominator}"
    return f"{numerator}*{base}/{denominator}"


class QuadraticSurdTruth(TruthModel):
    answer_type: Literal[AnswerType.QUADRATIC_SURD] = AnswerType.QUADRATIC_SURD
    a: RationalValue
    b: RationalValue
    radicand: StrictInt

    @model_validator(mode="after")
    def validate_surd(self) -> QuadraticSurdTruth:
        if self.b.numerator == 0:
            raise ValueError("quadratic surd coefficient b must be nonzero")
        if not 2 <= self.radicand <= 30 or not _is_square_free(self.radicand):
            raise ValueError("radicand must be square-free and between 2 and 30")
        return self

    @property
    def answer_class(self) -> AnswerClass:
        return AnswerClass.EXACT_SCALAR

    @property
    def canonical(self) -> str:
        radical = _coefficient_times_base(self.b, f"sqrt({self.radicand})")
        if self.a.numerator == 0:
            return radical
        separator = "" if radical.startswith("-") else "+"
        return f"{self.a.canonical}{separator}{radical}"


ConstantType: TypeAlias = Literal["pi", "pi_squared", "log", "exp"]


class RestrictedConstantTruth(TruthModel):
    answer_type: Literal[AnswerType.RESTRICTED_EXACT_CONSTANT] = (
        AnswerType.RESTRICTED_EXACT_CONSTANT
    )
    constant_type: ConstantType
    coefficient: RationalValue
    argument: RationalValue | StrictInt | None

    @model_validator(mode="after")
    def validate_constant(self) -> RestrictedConstantTruth:
        if self.coefficient.numerator == 0:
            raise ValueError("restricted constant coefficient must be nonzero")
        if self.constant_type in {"pi", "pi_squared"}:
            if self.argument is not None:
                raise ValueError("pi constants do not take an argument")
        elif self.constant_type == "log":
            if not isinstance(self.argument, RationalValue):
                raise ValueError("log argument must be an exact rational")
            if self.argument.numerator <= 0 or (
                self.argument.numerator == self.argument.denominator
            ):
                raise ValueError("log argument must be positive and not equal to one")
        elif not isinstance(self.argument, int) or isinstance(self.argument, bool):
            raise ValueError("exp argument must be an integer")
        elif self.argument == 0:
            raise ValueError("exp argument must be nonzero")
        return self

    @property
    def answer_class(self) -> AnswerClass:
        return AnswerClass.EXACT_SCALAR

    @property
    def canonical(self) -> str:
        if self.constant_type == "pi":
            base = "pi"
        elif self.constant_type == "pi_squared":
            base = "pi^2"
        elif self.constant_type == "log":
            base = f"log({self.argument.canonical})"
        else:
            base = f"exp({self.argument})"
        return _coefficient_times_base(self.coefficient, base)


ScalarTruth = Annotated[
    IntegerTruth | RationalTruth | QuadraticSurdTruth | RestrictedConstantTruth,
    Field(discriminator="answer_type"),
]

ExactRealTruth = Annotated[
    IntegerTruth | RationalTruth | QuadraticSurdTruth,
    Field(discriminator="answer_type"),
]


class OrderedTupleTruth(TruthModel):
    answer_type: Literal[AnswerType.ORDERED_TUPLE] = AnswerType.ORDERED_TUPLE
    items: tuple[ScalarTruth, ...]

    @model_validator(mode="after")
    def validate_length(self) -> OrderedTupleTruth:
        if not 2 <= len(self.items) <= 4:
            raise ValueError("ordered tuple length must be between 2 and 4")
        return self

    @property
    def answer_class(self) -> AnswerClass:
        return AnswerClass.EXACT_STRUCTURE

    @property
    def canonical(self) -> str:
        return f"({','.join(item.canonical for item in self.items)})"


class FiniteSetTruth(TruthModel):
    answer_type: Literal[AnswerType.FINITE_SET] = AnswerType.FINITE_SET
    common_domain: AnswerType | None
    elements: tuple[ScalarTruth, ...]

    @model_validator(mode="after")
    def validate_set(self) -> FiniteSetTruth:
        scalar_types = {
            AnswerType.INTEGER,
            AnswerType.NONINTEGER_RATIONAL,
            AnswerType.QUADRATIC_SURD,
            AnswerType.RESTRICTED_EXACT_CONSTANT,
        }
        if not self.elements:
            if self.common_domain is not None:
                raise ValueError("empty set common_domain must be null")
            return self
        if self.common_domain is None:
            raise ValueError("nonempty set requires a common_domain")
        if self.common_domain not in scalar_types:
            raise ValueError("set common_domain must be a scalar answer type")
        if len(self.elements) > 4:
            raise ValueError("finite set cardinality must not exceed 4")
        if any(
            element.answer_type is not self.common_domain for element in self.elements
        ):
            raise ValueError("every set element subtype must match common_domain")
        if self.common_domain is AnswerType.QUADRATIC_SURD and len(
            {element.radicand for element in self.elements}
        ) != 1:
            raise ValueError("quadratic-surd set elements must share one radicand")
        if self.common_domain is AnswerType.RESTRICTED_EXACT_CONSTANT and len(
            {
                (element.constant_type, element.argument)
                for element in self.elements
            }
        ) != 1:
            raise ValueError("restricted-constant set elements must share one base")
        keys = [(item.answer_type.value, item.canonical) for item in self.elements]
        if len(keys) != len(set(keys)):
            raise ValueError("finite set elements must not contain duplicates")
        sorted_elements = tuple(
            item
            for _, item in sorted(
                zip(keys, self.elements, strict=True), key=lambda pair: pair[0]
            )
        )
        object.__setattr__(self, "elements", sorted_elements)
        return self

    @property
    def answer_class(self) -> AnswerClass:
        return AnswerClass.EXACT_STRUCTURE

    @property
    def canonical(self) -> str:
        return "{" + ",".join(item.canonical for item in self.elements) + "}"


EndpointKind: TypeAlias = Literal[
    "finite", "negative_infinity", "positive_infinity"
]


class IntervalEndpoint(ExactModel):
    kind: EndpointKind
    value: ExactRealTruth | None

    @model_validator(mode="after")
    def validate_kind_and_value(self) -> IntervalEndpoint:
        if self.kind == "finite" and self.value is None:
            raise ValueError("finite endpoint requires an exact-real value")
        if self.kind != "finite" and self.value is not None:
            raise ValueError("infinity endpoint cannot contain a finite value")
        return self

    @property
    def canonical(self) -> str:
        if self.kind == "negative_infinity":
            return "-inf"
        if self.kind == "positive_infinity":
            return "inf"
        return self.value.canonical


def _scalar_expression(value: ExactRealTruth):
    if isinstance(value, IntegerTruth):
        return SympyInteger(value.value)
    if isinstance(value, RationalTruth):
        return SympyRational(value.value.numerator, value.value.denominator)
    return SympyRational(value.a.numerator, value.a.denominator) + SympyRational(
        value.b.numerator, value.b.denominator
    ) * sqrt(value.radicand)


def _endpoint_expression(endpoint: IntervalEndpoint):
    if endpoint.kind == "negative_infinity":
        return -oo
    if endpoint.kind == "positive_infinity":
        return oo
    return _scalar_expression(endpoint.value)


class IntervalComponent(ExactModel):
    lower: IntervalEndpoint
    upper: IntervalEndpoint
    lower_closed: StrictBool
    upper_closed: StrictBool

    @model_validator(mode="after")
    def validate_component(self) -> IntervalComponent:
        if self.lower.kind != "finite" and self.lower_closed:
            raise ValueError("infinity endpoint must be open")
        if self.upper.kind != "finite" and self.upper_closed:
            raise ValueError("infinity endpoint must be open")
        lower = _endpoint_expression(self.lower)
        upper = _endpoint_expression(self.upper)
        if lower > upper:
            raise ValueError("lower endpoint must not exceed upper endpoint")
        if lower == upper and not (self.lower_closed and self.upper_closed):
            raise ValueError("equal endpoints must define a closed singleton")
        return self

    @property
    def canonical(self) -> str:
        left = "[" if self.lower_closed else "("
        right = "]" if self.upper_closed else ")"
        return f"{left}{self.lower.canonical},{self.upper.canonical}{right}"


class IntervalUnionTruth(TruthModel):
    answer_type: Literal[AnswerType.INTERVAL_UNION] = AnswerType.INTERVAL_UNION
    components: tuple[IntervalComponent, ...]

    @model_validator(mode="after")
    def validate_components(self) -> IntervalUnionTruth:
        if not 1 <= len(self.components) <= 2:
            raise ValueError("interval union must contain one or two components")
        if len(self.components) == 2:
            first, second = self.components
            first_lower = _endpoint_expression(first.lower)
            second_lower = _endpoint_expression(second.lower)
            if first_lower >= second_lower:
                raise ValueError("interval components must be in increasing order")
            first_upper = _endpoint_expression(first.upper)
            if first_upper > second_lower or (
                first_upper == second_lower
                and (first.upper_closed or second.lower_closed)
            ):
                raise ValueError("interval components must be disjoint and normalized")
        return self

    @property
    def answer_class(self) -> AnswerClass:
        return AnswerClass.EXACT_STRUCTURE

    @property
    def canonical(self) -> str:
        return " U ".join(component.canonical for component in self.components)


GroundTruth = Annotated[
    IntegerTruth
    | RationalTruth
    | QuadraticSurdTruth
    | RestrictedConstantTruth
    | OrderedTupleTruth
    | FiniteSetTruth
    | IntervalUnionTruth,
    Field(discriminator="answer_type"),
]


def _validate_json_value(value: Any, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite JSON number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} contains a non-string JSON key")
            _validate_json_value(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} contains a non-JSON value")


class ProblemContract(ExactModel):
    schema_version: Literal["exogenous_truth.phase1.v1"] = (
        "exogenous_truth.phase1.v1"
    )
    contract_id: str = Field(min_length=1)
    seed: StrictInt
    answer_class: AnswerClass
    answer_type: AnswerType
    ground_truth: GroundTruth
    truth_invariants: dict[str, Any]
    domain: CoreDomain | None
    task_family: RootTask | None
    domain_control: DomainControl
    task_family_control: TaskFamilyControl
    compatible_domains: tuple[CoreDomain, ...]
    compatible_task_families: tuple[RootTask, ...]
    verifier_id: str = Field(min_length=1)
    sampler_metadata: dict[str, Any]

    @model_validator(mode="after")
    def validate_contract(self) -> ProblemContract:
        if self.answer_type is not self.ground_truth.answer_type:
            raise ValueError("answer_type must match the ground-truth discriminator")
        if self.answer_class is not self.ground_truth.answer_class:
            raise ValueError("answer_class must match the ground-truth answer class")
        if not self.compatible_domains or len(set(self.compatible_domains)) != len(
            self.compatible_domains
        ):
            raise ValueError("compatible_domains must be nonempty and unique")
        if not self.compatible_task_families or len(
            set(self.compatible_task_families)
        ) != len(self.compatible_task_families):
            raise ValueError("compatible_task_families must be nonempty and unique")
        if self.domain_control is DomainControl.SAMPLED:
            if self.domain is None or self.domain not in self.compatible_domains:
                raise ValueError("sampled domain must belong to compatible_domains")
        elif self.domain is not None:
            raise ValueError("free domain must be null")
        if self.task_family_control is TaskFamilyControl.SAMPLED:
            if (
                self.task_family is None
                or self.task_family not in self.compatible_task_families
            ):
                raise ValueError(
                    "sampled task family must belong to compatible_task_families"
                )
        elif self.task_family is not None:
            raise ValueError("derived task family must be null")
        forbidden = {
            "difficulty",
            "solver_accuracy",
            "training_step",
            "ast_depth",
            "learning_progress",
        }
        present = sorted(forbidden.intersection(self.sampler_metadata))
        if present:
            raise ValueError(
                f"sampler_metadata contains forbidden key: {', '.join(present)}"
            )
        _validate_json_value(self.truth_invariants, "truth_invariants")
        _validate_json_value(self.sampler_metadata, "sampler_metadata")
        return self


class VerificationResult(ExactModel):
    code: VerificationCode
    detail: str | None = None

    @property
    def valid(self) -> bool:
        return self.code is VerificationCode.VALID
