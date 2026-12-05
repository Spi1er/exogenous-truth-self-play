from __future__ import annotations

from fractions import Fraction

from exogenous_truth.models import (
    AnswerType,
    CoreDomain,
    FiniteSetTruth,
    IntegerTruth,
    IntervalUnionTruth,
    OrderedTupleTruth,
    QuadraticSurdTruth,
    RationalTruth,
    RestrictedConstantTruth,
    RootTask,
)


def _rational_in_unit_interval(truth: RationalTruth) -> bool:
    value = Fraction(truth.value.numerator, truth.value.denominator)
    return Fraction(0) <= value <= Fraction(1)


def arithmetic_prealgebra_restricted_constant_compatible(
    truth: RestrictedConstantTruth,
) -> bool:
    return truth.constant_type in {"pi", "pi_squared"}


def arithmetic_prealgebra_tuple_compatible(truth: OrderedTupleTruth) -> bool:
    return len(truth.items) == 2 and all(
        isinstance(item, (IntegerTruth, RationalTruth)) for item in truth.items
    )


def arithmetic_prealgebra_set_compatible(truth: FiniteSetTruth) -> bool:
    return truth.common_domain in {
        None,
        AnswerType.INTEGER,
        AnswerType.NONINTEGER_RATIONAL,
    }


def algebra_restricted_constant_compatible(
    truth: RestrictedConstantTruth,
) -> bool:
    return truth.constant_type in {"pi", "pi_squared", "log", "exp"}


def number_theory_rational_compatible(truth: RationalTruth) -> bool:
    return truth.value.denominator >= 2


def number_theory_tuple_compatible(truth: OrderedTupleTruth) -> bool:
    return 2 <= len(truth.items) <= 4 and all(
        isinstance(item, IntegerTruth) for item in truth.items
    )


def counting_probability_tuple_compatible(truth: OrderedTupleTruth) -> bool:
    return len(truth.items) == 2 and all(
        isinstance(item, IntegerTruth)
        or (isinstance(item, RationalTruth) and _rational_in_unit_interval(item))
        for item in truth.items
    )


def counting_probability_set_compatible(truth: FiniteSetTruth) -> bool:
    return truth.common_domain in {None, AnswerType.INTEGER}


def coordinate_geometry_restricted_constant_compatible(
    truth: RestrictedConstantTruth,
) -> bool:
    return truth.constant_type in {"pi", "pi_squared"}


def truth_invariants(truth) -> dict[str, object]:
    invariants: dict[str, object] = {"answer_type": truth.answer_type.value}
    if isinstance(truth, IntegerTruth):
        invariants["sign"] = (
            "negative" if truth.value < 0 else "positive" if truth.value > 0 else "zero"
        )
    elif isinstance(truth, RationalTruth):
        invariants["in_unit_interval"] = _rational_in_unit_interval(truth)
    elif isinstance(truth, QuadraticSurdTruth):
        invariants["radicand"] = truth.radicand
    elif isinstance(truth, RestrictedConstantTruth):
        invariants["constant_type"] = truth.constant_type
    elif isinstance(truth, OrderedTupleTruth):
        invariants["length"] = len(truth.items)
        invariants["item_types"] = [item.answer_type.value for item in truth.items]
    elif isinstance(truth, FiniteSetTruth):
        invariants["cardinality"] = len(truth.elements)
        invariants["common_domain"] = (
            truth.common_domain.value if truth.common_domain is not None else None
        )
    elif isinstance(truth, IntervalUnionTruth):
        invariants["component_count"] = len(truth.components)
        invariants["has_negative_infinity"] = any(
            component.lower.kind == "negative_infinity"
            for component in truth.components
        )
        invariants["has_positive_infinity"] = any(
            component.upper.kind == "positive_infinity"
            for component in truth.components
        )
    else:
        raise TypeError(f"unsupported truth type: {type(truth).__name__}")
    return invariants


def _domain_compatible(domain: CoreDomain, truth) -> bool:
    if domain is CoreDomain.ARITHMETIC_PREALGEBRA:
        if isinstance(truth, (IntegerTruth, RationalTruth, QuadraticSurdTruth)):
            return True
        if isinstance(truth, RestrictedConstantTruth):
            return arithmetic_prealgebra_restricted_constant_compatible(truth)
        if isinstance(truth, OrderedTupleTruth):
            return arithmetic_prealgebra_tuple_compatible(truth)
        if isinstance(truth, FiniteSetTruth):
            return arithmetic_prealgebra_set_compatible(truth)
        return False

    if domain is CoreDomain.ALGEBRA:
        return True

    if domain is CoreDomain.NUMBER_THEORY:
        if isinstance(truth, IntegerTruth):
            return True
        if isinstance(truth, RationalTruth):
            return number_theory_rational_compatible(truth)
        if isinstance(truth, OrderedTupleTruth):
            return number_theory_tuple_compatible(truth)
        return isinstance(truth, FiniteSetTruth)

    if domain is CoreDomain.COUNTING_PROBABILITY:
        if isinstance(truth, IntegerTruth):
            return True
        if isinstance(truth, RationalTruth):
            return _rational_in_unit_interval(truth)
        if isinstance(truth, OrderedTupleTruth):
            return counting_probability_tuple_compatible(truth)
        if isinstance(truth, FiniteSetTruth):
            return counting_probability_set_compatible(truth)
        return False

    if domain is CoreDomain.COORDINATE_GEOMETRY:
        if isinstance(truth, RestrictedConstantTruth):
            return coordinate_geometry_restricted_constant_compatible(truth)
        return isinstance(
            truth,
            (
                IntegerTruth,
                RationalTruth,
                QuadraticSurdTruth,
                OrderedTupleTruth,
                FiniteSetTruth,
            ),
        )

    return True


def compatible_domains(truth) -> tuple[CoreDomain, ...]:
    return tuple(domain for domain in CoreDomain if _domain_compatible(domain, truth))


_ROOT_MATRIX = {
    CoreDomain.ARITHMETIC_PREALGEBRA: tuple(RootTask),
    CoreDomain.ALGEBRA: tuple(RootTask),
    CoreDomain.NUMBER_THEORY: tuple(RootTask),
    CoreDomain.COUNTING_PROBABILITY: (
        RootTask.EVALUATE,
        RootTask.COUNT,
        RootTask.OPTIMIZE,
    ),
    CoreDomain.COORDINATE_GEOMETRY: tuple(RootTask),
    CoreDomain.PRECALCULUS: tuple(RootTask),
}


def _optimize_compatible(domain: CoreDomain, truth) -> bool:
    if not (
        isinstance(
            truth,
            (IntegerTruth, RationalTruth, QuadraticSurdTruth, RestrictedConstantTruth),
        )
        or (isinstance(truth, OrderedTupleTruth) and len(truth.items) == 2)
    ):
        return False
    if domain is CoreDomain.ARITHMETIC_PREALGEBRA:
        return isinstance(truth, (IntegerTruth, RationalTruth)) or (
            isinstance(truth, OrderedTupleTruth)
            and all(isinstance(item, (IntegerTruth, RationalTruth)) for item in truth.items)
        )
    if domain is CoreDomain.NUMBER_THEORY:
        return isinstance(truth, IntegerTruth) or (
            isinstance(truth, OrderedTupleTruth)
            and all(isinstance(item, IntegerTruth) for item in truth.items)
        )
    if domain is CoreDomain.COUNTING_PROBABILITY:
        return isinstance(truth, IntegerTruth) or (
            isinstance(truth, RationalTruth) and _rational_in_unit_interval(truth)
        ) or (
            isinstance(truth, OrderedTupleTruth)
            and counting_probability_tuple_compatible(truth)
        )
    return True


def compatible_root_tasks(domain: CoreDomain, truth) -> tuple[RootTask, ...]:
    if not _domain_compatible(domain, truth):
        return ()
    tasks = []
    for task in _ROOT_MATRIX[domain]:
        if task is RootTask.COUNT and not isinstance(truth, IntegerTruth):
            continue
        if task is RootTask.OPTIMIZE and not _optimize_compatible(domain, truth):
            continue
        tasks.append(task)
    return tuple(tasks)
