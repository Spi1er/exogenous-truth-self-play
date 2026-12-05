from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction
from functools import cmp_to_key, lru_cache
from typing import Any, Protocol, Sequence

from exogenous_truth.config import SamplerConfig
from exogenous_truth.models import (
    AnswerType,
    FiniteSetTruth,
    IntegerTruth,
    IntervalComponent,
    IntervalEndpoint,
    IntervalUnionTruth,
    OrderedTupleTruth,
    QuadraticSurdTruth,
    RationalTruth,
    RationalValue,
    RestrictedConstantTruth,
    _scalar_expression,
)


class RandomSource(Protocol):
    def random(self) -> float: ...

    def choice(self, population: Sequence[Any]) -> Any: ...

    def randint(self, lower: int, upper: int) -> int: ...


def sample_integer_truth(config: SamplerConfig, rng: RandomSource) -> IntegerTruth:
    if rng.random() < config.integer_zero_probability:
        return IntegerTruth(value=0)
    sign = rng.choice((-1, 1))
    magnitude = rng.randint(
        config.integer_magnitude_min, config.integer_magnitude_max
    )
    return IntegerTruth(value=sign * magnitude)


@lru_cache(maxsize=None)
def _rational_support(
    denominator_min: int, denominator_max: int, abs_max: int
) -> tuple[RationalValue, ...]:
    values = []
    for denominator in range(denominator_min, denominator_max + 1):
        numerator_bound = abs_max * denominator
        for numerator in range(-numerator_bound, numerator_bound + 1):
            if numerator == 0 or math.gcd(abs(numerator), denominator) != 1:
                continue
            values.append(
                RationalValue(numerator=numerator, denominator=denominator)
            )
    return tuple(
        sorted(
            values,
            key=lambda value: Fraction(value.numerator, value.denominator),
        )
    )


def rational_support(config: SamplerConfig) -> tuple[RationalValue, ...]:
    return _rational_support(
        config.rational_denominator_min,
        config.rational_denominator_max,
        config.rational_abs_max,
    )


def sample_rational_truth(
    config: SamplerConfig, rng: RandomSource
) -> RationalTruth:
    return RationalTruth(value=rng.choice(rational_support(config)))


@lru_cache(maxsize=None)
def _surd_coefficient_support(
    abs_max: int, denominator_max: int
) -> tuple[RationalValue, ...]:
    values = []
    for denominator in range(1, denominator_max + 1):
        numerator_bound = abs_max * denominator
        for numerator in range(-numerator_bound, numerator_bound + 1):
            if math.gcd(abs(numerator), denominator) != 1:
                continue
            values.append(
                RationalValue(numerator=numerator, denominator=denominator)
            )
    return tuple(
        sorted(
            values,
            key=lambda value: Fraction(value.numerator, value.denominator),
        )
    )


def surd_coefficient_support(config: SamplerConfig) -> tuple[RationalValue, ...]:
    return _surd_coefficient_support(
        config.surd_coefficient_abs_max,
        config.surd_coefficient_denominator_max,
    )


def _is_square_free(value: int) -> bool:
    factor = 2
    while factor * factor <= value:
        if value % (factor * factor) == 0:
            return False
        factor += 1
    return True


@lru_cache(maxsize=None)
def _surd_radicand_support(lower: int, upper: int) -> tuple[int, ...]:
    return tuple(value for value in range(lower, upper + 1) if _is_square_free(value))


def surd_radicand_support(config: SamplerConfig) -> tuple[int, ...]:
    return _surd_radicand_support(
        config.surd_radicand_min, config.surd_radicand_max
    )


def sample_quadratic_surd_truth(
    config: SamplerConfig, rng: RandomSource
) -> QuadraticSurdTruth:
    coefficient_support = surd_coefficient_support(config)
    nonzero_support = tuple(
        value for value in coefficient_support if value.numerator != 0
    )
    return QuadraticSurdTruth(
        a=rng.choice(coefficient_support),
        b=rng.choice(nonzero_support),
        radicand=rng.choice(surd_radicand_support(config)),
    )


@lru_cache(maxsize=None)
def _restricted_coefficient_support(
    numerator_max: int, denominator_max: int
) -> tuple[RationalValue, ...]:
    values = []
    for denominator in range(1, denominator_max + 1):
        for numerator in range(-numerator_max, numerator_max + 1):
            if numerator == 0 or math.gcd(abs(numerator), denominator) != 1:
                continue
            values.append(
                RationalValue(numerator=numerator, denominator=denominator)
            )
    return tuple(
        sorted(
            values,
            key=lambda value: Fraction(value.numerator, value.denominator),
        )
    )


def restricted_coefficient_support(
    config: SamplerConfig,
) -> tuple[RationalValue, ...]:
    return _restricted_coefficient_support(
        config.q_numerator_max, config.q_denominator_max
    )


def _sample_constant_type(config: SamplerConfig, draw: float) -> str:
    return _sample_weighted_value(
        ("pi", "pi_squared", "log", "exp"),
        config.restricted_constant_weights,
        draw,
    )


def _sample_weighted_value(values, weights, draw: float):
    if not 0.0 <= draw < 1.0:
        raise ValueError("random draw must be in [0, 1)")
    target = Decimal(str(draw))
    cumulative = Decimal("0")
    for value, weight in zip(values, weights, strict=True):
        cumulative += Decimal(str(weight))
        if target < cumulative:
            return value
    raise RuntimeError("sampling weights did not cover the random draw")


def sample_restricted_constant_truth(
    config: SamplerConfig, rng: RandomSource
) -> RestrictedConstantTruth:
    constant_type = _sample_constant_type(config, rng.random())
    coefficient = rng.choice(restricted_coefficient_support(config))
    if constant_type in {"pi", "pi_squared"}:
        argument = None
    elif constant_type == "log":
        argument = RationalValue(
            numerator=rng.choice(config.log_arguments), denominator=1
        )
    else:
        argument = rng.choice(config.exp_exponents)
    return RestrictedConstantTruth(
        constant_type=constant_type,
        coefficient=coefficient,
        argument=argument,
    )


def sample_scalar_answer_type(
    config: SamplerConfig, rng: RandomSource
) -> AnswerType:
    return _sample_weighted_value(
        (
            AnswerType.INTEGER,
            AnswerType.NONINTEGER_RATIONAL,
            AnswerType.QUADRATIC_SURD,
            AnswerType.RESTRICTED_EXACT_CONSTANT,
        ),
        config.exact_scalar_weights,
        rng.random(),
    )


def sample_scalar_truth(answer_type: AnswerType, config: SamplerConfig, rng: RandomSource):
    factories = {
        AnswerType.INTEGER: sample_integer_truth,
        AnswerType.NONINTEGER_RATIONAL: sample_rational_truth,
        AnswerType.QUADRATIC_SURD: sample_quadratic_surd_truth,
        AnswerType.RESTRICTED_EXACT_CONSTANT: sample_restricted_constant_truth,
    }
    try:
        factory = factories[answer_type]
    except KeyError as error:
        raise ValueError(f"not a scalar answer type: {answer_type}") from error
    return factory(config, rng)


def sample_ordered_tuple_truth(
    config: SamplerConfig, rng: RandomSource
) -> OrderedTupleTruth:
    length = rng.choice((2, 3, 4))
    items = tuple(
        sample_scalar_truth(sample_scalar_answer_type(config, rng), config, rng)
        for _ in range(length)
    )
    return OrderedTupleTruth(items=items)


def sample_set_cardinality(config: SamplerConfig, rng: RandomSource) -> int:
    if rng.random() < config.set_empty_probability:
        return 0
    return rng.choice(config.set_nonempty_cardinalities)


def sample_interval_component_count(
    config: SamplerConfig, rng: RandomSource
) -> int:
    return rng.choice(config.interval_component_counts)


def sample_interval_finite_endpoint_type(
    config: SamplerConfig, rng: RandomSource
) -> AnswerType:
    return _sample_weighted_value(
        (
            AnswerType.INTEGER,
            AnswerType.NONINTEGER_RATIONAL,
            AnswerType.QUADRATIC_SURD,
        ),
        config.interval_finite_endpoint_type_weights,
        rng.random(),
    )


def sample_interval_finite_endpoint_truth(
    config: SamplerConfig, rng: RandomSource
):
    answer_type = sample_interval_finite_endpoint_type(config, rng)
    return sample_scalar_truth(answer_type, config, rng)


def sample_distinct_interval_finite_endpoint_truths(
    count: int, config: SamplerConfig, rng: RandomSource
) -> tuple:
    endpoints = []
    canonical_values = set()
    while len(endpoints) < count:
        endpoint = sample_interval_finite_endpoint_truth(config, rng)
        if endpoint.canonical in canonical_values:
            continue
        canonical_values.add(endpoint.canonical)
        endpoints.append(endpoint)
    return tuple(endpoints)


def _compare_exact_real_truths(left, right) -> int:
    difference = _scalar_expression(left) - _scalar_expression(right)
    if difference.is_negative:
        return -1
    if difference.is_positive:
        return 1
    if difference.is_zero:
        return 0
    raise ValueError("exact-real endpoint order could not be determined")


def sort_interval_finite_endpoint_truths(endpoints: Sequence) -> tuple:
    return tuple(sorted(endpoints, key=cmp_to_key(_compare_exact_real_truths)))


def sample_interval_union_truth(
    config: SamplerConfig, rng: RandomSource
) -> IntervalUnionTruth:
    component_count = sample_interval_component_count(config, rng)
    left_infinite, right_infinite = sample_interval_outer_infinities(config, rng)
    finite_count = 2 * component_count - left_infinite - right_infinite
    finite_values = iter(
        sort_interval_finite_endpoint_truths(
            sample_distinct_interval_finite_endpoint_truths(
                finite_count, config, rng
            )
        )
    )

    endpoints = []
    closed = []
    for slot in range(2 * component_count):
        if slot == 0 and left_infinite:
            endpoints.append(
                IntervalEndpoint(kind="negative_infinity", value=None)
            )
            closed.append(False)
        elif slot == 2 * component_count - 1 and right_infinite:
            endpoints.append(
                IntervalEndpoint(kind="positive_infinity", value=None)
            )
            closed.append(False)
        else:
            endpoints.append(IntervalEndpoint(kind="finite", value=next(finite_values)))
            closed.append(sample_interval_finite_endpoint_closed(config, rng))

    components = tuple(
        IntervalComponent(
            lower=endpoints[index],
            upper=endpoints[index + 1],
            lower_closed=closed[index],
            upper_closed=closed[index + 1],
        )
        for index in range(0, len(endpoints), 2)
    )
    return IntervalUnionTruth(components=components)


def sample_interval_outer_infinities(
    config: SamplerConfig, rng: RandomSource
) -> tuple[bool, bool]:
    return (
        rng.random() < config.interval_outer_infinity_probability,
        rng.random() < config.interval_outer_infinity_probability,
    )


def sample_interval_finite_endpoint_closed(
    config: SamplerConfig, rng: RandomSource
) -> bool:
    return rng.random() < config.interval_finite_endpoint_closed_probability


def _sample_shared_constant_template(config: SamplerConfig, rng: RandomSource):
    constant_type = _sample_constant_type(config, rng.random())
    if constant_type in {"pi", "pi_squared"}:
        argument = None
    elif constant_type == "log":
        argument = RationalValue(
            numerator=rng.choice(config.log_arguments), denominator=1
        )
    else:
        argument = rng.choice(config.exp_exponents)
    return constant_type, argument


def sample_finite_set_truth(
    config: SamplerConfig, rng: RandomSource
) -> FiniteSetTruth:
    cardinality = sample_set_cardinality(config, rng)
    if cardinality == 0:
        return FiniteSetTruth(common_domain=None, elements=())

    common_domain = sample_scalar_answer_type(config, rng)
    shared_radicand = None
    shared_constant_type = None
    shared_constant_argument = None
    if common_domain is AnswerType.QUADRATIC_SURD:
        shared_radicand = rng.choice(surd_radicand_support(config))
    elif common_domain is AnswerType.RESTRICTED_EXACT_CONSTANT:
        shared_constant_type, shared_constant_argument = (
            _sample_shared_constant_template(config, rng)
        )

    elements = []
    canonical_values = set()
    while len(elements) < cardinality:
        if common_domain is AnswerType.INTEGER:
            element = sample_integer_truth(config, rng)
        elif common_domain is AnswerType.NONINTEGER_RATIONAL:
            element = sample_rational_truth(config, rng)
        elif common_domain is AnswerType.QUADRATIC_SURD:
            coefficient_support = surd_coefficient_support(config)
            nonzero_support = tuple(
                value for value in coefficient_support if value.numerator != 0
            )
            element = QuadraticSurdTruth(
                a=rng.choice(coefficient_support),
                b=rng.choice(nonzero_support),
                radicand=shared_radicand,
            )
        else:
            element = RestrictedConstantTruth(
                constant_type=shared_constant_type,
                coefficient=rng.choice(restricted_coefficient_support(config)),
                argument=shared_constant_argument,
            )
        if element.canonical in canonical_values:
            continue
        canonical_values.add(element.canonical)
        elements.append(element)

    return FiniteSetTruth(common_domain=common_domain, elements=tuple(elements))


def sample_truth(answer_type: AnswerType, config: SamplerConfig, rng: RandomSource):
    factories = {
        AnswerType.INTEGER: sample_integer_truth,
        AnswerType.NONINTEGER_RATIONAL: sample_rational_truth,
        AnswerType.QUADRATIC_SURD: sample_quadratic_surd_truth,
        AnswerType.RESTRICTED_EXACT_CONSTANT: sample_restricted_constant_truth,
        AnswerType.ORDERED_TUPLE: sample_ordered_tuple_truth,
        AnswerType.FINITE_SET: sample_finite_set_truth,
        AnswerType.INTERVAL_UNION: sample_interval_union_truth,
    }
    return factories[answer_type](config, rng)
