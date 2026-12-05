from __future__ import annotations

from sympy import Interval, Rational, Union, exp, log, oo, pi, simplify, sqrt

from exogenous_truth.answer_parsing import (
    AnswerParseError,
    AnswerTypeMismatchError,
    MissingBoxError,
    MultipleBoxesError,
    NonFiniteAnswerError,
    extract_single_boxed,
    parse_typed_answer,
)
from exogenous_truth.models import (
    FiniteSetTruth,
    IntegerTruth,
    IntervalUnionTruth,
    OrderedTupleTruth,
    QuadraticSurdTruth,
    RationalTruth,
    RestrictedConstantTruth,
    VerificationCode,
    VerificationResult,
    _endpoint_expression,
)


def _truth_scalar_expression(truth):
    if isinstance(truth, IntegerTruth):
        return Rational(truth.value)
    if isinstance(truth, RationalTruth):
        return Rational(truth.value.numerator, truth.value.denominator)
    if isinstance(truth, QuadraticSurdTruth):
        return Rational(truth.a.numerator, truth.a.denominator) + Rational(
            truth.b.numerator, truth.b.denominator
        ) * sqrt(truth.radicand)
    coefficient = Rational(
        truth.coefficient.numerator, truth.coefficient.denominator
    )
    if truth.constant_type == "pi":
        base = pi
    elif truth.constant_type == "pi_squared":
        base = pi**2
    elif truth.constant_type == "log":
        base = log(Rational(truth.argument.numerator, truth.argument.denominator))
    else:
        base = exp(truth.argument)
    return coefficient * base


def _scalar_equal(candidate, truth) -> bool:
    difference = simplify(candidate - _truth_scalar_expression(truth))
    return difference == 0 or difference.is_zero is True


def _truth_interval_set(truth: IntervalUnionTruth):
    components = (
        Interval(
            _endpoint_expression(component.lower),
            _endpoint_expression(component.upper),
            left_open=not component.lower_closed,
            right_open=not component.upper_closed,
        )
        for component in truth.components
    )
    return Union(*components)


def _typed_equal(candidate, truth) -> bool:
    if isinstance(truth, OrderedTupleTruth):
        return len(candidate) == len(truth.items) and all(
            _scalar_equal(value, item)
            for value, item in zip(candidate, truth.items, strict=True)
        )
    if isinstance(truth, FiniteSetTruth):
        expected = frozenset(_truth_scalar_expression(item) for item in truth.elements)
        return candidate == expected
    if isinstance(truth, IntervalUnionTruth):
        return candidate == _truth_interval_set(truth)
    return _scalar_equal(candidate, truth)


def verify_answer(raw_solver_output: str, truth) -> VerificationResult:
    try:
        boxed = extract_single_boxed(raw_solver_output)
        candidate = parse_typed_answer(boxed, truth)
        equivalent = _typed_equal(candidate, truth)
    except MissingBoxError as error:
        return VerificationResult(code=VerificationCode.FORMAT_MISSING_BOX, detail=str(error))
    except MultipleBoxesError as error:
        return VerificationResult(code=VerificationCode.FORMAT_MULTIPLE_BOXES, detail=str(error))
    except NonFiniteAnswerError as error:
        return VerificationResult(code=VerificationCode.NON_FINITE, detail=str(error))
    except AnswerTypeMismatchError as error:
        return VerificationResult(code=VerificationCode.TYPE_MISMATCH, detail=str(error))
    except AnswerParseError as error:
        return VerificationResult(code=VerificationCode.PARSE_ERROR, detail=str(error))
    except Exception as error:
        return VerificationResult(code=VerificationCode.PARSE_ERROR, detail=str(error))
    if equivalent:
        return VerificationResult(code=VerificationCode.VALID)
    return VerificationResult(code=VerificationCode.NOT_EQUIVALENT)
