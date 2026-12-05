import pytest

from exogenous_truth.answer_parsing import (
    MissingBoxError,
    MultipleBoxesError,
    extract_single_boxed,
)
from exogenous_truth.equivalence import verify_answer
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
    VerificationCode,
)


def rational(numerator, denominator=1):
    return RationalValue(numerator=numerator, denominator=denominator)


def test_single_box_extraction_is_strict_and_brace_aware():
    assert extract_single_boxed(r"work \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    with pytest.raises(MissingBoxError):
        extract_single_boxed("answer 1/2")
    with pytest.raises(MultipleBoxesError):
        extract_single_boxed(r"\boxed{1} then \boxed{2}")


def test_integer_accepts_exactly_equivalent_rational_and_decimal_forms():
    truth = IntegerTruth(value=2)

    for candidate in ("2", "2/1", "2.0"):
        assert verify_answer(rf"result \boxed{{{candidate}}}", truth).code is VerificationCode.VALID


def test_rational_accepts_plain_decimal_and_simple_latex_forms():
    truth = RationalTruth(value=rational(1, 2))

    for candidate in ("2/4", "0.5", r"\frac{1}{2}"):
        assert verify_answer(rf"result \boxed{{{candidate}}}", truth).valid


def test_surd_and_restricted_constant_use_exact_symbolic_equivalence():
    surd = QuadraticSurdTruth(a=rational(1), b=rational(1), radicand=2)
    constant = RestrictedConstantTruth(
        constant_type="pi", coefficient=rational(1, 2), argument=None
    )

    assert verify_answer(r"\boxed{(2+\sqrt{8})/2}", surd).valid
    assert verify_answer(r"\boxed{\pi/2}", constant).valid
    assert verify_answer(r"\boxed{2.414}", surd).code is VerificationCode.NOT_EQUIVALENT


def test_scalar_rejects_nonfinite_free_symbol_and_structural_value():
    truth = IntegerTruth(value=2)

    assert verify_answer(r"\boxed{inf}", truth).code is VerificationCode.NON_FINITE
    assert verify_answer(r"\boxed{x+2}", truth).code is VerificationCode.PARSE_ERROR
    assert verify_answer(r"\boxed{{2}}", truth).code is VerificationCode.TYPE_MISMATCH


def test_tuple_is_ordered_and_parses_each_heterogeneous_position():
    truth = OrderedTupleTruth(
        items=(
            IntegerTruth(value=3),
            RestrictedConstantTruth(
                constant_type="pi", coefficient=rational(1, 2), argument=None
            ),
        )
    )

    assert verify_answer(r"\boxed{(3,\pi/2)}", truth).valid
    assert verify_answer(r"\boxed{(\pi/2,3)}", truth).code is VerificationCode.NOT_EQUIVALENT


def test_set_is_unordered_and_duplicate_candidates_normalize():
    truth = FiniteSetTruth(
        common_domain=AnswerType.INTEGER,
        elements=(IntegerTruth(value=-1), IntegerTruth(value=1)),
    )

    assert verify_answer(r"\boxed{\{1,-1,1\}}", truth).valid
    assert verify_answer(r"\boxed{3}", truth).code is VerificationCode.TYPE_MISMATCH


def interval_truth():
    return IntervalUnionTruth(
        components=(
            IntervalComponent(
                lower=IntervalEndpoint(kind="negative_infinity", value=None),
                upper=IntervalEndpoint(kind="finite", value=IntegerTruth(value=-1)),
                lower_closed=False,
                upper_closed=True,
            ),
            IntervalComponent(
                lower=IntervalEndpoint(kind="finite", value=IntegerTruth(value=2)),
                upper=IntervalEndpoint(kind="positive_infinity", value=None),
                lower_closed=False,
                upper_closed=False,
            ),
        )
    )


def test_interval_union_accepts_reordered_latex_union_and_checks_openness():
    truth = interval_truth()

    assert verify_answer(
        r"\boxed{(2,\infty) \cup (-\infty,-1]}", truth
    ).valid
    assert verify_answer(
        r"\boxed{(2,inf) U (-inf,-1)}", truth
    ).code is VerificationCode.NOT_EQUIVALENT


def test_interval_rejects_closed_infinity_before_symbolic_normalization():
    assert verify_answer(
        r"\boxed{[-inf,-1] U (2,inf)}", interval_truth()
    ).code is VerificationCode.PARSE_ERROR


def test_verifier_returns_structured_box_format_failures():
    truth = IntegerTruth(value=1)

    assert verify_answer("one", truth).code is VerificationCode.FORMAT_MISSING_BOX
    assert verify_answer(
        r"\boxed{1}\boxed{1}", truth
    ).code is VerificationCode.FORMAT_MULTIPLE_BOXES
