from exogenous_truth.compatibility import (
    algebra_restricted_constant_compatible,
    arithmetic_prealgebra_set_compatible,
    arithmetic_prealgebra_restricted_constant_compatible,
    arithmetic_prealgebra_tuple_compatible,
    compatible_domains,
    compatible_root_tasks,
    coordinate_geometry_restricted_constant_compatible,
    counting_probability_set_compatible,
    counting_probability_tuple_compatible,
    number_theory_rational_compatible,
    number_theory_tuple_compatible,
    truth_invariants,
)
from exogenous_truth.models import (
    AnswerType,
    CoreDomain,
    FiniteSetTruth,
    IntegerTruth,
    OrderedTupleTruth,
    QuadraticSurdTruth,
    RationalTruth,
    RationalValue,
    RestrictedConstantTruth,
    RootTask,
)


def test_arithmetic_prealgebra_constant_accepts_only_pi_grammars():
    coefficient = RationalValue(numerator=1, denominator=1)
    truths = {
        "pi": RestrictedConstantTruth(
            constant_type="pi", coefficient=coefficient, argument=None
        ),
        "pi_squared": RestrictedConstantTruth(
            constant_type="pi_squared", coefficient=coefficient, argument=None
        ),
        "log": RestrictedConstantTruth(
            constant_type="log",
            coefficient=coefficient,
            argument=RationalValue(numerator=2, denominator=1),
        ),
        "exp": RestrictedConstantTruth(
            constant_type="exp", coefficient=coefficient, argument=1
        ),
    }

    assert {
        name: arithmetic_prealgebra_restricted_constant_compatible(truth)
        for name, truth in truths.items()
    } == {
        "pi": True,
        "pi_squared": True,
        "log": False,
        "exp": False,
    }


def test_arithmetic_prealgebra_tuple_accepts_only_two_integer_or_rational_items():
    integer = IntegerTruth(value=2)
    rational = RationalTruth(
        value=RationalValue(numerator=1, denominator=3)
    )
    surd = QuadraticSurdTruth(
        a=RationalValue(numerator=0, denominator=1),
        b=RationalValue(numerator=1, denominator=1),
        radicand=2,
    )

    assert arithmetic_prealgebra_tuple_compatible(
        OrderedTupleTruth(items=(integer, rational))
    )
    assert not arithmetic_prealgebra_tuple_compatible(
        OrderedTupleTruth(items=(integer, rational, integer))
    )
    assert not arithmetic_prealgebra_tuple_compatible(
        OrderedTupleTruth(items=(integer, surd))
    )


def test_arithmetic_prealgebra_set_accepts_empty_integer_or_rational_sets():
    integer = IntegerTruth(value=2)
    rational = RationalTruth(
        value=RationalValue(numerator=1, denominator=3)
    )
    surd = QuadraticSurdTruth(
        a=RationalValue(numerator=0, denominator=1),
        b=RationalValue(numerator=1, denominator=1),
        radicand=2,
    )

    truths = (
        FiniteSetTruth(common_domain=None, elements=()),
        FiniteSetTruth(
            common_domain=AnswerType.INTEGER, elements=(integer,)
        ),
        FiniteSetTruth(
            common_domain=AnswerType.NONINTEGER_RATIONAL,
            elements=(rational,),
        ),
        FiniteSetTruth(
            common_domain=AnswerType.QUADRATIC_SURD, elements=(surd,)
        ),
    )

    assert [arithmetic_prealgebra_set_compatible(truth) for truth in truths] == [
        True,
        True,
        True,
        False,
    ]


def test_algebra_accepts_every_restricted_constant_grammar_at_truth_level():
    coefficient = RationalValue(numerator=1, denominator=1)
    truths = (
        RestrictedConstantTruth(
            constant_type="pi", coefficient=coefficient, argument=None
        ),
        RestrictedConstantTruth(
            constant_type="pi_squared", coefficient=coefficient, argument=None
        ),
        RestrictedConstantTruth(
            constant_type="log",
            coefficient=coefficient,
            argument=RationalValue(numerator=2, denominator=1),
        ),
        RestrictedConstantTruth(
            constant_type="exp", coefficient=coefficient, argument=1
        ),
    )

    assert all(algebra_restricted_constant_compatible(truth) for truth in truths)


def test_number_theory_accepts_entire_noninteger_rational_support():
    truths = (
        RationalTruth(
            value=RationalValue(numerator=1, denominator=2)
        ),
        RationalTruth(
            value=RationalValue(numerator=-999, denominator=50)
        ),
    )

    assert all(number_theory_rational_compatible(truth) for truth in truths)


def test_number_theory_tuple_requires_all_integer_items():
    integer = IntegerTruth(value=2)
    rational = RationalTruth(
        value=RationalValue(numerator=1, denominator=3)
    )

    assert number_theory_tuple_compatible(
        OrderedTupleTruth(items=(integer, integer, integer, integer))
    )
    assert not number_theory_tuple_compatible(
        OrderedTupleTruth(items=(integer, rational))
    )


def test_counting_probability_tuple_requires_two_integer_or_unit_rational_items():
    integer = IntegerTruth(value=2)
    half = RationalTruth(value=RationalValue(numerator=1, denominator=2))
    negative = RationalTruth(value=RationalValue(numerator=-1, denominator=2))

    assert counting_probability_tuple_compatible(
        OrderedTupleTruth(items=(integer, half))
    )
    assert not counting_probability_tuple_compatible(
        OrderedTupleTruth(items=(integer, negative))
    )
    assert not counting_probability_tuple_compatible(
        OrderedTupleTruth(items=(integer, half, integer))
    )


def test_counting_probability_set_accepts_empty_or_integer_only():
    empty = FiniteSetTruth(common_domain=None, elements=())
    integers = FiniteSetTruth(
        common_domain=AnswerType.INTEGER,
        elements=(IntegerTruth(value=1), IntegerTruth(value=2)),
    )
    rationals = FiniteSetTruth(
        common_domain=AnswerType.NONINTEGER_RATIONAL,
        elements=(
            RationalTruth(value=RationalValue(numerator=1, denominator=2)),
        ),
    )

    assert counting_probability_set_compatible(empty)
    assert counting_probability_set_compatible(integers)
    assert not counting_probability_set_compatible(rationals)


def test_coordinate_geometry_constant_accepts_only_pi_grammars():
    coefficient = RationalValue(numerator=1, denominator=1)
    pi_truth = RestrictedConstantTruth(
        constant_type="pi", coefficient=coefficient, argument=None
    )
    log_truth = RestrictedConstantTruth(
        constant_type="log",
        coefficient=coefficient,
        argument=RationalValue(numerator=2, denominator=1),
    )

    assert coordinate_geometry_restricted_constant_compatible(pi_truth)
    assert not coordinate_geometry_restricted_constant_compatible(log_truth)


def test_truth_invariants_are_minimal_deterministic_json_values():
    tuple_truth = OrderedTupleTruth(
        items=(
            IntegerTruth(value=-2),
            RationalTruth(value=RationalValue(numerator=1, denominator=2)),
        )
    )

    assert truth_invariants(IntegerTruth(value=0)) == {
        "answer_type": "integer",
        "sign": "zero",
    }
    assert truth_invariants(tuple_truth) == {
        "answer_type": "ordered_tuple",
        "length": 2,
        "item_types": ["integer", "noninteger_rational"],
    }


def test_probability_accepts_only_unit_interval_rational_truth():
    half = RationalTruth(value=RationalValue(numerator=1, denominator=2))
    negative = RationalTruth(value=RationalValue(numerator=-1, denominator=2))
    above_one = RationalTruth(value=RationalValue(numerator=3, denominator=2))

    assert CoreDomain.COUNTING_PROBABILITY in compatible_domains(half)
    assert CoreDomain.COUNTING_PROBABILITY not in compatible_domains(negative)
    assert CoreDomain.COUNTING_PROBABILITY not in compatible_domains(above_one)


def test_number_theory_rejects_surd_constant_and_interval_truth():
    surd = QuadraticSurdTruth(
        a=RationalValue(numerator=0, denominator=1),
        b=RationalValue(numerator=1, denominator=1),
        radicand=2,
    )
    constant = RestrictedConstantTruth(
        constant_type="pi",
        coefficient=RationalValue(numerator=1, denominator=1),
        argument=None,
    )

    assert CoreDomain.NUMBER_THEORY not in compatible_domains(surd)
    assert CoreDomain.NUMBER_THEORY not in compatible_domains(constant)


def test_coordinate_geometry_accepts_tuple_and_finite_set():
    tuple_truth = OrderedTupleTruth(
        items=(IntegerTruth(value=1), IntegerTruth(value=2))
    )
    set_truth = FiniteSetTruth(
        common_domain=AnswerType.INTEGER,
        elements=(IntegerTruth(value=1),),
    )

    assert CoreDomain.COORDINATE_GEOMETRY in compatible_domains(tuple_truth)
    assert CoreDomain.COORDINATE_GEOMETRY in compatible_domains(set_truth)


def test_count_root_requires_integer_truth_and_optimize_obeys_shape_rules():
    integer = IntegerTruth(value=2)
    rational = RationalTruth(value=RationalValue(numerator=1, denominator=2))
    pair = OrderedTupleTruth(items=(integer, integer))
    triple = OrderedTupleTruth(items=(integer, integer, integer))

    assert RootTask.COUNT in compatible_root_tasks(CoreDomain.ALGEBRA, integer)
    assert RootTask.COUNT not in compatible_root_tasks(CoreDomain.ALGEBRA, rational)
    assert RootTask.OPTIMIZE in compatible_root_tasks(CoreDomain.NUMBER_THEORY, pair)
    assert RootTask.OPTIMIZE not in compatible_root_tasks(
        CoreDomain.NUMBER_THEORY, triple
    )


def test_every_returned_domain_and_root_task_respects_static_matrices():
    truths = (
        IntegerTruth(value=2),
        RationalTruth(value=RationalValue(numerator=1, denominator=2)),
        OrderedTupleTruth(items=(IntegerTruth(value=1), IntegerTruth(value=2))),
        FiniteSetTruth(common_domain=None, elements=()),
    )
    domain_answer_matrix = {
        CoreDomain.ARITHMETIC_PREALGEBRA: {
            AnswerType.INTEGER,
            AnswerType.NONINTEGER_RATIONAL,
            AnswerType.QUADRATIC_SURD,
            AnswerType.RESTRICTED_EXACT_CONSTANT,
            AnswerType.ORDERED_TUPLE,
            AnswerType.FINITE_SET,
        },
        CoreDomain.ALGEBRA: set(AnswerType),
        CoreDomain.NUMBER_THEORY: {
            AnswerType.INTEGER,
            AnswerType.NONINTEGER_RATIONAL,
            AnswerType.ORDERED_TUPLE,
            AnswerType.FINITE_SET,
        },
        CoreDomain.COUNTING_PROBABILITY: {
            AnswerType.INTEGER,
            AnswerType.NONINTEGER_RATIONAL,
            AnswerType.ORDERED_TUPLE,
            AnswerType.FINITE_SET,
        },
        CoreDomain.COORDINATE_GEOMETRY: {
            AnswerType.INTEGER,
            AnswerType.NONINTEGER_RATIONAL,
            AnswerType.QUADRATIC_SURD,
            AnswerType.RESTRICTED_EXACT_CONSTANT,
            AnswerType.ORDERED_TUPLE,
            AnswerType.FINITE_SET,
        },
        CoreDomain.PRECALCULUS: set(AnswerType),
    }

    for truth in truths:
        for domain in compatible_domains(truth):
            assert truth.answer_type in domain_answer_matrix[domain]
            assert compatible_root_tasks(domain, truth)
