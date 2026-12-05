from fractions import Fraction

from exogenous_truth.config import SamplerConfig
from exogenous_truth.models import (
    AnswerType,
    FiniteSetTruth,
    IntegerTruth,
    IntervalUnionTruth,
    OrderedTupleTruth,
    QuadraticSurdTruth,
    RationalTruth,
    RationalValue,
    RestrictedConstantTruth,
)
from exogenous_truth.truth_sampling import (
    rational_support,
    restricted_coefficient_support,
    sample_distinct_interval_finite_endpoint_truths,
    sample_integer_truth,
    sample_interval_component_count,
    sample_interval_finite_endpoint_closed,
    sample_interval_finite_endpoint_truth,
    sample_interval_finite_endpoint_type,
    sample_interval_outer_infinities,
    sample_interval_union_truth,
    sample_finite_set_truth,
    sample_ordered_tuple_truth,
    sample_quadratic_surd_truth,
    sample_rational_truth,
    sample_restricted_constant_truth,
    sample_scalar_answer_type,
    sample_set_cardinality,
    sample_truth,
    sort_interval_finite_endpoint_truths,
    surd_coefficient_support,
    surd_radicand_support,
)


class RecordingRng:
    def __init__(self, *, random_values=(), choices=(), integers=()):
        self.random_values = iter(random_values)
        self.choices = iter(choices)
        self.integers = iter(integers)
        self.choice_populations = []

    def random(self):
        return next(self.random_values)

    def choice(self, population):
        population = tuple(population)
        self.choice_populations.append(population)
        selected = next(self.choices)
        if callable(selected):
            return selected(population)
        return selected

    def randint(self, lower, upper):
        selected = next(self.integers)
        assert lower <= selected <= upper
        return selected


def test_sample_truth_dispatches_all_seven_core_answer_types():
    class StubRng:
        def random(self):
            return 0.0

        def choice(self, population):
            return tuple(population)[0]

        def randint(self, lower, upper):
            return lower

    config = SamplerConfig()
    rng = StubRng()

    assert {
        answer_type: sample_truth(answer_type, config, rng).answer_type
        for answer_type in AnswerType
    } == {answer_type: answer_type for answer_type in AnswerType}

def test_integer_uses_explicit_two_percent_zero_branch():
    zero = sample_integer_truth(
        SamplerConfig(), RecordingRng(random_values=(0.019,))
    )
    nonzero = sample_integer_truth(
        SamplerConfig(),
        RecordingRng(random_values=(0.02,), choices=(-1,), integers=(999,)),
    )

    assert zero == IntegerTruth(value=0)
    assert nonzero == IntegerTruth(value=-999)


def test_rational_support_is_the_distinct_mathematical_truth_set():
    config = SamplerConfig(
        rational_denominator_min=2,
        rational_denominator_max=2,
        rational_abs_max=2,
    )

    support = rational_support(config)

    assert [value.canonical for value in support] == ["-3/2", "-1/2", "1/2", "3/2"]


def test_rational_sampler_makes_every_distinct_truth_one_choice_candidate():
    config = SamplerConfig(
        rational_denominator_min=2,
        rational_denominator_max=2,
        rational_abs_max=2,
    )
    rng = RecordingRng(choices=(lambda population: population[2],))

    truth = sample_rational_truth(config, rng)

    assert isinstance(truth, RationalTruth)
    assert truth.canonical == "1/2"
    assert [value.canonical for value in rng.choice_populations[0]] == [
        "-3/2",
        "-1/2",
        "1/2",
        "3/2",
    ]


def test_default_rational_support_obeys_confirmed_boundaries():
    support = rational_support(SamplerConfig())
    fractions = [Fraction(value.numerator, value.denominator) for value in support]

    assert len(fractions) == len(set(fractions))
    assert fractions == sorted(fractions)
    assert all(value != 0 and value.denominator != 1 for value in fractions)
    assert all(2 <= value.denominator <= 50 for value in fractions)
    assert all(abs(value) <= 20 for value in fractions)
    assert {value > 0 for value in fractions} == {False, True}
    assert sum(value > 0 for value in fractions) == sum(value < 0 for value in fractions)


def test_restricted_coefficient_support_is_uniform_candidate_set():
    support = restricted_coefficient_support(SamplerConfig())
    fractions = [Fraction(value.numerator, value.denominator) for value in support]

    assert len(fractions) == len(set(fractions))
    assert fractions == sorted(fractions)
    assert all(value != 0 for value in fractions)
    assert all(1 <= abs(value.numerator) <= 10 for value in fractions)
    assert all(1 <= value.denominator <= 10 for value in fractions)
    assert sum(value > 0 for value in fractions) == sum(value < 0 for value in fractions)


def test_restricted_constant_uses_confirmed_grammar_weights_and_arguments():
    config = SamplerConfig()
    cases = [
        (0.00, "pi", None),
        (0.50, "pi_squared", None),
        (0.70, "log", Fraction(13, 1)),
        (0.90, "exp", 5),
    ]

    for draw, expected_type, expected_argument in cases:
        rng = RecordingRng(
            random_values=(draw,),
            choices=(lambda population: population[-1], lambda population: population[-1]),
        )
        truth = sample_restricted_constant_truth(config, rng)

        assert isinstance(truth, RestrictedConstantTruth)
        assert truth.constant_type == expected_type
        if truth.constant_type == "log":
            assert Fraction(
                truth.argument.numerator, truth.argument.denominator
            ) == expected_argument
        else:
            assert truth.argument == expected_argument


def test_restricted_constant_choice_populations_match_confirmed_supports():
    config = SamplerConfig()
    log_rng = RecordingRng(
        random_values=(0.70,),
        choices=(lambda population: population[0], lambda population: population[0]),
    )
    exp_rng = RecordingRng(
        random_values=(0.90,),
        choices=(lambda population: population[0], lambda population: population[0]),
    )

    sample_restricted_constant_truth(config, log_rng)
    sample_restricted_constant_truth(config, exp_rng)

    assert log_rng.choice_populations[1] == (2, 3, 5, 7, 11, 13)
    assert exp_rng.choice_populations[1] == (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5)


def test_surd_coefficient_support_contains_each_distinct_truth_once():
    config = SamplerConfig(
        surd_coefficient_abs_max=1,
        surd_coefficient_denominator_max=2,
    )

    support = surd_coefficient_support(config)

    assert [value.canonical for value in support] == ["-1", "-1/2", "0", "1/2", "1"]


def test_surd_radicand_support_is_every_square_free_integer_2_to_30():
    assert surd_radicand_support(SamplerConfig()) == (
        2,
        3,
        5,
        6,
        7,
        10,
        11,
        13,
        14,
        15,
        17,
        19,
        21,
        22,
        23,
        26,
        29,
        30,
    )


def test_surd_sampler_uses_full_a_nonzero_b_and_squarefree_d_candidates():
    config = SamplerConfig(
        surd_coefficient_abs_max=1,
        surd_coefficient_denominator_max=2,
        surd_radicand_min=2,
        surd_radicand_max=7,
    )
    rng = RecordingRng(
        choices=(
            lambda population: population[2],
            lambda population: population[0],
            lambda population: population[-1],
        )
    )

    truth = sample_quadratic_surd_truth(config, rng)

    assert truth == QuadraticSurdTruth(
        a=RationalValue(numerator=0, denominator=1),
        b=RationalValue(numerator=-1, denominator=1),
        radicand=7,
    )
    assert [value.canonical for value in rng.choice_populations[0]] == [
        "-1",
        "-1/2",
        "0",
        "1/2",
        "1",
    ]
    assert [value.canonical for value in rng.choice_populations[1]] == [
        "-1",
        "-1/2",
        "1/2",
        "1",
    ]
    assert rng.choice_populations[2] == (2, 3, 5, 6, 7)


def test_scalar_subtype_selector_uses_confirmed_35_35_20_10_boundaries():
    cases = [
        (0.00, AnswerType.INTEGER),
        (0.35, AnswerType.NONINTEGER_RATIONAL),
        (0.70, AnswerType.QUADRATIC_SURD),
        (0.90, AnswerType.RESTRICTED_EXACT_CONSTANT),
    ]

    for draw, expected in cases:
        assert sample_scalar_answer_type(
            SamplerConfig(), RecordingRng(random_values=(draw,))
        ) is expected


def test_tuple_length_is_uniform_choice_and_positions_sample_independently():
    config = SamplerConfig(
        rational_denominator_min=2,
        rational_denominator_max=2,
        rational_abs_max=1,
    )
    rng = RecordingRng(
        random_values=(0.00, 0.00, 0.35),
        choices=(2, lambda population: population[-1]),
    )

    truth = sample_ordered_tuple_truth(config, rng)

    assert truth == OrderedTupleTruth(
        items=(
            IntegerTruth(value=0),
            RationalTruth(value=RationalValue(numerator=1, denominator=2)),
        )
    )
    assert rng.choice_populations[0] == (2, 3, 4)


def test_tuple_does_not_condition_on_heterogeneity():
    rng = RecordingRng(
        random_values=(0.00, 0.00, 0.00, 0.00),
        choices=(2,),
    )

    truth = sample_ordered_tuple_truth(SamplerConfig(), rng)

    assert truth == OrderedTupleTruth(
        items=(IntegerTruth(value=0), IntegerTruth(value=0))
    )


def test_set_has_five_percent_empty_then_uniform_nonempty_cardinality():
    empty_rng = RecordingRng(random_values=(0.049,))
    nonempty_rng = RecordingRng(random_values=(0.05,), choices=(4,))

    assert sample_set_cardinality(SamplerConfig(), empty_rng) == 0
    assert sample_set_cardinality(SamplerConfig(), nonempty_rng) == 4
    assert empty_rng.choice_populations == []
    assert nonempty_rng.choice_populations == [(1, 2, 3, 4)]


def test_interval_component_count_is_uniform_choice_between_one_and_two():
    rng = RecordingRng(choices=(2,))

    assert sample_interval_component_count(SamplerConfig(), rng) == 2
    assert rng.choice_populations == [(1, 2)]


def test_interval_finite_endpoint_type_uses_confirmed_7_7_4_weights():
    cases = [
        (0.00, AnswerType.INTEGER),
        (7 / 18, AnswerType.NONINTEGER_RATIONAL),
        (14 / 18, AnswerType.QUADRATIC_SURD),
    ]

    for draw, expected in cases:
        assert sample_interval_finite_endpoint_type(
            SamplerConfig(), RecordingRng(random_values=(draw,))
        ) is expected


def test_interval_outer_infinities_use_independent_twenty_percent_draws():
    left_only = sample_interval_outer_infinities(
        SamplerConfig(), RecordingRng(random_values=(0.199, 0.20))
    )
    right_only = sample_interval_outer_infinities(
        SamplerConfig(), RecordingRng(random_values=(0.20, 0.199))
    )

    assert left_only == (True, False)
    assert right_only == (False, True)


def test_interval_finite_endpoint_is_closed_on_half_of_draw_range():
    closed = sample_interval_finite_endpoint_closed(
        SamplerConfig(), RecordingRng(random_values=(0.499,))
    )
    opened = sample_interval_finite_endpoint_closed(
        SamplerConfig(), RecordingRng(random_values=(0.50,))
    )

    assert closed is True
    assert opened is False


def test_interval_finite_endpoint_reuses_confirmed_scalar_factory():
    integer = sample_interval_finite_endpoint_truth(
        SamplerConfig(), RecordingRng(random_values=(0.00, 0.019))
    )
    rational = sample_interval_finite_endpoint_truth(
        SamplerConfig(
            rational_denominator_min=2,
            rational_denominator_max=2,
            rational_abs_max=1,
        ),
        RecordingRng(
            random_values=(0.40,), choices=(lambda population: population[-1],)
        ),
    )

    assert integer == IntegerTruth(value=0)
    assert rational == RationalTruth(
        value=RationalValue(numerator=1, denominator=2)
    )


def test_interval_finite_endpoint_batch_resamples_only_duplicate_values():
    rng = RecordingRng(
        random_values=(0.00, 0.00, 0.00, 0.00, 0.00, 0.50),
        choices=(1,),
        integers=(1,),
    )

    endpoints = sample_distinct_interval_finite_endpoint_truths(
        2, SamplerConfig(), rng
    )

    assert endpoints == (IntegerTruth(value=0), IntegerTruth(value=1))


def test_interval_finite_endpoints_sort_by_exact_mathematical_value():
    endpoints = (
        IntegerTruth(value=2),
        RationalTruth(value=RationalValue(numerator=3, denominator=2)),
        QuadraticSurdTruth(
            a=RationalValue(numerator=0, denominator=1),
            b=RationalValue(numerator=1, denominator=1),
            radicand=2,
        ),
        IntegerTruth(value=-1),
    )

    ordered = sort_interval_finite_endpoint_truths(endpoints)

    assert [endpoint.canonical for endpoint in ordered] == [
        "-1",
        "sqrt(2)",
        "3/2",
        "2",
    ]


def test_interval_factory_preserves_sampled_component_count_without_merging():
    rng = RecordingRng(
        random_values=(
            0.10,
            0.20,
            0.00,
            0.50,
            0.00,
            0.50,
            0.00,
            0.50,
            0.499,
            0.50,
            0.499,
        ),
        choices=(2, 1, -1, 1),
        integers=(8, 2, 5),
    )

    truth = sample_interval_union_truth(SamplerConfig(), rng)

    assert isinstance(truth, IntervalUnionTruth)
    assert len(truth.components) == 2
    assert truth.canonical == "(-inf,-2] U (5,8]"


def test_empty_set_consumes_no_common_domain_draw():
    rng = RecordingRng(random_values=(0.00,))

    truth = sample_finite_set_truth(SamplerConfig(), rng)

    assert truth == FiniteSetTruth(common_domain=None, elements=())
    assert rng.choice_populations == []


def test_integer_set_resamples_only_duplicate_element():
    rng = RecordingRng(
        random_values=(0.05, 0.00, 0.00, 0.00, 0.50),
        choices=(2, 1),
        integers=(1,),
    )

    truth = sample_finite_set_truth(SamplerConfig(), rng)

    assert truth == FiniteSetTruth(
        common_domain=AnswerType.INTEGER,
        elements=(IntegerTruth(value=0), IntegerTruth(value=1)),
    )


def test_rational_set_keeps_every_element_in_rational_subtype():
    config = SamplerConfig(
        rational_denominator_min=2,
        rational_denominator_max=2,
        rational_abs_max=1,
    )
    rng = RecordingRng(
        random_values=(0.05, 0.35),
        choices=(1, lambda population: population[-1]),
    )

    truth = sample_finite_set_truth(config, rng)

    assert truth == FiniteSetTruth(
        common_domain=AnswerType.NONINTEGER_RATIONAL,
        elements=(RationalTruth(value=RationalValue(numerator=1, denominator=2)),),
    )


def test_surd_set_shares_one_radicand_and_resamples_only_coefficients():
    config = SamplerConfig(
        surd_coefficient_abs_max=1,
        surd_coefficient_denominator_max=1,
        surd_radicand_min=2,
        surd_radicand_max=7,
    )
    rng = RecordingRng(
        random_values=(0.05, 0.70),
        choices=(
            2,
            2,
            lambda population: population[1],
            lambda population: population[0],
            lambda population: population[-1],
            lambda population: population[-1],
        ),
    )

    truth = sample_finite_set_truth(config, rng)

    assert truth.common_domain is AnswerType.QUADRATIC_SURD
    assert {element.radicand for element in truth.elements} == {2}
    assert {element.canonical for element in truth.elements} == {"-sqrt(2)", "1+sqrt(2)"}
    assert rng.choice_populations[1] == (2, 3, 5, 6, 7)


def test_constant_set_shares_grammar_and_argument_but_varies_q():
    rng = RecordingRng(
        random_values=(0.05, 0.90, 0.70),
        choices=(
            2,
            13,
            lambda population: population[0],
            lambda population: population[-1],
        ),
    )

    truth = sample_finite_set_truth(SamplerConfig(), rng)

    assert truth.common_domain is AnswerType.RESTRICTED_EXACT_CONSTANT
    assert {element.constant_type for element in truth.elements} == {"log"}
    assert {element.argument.canonical for element in truth.elements} == {"13"}
    assert len({element.coefficient.canonical for element in truth.elements}) == 2
