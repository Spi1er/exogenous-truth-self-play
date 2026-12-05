import json

import pytest
from pydantic import ValidationError

from exogenous_truth.models import (
    AnswerClass,
    AnswerType,
    CoreDomain,
    DomainControl,
    FiniteSetTruth,
    IntegerTruth,
    IntervalComponent,
    IntervalEndpoint,
    IntervalUnionTruth,
    OrderedTupleTruth,
    ProblemContract,
    QuadraticSurdTruth,
    RationalTruth,
    RationalValue,
    RestrictedConstantTruth,
    RootTask,
    TaskFamilyControl,
)


def rational(numerator: int, denominator: int = 1) -> RationalValue:
    return RationalValue(numerator=numerator, denominator=denominator)


def integer_contract(**overrides) -> ProblemContract:
    values = {
        "contract_id": "contract-7",
        "seed": 7,
        "answer_class": AnswerClass.EXACT_SCALAR,
        "answer_type": AnswerType.INTEGER,
        "ground_truth": IntegerTruth(value=2),
        "truth_invariants": {"sign": "positive"},
        "domain": CoreDomain.ALGEBRA,
        "task_family": None,
        "domain_control": DomainControl.SAMPLED,
        "task_family_control": TaskFamilyControl.DERIVED,
        "compatible_domains": (CoreDomain.ALGEBRA, CoreDomain.PRECALCULUS),
        "compatible_task_families": (RootTask.EVALUATE, RootTask.SOLVE),
        "verifier_id": "typed-exact-v1",
        "sampler_metadata": {"integer_branch": "nonzero"},
    }
    values.update(overrides)
    return ProblemContract(**values)


def test_leaf_type_implies_correct_answer_class():
    scalar = IntegerTruth(value=2)
    structure = OrderedTupleTruth(
        items=(IntegerTruth(value=2), RationalTruth(value=rational(1, 2)))
    )

    assert scalar.answer_class is AnswerClass.EXACT_SCALAR
    assert structure.answer_class is AnswerClass.EXACT_STRUCTURE


def test_noninteger_rational_rejects_denominator_one():
    with pytest.raises(ValidationError, match="non-integer"):
        RationalTruth(value=rational(2, 1))


def test_rational_value_requires_reduced_positive_denominator():
    with pytest.raises(ValidationError, match="positive"):
        rational(1, -2)
    with pytest.raises(ValidationError, match="reduced"):
        rational(2, 4)


def test_surd_rejects_zero_b_or_nonsquarefree_radicand():
    with pytest.raises(ValidationError, match="nonzero"):
        QuadraticSurdTruth(a=rational(1), b=rational(0), radicand=2)
    with pytest.raises(ValidationError, match="square-free"):
        QuadraticSurdTruth(a=rational(1), b=rational(1), radicand=8)


def test_tuple_allows_heterogeneous_scalar_positions():
    truth = OrderedTupleTruth(
        items=(
            IntegerTruth(value=3),
            RestrictedConstantTruth(
                constant_type="pi",
                coefficient=rational(1, 2),
                argument=None,
            ),
        )
    )

    assert truth.canonical == "(3,pi/2)"
    assert [item.answer_type for item in truth.items] == [
        AnswerType.INTEGER,
        AnswerType.RESTRICTED_EXACT_CONSTANT,
    ]


def test_set_rejects_recursive_structure_and_duplicates():
    duplicate = IntegerTruth(value=1)
    with pytest.raises(ValidationError, match="duplicate"):
        FiniteSetTruth(
            common_domain=AnswerType.INTEGER,
            elements=(duplicate, duplicate),
        )

    nested = OrderedTupleTruth(items=(IntegerTruth(value=1), IntegerTruth(value=2)))
    with pytest.raises(ValidationError):
        FiniteSetTruth(
            common_domain=AnswerType.INTEGER,
            elements=(nested,),
        )


def test_empty_set_requires_null_domain_and_nonempty_set_forbids_null():
    empty = FiniteSetTruth(common_domain=None, elements=())

    assert empty.common_domain is None
    assert empty.canonical == "{}"

    with pytest.raises(ValidationError, match="empty set common_domain must be null"):
        FiniteSetTruth(common_domain=AnswerType.INTEGER, elements=())
    with pytest.raises(ValidationError, match="nonempty set requires a common_domain"):
        FiniteSetTruth(common_domain=None, elements=(IntegerTruth(value=1),))


def test_nonempty_set_requires_one_subtype_and_shared_field_parameters():
    with pytest.raises(ValidationError, match="match common_domain"):
        FiniteSetTruth(
            common_domain=AnswerType.NONINTEGER_RATIONAL,
            elements=(IntegerTruth(value=1),),
        )

    with pytest.raises(ValidationError, match="share one radicand"):
        FiniteSetTruth(
            common_domain=AnswerType.QUADRATIC_SURD,
            elements=(
                QuadraticSurdTruth(a=rational(0), b=rational(1), radicand=2),
                QuadraticSurdTruth(a=rational(0), b=rational(1), radicand=3),
            ),
        )

    with pytest.raises(ValidationError, match="share one base"):
        FiniteSetTruth(
            common_domain=AnswerType.RESTRICTED_EXACT_CONSTANT,
            elements=(
                RestrictedConstantTruth(
                    constant_type="log",
                    coefficient=rational(1),
                    argument=rational(2),
                ),
                RestrictedConstantTruth(
                    constant_type="log",
                    coefficient=rational(1),
                    argument=rational(3),
                ),
            ),
        )


def test_interval_rejects_complex_or_unordered_endpoints():
    constant = RestrictedConstantTruth(
        constant_type="pi", coefficient=rational(1), argument=None
    )
    with pytest.raises(ValidationError):
        IntervalEndpoint(kind="finite", value=constant)

    with pytest.raises(ValidationError, match="lower endpoint"):
        IntervalComponent(
            lower=IntervalEndpoint(kind="finite", value=IntegerTruth(value=2)),
            upper=IntervalEndpoint(kind="finite", value=IntegerTruth(value=1)),
            lower_closed=True,
            upper_closed=True,
        )


def test_infinity_endpoint_must_be_open():
    with pytest.raises(ValidationError, match="infinity endpoint"):
        IntervalComponent(
            lower=IntervalEndpoint(kind="negative_infinity", value=None),
            upper=IntervalEndpoint(kind="finite", value=IntegerTruth(value=1)),
            lower_closed=True,
            upper_closed=True,
        )


def test_contract_rejects_difficulty_metadata():
    with pytest.raises(ValidationError, match="difficulty"):
        integer_contract(sampler_metadata={"difficulty": "easy"})


def test_contract_validates_controlled_values_and_truth_discriminator():
    with pytest.raises(ValidationError, match="answer_type"):
        integer_contract(answer_type=AnswerType.NONINTEGER_RATIONAL)
    with pytest.raises(ValidationError, match="sampled domain"):
        integer_contract(domain=None)
    with pytest.raises(ValidationError, match="derived task family"):
        integer_contract(task_family=RootTask.EVALUATE)


def test_contract_json_round_trip_preserves_union_subtype():
    original = integer_contract()

    encoded = original.model_dump_json()
    restored = ProblemContract.model_validate_json(encoded)

    assert restored == original
    assert isinstance(restored.ground_truth, IntegerTruth)
    assert json.loads(encoded)["schema_version"] == "exogenous_truth.phase1.v1"


def test_canonical_is_computed_but_not_serialized_and_display_is_absent():
    truth = QuadraticSurdTruth(a=rational(1), b=rational(1, 2), radicand=2)

    assert truth.canonical == "1+sqrt(2)/2"
    assert "canonical" not in truth.model_dump()
    assert "display" not in truth.model_dump()
    assert not hasattr(truth, "display")


def test_interval_union_round_trip_preserves_nested_endpoint_types():
    truth = IntervalUnionTruth(
        components=(
            IntervalComponent(
                lower=IntervalEndpoint(kind="negative_infinity", value=None),
                upper=IntervalEndpoint(
                    kind="finite", value=RationalTruth(value=rational(-1, 2))
                ),
                lower_closed=False,
                upper_closed=True,
            ),
        )
    )
    contract = integer_contract(
        answer_class=AnswerClass.EXACT_STRUCTURE,
        answer_type=AnswerType.INTERVAL_UNION,
        ground_truth=truth,
    )

    restored = ProblemContract.model_validate_json(contract.model_dump_json())

    assert isinstance(restored.ground_truth, IntervalUnionTruth)
    assert isinstance(restored.ground_truth.components[0].upper.value, RationalTruth)
