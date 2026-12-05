from exogenous_truth.config import SamplerConfig
from exogenous_truth.models import (
    AnswerClass,
    AnswerType,
    CoreDomain,
    DomainControl,
    RootTask,
    TaskFamilyControl,
)
from exogenous_truth.sampler import (
    sample_answer_class,
    sample_answer_type,
    sample_contract,
)


class DrawRng:
    def __init__(self, *draws):
        self.draws = iter(draws)

    def random(self):
        return next(self.draws)


def test_sampler_uses_confirmed_class_and_subtype_weight_boundaries():
    config = SamplerConfig()

    assert sample_answer_class(config, DrawRng(0.00)) is AnswerClass.EXACT_SCALAR
    assert sample_answer_class(config, DrawRng(0.80)) is AnswerClass.EXACT_STRUCTURE
    assert sample_answer_type(
        AnswerClass.EXACT_SCALAR, config, DrawRng(0.35)
    ) is AnswerType.NONINTEGER_RATIONAL
    assert sample_answer_type(
        AnswerClass.EXACT_STRUCTURE, config, DrawRng(0.80)
    ) is AnswerType.INTERVAL_UNION


def test_sampled_domain_and_family_belong_to_recorded_compatible_sets():
    config = SamplerConfig(
        answer_class_weights=(1.0, 0.0),
        exact_scalar_weights=(1.0, 0.0, 0.0, 0.0),
        integer_zero_probability=1.0,
        domain_control=DomainControl.SAMPLED,
        task_family_control=TaskFamilyControl.SAMPLED,
    )

    contract = sample_contract(config, seed=7)

    assert contract.domain in contract.compatible_domains
    assert contract.task_family in contract.compatible_task_families
    assert contract.answer_type is AnswerType.INTEGER


def test_free_domain_records_all_candidates_and_uses_their_ordered_family_union():
    config = SamplerConfig(
        answer_class_weights=(1.0, 0.0),
        exact_scalar_weights=(1.0, 0.0, 0.0, 0.0),
        integer_zero_probability=1.0,
        domain_control=DomainControl.FREE,
        task_family_control=TaskFamilyControl.SAMPLED,
    )

    contract = sample_contract(config, seed=11)

    assert contract.domain is None
    assert contract.compatible_domains == tuple(CoreDomain)
    assert contract.compatible_task_families == tuple(RootTask)
    assert contract.task_family in tuple(RootTask)


def test_derived_family_is_null_but_compatible_families_are_recorded():
    contract = sample_contract(SamplerConfig(), seed=19)

    assert contract.task_family is None
    assert contract.compatible_task_families


def test_same_config_and_seed_produce_byte_identical_contract_json():
    config = SamplerConfig()

    first = (sample_contract(config, seed=23).model_dump_json() + "\n").encode()
    second = (sample_contract(config, seed=23).model_dump_json() + "\n").encode()

    assert first == second


def test_contract_id_changes_with_seed():
    config = SamplerConfig(
        answer_class_weights=(1.0, 0.0),
        exact_scalar_weights=(1.0, 0.0, 0.0, 0.0),
        integer_zero_probability=1.0,
    )

    assert sample_contract(config, seed=1).contract_id != sample_contract(
        config, seed=2
    ).contract_id
