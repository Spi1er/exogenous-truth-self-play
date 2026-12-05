import json

import pytest
from pydantic import ValidationError

from exogenous_truth.models import (
    AnswerClass,
    AnswerType,
    CoreDomain,
    DomainControl,
    IntegerTruth,
    ProblemContract,
    RootTask,
    TaskFamilyControl,
)
from exogenous_truth.proposer_view import (
    ProposerContractView,
    build_proposer_view,
    compact_view_json,
)


@pytest.fixture
def integer_contract() -> ProblemContract:
    return ProblemContract(
        contract_id="contract-7",
        seed=7,
        answer_class=AnswerClass.EXACT_SCALAR,
        answer_type=AnswerType.INTEGER,
        ground_truth=IntegerTruth(value=2),
        truth_invariants={"answer_type": "integer", "sign": "positive"},
        domain=CoreDomain.ARITHMETIC_PREALGEBRA,
        task_family=None,
        domain_control=DomainControl.SAMPLED,
        task_family_control=TaskFamilyControl.DERIVED,
        compatible_domains=(
            CoreDomain.ARITHMETIC_PREALGEBRA,
            CoreDomain.ALGEBRA,
        ),
        compatible_task_families=(RootTask.EVALUATE, RootTask.SOLVE),
        verifier_id="typed-exact-v1",
        sampler_metadata={"integer_branch": "nonzero"},
    )


def test_view_has_only_confirmed_fields_in_confirmed_order(integer_contract):
    view = build_proposer_view(integer_contract)

    assert list(view.model_dump(mode="json")) == [
        "view_version",
        "answer_type",
        "ground_truth",
        "truth_invariants",
        "domain_control",
        "domain",
        "compatible_domains",
        "task_family_control",
        "task_family",
        "compatible_task_families",
    ]
    encoded = compact_view_json(view)
    assert "contract_id" not in encoded
    assert "seed" not in encoded
    assert "verifier_id" not in encoded
    assert "sampler_metadata" not in encoded
    assert encoded == json.dumps(
        view.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")
    )


def test_view_reuses_typed_ground_truth(integer_contract):
    restored = ProposerContractView.model_validate_json(
        compact_view_json(build_proposer_view(integer_contract))
    )

    assert restored.ground_truth == integer_contract.ground_truth


def test_view_is_strict_and_immutable(integer_contract):
    payload = build_proposer_view(integer_contract).model_dump(mode="json")
    payload["contract_id"] = "must-not-be-accepted"

    with pytest.raises(ValidationError):
        ProposerContractView.model_validate(payload)

    view = build_proposer_view(integer_contract)
    with pytest.raises(ValidationError):
        view.answer_type = AnswerType.NONINTEGER_RATIONAL
