import json
from pathlib import Path

import pytest

from exogenous_truth.config import SamplerConfig
from exogenous_truth.models import CoreDomain
from exogenous_truth.proposer_evaluation_config import (
    CapabilityId,
    CohortConfig,
    EvaluationConfig,
    PromptArm,
    classify_contract,
    generation_seed,
    paired_generation_seed,
)
from exogenous_truth.sampler import sample_contract


def _config_payload() -> dict:
    return {
        "schema_version": "exogenous_truth.proposer_evaluation.v1",
        "experiment_id": "qwen3-4b-smoke",
        "model": {
            "model_id": "Qwen/Qwen3-4B",
            "served_model_name": "qwen3-4b",
            "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        },
        "cohort": {
            "kind": "natural",
            "seed_start": 0,
            "eligible_contracts": 16,
            "replicates": 1,
            "arms": ["zero_shot", "one_shot"],
        },
        "max_in_flight": 1,
    }


def test_cohort_defaults_to_one_shot_only() -> None:
    config = CohortConfig(eligible_contracts=1, replicates=1)

    assert config.arms == (PromptArm.ONE_SHOT,)


def test_zero_shot_remains_an_explicit_arm() -> None:
    config = CohortConfig(
        eligible_contracts=1,
        replicates=1,
        arms=(PromptArm.ZERO_SHOT,),
    )

    assert config.arms == (PromptArm.ZERO_SHOT,)


def test_config_uses_frozen_sampler_and_qwen_decoding() -> None:
    config = EvaluationConfig.model_validate(_config_payload())

    assert config.sampler == SamplerConfig()
    assert config.decoding.enable_thinking is False
    assert config.decoding.temperature == 0.7
    assert config.decoding.top_p == 0.8
    assert config.decoding.top_k == 20
    assert config.decoding.min_p == 0
    assert config.decoding.max_new_tokens == 2048


def test_config_forbids_unknown_fields_and_mutable_revision() -> None:
    payload = _config_payload()
    payload["unexpected"] = True
    with pytest.raises(ValueError):
        EvaluationConfig.model_validate(payload)

    payload = _config_payload()
    payload["model"]["revision"] = "main"
    with pytest.raises(ValueError, match="immutable commit SHA"):
        EvaluationConfig.model_validate(payload)


def test_config_round_trips_as_json(tmp_path) -> None:
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(_config_payload()), encoding="utf-8")

    config = EvaluationConfig.from_json_file(path)

    assert config.experiment_id == "qwen3-4b-smoke"


def test_contract_classifier_only_accepts_current_phase_two_slices() -> None:
    eligible = []
    unsupported = []
    for seed in range(200):
        contract = sample_contract(SamplerConfig(), seed)
        result = classify_contract(contract)
        (eligible if result.eligible else unsupported).append((contract, result))

    assert eligible
    assert unsupported
    for contract, result in eligible:
        assert contract.domain in {
            CoreDomain.ARITHMETIC_PREALGEBRA,
            CoreDomain.ALGEBRA,
        }
        assert result.capability_id in {
            CapabilityId.EVALUATE_EXACT_ARITHMETIC,
            CapabilityId.SOLVE_UNIVARIATE_AFFINE,
        }
    assert all(result.reason for _, result in unsupported)


def test_generation_seed_is_stable_and_request_specific() -> None:
    first = generation_seed("exp", "model", "contract", "zero_shot", 0)
    assert first == generation_seed("exp", "model", "contract", "zero_shot", 0)
    assert first != generation_seed("exp", "model", "contract", "one_shot", 0)
    assert 0 <= first < 2**31


def test_truth_checked_arm_cannot_mix_with_v1_arms() -> None:
    assert PromptArm("truth_checked").value == "truth_checked"

    payload = _config_payload()
    payload["cohort"]["arms"] = ["truth_checked", "one_shot"]
    with pytest.raises(ValueError, match="separate experiment"):
        EvaluationConfig.model_validate(payload)


def test_nondegenerate_prompt_arms_are_explicit_enum_values() -> None:
    assert PromptArm("nondegenerate_one_shot") is (
        PromptArm.NONDEGENERATE_ONE_SHOT
    )
    assert PromptArm("nondegenerate_three_shot") is (
        PromptArm.NONDEGENERATE_THREE_SHOT
    )


def test_fixed_nondegenerate_cohort_requires_the_frozen_audit_shape() -> None:
    payload = _config_payload()
    payload["cohort"] = {
        "kind": "fixed",
        "fixed_contracts_path": "cohort.jsonl",
        "eligible_contracts": 64,
        "replicates": 1,
        "arms": ["nondegenerate_one_shot", "nondegenerate_three_shot"],
    }

    config = EvaluationConfig.model_validate(payload)

    assert config.cohort.kind == "fixed"
    assert config.cohort.fixed_contracts_path == "cohort.jsonl"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("eligible_contracts", 63),
        ("replicates", 2),
        ("arms", ["nondegenerate_one_shot"]),
        ("fixed_contracts_path", None),
    ],
)
def test_fixed_nondegenerate_cohort_rejects_other_shapes(field, value) -> None:
    payload = _config_payload()
    payload["cohort"] = {
        "kind": "fixed",
        "fixed_contracts_path": "cohort.jsonl",
        "eligible_contracts": 64,
        "replicates": 1,
        "arms": ["nondegenerate_one_shot", "nondegenerate_three_shot"],
    }
    payload["cohort"][field] = value

    with pytest.raises(ValueError, match="fixed nondegenerate cohort"):
        EvaluationConfig.model_validate(payload)


def test_qwen3_8b_base_nondegenerate_config_is_loadable() -> None:
    path = (
        Path(__file__).parents[2]
        / "configs/proposer_evaluation/qwen3_8b_base_nondegenerate_64.json"
    )

    config = EvaluationConfig.from_json_file(path)

    assert config.model.model_id == "Qwen/Qwen3-8B-Base"
    assert config.model.revision == "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
    assert config.cohort.eligible_contracts == 64


def test_paired_generation_seed_is_stable_without_an_arm_component() -> None:
    first = paired_generation_seed("exp", "model", "contract", 0)

    assert first == paired_generation_seed("exp", "model", "contract", 0)
    assert first != paired_generation_seed("exp", "model", "other", 0)
    assert 0 <= first < 2**31
