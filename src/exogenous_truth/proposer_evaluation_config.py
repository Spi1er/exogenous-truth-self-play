from __future__ import annotations

import hashlib
import json
import re
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from exogenous_truth.config import SamplerConfig
from exogenous_truth.models import AnswerType, CoreDomain, ProblemContract, RootTask
from exogenous_truth.phase2_versions import EVALUATE_PROFILE_ID, SOLVE_PROFILE_ID


EVALUATION_SCHEMA_VERSION = "exogenous_truth.proposer_evaluation.v1"


class CapabilityId(str, Enum):
    EVALUATE_EXACT_ARITHMETIC = EVALUATE_PROFILE_ID
    SOLVE_UNIVARIATE_AFFINE = SOLVE_PROFILE_ID


class PromptArm(str, Enum):
    ZERO_SHOT = "zero_shot"
    ONE_SHOT = "one_shot"
    TRUTH_CHECKED = "truth_checked"
    NONDEGENERATE_ONE_SHOT = "nondegenerate_one_shot"
    NONDEGENERATE_THREE_SHOT = "nondegenerate_three_shot"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(StrictModel):
    model_id: str = Field(min_length=1)
    served_model_name: str = Field(min_length=1)
    revision: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_revision(self) -> "ModelConfig":
        if not (
            re.fullmatch(r"[0-9a-f]{40}", self.revision)
            or self.revision.startswith("local-")
        ):
            raise ValueError("revision must be an immutable commit SHA")
        return self


class DecodingConfig(StrictModel):
    enable_thinking: Literal[False] = False
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    max_new_tokens: int = 2048


class CohortConfig(StrictModel):
    kind: Literal["natural", "fixed"] = "natural"
    fixed_contracts_path: str | None = None
    seed_start: int = Field(default=0, ge=0)
    eligible_contracts: int = Field(ge=1)
    replicates: int = Field(ge=1)
    arms: tuple[PromptArm, ...] = (PromptArm.ONE_SHOT,)

    @model_validator(mode="after")
    def validate_prompt_protocol(self) -> "CohortConfig":
        if self.kind == "fixed":
            expected_arms = (
                PromptArm.NONDEGENERATE_ONE_SHOT,
                PromptArm.NONDEGENERATE_THREE_SHOT,
            )
            if (
                not self.fixed_contracts_path
                or self.eligible_contracts != 64
                or self.replicates != 1
                or self.arms != expected_arms
            ):
                raise ValueError(
                    "fixed nondegenerate cohort requires 64 contracts, one "
                    "replicate, and the paired one-shot/three-shot arms"
                )
        elif self.fixed_contracts_path is not None:
            raise ValueError("natural cohort cannot set fixed_contracts_path")
        if PromptArm.TRUTH_CHECKED in self.arms and self.arms != (
            PromptArm.TRUTH_CHECKED,
        ):
            raise ValueError(
                "truth_checked must run in a separate experiment"
            )
        return self


class EvaluationConfig(StrictModel):
    schema_version: Literal[EVALUATION_SCHEMA_VERSION] = EVALUATION_SCHEMA_VERSION
    experiment_id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9._-]*$")
    model: ModelConfig
    cohort: CohortConfig
    decoding: DecodingConfig = DecodingConfig()
    sampler: SamplerConfig = SamplerConfig()
    max_in_flight: int = Field(default=1, ge=1)
    bootstrap_seed: int = 1729
    bootstrap_samples: int = Field(default=1000, ge=1)
    smoke_experiment_id: str | None = None

    @model_validator(mode="after")
    def validate_frozen_sampler(self) -> "EvaluationConfig":
        if self.sampler != SamplerConfig():
            raise ValueError("natural evaluation must use the default SamplerConfig")
        return self

    @classmethod
    def from_json_file(cls, path: str | Path) -> "EvaluationConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(payload)


class Eligibility(StrictModel):
    eligible: bool
    capability_id: CapabilityId | None
    reason: str


def classify_contract(contract: ProblemContract) -> Eligibility:
    if contract.answer_type not in {
        AnswerType.INTEGER,
        AnswerType.NONINTEGER_RATIONAL,
    }:
        return Eligibility(
            eligible=False,
            capability_id=None,
            reason="answer_type_not_supported_by_current_capabilities",
        )
    if (
        contract.domain is CoreDomain.ARITHMETIC_PREALGEBRA
        and RootTask.EVALUATE in contract.compatible_task_families
    ):
        return Eligibility(
            eligible=True,
            capability_id=CapabilityId.EVALUATE_EXACT_ARITHMETIC,
            reason="eligible",
        )
    if (
        contract.domain is CoreDomain.ALGEBRA
        and RootTask.SOLVE in contract.compatible_task_families
    ):
        return Eligibility(
            eligible=True,
            capability_id=CapabilityId.SOLVE_UNIVARIATE_AFFINE,
            reason="eligible",
        )
    return Eligibility(
        eligible=False,
        capability_id=None,
        reason="sampled_domain_not_supported_by_current_capabilities",
    )


def generation_seed(
    experiment_id: str,
    model_id: str,
    contract_id: str,
    arm: str,
    replicate: int,
) -> int:
    payload = "\x1f".join(
        (experiment_id, model_id, contract_id, arm, str(replicate))
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31)


def paired_generation_seed(
    experiment_id: str,
    model_id: str,
    contract_id: str,
    replicate: int,
) -> int:
    payload = "\x1f".join(
        (experiment_id, model_id, contract_id, str(replicate))
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31)
