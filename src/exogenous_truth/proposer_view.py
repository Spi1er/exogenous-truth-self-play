from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from exogenous_truth.models import (
    AnswerType,
    CoreDomain,
    DomainControl,
    GroundTruth,
    ProblemContract,
    RootTask,
    TaskFamilyControl,
)
from exogenous_truth.phase2_versions import PROPOSER_VIEW_VERSION


class ProposerContractView(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    view_version: Literal[PROPOSER_VIEW_VERSION] = PROPOSER_VIEW_VERSION
    answer_type: AnswerType
    ground_truth: GroundTruth
    truth_invariants: dict[str, Any]
    domain_control: DomainControl
    domain: CoreDomain | None
    compatible_domains: tuple[CoreDomain, ...]
    task_family_control: TaskFamilyControl
    task_family: RootTask | None
    compatible_task_families: tuple[RootTask, ...]


def build_proposer_view(contract: ProblemContract) -> ProposerContractView:
    return ProposerContractView(
        answer_type=contract.answer_type,
        ground_truth=contract.ground_truth,
        truth_invariants=contract.truth_invariants,
        domain_control=contract.domain_control,
        domain=contract.domain,
        compatible_domains=contract.compatible_domains,
        task_family_control=contract.task_family_control,
        task_family=contract.task_family,
        compatible_task_families=contract.compatible_task_families,
    )


def compact_view_json(view: ProposerContractView) -> str:
    return json.dumps(
        view.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
    )
