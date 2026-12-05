from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictStr,
    field_validator,
    model_validator,
)

from exogenous_truth.models import AnswerType, GroundTruth, ProblemContract
from exogenous_truth.phase2_versions import (
    EVALUATE_PROFILE_ID,
    PROBLEM_DSL_VERSION,
    RENDER_SEMANTICS_VERSION,
    RENDERER_VERSION,
    SOLVE_PROFILE_ID,
    SOLVER_HANDOFF_VERSION,
    TYPED_AST_VERSION,
)
from exogenous_truth.problem_renderer import (
    RenderedProblem,
    validate_render_round_trip,
)
from exogenous_truth.problem_verifier import VerifiedEqualArtifact


Sha256Hex = Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]


class SolverHandoff(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    handoff_version: Literal[SOLVER_HANDOFF_VERSION]
    contract_id: StrictStr
    truth_schema_version: Literal["exogenous_truth.phase1.v1"]
    problem_dsl_version: Literal[PROBLEM_DSL_VERSION]
    typed_ast_version: Literal[TYPED_AST_VERSION]
    capability_profile_id: Literal[EVALUATE_PROFILE_ID, SOLVE_PROFILE_ID]
    render_semantics_version: Literal[RENDER_SEMANTICS_VERSION]
    renderer_version: Literal[RENDERER_VERSION]
    canonical_problem_hash: Sha256Hex
    render_semantic_hash: Sha256Hex
    answer_type: AnswerType
    ground_truth: GroundTruth
    question_text: StrictStr

    @field_validator("answer_type", mode="before")
    @classmethod
    def parse_canonical_answer_type(cls, value: object) -> object:
        if type(value) is str:
            try:
                return AnswerType(value)
            except ValueError:
                return value
        return value

    @model_validator(mode="after")
    def validate_answer_type(self) -> SolverHandoff:
        if self.answer_type is not self.ground_truth.answer_type:
            raise ValueError("answer_type must match ground_truth.answer_type")
        return self

    def canonical_json_bytes(self) -> bytes:
        return json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")


def _build_solver_handoff(
    contract: ProblemContract,
    artifact: VerifiedEqualArtifact,
    rendered: RenderedProblem,
) -> SolverHandoff:
    validate_render_round_trip(rendered, artifact)
    success = artifact._check_success
    versions = success._evidence.effective_versions
    return SolverHandoff(
        handoff_version=SOLVER_HANDOFF_VERSION,
        contract_id=contract.contract_id,
        truth_schema_version=contract.schema_version,
        problem_dsl_version=versions.problem_dsl,
        typed_ast_version=versions.typed_ast,
        capability_profile_id=success._evidence.capability_profile_id,
        render_semantics_version=versions.render_semantics,
        renderer_version=rendered.renderer_version,
        canonical_problem_hash=artifact.canonical_problem_hash,
        render_semantic_hash=artifact.render_semantic_hash,
        answer_type=contract.answer_type,
        ground_truth=contract.ground_truth,
        question_text=rendered.question_text,
    )
