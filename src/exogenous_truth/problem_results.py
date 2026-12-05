from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from exogenous_truth.phase2_versions import (
    CHECK_RESULT_VERSION,
    MAX_DEPTH,
    MAX_NODES,
    PROBLEM_DSL_VERSION,
    PROPOSER_VIEW_VERSION,
    RENDER_SEMANTICS_VERSION,
    RENDERER_VERSION,
    TYPED_AST_VERSION,
)


class TerminalCategory(str, Enum):
    PARSE_FAILURE = "PARSE_FAILURE"
    STATIC_INVALID = "STATIC_INVALID"
    VERIFIER_UNKNOWN = "VERIFIER_UNKNOWN"
    ANSWER_MISMATCH = "ANSWER_MISMATCH"
    VERIFIED_VALID = "VERIFIED_VALID"


class CheckStage(str, Enum):
    TRANSPORT = "transport"
    JSON = "json"
    SCHEMA = "schema"
    RESOURCE = "resource"
    BINDING = "binding"
    TYPING = "typing"
    CAPABILITY = "capability"
    CONTRACT = "contract"
    SEMANTIC = "semantic"


@dataclass(frozen=True)
class ResourceUsage:
    node_count: int
    max_depth: int
    node_limit: int = MAX_NODES
    depth_limit: int = MAX_DEPTH


@dataclass(frozen=True)
class EffectiveVersions:
    problem_dsl: str
    proposer_view: str
    typed_ast: str
    capability_profile: str | None
    check_result: str
    render_semantics: str
    renderer: str


def effective_versions(capability_profile: str | None = None) -> EffectiveVersions:
    return EffectiveVersions(
        problem_dsl=PROBLEM_DSL_VERSION,
        proposer_view=PROPOSER_VIEW_VERSION,
        typed_ast=TYPED_AST_VERSION,
        capability_profile=capability_profile,
        check_result=CHECK_RESULT_VERSION,
        render_semantics=RENDER_SEMANTICS_VERSION,
        renderer=RENDERER_VERSION,
    )


@dataclass(frozen=True)
class CheckFailure:
    terminal_category: TerminalCategory
    stage: CheckStage
    stable_error_code: str
    json_path: str
    reason: str
    observed_resource_usage: ResourceUsage | None
    effective_versions: EffectiveVersions
