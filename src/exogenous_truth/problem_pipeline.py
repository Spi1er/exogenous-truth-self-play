from __future__ import annotations

import json
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from fractions import Fraction
from typing import Any

from pydantic import BaseModel

from exogenous_truth.formal_solver import BackendResult
from exogenous_truth.models import ProblemContract
from exogenous_truth.problem_ast import CheckedTypedAST
from exogenous_truth.problem_checker import (
    CheckEvidence,
    CheckSuccess,
    check_candidate,
)
from exogenous_truth.problem_renderer import (
    RenderedProblem,
    RendererConfig,
    render_verified_problem,
)
from exogenous_truth.problem_results import CheckFailure, TerminalCategory
from exogenous_truth.problem_transport import TransportPayload, parse_problem_output
from exogenous_truth.problem_verifier import (
    ProblemVerificationCode,
    ProblemVerificationResult,
    verify_checked_problem,
)
from exogenous_truth.proposer_view import ProposerContractView, build_proposer_view
from exogenous_truth.solver_handoff import SolverHandoff, _build_solver_handoff


VALIDITY_REWARDS = {
    TerminalCategory.PARSE_FAILURE: -1.0,
    TerminalCategory.STATIC_INVALID: -0.8,
    TerminalCategory.VERIFIER_UNKNOWN: -0.6,
    TerminalCategory.ANSWER_MISMATCH: -0.4,
}


@dataclass(frozen=True)
class ProposalTrajectory:
    contract: ProblemContract
    reduced_view: ProposerContractView
    raw_proposer_output: str
    parse_result: TransportPayload | CheckFailure
    check_result: CheckSuccess | CheckFailure | None
    canonical_ast: CheckedTypedAST | None
    canonical_json: bytes | None
    canonical_problem_hash: str | None
    render_semantic_hash: str | None
    checker_evidence: CheckEvidence | None
    backend_result: BackendResult | None
    verification: ProblemVerificationResult | None
    render: RenderedProblem | None
    question_text: str | None
    round_trip_succeeded: bool | None
    terminal_category: TerminalCategory
    validity_reward: float | None
    solver_handoff: SolverHandoff | None

    def debug_record_json(self) -> bytes:
        return json.dumps(
            _jsonable(self),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")


@dataclass(frozen=True)
class CheckedProposalContext:
    contract: ProblemContract
    reduced_view: ProposerContractView
    raw_proposer_output: str
    check_success: CheckSuccess


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value):
        return {item.name: _jsonable(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    raise TypeError(f"cannot serialize trajectory value {type(value).__name__}")


def _early_failure_trajectory(
    contract: ProblemContract,
    view: ProposerContractView,
    raw_output: str,
    parse_result: TransportPayload | CheckFailure,
    check_result: CheckFailure | None,
) -> ProposalTrajectory:
    failure = check_result or parse_result
    if not isinstance(failure, CheckFailure):
        raise TypeError("early failure trajectory requires a CheckFailure")
    return ProposalTrajectory(
        contract=contract,
        reduced_view=view,
        raw_proposer_output=raw_output,
        parse_result=parse_result,
        check_result=check_result,
        canonical_ast=None,
        canonical_json=None,
        canonical_problem_hash=None,
        render_semantic_hash=None,
        checker_evidence=None,
        backend_result=None,
        verification=None,
        render=None,
        question_text=None,
        round_trip_succeeded=None,
        terminal_category=failure.terminal_category,
        validity_reward=VALIDITY_REWARDS[failure.terminal_category],
        solver_handoff=None,
    )


def _base_verified_fields(
    context: CheckedProposalContext, verification: ProblemVerificationResult
) -> dict[str, object]:
    success = context.check_success
    return {
        "contract": context.contract,
        "reduced_view": context.reduced_view,
        "raw_proposer_output": context.raw_proposer_output,
        "parse_result": parse_problem_output(context.raw_proposer_output),
        "check_result": success,
        "canonical_ast": success._checked_ast,
        "canonical_json": success.canonical_json,
        "canonical_problem_hash": success.canonical_problem_hash,
        "render_semantic_hash": success.render_semantic_hash,
        "checker_evidence": success._evidence,
        "backend_result": verification.backend_result,
        "verification": verification,
    }


def _reduce_verification_result(
    context: CheckedProposalContext,
    verification: ProblemVerificationResult,
    renderer_config: RendererConfig,
) -> ProposalTrajectory:
    base = _base_verified_fields(context, verification)
    if verification.code is ProblemVerificationCode.UNKNOWN:
        return ProposalTrajectory(
            **base,
            render=None,
            question_text=None,
            round_trip_succeeded=None,
            terminal_category=TerminalCategory.VERIFIER_UNKNOWN,
            validity_reward=VALIDITY_REWARDS[TerminalCategory.VERIFIER_UNKNOWN],
            solver_handoff=None,
        )
    if verification.code is ProblemVerificationCode.VERIFIED_NOT_EQUAL:
        return ProposalTrajectory(
            **base,
            render=None,
            question_text=None,
            round_trip_succeeded=None,
            terminal_category=TerminalCategory.ANSWER_MISMATCH,
            validity_reward=VALIDITY_REWARDS[TerminalCategory.ANSWER_MISMATCH],
            solver_handoff=None,
        )
    if verification.code is not ProblemVerificationCode.VERIFIED_EQUAL:
        raise TypeError(f"unhandled verification result: {verification.code}")
    artifact = verification.verified_equal_artifact
    if artifact is None:
        raise TypeError("VERIFIED_EQUAL result is missing its verifier artifact")

    rendered = render_verified_problem(artifact, renderer_config)
    handoff = _build_solver_handoff(context.contract, artifact, rendered)
    return ProposalTrajectory(
        **base,
        render=rendered,
        question_text=rendered.question_text,
        round_trip_succeeded=True,
        terminal_category=TerminalCategory.VERIFIED_VALID,
        validity_reward=None,
        solver_handoff=handoff,
    )


def process_proposal(
    contract: ProblemContract,
    raw_proposer_output: str,
    renderer_config: RendererConfig = RendererConfig(),
) -> ProposalTrajectory:
    view = build_proposer_view(contract)
    parsed = parse_problem_output(raw_proposer_output)
    if isinstance(parsed, CheckFailure):
        return _early_failure_trajectory(
            contract, view, raw_proposer_output, parsed, None
        )
    checked = check_candidate(parsed.candidate, view)
    if isinstance(checked, CheckFailure):
        return _early_failure_trajectory(
            contract, view, raw_proposer_output, parsed, checked
        )
    context = CheckedProposalContext(contract, view, raw_proposer_output, checked)
    verification = verify_checked_problem(checked, view)
    return _reduce_verification_result(context, verification, renderer_config)
